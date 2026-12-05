"""RL post-training of the word-level GPT, following the Module 11 notebook
(Module_11_ReinforcementLearningAndLLM.ipynb).

Same RL framing as Module 11:
- state       = the current context (prompt + words generated so far)
- action      = the next word, sampled from the GPT
- reward      = a shaped reward that scores how well the response follows the target format
- Environment = holds the state, `reset()` starts episodes, `step(action)` appends a word and returns the reward
- Policy      = `get_action()`, `compute_loss()` = -(logp * weights).mean(), `train_one_epoch()`

Target format: every response starts with "my dear friend" and ends with "said the count",
so the GPT answers in the voice of the Count of Monte Cristo. (Lowercase, no punctuation: the GPT's
vocabulary has neither.) RL can only strengthen behaviour the base model already produces now and then, so
the format is built from words the base GPT uses often; a phrase like "let me know if you have any other
questions" almost never appears in the novel, so the policy would never sample it and never get rewarded.

Changes needed to scale Module 11's toy example to a real GPT (all from the Spinning Up policy-gradient
tutorial that Module 11 is based on, plus the standard RLHF KL term):
- episodes run as a batch of 128 at once instead of one by one
- each word is weighted by its reward-to-go (rewards that come after it) minus a baseline, not by the
  whole-episode return, which lowers the variance of the gradient
- a KL penalty keeps the policy close to the base GPT, so the body of the response stays fluent
"""
import copy
import random
import time

import torch
import torch.nn.functional as F

from .gpt import SEQ_LEN, next_token_logits

OPENING = "my dear friend".split()
CLOSING = "said the count".split()
MAX_PROMPT_LEN = 8        # prompts are 1-8 words; the response fills the rest of the 30-word window
FORMAT_BONUS = 5.0        # like Module 11's +50 for ending in 'm': a big bonus for the full target behaviour
MAX_RETURN = len(OPENING) + len(CLOSING) + FORMAT_BONUS


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------
def word_reward(word, t, n_words):
    """Reward for putting `word` at position t of an n_words-long response.

    +1 for each opening word in its place (the first 3 positions), +1 for each closing word in its place
    (the last 3 positions), 0 for body words. Word-by-word credit gives the policy a learning signal
    long before it can produce a perfect response.
    """
    if t < len(OPENING):
        return 1.0 if word == OPENING[t] else 0.0
    k = t - (n_words - len(CLOSING))
    if k >= 0:
        return 1.0 if word == CLOSING[k] else 0.0
    return 0.0


def follows_format(response_words) -> bool:
    return response_words[:len(OPENING)] == OPENING and response_words[-len(CLOSING):] == CLOSING


def shaped_reward(response_words):
    """Total reward of a full response (max 3 + 3 + 5 = 11), as in Module 11's shaped_reward()."""
    n = len(response_words)
    total = sum(word_reward(w, t, n) for t, w in enumerate(response_words))
    return total + (FORMAT_BONUS if follows_format(response_words) else 0.0)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
def sample_prompts(encoded_corpus, n, length):
    """n random `length`-word windows from the corpus, as an (n, length) tensor."""
    starts = [random.randrange(0, len(encoded_corpus) - length) for _ in range(n)]
    return torch.tensor([encoded_corpus[s: s + length] for s in starts], dtype=torch.long)


class Environment:
    """A batch of text-generation episodes. Each episode starts from a random 1-8 word prompt taken from
    the novel and ends when the 30-word context window is full."""

    def __init__(self, encoded_corpus, inv_vocab, n_episodes=128, device="cpu"):
        self.encoded_corpus = encoded_corpus
        self.inv_vocab = inv_vocab
        self.n_episodes = n_episodes
        self.device = device

    def reset(self):
        p_len = random.randint(1, MAX_PROMPT_LEN)
        self.prompt = sample_prompts(self.encoded_corpus, self.n_episodes, p_len).to(self.device)
        self.state = self.prompt.clone()
        self.n_words = SEQ_LEN - p_len          # response length
        return self.state

    def step(self, actions):
        """Append one word to every episode; return (new_context, reward, done)."""
        self.state = torch.cat([self.state, actions.unsqueeze(1)], dim=1)
        t = self.state.size(1) - self.prompt.size(1) - 1
        words = [self.inv_vocab[int(a)] for a in actions.tolist()]
        reward = torch.tensor([word_reward(w, t, self.n_words) for w in words], device=self.device)
        done = t == self.n_words - 1
        if done:                                # end-of-episode bonus for the exact format
            bonus = [FORMAT_BONUS if follows_format(r) else 0.0 for r in self.response_words()]
            reward = reward + torch.tensor(bonus, device=self.device)
        return self.state, reward, done

    def responses(self):
        return self.state[:, self.prompt.size(1):]

    def response_words(self):
        return [[self.inv_vocab[int(t)] for t in row] for row in self.responses().tolist()]


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
def response_logprobs(model, prompts, responses):
    """log pi(word_t | context_t) for every generated word, shape (n, T), in one forward pass."""
    full = torch.cat([prompts, responses], dim=1)          # length <= SEQ_LEN, so nothing is truncated
    logits, _ = model(full[:, :-1])
    logits = logits[:, prompts.size(1) - 1:, :].clone()    # the positions that predicted the response
    logits[..., 0] = float("-inf")                         # same masking as at sampling time
    logits[..., 1] = float("-inf")
    return F.log_softmax(logits, dim=-1).gather(-1, responses.unsqueeze(-1))[..., 0]   # [..., 0], not .squeeze(): safer on Apple MPS


class Policy:
    def __init__(self, model, optimizer, beta=0.05):
        self.model = model
        self.optimizer = optimizer
        self.beta = beta
        self.reference = copy.deepcopy(model).eval()       # frozen base GPT for the KL penalty
        for p in self.reference.parameters():
            p.requires_grad_(False)
        self.model.eval()                                  # dropout off, so sampling and updates match

    @torch.no_grad()
    def get_action(self, context):
        """Sample the next word for every episode from the GPT (same as Module 11's get_action)."""
        dist = torch.distributions.Categorical(logits=next_token_logits(self.model, context))
        action = dist.sample()
        return action, dist.log_prob(action)

    def compute_loss(self, logp, weights, kl):
        """Module 11's policy-gradient loss -(logp * weights).mean(), plus the KL penalty."""
        return -(logp * weights).mean() + self.beta * kl.mean()

    def train_one_epoch(self, env):
        # 1) collect experience by acting in the environment with the current policy
        context, rewards = env.reset(), []
        while True:
            action, _ = self.get_action(context)
            context, reward, done = env.step(action)
            rewards.append(reward)
            if done:
                break
        rewards = torch.stack(rewards, dim=1)                              # (n, T)

        # 2) weight for each log pi(a|s): reward-to-go minus a baseline (the mean at that position)
        reward_to_go = rewards.flip(1).cumsum(1).flip(1)
        weights = reward_to_go - reward_to_go.mean(0, keepdim=True)
        weights = weights / (weights.std() + 1e-6)

        # 3) recompute log-probs with gradients (one pass instead of keeping 25 graphs from the rollout)
        responses = env.responses()
        logp = response_logprobs(self.model, env.prompt, responses)
        with torch.no_grad():
            ref_logp = response_logprobs(self.reference, env.prompt, responses)
        log_ratio = ref_logp - logp
        kl = torch.exp(log_ratio) - log_ratio - 1                         # per-word KL(policy || base) estimate

        # 4) a single policy-gradient update step
        self.optimizer.zero_grad()
        loss = self.compute_loss(logp, weights, kl)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        words = env.response_words()
        returns = rewards.sum(1)
        rate = sum(follows_format(w) for w in words) / len(words)
        return loss.item(), returns.mean().item(), rate, kl.mean().item()


def train_policy(policy, env, epochs=400, log_every=20):
    """Module 11's training loop: repeat train_one_epoch and record the average return."""
    history = {"epoch": [], "return": [], "format_rate": [], "kl": []}
    start = time.time()
    for epoch in range(1, epochs + 1):
        loss, ret, rate, kl = policy.train_one_epoch(env)
        history["epoch"].append(epoch)
        history["return"].append(ret)
        history["format_rate"].append(rate)
        history["kl"].append(kl)
        if epoch % log_every == 0 or epoch == 1 or epoch == epochs:
            print(f"  epoch {epoch:4d}/{epochs}  loss {loss:7.3f}  return {ret:6.2f} / {MAX_RETURN:.0f}  "
                  f"format followed {rate:6.1%}  KL {kl:.3f}  [{time.time() - start:.0f}s]", flush=True)
    return history
