"""Step 2: post-train the base GPT with reinforcement learning (Module 11's policy gradient) so every
response follows the format

    "my dear friend ... said the count"

Loads models/gpt_base.pth, saves models/gpt_rl.pth.

Usage:
    python train_rl.py                 # 300 policy-gradient epochs
    python train_rl.py --epochs 200    # quicker run
"""
import argparse
import json
import random

import torch

from helper_lib.gpt import GPT, encode, generate, load_corpus, load_vocab, tokenize
from helper_lib.rl import CLOSING, OPENING, Environment, Policy, follows_format, train_policy
from helper_lib.utils import pick_device

TEST_PROMPTS = ["what do you think of the count", "where is the ship", "who is dantes",
                "tell me about the prison", "why did he leave marseilles"]


def format_rate(model, vocab, inv_vocab, device, n=50):
    """Share of sampled responses (temperature 1.0) that follow the format exactly."""
    hits = 0
    for i in range(n):
        prompt = TEST_PROMPTS[i % len(TEST_PROMPTS)]
        n_new = 30 - len(tokenize(prompt))
        _, text = generate(model, vocab, inv_vocab, prompt, max_new_tokens=n_new, temperature=1.0, device=device)
        hits += follows_format(text.split())
    return hits / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta", type=float, default=0.05, help="KL penalty weight")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    device = args.device or pick_device()
    print(f"RL post-training on: {device}")
    print(f"Target format: '{' '.join(OPENING)} ... {' '.join(CLOSING)}'")

    vocab, inv_vocab = load_vocab("models/gpt_vocab.json")
    encoded = encode(tokenize(load_corpus()), vocab)
    policy = GPT()
    policy.load_state_dict(torch.load("models/gpt_base.pth", map_location="cpu"))
    policy.to(device)

    before = format_rate(policy, vocab, inv_vocab, device)
    print(f"Base model follows the format in {before:.0%} of sampled responses")

    env = Environment(encoded, inv_vocab, n_episodes=128, device=device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    agent = Policy(policy, optimizer, beta=args.beta)
    history = train_policy(agent, env, epochs=args.epochs)

    after = format_rate(policy, vocab, inv_vocab, device)
    print(f"\nPost-trained model follows the format in {after:.0%} of sampled responses (base: {before:.0%})")

    policy.cpu()
    torch.save(policy.state_dict(), "models/gpt_rl.pth")
    history["format_rate_before"], history["format_rate_after"] = before, after
    with open("outputs/rl_history.json", "w") as fh:
        json.dump(history, fh, indent=2)
    print("Saved models/gpt_rl.pth")

    print("\nSample responses from the post-trained model:")
    for prompt in TEST_PROMPTS[:3]:
        n_new = 30 - len(tokenize(prompt))
        _, text = generate(policy, vocab, inv_vocab, prompt, max_new_tokens=n_new, temperature=1.0, seed=1)
        print(f"  {prompt} -> {text}")


if __name__ == "__main__":
    main()
