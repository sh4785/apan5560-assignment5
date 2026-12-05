"""Word-level GPT from the Module 9 GPT Practical (Practical_GPT.ipynb), packaged for training and the API.

Same preprocessing and architecture as the notebook:
- The Count of Monte Cristo (Project Gutenberg), lowercased, punctuation stripped, split on whitespace
- 10,000-word vocabulary: 0 = <PAD>, 1 = <UNK>, 2..9999 = most frequent words
- Token + learned positional embeddings -> one Transformer block (8 heads) -> linear LM head
"""
import json
import os
import re
import urllib.request
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/1184/pg1184.txt"
SEQ_LEN = 30
VOCAB_SIZE = 10_000
EMBED_DIM = 256
NUM_HEADS = 8
FF_DIM = 512


# ---------------------------------------------------------------------------
# Data: corpus, tokenizer, vocabulary
# ---------------------------------------------------------------------------
def load_corpus(cache_path: str = "data/monte_cristo.txt") -> str:
    """Download (once) and return the novel text, without the Gutenberg licence header/footer."""
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as fh:
            raw_text = fh.read()
    else:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with urllib.request.urlopen(GUTENBERG_URL, timeout=60) as resp:
            raw_text = resp.read().decode("utf-8")
        with open(cache_path, "w", encoding="utf-8") as fh:
            fh.write(raw_text)
    start_idx = raw_text.find("Chapter 1")
    end_idx = raw_text.rfind("Chapter 5")
    return raw_text[start_idx:end_idx]


def tokenize(text: str):
    """Notebook tokenizer: keep letters/digits/whitespace, lowercase, split on whitespace."""
    return re.sub(r"[^a-zA-Z0-9\s]", "", text).lower().split()


def build_vocab(tokens, vocab_size: int = VOCAB_SIZE, extra_words=()):
    """word -> id, ordered by frequency. `extra_words` are guaranteed a slot (used for the RL format phrases)."""
    counter = Counter(tokens)
    words = [w for w, _ in counter.most_common(vocab_size - 2)]
    missing = [w for w in dict.fromkeys(extra_words) if w not in words]
    if missing:                                   # swap the rarest words out for any missing format words
        words = words[: len(words) - len(missing)] + missing
    vocab = {w: i + 2 for i, w in enumerate(words)}
    vocab["<PAD>"] = 0
    vocab["<UNK>"] = 1
    return vocab


def save_vocab(vocab, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(vocab, fh)


def load_vocab(path: str):
    with open(path) as fh:
        vocab = json.load(fh)
    return vocab, {i: w for w, i in vocab.items()}


def encode(words, vocab):
    return [vocab.get(w, vocab["<UNK>"]) for w in words]


class TextDataset(Dataset):
    """Sliding windows: item i is (tokens[i : i+SEQ_LEN], tokens[i+1 : i+SEQ_LEN+1])."""

    def __init__(self, data, seq_len: int = SEQ_LEN):
        self.data, self.seq_len = data, seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        return (torch.tensor(self.data[idx: idx + self.seq_len], dtype=torch.long),
                torch.tensor(self.data[idx + 1: idx + self.seq_len + 1], dtype=torch.long))


# ---------------------------------------------------------------------------
# Model (identical to the notebook)
# ---------------------------------------------------------------------------
def causal_attention_mask(n_dest, n_src, device):
    """True where attention is ALLOWED (query i may look at key j iff j <= i)."""
    i = torch.arange(n_dest, device=device).unsqueeze(1)
    j = torch.arange(n_src, device=device).unsqueeze(0)
    return i >= j


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return self.token_emb(x) + self.pos_emb(positions)


class TransformerBlock(nn.Module):
    def __init__(self, num_heads, embed_dim, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout_rate, batch_first=True)
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim), nn.ReLU(), nn.Linear(ff_dim, embed_dim), nn.Dropout(dropout_rate),
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        allowed = causal_attention_mask(x.size(1), x.size(1), x.device)
        attn_output, attn_weights = self.attn(x, x, x, attn_mask=~allowed, need_weights=True,
                                              average_attn_weights=True)
        x = self.ln_1(x + self.dropout_1(attn_output))
        x = self.ln_2(x + self.ffn(x))
        return x, attn_weights


class GPT(nn.Module):
    def __init__(self, max_len=SEQ_LEN, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM,
                 num_heads=NUM_HEADS, ff_dim=FF_DIM):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        x, attn_weights = self.transformer(x)
        return self.lm_head(x), attn_weights


# ---------------------------------------------------------------------------
# Generation (same sampling rules as the notebook's TextGenerator)
# ---------------------------------------------------------------------------
def next_token_logits(model, tokens, seq_len=SEQ_LEN):
    """Logits for the next token given a (B, L) batch of token ids (context truncated to seq_len)."""
    logits, _ = model(tokens[:, -seq_len:])
    logits = logits[:, -1, :].clone()
    logits[:, 0] = float("-inf")     # never generate <PAD>
    logits[:, 1] = float("-inf")     # never generate <UNK>
    return logits


@torch.no_grad()
def generate(model, vocab, inv_vocab, prompt: str, max_new_tokens: int = 25, temperature: float = 1.0,
             top_k=None, device="cpu", seed=None):
    """Autoregressive sampling. Returns (full_text, generated_part)."""
    if seed is not None:
        torch.manual_seed(seed)
    model.eval()
    ids = encode(tokenize(prompt), vocab)
    if not ids:
        raise ValueError("Prompt produced no tokens.")
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        logits = next_token_logits(model, x) / max(temperature, 1e-6)
        if top_k is not None:
            kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
            logits[logits < kth] = float("-inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        x = torch.cat([x, nxt], dim=1)
    words = [inv_vocab[int(i)] for i in x[0].tolist()]
    return " ".join(words), " ".join(words[len(ids):])
