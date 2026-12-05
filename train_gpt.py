"""Step 1: train the base word-level GPT exactly as in the Module 9 GPT Practical notebook.

Saves models/gpt_base.pth and models/gpt_vocab.json (the vocabulary the API needs).

Usage:
    python train_gpt.py                 # 2500 steps on GPU / Apple MPS, 2000 on CPU
    python train_gpt.py --steps 1000    # quicker run
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from helper_lib.gpt import (GPT, SEQ_LEN, TextDataset, build_vocab, encode, generate, load_corpus,
                            save_vocab, tokenize)
from helper_lib.rl import CLOSING, OPENING
from helper_lib.utils import pick_device


@torch.no_grad()
def evaluate(model, loader, criterion, device, max_batches=40):
    model.eval()
    total, n = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        logits, _ = model(x.to(device))
        total += criterion(logits.reshape(-1, logits.size(-1)), y.to(device).reshape(-1)).item()
        n += 1
    model.train()
    return total / max(n, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = args.device or pick_device()
    steps = args.steps or (2500 if device != "cpu" else 2000)
    print(f"Training base GPT on: {device} for {steps} steps")

    tokens = tokenize(load_corpus())
    # The RL format phrases must be in the vocabulary, or the model could never say them
    vocab = build_vocab(tokens, extra_words=OPENING + CLOSING)
    encoded = encode(tokens, vocab)
    split = int(0.95 * len(encoded))
    train_loader = DataLoader(TextDataset(encoded[:split]), batch_size=64, shuffle=True, drop_last=True)
    val_loader = DataLoader(TextDataset(encoded[split:]), batch_size=64, shuffle=False, drop_last=True)
    print(f"Corpus: {len(tokens):,} tokens, vocabulary {len(vocab):,}")

    model = GPT().to(device)
    print(f"GPT parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    history = {"step": [], "train_loss": [], "val_loss": []}
    step, running, start = 0, [], time.time()
    model.train()
    while step < steps:
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running.append(loss.item())
            step += 1
            if step % 250 == 0 or step == steps:
                avg = sum(running[-250:]) / len(running[-250:])
                val = evaluate(model, val_loader, criterion, device)
                history["step"].append(step)
                history["train_loss"].append(avg)
                history["val_loss"].append(val)
                print(f"  step {step}/{steps}  train loss {avg:.3f} (ppl {math.exp(avg):.0f})  "
                      f"val loss {val:.3f} (ppl {math.exp(val):.0f})  [{time.time() - start:.0f}s]", flush=True)
            if step >= steps:
                break

    model.cpu()
    torch.save(model.state_dict(), "models/gpt_base.pth")
    save_vocab(vocab, "models/gpt_vocab.json")
    with open("outputs/gpt_base_history.json", "w") as fh:
        json.dump(history, fh, indent=2)
    print("Saved models/gpt_base.pth and models/gpt_vocab.json")

    inv_vocab = {i: w for w, i in vocab.items()}
    print("\nSample from the base model:")
    _, text = generate(model, vocab, inv_vocab, "what do you think of the count", max_new_tokens=25,
                       temperature=0.8, seed=0)
    print("  what do you think of the count ->", text)


if __name__ == "__main__":
    main()
