"""Train the Energy-Based Model on CIFAR-10 and save its weights (Assignment 4).

Usage:
    python train_ebm.py               # default 10 epochs, 40 Langevin steps per batch
    python train_ebm.py --epochs 5    # shorter run
    python train_ebm.py --device cpu  # force CPU if MPS gives errors
"""
import argparse
import json

import torch

from helper_lib import get_cifar10_loader, get_model, save_samples_grid, save_model
from helper_lib.ebm import generate_ebm_samples
from helper_lib.trainer import train_ebm
from helper_lib.utils import pick_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=40, help="Langevin steps per training batch")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = args.device or pick_device()
    print(f"Training energy-based model on: {device}")

    loader = get_cifar10_loader(batch_size=args.batch_size, train=True)
    model = get_model("EBM")
    print(f"EnergyModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    def on_epoch_end(epoch, m):
        # Same sampler the API uses: start from noise and run Langevin dynamics
        if epoch == 1 or epoch == args.epochs:
            imgs = generate_ebm_samples(m, num_samples=16, steps=200, device=device, seed=0)
            save_samples_grid(imgs, f"outputs/ebm_epoch_{epoch:02d}.png", upscale=4)
            print(f"  saved outputs/ebm_epoch_{epoch:02d}.png")

    history = train_ebm(model, loader, device=device, epochs=args.epochs, lr=args.lr,
                        steps=args.steps, on_epoch_end=on_epoch_end)

    model.cpu()
    save_model(model, "models/ebm.pth")
    with open("outputs/ebm_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("Saved models/ebm.pth")


if __name__ == "__main__":
    main()
