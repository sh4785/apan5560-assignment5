"""Train the diffusion model (UNet noise predictor) on CIFAR-10 and save its weights (Assignment 4).

Usage:
    python train_diffusion.py               # default 30 epochs (3+ is enough for the assignment), auto-picks GPU / Apple MPS / CPU
    python train_diffusion.py --epochs 10   # shorter run
    python train_diffusion.py --device cpu  # force CPU if MPS gives errors
"""
import argparse
import json

import torch

from helper_lib import get_cifar10_loader, get_model, save_samples_grid, save_model
from helper_lib.diffusion import Diffusion
from helper_lib.trainer import train_diffusion
from helper_lib.utils import pick_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = args.device or pick_device()
    print(f"Training diffusion model on: {device}")

    loader = get_cifar10_loader(batch_size=args.batch_size, train=True)
    model = get_model("Diffusion")
    diffusion = Diffusion(T=1000)
    print(f"UNet parameters: {sum(p.numel() for p in model.parameters()):,}")

    def on_epoch_end(epoch, ema_model):
        # Save a sample grid after epoch 1 and at the end, to show progress
        if epoch == 1 or epoch == args.epochs:
            imgs = diffusion.sample(ema_model, num_samples=16, steps=100, device=device, seed=0)
            save_samples_grid(imgs, f"outputs/diffusion_epoch_{epoch:02d}.png", upscale=4)
            print(f"  saved outputs/diffusion_epoch_{epoch:02d}.png")

    ema, history = train_diffusion(model, diffusion, loader, device=device, epochs=args.epochs,
                                   lr=args.lr, on_epoch_end=on_epoch_end)

    ema.cpu()
    save_model(ema, "models/diffusion_unet.pth")
    with open("outputs/diffusion_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("Saved models/diffusion_unet.pth")


if __name__ == "__main__":
    main()
