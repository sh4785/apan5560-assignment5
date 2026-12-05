"""Sampling helpers: GAN digit generation and turning image batches into PNG grids."""
import io
import math
from typing import Optional

import torch
from PIL import Image
from torchvision.utils import make_grid


@torch.no_grad()
def generate_samples(generator, num_samples: int = 16, device: str = "cpu",
                     latent_dim: int = 100, seed: Optional[int] = None) -> torch.Tensor:
    """Return a (num_samples, 1, 28, 28) tensor of generated digits in [0, 1]."""
    if seed is not None:
        torch.manual_seed(seed)
    generator.eval()
    z = torch.randn(num_samples, latent_dim, device=device)
    imgs = generator(z)
    imgs = (imgs + 1) / 2  # Tanh output [-1, 1] -> [0, 1]
    return imgs.clamp(0, 1).cpu()


def samples_to_png(imgs: torch.Tensor, upscale: int = 1) -> bytes:
    """Arrange images (B, C, H, W) in [0, 1] in a square-ish grid and return PNG bytes.

    upscale > 1 enlarges the grid (nearest neighbour) so 32x32 CIFAR images are easier to see.
    """
    nrow = math.ceil(math.sqrt(imgs.size(0)))
    grid = make_grid(imgs, nrow=nrow, padding=2)            # (3, H, W) in [0, 1]
    arr = grid.mul(255).byte().permute(1, 2, 0).numpy()     # (H, W, 3) uint8
    img = Image.fromarray(arr)
    if upscale > 1:
        img = img.resize((img.width * upscale, img.height * upscale), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def save_samples_grid(imgs: torch.Tensor, path: str, upscale: int = 1) -> None:
    with open(path, "wb") as f:
        f.write(samples_to_png(imgs, upscale=upscale))
