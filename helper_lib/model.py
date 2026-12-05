"""Model architectures.

- GAN for 28x28 MNIST digits (Assignment 3)
- Energy-Based Model and diffusion UNet for 32x32 CIFAR-10 images (Assignment 4)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_DIM = 100  # size of the noise vector z


class Generator(nn.Module):
    """z (B, 100) -> image (B, 1, 28, 28) in [-1, 1]."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        # Fully connected layer: 100 -> 7*7*128
        self.fc = nn.Linear(latent_dim, 7 * 7 * 128)
        self.deconv = nn.Sequential(
            # (B,128,7,7) -> (B,64,14,14)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # (B,64,14,14) -> (B,1,28,28)
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(-1, 128, 7, 7)  # reshape to (B, 128, 7, 7)
        return self.deconv(x)


class Discriminator(nn.Module):
    """image (B, 1, 28, 28) -> probability image is real (B, 1)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # (B,1,28,28) -> (B,64,14,14)
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B,64,14,14) -> (B,128,7,7)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # Flatten -> Linear -> single real/fake probability
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def weights_init(m: nn.Module) -> None:
    """DCGAN-style init: N(0, 0.02) for conv/linear, N(1, 0.02) for BatchNorm."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


# ---------------------------------------------------------------------------
# Energy-Based Model (Assignment 4)
# ---------------------------------------------------------------------------
class Swish(nn.Module):
    """Swish / SiLU activation: x * sigmoid(x). Smooth, so energy gradients w.r.t. the image are smooth too."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class EnergyModel(nn.Module):
    """CIFAR-10 image (B, 3, 32, 32) -> scalar energy E(x) of shape (B,).

    Low energy = the model thinks the image looks real. No BatchNorm, because the
    energy of one image must not depend on the other images in the batch.
    """

    def __init__(self, hidden: int = 32):
        super().__init__()
        c = hidden
        self.net = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=5, stride=2, padding=4), Swish(),          # 32 -> 18
            nn.Conv2d(c, 2 * c, kernel_size=3, stride=2, padding=1), Swish(),      # 18 -> 9
            nn.Conv2d(2 * c, 4 * c, kernel_size=3, stride=2, padding=1), Swish(),  # 9 -> 5
            nn.Conv2d(4 * c, 4 * c, kernel_size=3, stride=2, padding=1), Swish(),  # 5 -> 3
            nn.Flatten(),
            nn.Linear(4 * c * 3 * 3, 4 * c), Swish(),
            nn.Linear(4 * c, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Diffusion model: UNet noise predictor (Assignment 4)
# ---------------------------------------------------------------------------
def sinusoidal_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal timestep embedding, same formula as transformer positional encoding.

    For k = 0 .. dim/2 - 1:   w_k = 1 / max_period^(2k / dim)
        emb[2k]   = sin(t * w_k)
        emb[2k+1] = cos(t * w_k)
    t: (B,) integer timesteps  ->  (B, dim) float embedding
    """
    half = dim // 2
    k = torch.arange(half, dtype=torch.float32, device=t.device)
    freqs = torch.exp(-math.log(max_period) * (2 * k / dim))       # w_k
    args = t.float()[:, None] * freqs[None, :]                      # (B, half)
    return torch.stack([torch.sin(args), torch.cos(args)], dim=-1).flatten(1)  # interleave sin, cos


class ResBlock(nn.Module):
    """GroupNorm -> SiLU -> Conv, plus the time embedding added to every pixel, plus a skip connection."""

    def __init__(self, in_ch: int, out_ch: int, t_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(F.silu(t_emb))[:, :, None, None]   # broadcast timestep info over H, W
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Predicts the noise eps_theta(x_t, t) that was added to a 32x32 RGB image.

    32x32 --down(stride-2 conv)--> 16x16 --down--> 8x8 bottleneck --up--> 16x16 --up--> 32x32
    with skip connections from each encoder level to the matching decoder level.
    """

    def __init__(self, in_ch: int = 3, base: int = 32):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 2
        self.t_dim = base * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(base, self.t_dim), nn.SiLU(), nn.Linear(self.t_dim, self.t_dim),
        )
        self.base = base
        self.inc = nn.Conv2d(in_ch, c1, 3, padding=1)
        # Encoder
        self.down1 = ResBlock(c1, c1, self.t_dim)                       # 32x32
        self.pool1 = nn.Conv2d(c1, c1, 3, stride=2, padding=1)          # 32 -> 16
        self.down2 = ResBlock(c1, c2, self.t_dim)                       # 16x16
        self.pool2 = nn.Conv2d(c2, c2, 3, stride=2, padding=1)          # 16 -> 8
        # Bottleneck
        self.mid1 = ResBlock(c2, c3, self.t_dim)                        # 8x8
        self.mid2 = ResBlock(c3, c3, self.t_dim)
        # Decoder
        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c3, c3, 3, padding=1))
        self.dec2 = ResBlock(c3 + c2, c2, self.t_dim)                   # 16x16
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c2, c2, 3, padding=1))
        self.dec1 = ResBlock(c2 + c1, c1, self.t_dim)                   # 32x32
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, in_ch, 3, padding=1))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.base))
        h0 = self.inc(x)
        s1 = self.down1(h0, t_emb)
        s2 = self.down2(self.pool1(s1), t_emb)
        h = self.mid2(self.mid1(self.pool2(s2), t_emb), t_emb)
        h = self.dec2(torch.cat([self.up2(h), s2], dim=1), t_emb)
        h = self.dec1(torch.cat([self.up1(h), s1], dim=1), t_emb)
        return self.out(h)   # same shape as x: the predicted noise


def get_model(model_name: str):
    """Factory used across the helper library.

    'GAN'       -> (generator, discriminator)
    'EBM'       -> EnergyModel
    'Diffusion' -> UNet noise predictor
    """
    name = model_name.lower()
    if name == "gan":
        generator, discriminator = Generator(), Discriminator()
        generator.apply(weights_init)
        discriminator.apply(weights_init)
        return generator, discriminator
    if name == "ebm":
        return EnergyModel()
    if name == "diffusion":
        return UNet()
    raise ValueError(f"Unknown model name: {model_name}")
