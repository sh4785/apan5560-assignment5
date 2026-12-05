"""DDPM noise schedule, training loss, and ancestral sampling."""
from typing import Optional

import torch
import torch.nn.functional as F


class Diffusion:
    """Linear beta schedule with T steps.

    Forward (noising):  x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,   eps ~ N(0, I)
    Training loss:      || eps - eps_theta(x_t, t) ||^2
    """

    def __init__(self, T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02, device: str = "cpu"):
        self.T = T
        betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float32)
        self.alpha_bar = torch.cumprod(1.0 - betas, dim=0).to(device)

    def to(self, device):
        self.alpha_bar = self.alpha_bar.to(device)
        return self

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Jump straight to timestep t: add the right amount of Gaussian noise to x0."""
        ab = self.alpha_bar[t].view(-1, 1, 1, 1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, model, x0: torch.Tensor) -> torch.Tensor:
        """Pick a random t per image, noise it, and ask the UNet to predict the noise (MSE)."""
        t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        return F.mse_loss(model(x_t, t), noise)

    @torch.no_grad()
    def sample(self, model, num_samples: int = 16, steps: int = 100, device: str = "cpu",
               seed: Optional[int] = None) -> torch.Tensor:
        """Reverse process (DDPM ancestral sampling) from pure noise, using `steps` of the T timesteps.

        At each step: the UNet predicts the noise eps, we estimate x_0 from it (clipped to [-1, 1]),
        then sample x_{t'} from the posterior q(x_{t'} | x_t, x_0) at the next, less noisy timestep t'.
        With steps = 1000 this is exactly the original DDPM sampler; fewer steps skip timesteps.
        Returns images in [0, 1].
        """
        if seed is not None:
            torch.manual_seed(seed)
        model.eval()
        x = torch.randn(num_samples, 3, 32, 32, device=device)
        timesteps = torch.linspace(self.T - 1, 0, steps).round().long().unique_consecutive().tolist()
        one = torch.tensor(1.0, device=device)
        for i, t in enumerate(timesteps):
            ab = self.alpha_bar[t]
            ab_prev = self.alpha_bar[timesteps[i + 1]] if i + 1 < len(timesteps) else one
            beta = 1 - ab / ab_prev                                  # effective beta for this (possibly skipped) step

            eps = model(x, torch.full((num_samples,), t, device=device, dtype=torch.long))
            x0_pred = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)

            # Posterior mean and variance of q(x_{t'} | x_t, x_0)
            mean = (ab_prev.sqrt() * beta / (1 - ab)) * x0_pred + ((1 - beta).sqrt() * (1 - ab_prev) / (1 - ab)) * x
            if i + 1 < len(timesteps):
                var = (1 - ab_prev) / (1 - ab) * beta
                x = mean + var.sqrt() * torch.randn_like(x)
            else:
                x = mean
        return ((x + 1) / 2).clamp(0, 1).cpu()
