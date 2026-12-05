"""Energy-based model sampling: Langevin dynamics + replay buffer.

The key idea of Assignment 4: during sampling we do gradient descent on the
IMAGE, not on the network weights. So we
  1. freeze the model parameters (requires_grad=False),
  2. mark the image tensor as requiring gradients (requires_grad=True),
  3. compute dE/dx with torch.autograd.grad and step x downhill in energy.
"""
from typing import Optional

import torch


def langevin_sample(model, x: torch.Tensor, steps: int = 60, step_size: float = 10.0,
                    noise_std: float = 0.005, grad_clip: float = 0.03) -> torch.Tensor:
    """Run `steps` of Langevin dynamics starting from x. Returns lower-energy images in [-1, 1].

    x_{k+1} = x_k - step_size * clip(dE/dx_k) + noise
    """
    was_training = model.training
    model.eval()

    # 1) Freeze the weights: we want dE/dx, not dE/dtheta
    flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    # 2) The image is now the thing being optimized
    x = x.detach().clone().requires_grad_(True)

    with torch.enable_grad():   # works even if called inside torch.no_grad() (e.g. from the API)
        for _ in range(steps):
            with torch.no_grad():
                x.add_(noise_std * torch.randn_like(x)).clamp_(-1.0, 1.0)   # exploration noise

            energy = model(x).sum()
            grad_x, = torch.autograd.grad(energy, x)                         # 3) dE/dx only

            with torch.no_grad():
                x.add_(-step_size * grad_x.clamp(-grad_clip, grad_clip)).clamp_(-1.0, 1.0)

    # Restore the model for training
    for p, flag in zip(model.parameters(), flags):
        p.requires_grad_(flag)
    model.train(was_training)
    return x.detach()


class ReplayBuffer:
    """Persistent chains: most Langevin runs continue from earlier samples, 5% restart from noise."""

    def __init__(self, size: int = 8192, shape=(3, 32, 32), device: str = "cpu", reinit_prob: float = 0.05):
        self.buffer = torch.rand(size, *shape, device=device) * 2 - 1   # uniform noise in [-1, 1]
        self.reinit_prob = reinit_prob

    def sample(self, n: int):
        idx = torch.randint(0, self.buffer.size(0), (n,), device=self.buffer.device)
        x = self.buffer[idx].clone()
        fresh = torch.rand(n, device=x.device) < self.reinit_prob
        x[fresh] = torch.rand_like(x[fresh]) * 2 - 1
        return x, idx

    def update(self, x: torch.Tensor, idx: torch.Tensor) -> None:
        self.buffer[idx] = x.detach()


def generate_ebm_samples(model, num_samples: int = 16, steps: int = 200, step_size: float = 10.0,
                         noise_std: float = 0.005, device: str = "cpu",
                         seed: Optional[int] = None) -> torch.Tensor:
    """Inference: start from uniform noise and let Langevin dynamics find low-energy images. Returns [0, 1]."""
    if seed is not None:
        torch.manual_seed(seed)
    x = torch.rand(num_samples, 3, 32, 32, device=device) * 2 - 1
    x = langevin_sample(model, x, steps=steps, step_size=step_size, noise_std=noise_std)
    return ((x + 1) / 2).clamp(0, 1).cpu()
