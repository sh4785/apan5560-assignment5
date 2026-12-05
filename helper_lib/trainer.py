"""Training loops for the GAN, the Energy-Based Model, and the diffusion model."""
import copy
import time

import torch
import torch.nn as nn

from .ebm import ReplayBuffer, langevin_sample


def train_gan(generator, discriminator, data_loader, device="cpu", epochs=15, lr=2e-4, latent_dim=100):
    """Alternate one discriminator step and one generator step per batch.

    D maximizes log D(x) + log(1 - D(G(z)))
    G uses the non-saturating loss: maximize log D(G(z)), i.e. BCE(D(G(z)), 1)
    """
    generator.to(device)
    discriminator.to(device)

    criterion = nn.BCELoss()
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    history = {"d_loss": [], "g_loss": []}

    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()
        d_running, g_running = 0.0, 0.0

        for real, _ in data_loader:
            real = real.to(device)
            b = real.size(0)
            real_labels = torch.ones(b, 1, device=device)
            fake_labels = torch.zeros(b, 1, device=device)

            # ---- 1) Train Discriminator ----
            z = torch.randn(b, latent_dim, device=device)
            fake = generator(z)
            d_loss_real = criterion(discriminator(real), real_labels)
            d_loss_fake = criterion(discriminator(fake.detach()), fake_labels)  # detach: don't update G here
            d_loss = d_loss_real + d_loss_fake

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # ---- 2) Train Generator ----
            g_loss = criterion(discriminator(fake), real_labels)  # G wants D to say "real"

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            d_running += d_loss.item()
            g_running += g_loss.item()

        n = len(data_loader)
        history["d_loss"].append(d_running / n)
        history["g_loss"].append(g_running / n)
        print(f"Epoch [{epoch}/{epochs}]  D loss: {d_running / n:.4f}  G loss: {g_running / n:.4f}")

    return history


def _progress(epoch, epochs, i, n, start, **metrics):
    elapsed = time.time() - start
    eta = elapsed / i * (n - i)
    vals = "  ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
    print(f"  epoch {epoch}/{epochs}  batch {i}/{n}  {vals}  ({elapsed:.0f}s elapsed, ~{eta:.0f}s left in epoch)",
          flush=True)


def train_ebm(model, data_loader, device="cpu", epochs=10, lr=1e-4, steps=40, step_size=10.0,
              noise_std=0.005, alpha=0.1, on_epoch_end=None):
    """Contrastive divergence training with Langevin samples from a replay buffer.

    loss = E(real) - E(fake) + alpha * (E(real)^2 + E(fake)^2)
    Pushes energy DOWN on real CIFAR-10 images and UP on the model's own samples.
    The squared term keeps energies near 0 so training stays stable.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.0, 0.999))
    buffer = ReplayBuffer(size=8192, shape=(3, 32, 32), device=device)
    history = {"loss": [], "e_real": [], "e_fake": []}

    for epoch in range(1, epochs + 1):
        model.train()
        totals = {"loss": 0.0, "e_real": 0.0, "e_fake": 0.0}
        n, start = len(data_loader), time.time()

        for i, (real, _) in enumerate(data_loader, start=1):
            real = real.to(device)
            real = (real + 0.005 * torch.randn_like(real)).clamp(-1, 1)   # small noise smooths the data

            # Negative samples: continue chains from the buffer with Langevin dynamics (weights frozen inside)
            fake_init, idx = buffer.sample(real.size(0))
            fake = langevin_sample(model, fake_init, steps=steps, step_size=step_size, noise_std=noise_std)
            buffer.update(fake, idx)

            # Now update the WEIGHTS: fake is detached, so gradients only reach the model parameters
            e_real, e_fake = model(real), model(fake)
            loss = (e_real.mean() - e_fake.mean()) + alpha * (e_real.pow(2).mean() + e_fake.pow(2).mean())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            totals["loss"] += loss.item()
            totals["e_real"] += e_real.mean().item()
            totals["e_fake"] += e_fake.mean().item()
            if i % 50 == 0 or i == n:
                _progress(epoch, epochs, i, n, start, loss=totals["loss"] / i,
                          e_real=totals["e_real"] / i, e_fake=totals["e_fake"] / i)

        for k in history:
            history[k].append(totals[k] / n)
        print(f"Epoch [{epoch}/{epochs}]  loss: {history['loss'][-1]:.4f}  "
              f"E(real): {history['e_real'][-1]:.4f}  E(fake): {history['e_fake'][-1]:.4f}", flush=True)
        if on_epoch_end:
            on_epoch_end(epoch, model)

    return history


def train_diffusion(model, diffusion, data_loader, device="cpu", epochs=30, lr=2e-4, ema_decay=0.999,
                    on_epoch_end=None):
    """Standard DDPM training: random t, add noise, predict the noise with MSE loss.

    Keeps an exponential moving average (EMA) copy of the weights, which gives cleaner samples.
    The EMA decay warms up as (1 + step) / (10 + step), capped at ema_decay, so short runs
    are not dominated by the random initial weights.
    Returns (ema_model, history).
    """
    model.to(device)
    diffusion.to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"loss": []}
    step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running, n, start = 0.0, len(data_loader), time.time()

        for i, (x0, _) in enumerate(data_loader, start=1):
            x0 = x0.to(device)
            loss = diffusion.loss(model, x0)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            step += 1
            decay = min(ema_decay, (1 + step) / (10 + step))   # EMA warm-up
            with torch.no_grad():   # EMA update: ema = decay * ema + (1 - decay) * model
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)

            running += loss.item()
            if i % 50 == 0 or i == n:
                _progress(epoch, epochs, i, n, start, loss=running / i)

        history["loss"].append(running / n)
        print(f"Epoch [{epoch}/{epochs}]  loss: {history['loss'][-1]:.4f}", flush=True)
        if on_epoch_end:
            on_epoch_end(epoch, ema)

    return ema, history
