"""Conditional Variational Autoencoder for weekly product records.

Continuous targets (standard-normal space): units, price, orders, customers,
estimated inventory, and returned units (only scored when a return happened).
Binary target: whether any units were returned that week.
Condition: retail category (one-hot) and week of year (sin, cos).
"""
from __future__ import annotations

import torch
from torch import nn

from app.models.vae_spec import CONT, N_CONT, N_TARGET  # noqa: F401  (re-exported)


class ConditionalVAE(nn.Module):
    def __init__(self, n_cond: int, hidden: int = 128, latent: int = 8) -> None:
        super().__init__()
        self.n_cond, self.hidden, self.latent = n_cond, hidden, latent
        self.encoder = nn.Sequential(
            nn.Linear(N_TARGET + n_cond, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.to_mu = nn.Linear(hidden, latent)
        self.to_logvar = nn.Linear(hidden, latent)
        self.decoder = nn.Sequential(
            nn.Linear(latent + n_cond, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.out_mean = nn.Linear(hidden, N_CONT + 1)
        self.out_flag = nn.Linear(hidden, 1)
        # One learned noise level per continuous output.
        self.out_logvar = nn.Parameter(torch.full((N_CONT + 1,), -1.0))

    def encode(self, x: torch.Tensor, c: torch.Tensor):
        h = self.encoder(torch.cat([x, c], dim=1))
        return self.to_mu(h), self.to_logvar(h).clamp(-8, 8)

    def decode(self, z: torch.Tensor, c: torch.Tensor):
        h = self.decoder(torch.cat([z, c], dim=1))
        return self.out_mean(h), self.out_flag(h).squeeze(1)

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        mu, logvar = self.encode(x, c)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        mean, flag = self.decode(z, c)
        return mean, flag, mu, logvar

    def loss(self, x: torch.Tensor, c: torch.Tensor, beta: float):
        """Return (total, reconstruction, kl), each averaged per row."""
        mean, flag, mu, logvar = self(x, c)
        lv = self.out_logvar.clamp(-6, 3)
        target = x[:, : N_CONT + 1]
        nll = 0.5 * (lv + (target - mean) ** 2 / lv.exp() + 1.8378770664)
        has_return = x[:, -1]
        cont = nll[:, :N_CONT].sum(dim=1)
        amount = nll[:, N_CONT] * has_return
        bce = nn.functional.binary_cross_entropy_with_logits(flag, has_return, reduction="none")
        recon = (cont + amount + bce).mean()
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1)).mean()
        return recon + beta * kl, recon, kl

    @torch.no_grad()
    def sample(self, c: torch.Tensor, generator: torch.Generator | None = None):
        """Draw z ~ N(0, I) and sample from the decoder. Returns (continuous, flag)."""
        z = torch.randn(c.shape[0], self.latent, generator=generator)
        mean, flag = self.decode(z, c)
        std = torch.exp(0.5 * self.out_logvar.clamp(-6, 3))
        cont = mean + torch.randn(mean.shape, generator=generator) * std
        has_return = torch.rand(flag.shape, generator=generator) < torch.sigmoid(flag)
        return cont, has_return
