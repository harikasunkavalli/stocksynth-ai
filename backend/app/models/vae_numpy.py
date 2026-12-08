"""Sampling from the trained Conditional VAE with NumPy only (for servers without PyTorch).

This is not a different model: it reads the exact weights of saved_models/vae.pt, exported once to
saved_models/vae_numpy.npz by `python -m training.export_vae_numpy`, and repeats the decoder's arithmetic
(Linear -> SiLU -> Linear -> SiLU -> output heads). Only the random-number generator differs from PyTorch,
so a given seed gives different (but identically distributed) records than the local PyTorch version.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Decoder parameters copied from the PyTorch state dict.
KEYS = ["decoder.0.weight", "decoder.0.bias", "decoder.2.weight", "decoder.2.bias",
        "out_mean.weight", "out_mean.bias", "out_flag.weight", "out_flag.bias", "out_logvar"]


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class NumpyVAE:
    def __init__(self, params: dict[str, np.ndarray], n_cond: int, hidden: int, latent: int) -> None:
        self.p = {k: np.asarray(params[k], dtype=np.float32) for k in KEYS}
        self.n_cond, self.hidden, self.latent = n_cond, hidden, latent

    @classmethod
    def load(cls, path: Path) -> "NumpyVAE":
        with np.load(path) as f:
            return cls({k: f[k] for k in KEYS}, int(f["n_cond"]), int(f["hidden"]), int(f["latent"]))

    def eval(self) -> "NumpyVAE":  # same call as the PyTorch model; nothing to switch off here
        return self

    def decode(self, z: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.p
        h = np.concatenate([z, c], axis=1).astype(np.float32)
        h = _silu(h @ p["decoder.0.weight"].T + p["decoder.0.bias"])
        h = _silu(h @ p["decoder.2.weight"].T + p["decoder.2.bias"])
        return h @ p["out_mean.weight"].T + p["out_mean.bias"], (h @ p["out_flag.weight"].T + p["out_flag.bias"])[:, 0]

    def sample(self, c: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw z ~ N(0, I) and sample from the decoder. Returns (continuous, flag)."""
        z = rng.standard_normal((c.shape[0], self.latent)).astype(np.float32)
        mean, flag = self.decode(z, c)
        std = np.exp(0.5 * np.clip(self.p["out_logvar"], -6, 3))
        cont = mean + rng.standard_normal(mean.shape).astype(np.float32) * std
        has_return = rng.random(flag.shape) < _sigmoid(flag)
        return cont, has_return
