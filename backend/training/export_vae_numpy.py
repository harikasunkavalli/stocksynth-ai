"""Copy the trained VAE's decoder weights from vae.pt into vae_numpy.npz (no retraining, vae.pt is unchanged).

The deployed website runs without PyTorch and samples with app.models.vae_numpy.NumpyVAE.
Run from backend/:  python -m training.export_vae_numpy
Run it again whenever the VAE is retrained.
"""
from __future__ import annotations

import numpy as np
import torch

from app.models.vae_numpy import KEYS
from app.services.artifacts import SAVED


def main() -> None:
    ck = torch.load(SAVED / "vae.pt", map_location="cpu", weights_only=True)
    sd = ck["state_dict"]
    out = SAVED / "vae_numpy.npz"
    np.savez(out, n_cond=ck["n_cond"], hidden=ck["hidden"], latent=ck["latent"],
             **{k: sd[k].detach().cpu().numpy() for k in KEYS})
    print(f"Wrote {out} from vae.pt")


if __name__ == "__main__":
    main()
