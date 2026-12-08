"""Phase 3 - train the conditional VAE on real product-week records (CPU).

Usage (from backend/):  python -m training.train_vae [--epochs 60] [--batch-size 1024]
Products are split into train/validation/test, so test products are never seen in training.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import torch

from app.models.vae import ConditionalVAE
from app.models.vae_data import VAEEncoder
from training.load_raw import BACKEND, PROCESSED
from training.preprocess import CATEGORIES

SAVED = BACKEND / "saved_models"
SEED = 42


def load_weeks() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "product_week.csv.gz", parse_dates=["week"],
                     dtype={"stock_code": "string"})
    df["week_of_year"] = df["week"].dt.isocalendar().week.astype(int).clip(upper=52)
    return df


def split_by_product(df: pd.DataFrame, seed: int = SEED):
    codes = np.array(sorted(df["stock_code"].unique()))
    np.random.default_rng(seed).shuffle(codes)
    a, b = int(len(codes) * 0.8), int(len(codes) * 0.9)
    parts = [set(codes[:a]), set(codes[a:b]), set(codes[b:])]
    return [df[df["stock_code"].isin(p)].reset_index(drop=True) for p in parts]


def write_status(state: str, **extra) -> None:
    SAVED.mkdir(exist_ok=True)
    (SAVED / "vae_status.json").write_text(json.dumps(
        {"state": state, "updated_at": datetime.now().isoformat(timespec="seconds"), **extra},
        indent=2), encoding="utf-8")


def train(epochs: int, batch_size: int, beta_max: float, max_rows: int | None) -> dict:
    torch.manual_seed(SEED)
    df = load_weeks()
    train_df, val_df, test_df = split_by_product(df)
    if max_rows and len(train_df) > max_rows:
        train_df = train_df.sample(max_rows, random_state=SEED).reset_index(drop=True)
    enc = VAEEncoder(CATEGORIES).fit(train_df)

    def tensors(d: pd.DataFrame, seed: int):
        return enc.targets(d, seed), enc.condition(d["category"], d["week_of_year"])

    xt, ct = tensors(train_df, 1)
    xv, cv = tensors(val_df, 2)
    model = ConditionalVAE(enc.n_cond)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-4)
    history, best, best_state, t0 = [], float("inf"), None, time.time()
    warmup = max(1, epochs // 5)
    print(f"train {len(xt):,}  val {len(xv):,}  test {len(test_df):,} rows", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        beta = beta_max * min(1.0, epoch / warmup)
        order = torch.randperm(len(xt))
        sums = np.zeros(3)
        for i in range(0, len(xt), batch_size):
            b = order[i:i + batch_size]
            opt.zero_grad()
            total, recon, kl = model.loss(xt[b], ct[b], beta)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sums += np.array([total.item(), recon.item(), kl.item()]) * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            torch.manual_seed(SEED)  # same noise every epoch, so epochs are comparable
            vsum = np.zeros(3)
            for i in range(0, len(xv), 4096):
                part = model.loss(xv[i:i + 4096], cv[i:i + 4096], beta_max)
                vsum += np.array([p.item() for p in part]) * len(xv[i:i + 4096])
            torch.manual_seed(SEED + epoch)
        tr, va = sums / len(xt), vsum / len(xv)
        history.append({"epoch": epoch, "beta": round(beta, 4),
                        "train_loss": tr[0], "train_recon": tr[1], "train_kl": tr[2],
                        "val_loss": va[0], "val_recon": va[1], "val_kl": va[2]})
        # Select only after warm-up, when the training objective matches validation.
        if epoch >= warmup and va[0] < best:
            best, best_state = va[0], {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:3d}  train {tr[0]:.4f}  val {va[0]:.4f}  kl {va[2]:.3f}", flush=True)
            write_status("training", epoch=epoch, epochs=epochs)

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "n_cond": enc.n_cond,
                "hidden": model.hidden, "latent": model.latent}, SAVED / "vae.pt")
    # Real rows of the held-out products, used by the app for real-vs-synthetic comparisons.
    test_df[["category", "week_of_year", "units", "avg_price", "revenue", "orders", "customers",
             "returned_units", "est_inventory_units"]].to_csv(PROCESSED / "vae_test_rows.csv.gz", index=False)
    mix = (train_df.groupby(["category", "week_of_year"]).size().reset_index(name="n"))
    joblib.dump({"categories": enc.categories, "quantile": enc.quantile,
                 "returns": enc.returns, "mix": mix}, SAVED / "vae_encoder.joblib")
    result = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1), "epochs": epochs, "best_epoch": best_epoch,
        "best_val_loss": best, "batch_size": batch_size, "beta_max": beta_max,
        "parameters": sum(p.numel() for p in model.parameters()),
        "architecture": {"type": "Conditional VAE", "inputs": 7, "condition": enc.n_cond,
                         "hidden": [model.hidden, model.hidden], "latent": model.latent,
                         "activation": "SiLU", "decoder": "Gaussian + Bernoulli"},
        "rows": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "split": "80/10/10 by product", "history": history,
        "products": {"train": int(train_df["stock_code"].nunique()), "val": int(val_df["stock_code"].nunique()),
                     "test": int(test_df["stock_code"].nunique())},
        "selection": "best epoch chosen on validation loss; test products not used",
    }
    (SAVED / "vae_training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_status("trained", epochs=epochs, best_epoch=best_epoch)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--max-rows", type=int, default=None, help="use fewer rows if memory is short")
    a = p.parse_args()
    write_status("training", epoch=0, epochs=a.epochs)
    try:
        r = train(a.epochs, a.batch_size, a.beta, a.max_rows)
    except BaseException as exc:
        write_status("failed", error=f"{type(exc).__name__}: {exc}")
        raise
    print(json.dumps({k: v for k, v in r.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
