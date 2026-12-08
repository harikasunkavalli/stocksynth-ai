"""Phase 4 - evaluate the VAE on REAL products held out of training.

Usage (from backend/):  python -m training.evaluate

Two different questions, reported separately:
* Reconstruction quality - can the VAE encode a real record and rebuild it? (loss, KL, per-feature error)
* Synthetic quality      - do NEW samples from the prior look like real held-out records?
The test products were never used for training, early stopping or any setting.
"""
from __future__ import annotations

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors

from app.models.vae import CONT, N_CONT, ConditionalVAE
from app.models.vae_data import VAEEncoder, export_frame, generate
from training.load_raw import PROCESSED
from training.train_vae import SAVED, SEED, load_weeks, split_by_product

NUMERIC = ["units", "avg_price", "revenue", "orders", "customers",
           "returned_units", "est_inventory_units"]
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
ESTIMATED_NOTE = "est_inventory_units is ESTIMATED, not observed, in both the real and the synthetic data."


def load_vae():
    ck = torch.load(SAVED / "vae.pt", map_location="cpu", weights_only=True)
    model = ConditionalVAE(ck["n_cond"], ck["hidden"], ck["latent"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    # joblib is only ever used on the file train_vae.py wrote locally.
    e = joblib.load(SAVED / "vae_encoder.joblib")
    return model, VAEEncoder(e["categories"], e["quantile"], e["returns"]), e["mix"]


def logs(df: pd.DataFrame, cols=NUMERIC) -> np.ndarray:
    return np.log1p(df[cols].to_numpy(np.float64))


def histogram(real: pd.Series, synth: pd.Series, bins: int = 30) -> list[dict]:
    edges = np.histogram_bin_edges(np.log1p(np.concatenate([real, synth])), bins=bins)
    hr = np.histogram(np.log1p(real), edges)[0] / len(real)
    hs = np.histogram(np.log1p(synth), edges)[0] / len(synth)
    mid = np.expm1((edges[:-1] + edges[1:]) / 2)
    return [{"value": round(float(m), 2), "real": float(r), "synthetic": float(s)}
            for m, r, s in zip(mid, hr, hs)]


def stats(s: pd.Series) -> dict:
    return {"mean": float(s.mean()), "std": float(s.std()), "median": float(s.median()),
            "p95": float(s.quantile(0.95)), "zero_share": float((s == 0).mean())}


def elbo_parts(model, enc, df: pd.DataFrame, seed: int) -> dict:
    """Average total loss (negative ELBO), reconstruction loss and KL divergence, beta = 1."""
    x, c = enc.targets(df, seed), enc.condition(df["category"], df["week_of_year"])
    sums, torch_seed = np.zeros(3), torch.random.get_rng_state()
    torch.manual_seed(SEED)
    with torch.no_grad():
        for i in range(0, len(x), 4096):
            part = model.loss(x[i:i + 4096], c[i:i + 4096], 1.0)
            sums += np.array([p.item() for p in part]) * len(x[i:i + 4096])
    torch.random.set_rng_state(torch_seed)
    t, r, k = sums / len(x)
    return {"rows": int(len(df)), "total_loss": float(t), "reconstruction_loss": float(r), "kl_divergence": float(k)}


def reconstruction(model, enc, df: pd.DataFrame) -> dict:
    """Encode real rows, decode the posterior mean without added noise, compare per feature."""
    x, c = enc.targets(df, 4), enc.condition(df["category"], df["week_of_year"])
    with torch.no_grad():
        mu, _ = model.encode(x, c)
        mean, flag = model.decode(mu, c)
    rebuilt, _ = enc.decode(mean, torch.sigmoid(flag) > 0.5, df["category"], df["week_of_year"])
    out = {}
    for j, col in enumerate(CONT):
        a, p = df[col].to_numpy(np.float64), rebuilt[col].to_numpy(np.float64)
        out[col] = {"r2_transformed": float(r2_score(x[:, j].numpy(), mean[:, j].numpy())),
                    "mae": float(np.mean(np.abs(a - p))),
                    "median_abs_pct_error": float(np.median(np.abs(a - p) / np.maximum(np.abs(a), 1)))}
    truth = df["returned_units"].to_numpy() > 0
    out["has_return_flag"] = {"accuracy": float(((torch.sigmoid(flag) > 0.5).numpy() == truth).mean()),
                              "auc": float(roc_auc_score(truth, torch.sigmoid(flag).numpy())) if truth.any() else None}
    return out


def detector_auc(real: pd.DataFrame, synth: pd.DataFrame) -> float:
    X = np.vstack([logs(real), logs(synth)])
    y = np.r_[np.zeros(len(real)), np.ones(len(synth))]
    prob = cross_val_predict(HistGradientBoostingClassifier(random_state=0), X, y, cv=3, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, prob))


def main() -> None:
    weeks = load_weeks()
    train_df, val_df, test_df = split_by_product(weeks)
    model, enc, mix = load_vae()
    sizes = {name: {"rows": int(len(d)), "products": int(d["stock_code"].nunique())}
             for name, d in (("train", train_df), ("validation", val_df), ("test", test_df))}
    sizes["all"] = {"rows": int(len(weeks)), "products": int(weeks["stock_code"].nunique())}
    if set(train_df["stock_code"]) & set(test_df["stock_code"]):
        raise AssertionError("Test products overlap training products")

    # --- reconstruction quality
    train_s = train_df.sample(min(len(train_df), 20_000), random_state=2).reset_index(drop=True)
    recon = {"loss_by_split": {"train_sample": elbo_parts(model, enc, train_s, 1),
                               "validation": elbo_parts(model, enc, val_df, 2),
                               "test": elbo_parts(model, enc, test_df, 3)},
             "test_features": reconstruction(model, enc, test_df)}

    # --- synthetic quality: same category and week mix as the real test rows
    n = min(len(test_df), 20_000)
    real = test_df.sample(n, random_state=1).reset_index(drop=True)
    cond = real.groupby(["category", "week_of_year"]).size().reset_index(name="n")
    synth, fixes = generate(model, enc, n, None, cond, seed=7)
    train_cmp = train_s.head(n)

    per_feature = {}
    for col in NUMERIC:
        per_feature[col] = {
            "ks": float(ks_2samp(real[col], synth[col]).statistic),
            # Real train vs real test: roughly the best a perfect generator could reach.
            "ks_real_baseline": float(ks_2samp(real[col], train_cmp[col]).statistic),
            "wasserstein_log": float(wasserstein_distance(np.log1p(real[col]), np.log1p(synth[col]))),
            "real": stats(real[col]), "synthetic": stats(synth[col]),
            "quantiles": [{"q": q, "real": float(real[col].quantile(q)), "synthetic": float(synth[col].quantile(q))}
                          for q in QUANTILES],
            "histogram": histogram(real[col], synth[col]),
        }
    cr, cs = np.corrcoef(logs(real).T), np.corrcoef(logs(synth).T)
    off = ~np.eye(len(NUMERIC), dtype=bool)

    # Synthetic prices are rounded to pennies; real weekly averages are not. Report both views.
    real_rounded = real.copy()
    real_rounded["avg_price"] = real_rounded["avg_price"].round(2)
    real_rounded["revenue"] = (real_rounded["units"] * real_rounded["avg_price"]).round(2)

    feats = ["avg_price", "orders", "customers", "est_inventory_units", "week_of_year"]
    def utility(src: pd.DataFrame) -> float:
        m = HistGradientBoostingRegressor(random_state=0).fit(src[feats], np.log1p(src["units"]))
        return float(r2_score(np.log1p(real["units"]), m.predict(real[feats])))

    k = 5000
    mu, sd = logs(train_df).mean(0), logs(train_df).std(0)
    nn = NearestNeighbors(n_neighbors=1).fit((logs(train_df) - mu) / sd)
    d_syn = nn.kneighbors((logs(synth.head(k)) - mu) / sd)[0][:, 0]
    d_real = nn.kneighbors((logs(real.head(k)) - mu) / sd)[0][:, 0]

    by_cat = {}
    for cat, g in real.groupby("category"):
        s = synth[synth["category"] == cat]
        if len(g) >= 50 and len(s) >= 50:
            by_cat[cat] = {"rows": int(len(g)), "ks_units": float(ks_2samp(g["units"], s["units"]).statistic),
                           "ks_price": float(ks_2samp(g["avg_price"], s["avg_price"]).statistic),
                           "real_median_units": float(g["units"].median()),
                           "synthetic_median_units": float(s["units"].median())}

    out = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "split": {"method": "80/10/10 by product (seed 42); test products unseen in training and model selection",
                  "sizes": sizes},
        "reconstruction": recon,
        "rows_compared": n, "reference": "real products held out of training",
        "synthetic_conditioning": "synthetic rows use the same category and week mix as the real test rows",
        "features": per_feature,
        "mean_ks": float(np.mean([f["ks"] for f in per_feature.values()])),
        "mean_ks_real_baseline": float(np.mean([f["ks_real_baseline"] for f in per_feature.values()])),
        "correlation": {"columns": NUMERIC, "real": cr.round(4).tolist(), "synthetic": cs.round(4).tolist(),
                        "mean_abs_difference": float(np.abs(cr - cs)[off].mean())},
        "discriminator_auc": detector_auc(real, synth),
        "discriminator_auc_prices_rounded": detector_auc(real_rounded, synth),
        "utility_r2": {"train_on_real": utility(train_cmp), "train_on_synthetic": utility(synth)},
        "privacy": {"median_distance_synthetic": float(np.median(d_syn)),
                    "median_distance_real_holdout": float(np.median(d_real)),
                    "exact_copy_share_synthetic": float((d_syn < 1e-9).mean()),
                    "exact_copy_share_real_holdout": float((d_real < 1e-9).mean())},
        "by_category": by_cat,
        "postprocessing_share": {a: b / n for a, b in fixes.items()},
        "notes": [ESTIMATED_NOTE,
                  "Synthetic records are statistically similar to real records, not identical to them.",
                  "Reconstruction measures encoding and decoding of real rows; it does not show that new samples are realistic."],
    }
    (SAVED / "vae_evaluation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    export_frame(synth.head(1000)).to_csv(PROCESSED / "synthetic_sample.csv", index=False)
    print(json.dumps({"sizes": sizes, "loss_by_split": recon["loss_by_split"]}, indent=1))
    for c, f in recon["test_features"].items():
        print("recon", c, {k: round(v, 3) for k, v in f.items() if v is not None})
    for c, f in per_feature.items():
        print(f"{c:22s} KS {f['ks']:.3f} (real baseline {f['ks_real_baseline']:.3f})")
    for key in ("mean_ks", "mean_ks_real_baseline", "discriminator_auc", "discriminator_auc_prices_rounded",
                "utility_r2", "privacy", "postprocessing_share"):
        print(key, out[key])
    print("correlation diff", out["correlation"]["mean_abs_difference"])


if __name__ == "__main__":
    main()
