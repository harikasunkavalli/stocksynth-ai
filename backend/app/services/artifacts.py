"""Loads trained models and tables once, and reports clearly when they are missing."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import xgboost as xgb

from app.models.vae_data import VAEEncoder
from app.models.vae_numpy import NumpyVAE

try:  # installed locally; the deployed site (512 MB server) runs the same weights with NumPy instead
    import torch
    from app.models.vae import ConditionalVAE
    torch.set_num_threads(2)
except ImportError:
    torch = None

BACKEND = Path(__file__).resolve().parents[2]
SAVED = BACKEND / "saved_models"
PROCESSED = BACKEND / "datasets" / "processed"
GENERATED = BACKEND / "datasets" / "generated"


class NotReady(RuntimeError):
    """A required model or dataset has not been built yet (HTTP 503)."""


def need(path: Path, command: str) -> Path:
    if not path.exists():
        raise NotReady(f"{path.name} does not exist yet. Run: python -m {command}")
    return path


def read_json(name: str, folder: Path = SAVED) -> dict | None:
    path = folder / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:  # being rewritten by a training run
        return None


def vae_status() -> dict:
    st = read_json("vae_status.json") or {"state": "not_trained"}
    st["model_file_present"] = (SAVED / "vae.pt").exists()
    return st


@lru_cache(maxsize=2)
def _vae(stamp: float):
    if torch is not None:
        ck = torch.load(SAVED / "vae.pt", map_location="cpu", weights_only=True)
        model = ConditionalVAE(ck["n_cond"], ck["hidden"], ck["latent"])
        model.load_state_dict(ck["state_dict"])
        model.eval()
    else:
        model = NumpyVAE.load(need(SAVED / "vae_numpy.npz", "training.export_vae_numpy"))
    e = joblib.load(need(SAVED / "vae_encoder.joblib", "training.train_vae"))
    return model, VAEEncoder(e["categories"], e["quantile"], e["returns"]), e["mix"]


def vae():
    if vae_status()["state"] == "training":
        raise NotReady("The VAE is training now. Try again when training finishes.")
    return _vae(need(SAVED / "vae.pt", "training.train_vae").stat().st_mtime)


@lru_cache(maxsize=1)
def topic_model():
    return joblib.load(need(SAVED / "news_topic.joblib", "training.train_news"))


@lru_cache(maxsize=4)
def _forecaster(name: str, stamp: float) -> xgb.Booster:
    b = xgb.Booster()
    b.load_model(SAVED / f"forecaster_{name}.json")
    b.set_param({"nthread": 2})
    return b


def forecaster(name: str) -> xgb.Booster:
    """Reloads automatically when the file changes, e.g. after training.update_data."""
    path = need(SAVED / f"forecaster_{name}.json", "training.train_forecaster")
    return _forecaster(name, path.stat().st_mtime)


def forecaster_info() -> dict:
    info = read_json("forecaster_metrics.json")
    if info is None:
        raise NotReady("Forecasters are not trained yet. Run: python -m training.train_forecaster")
    return info


@lru_cache(maxsize=1)
def daily() -> pd.DataFrame:
    df = pd.read_csv(need(PROCESSED / "daily_category_sales.csv", "training.preprocess"), parse_dates=["date"])
    return df.pivot(index="date", columns="category", values="units").sort_index()


@lru_cache(maxsize=2)
def _census(stamp: float) -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "census_monthly.csv", parse_dates=["date"], dtype={"cat_code": str})


def census() -> pd.DataFrame:
    """Reloads automatically when the file changes, e.g. after training.update_data."""
    return _census(need(PROCESSED / "census_monthly.csv", "training.preprocess").stat().st_mtime)


@lru_cache(maxsize=1)
def heldout_weeks() -> pd.DataFrame:
    """Real rows of the products held out of VAE training."""
    df = pd.read_csv(need(PROCESSED / "vae_test_rows.csv.gz", "training.train_vae"),
                     usecols=["category", "units", "avg_price", "revenue", "orders", "customers",
                              "returned_units", "est_inventory_units"])
    df["category"] = df["category"].astype("category")
    return df
