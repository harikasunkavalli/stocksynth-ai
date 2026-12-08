"""Encoding shared by VAE training, evaluation and the live API."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from app.models.vae_spec import CONT, N_CONT

try:  # training and local runs use PyTorch; the deployed site samples with NumPy (app.models.vae_numpy)
    import torch
except ImportError:
    torch = None

INTEGER = ["units", "orders", "customers", "est_inventory_units"]
MINIMUM = {"units": 1, "orders": 1, "customers": 0, "est_inventory_units": 0}
INVENTORY_BASIS = ("ESTIMATED, not observed: trailing 4-week sales x US Census inventory/sales ratio "
                   "(general merchandise stores). Online Retail II has no inventory quantities.")
EXPORT_NAMES = {"est_inventory_units": "inventory_units_ESTIMATED"}
SYNTH_COLUMNS = ["category", "week_of_year", "units", "avg_price", "revenue", "orders",
                 "customers", "returned_units", "est_inventory_units"]


@dataclass
class VAEEncoder:
    categories: list[str]
    quantile: QuantileTransformer | None = None
    returns: QuantileTransformer | None = None
    meta: dict = field(default_factory=dict)

    def _matrix(self, df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        m = df[CONT].to_numpy(dtype=np.float64).copy()
        for j, name in enumerate(CONT):
            if name in INTEGER:  # dequantise so tied integers spread out
                m[:, j] += rng.uniform(-0.5, 0.5, len(m))
        m[:, CONT.index("avg_price")] = np.log(m[:, CONT.index("avg_price")].clip(0.01))
        return m

    def fit(self, df: pd.DataFrame, seed: int = 42) -> "VAEEncoder":
        rng = np.random.default_rng(seed)
        self.quantile = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                            subsample=100_000, random_state=seed)
        self.quantile.fit(self._matrix(df, rng))
        pos = df.loc[df["returned_units"] > 0, ["returned_units"]].to_numpy(np.float64)
        pos = pos + rng.uniform(-0.5, 0.5, pos.shape)
        self.returns = QuantileTransformer(n_quantiles=min(500, len(pos)),
                                           output_distribution="normal", random_state=seed).fit(pos)
        return self

    def targets(self, df: pd.DataFrame, seed: int = 0) -> "torch.Tensor":
        rng = np.random.default_rng(seed)
        cont = np.clip(self.quantile.transform(self._matrix(df, rng)), -4, 4)
        flag = (df["returned_units"].to_numpy() > 0).astype(np.float64)
        amount = np.zeros(len(df))
        if flag.any():
            raw = df.loc[flag > 0, ["returned_units"]].to_numpy(np.float64)
            amount[flag > 0] = np.clip(
                self.returns.transform(raw + rng.uniform(-0.5, 0.5, raw.shape))[:, 0], -4, 4)
        return torch.tensor(np.column_stack([cont, amount, flag]), dtype=torch.float32)

    def condition(self, category, week_of_year, as_numpy: bool = False):
        ix = pd.Categorical(category, categories=self.categories).codes
        if (ix < 0).any():
            raise ValueError("Unknown category")
        one = np.eye(len(self.categories))[ix]
        ang = 2 * np.pi * np.asarray(week_of_year, dtype=np.float64) / 52.0
        c = np.column_stack([one, np.sin(ang), np.cos(ang)]).astype(np.float32)
        return c if as_numpy else torch.tensor(c, dtype=torch.float32)

    @property
    def n_cond(self) -> int:
        return len(self.categories) + 2

    def decode(self, cont, flag, category, week_of_year):
        """Back to business units. Returns (frame, counts of rows adjusted by each rule).
        cont and flag may be PyTorch tensors or NumPy arrays."""
        arr = np.asarray(cont).astype(np.float64)
        flag = np.asarray(flag)
        raw = self.quantile.inverse_transform(np.clip(arr[:, :N_CONT], -4, 4))
        df = pd.DataFrame(raw, columns=CONT)
        df["avg_price"] = np.exp(df["avg_price"]).clip(0.01).round(2)
        for name in INTEGER:
            df[name] = df[name].round().clip(MINIMUM[name]).astype("int64")
        amount = self.returns.inverse_transform(np.clip(arr[:, [N_CONT]], -4, 4))[:, 0]
        df["returned_units"] = np.where(flag, np.round(amount).clip(1), 0).astype("int64")
        fixes = {"orders_capped_at_units": int((df["orders"] > df["units"]).sum())}
        df["orders"] = np.minimum(df["orders"], df["units"])
        fixes["customers_capped_at_orders"] = int((df["customers"] > df["orders"]).sum())
        df["customers"] = np.minimum(df["customers"], df["orders"])
        df["revenue"] = (df["units"] * df["avg_price"]).round(2)
        df["category"] = list(category)
        df["week_of_year"] = np.asarray(week_of_year, dtype=int)
        return df[SYNTH_COLUMNS], fixes


def export_frame(df: pd.DataFrame) -> pd.DataFrame:
    """CSV layout: every row says it is synthetic and that inventory is an estimate."""
    out = df.rename(columns=EXPORT_NAMES)
    out.insert(0, "record_type", "SYNTHETIC (generated by VAE)")
    out["inventory_basis"] = INVENTORY_BASIS
    return out


def generate(model, enc: VAEEncoder, n: int, category: str | None,
             mix: pd.DataFrame, seed: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Generate n records. ``mix`` holds the real (category, week_of_year) frequencies.
    ``model`` is the PyTorch ConditionalVAE or its NumPy copy (app.models.vae_numpy.NumpyVAE)."""
    pool = mix if category is None else mix[mix["category"] == category]
    if pool.empty:
        raise ValueError(f"No training records for category {category!r}")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(pool), size=n, p=(pool["n"] / pool["n"].sum()).to_numpy())
    cats, weeks = pool["category"].to_numpy()[pick], pool["week_of_year"].to_numpy()[pick]
    inner_seed = int(rng.integers(2**31 - 1))
    model.eval()
    if torch is not None and isinstance(model, torch.nn.Module):
        cont, flag = model.sample(enc.condition(cats, weeks), torch.Generator().manual_seed(inner_seed))
    else:
        cont, flag = model.sample(enc.condition(cats, weeks, as_numpy=True), np.random.default_rng(inner_seed))
    return enc.decode(cont, flag, cats, weeks)
