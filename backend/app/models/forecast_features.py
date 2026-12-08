"""Feature building shared by forecaster training and live inference.

Every feature uses only information available at the forecast origin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAILY_HORIZON = 30
MONTHLY_HORIZON = 4
DAILY_FEATURES = ["cat", "h", "dow", "dom", "month", "doy_sin", "doy_cos", "days_to_xmas",
                  "m7", "m14", "m28", "m56", "dow4", "dow8", "ly_ratio", "ly_dow"]
MONTHLY_FEATURES = ["cat", "h", "month", "yoy0", "yoy1", "yoy2", "yoy3", "yoy6", "yoy12",
                    "yoy_mean3", "yoy_mean6", "yoy_mean12", "yoy_ly_target", "isr_yoy"]


def daily_origin(series: np.ndarray, start: pd.Timestamp, cat: int, o: int,
                 horizons=range(1, DAILY_HORIZON + 1)) -> tuple[np.ndarray, np.ndarray]:
    """Rows for one origin index ``o`` (last observed day). Returns (X, scale).

    Targets are log1p(units) - log1p(scale); ``scale`` is the trailing 28-day mean.
    """
    past = series[: o + 1]
    m = {w: past[-w:].mean() for w in (7, 14, 28, 56)}
    scale = max(m[28], 1.0)
    rows = []
    for h in horizons:
        d = start + pd.Timedelta(days=o + h)
        dow = d.dayofweek
        # Most recent observed days sharing the target's weekday.
        first = o + h - 7 * int(np.ceil(h / 7))
        idx = np.array([first - 7 * k for k in range(8)])
        vals = past[idx[idx >= 0]]
        ly = o + h - 364
        ly_o = o - 364
        if ly_o >= 27:
            ly_scale = max(past[ly_o - 27: ly_o + 1].mean(), 1.0)
            window = past[max(ly - 3, 0): ly + 4]
            ly_ratio = np.log1p(window.mean()) - np.log1p(ly_scale)
            ly_dow = np.log1p(past[ly]) - np.log1p(ly_scale)
        else:
            ly_ratio = ly_dow = np.nan
        xmas = pd.Timestamp(d.year, 12, 25)
        if d > xmas:
            xmas = pd.Timestamp(d.year + 1, 12, 25)
        ang = 2 * np.pi * d.dayofyear / 365.25
        ls = np.log1p(scale)
        rows.append([cat, h, dow, d.day, d.month, np.sin(ang), np.cos(ang), (xmas - d).days,
                     np.log1p(m[7]) - ls, np.log1p(m[14]) - ls, ls, np.log1p(m[56]) - ls,
                     np.log1p(vals[:4].mean()) - ls, np.log1p(vals.mean()) - ls, ly_ratio, ly_dow])
    return np.array(rows, dtype=np.float64), np.full(len(rows), scale)


def daily_naive(series: np.ndarray, o: int, horizons=range(1, DAILY_HORIZON + 1)) -> np.ndarray:
    """Baseline: mean of the last four observed days with the same weekday."""
    out = []
    for h in horizons:
        first = o + h - 7 * int(np.ceil(h / 7))
        out.append(series[[first - 7 * k for k in range(4)]].mean())
    return np.array(out)


def monthly_origin(sales: np.ndarray, isr: np.ndarray, months: np.ndarray, cat: int, o: int,
                   horizons=range(1, MONTHLY_HORIZON + 1)) -> np.ndarray:
    """Rows for origin ``o``. Target = log(sales[t]) - log(sales[t-12]), t = o + h."""
    ls = np.log(sales[: o + 1])
    yoy = ls[12:] - ls[:-12]
    isr_yoy = np.nan
    if np.isfinite(isr[o]) and np.isfinite(isr[o - 12]):
        isr_yoy = np.log(isr[o]) - np.log(isr[o - 12])
    rows = []
    for h in horizons:
        rows.append([cat, h, (months[o] - 1 + h) % 12 + 1, yoy[-1], yoy[-2], yoy[-3], yoy[-4],
                     yoy[-7], yoy[-13], yoy[-3:].mean(), yoy[-6:].mean(), yoy[-12:].mean(),
                     yoy[-13 + h], isr_yoy])
    return np.array(rows, dtype=np.float64)
