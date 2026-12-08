"""Live inference for both forecasters, with an optional news scenario on top."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import xgboost as xgb

from app.models.forecast_features import (DAILY_FEATURES, DAILY_HORIZON, MONTHLY_FEATURES,
                                          MONTHLY_HORIZON, daily_naive, daily_origin, monthly_origin)
from app.services import artifacts
from training.preprocess import CATEGORIES, CENSUS_CATEGORIES

# Online Retail II gift categories -> closest Census kind of business (an assumption).
GIFT_TO_CENSUS = {"Festive & Seasonal": "452", "Lighting & Candles": "4423X", "Kitchen & Dining": "4423X",
                  "Bags & Travel": "448", "Toys & Games": "451", "Stationery & Gift Wrap": "452",
                  "Jewellery & Accessories": "448", "Garden & Outdoor": "444", "Home Decor": "4423X"}
# "Unknown" products have no Census match, so news scenarios are not applied to them.


class Stale(RuntimeError):
    """The newest data is too old to cover the requested dates (HTTP 409)."""


def categories() -> dict:
    return {"census": [{"code": k, "name": v} for k, v in CENSUS_CATEGORIES.items()],
            "online_retail": [{"code": c, "name": c} for c in CATEGORIES]}


def _predict(name: str, x: np.ndarray, names: list[str]) -> np.ndarray:
    b = artifacts.forecaster(name)
    best = artifacts.forecaster_info()[name]["best_iteration"] + 1
    return b.predict(xgb.DMatrix(x, feature_names=names), iteration_range=(0, best)).astype(np.float64)


def _scaled(points: list[dict], pct: float) -> list[dict]:
    f = 1 + pct / 100
    return [{**p, "scenario": round(p["forecast"] * f, 2)} for p in points]


def _block(points: list[dict], days: int, interval: list[float], pct: float | None) -> dict:
    total = sum(p["forecast"] for p in points[:days])
    out = {"days": days, "start": points[0]["date"], "end": points[days - 1]["date"], "total": round(total, 2),
           "low": round(total * np.exp(interval[0]), 2), "high": round(total * np.exp(interval[1]), 2)}
    if pct is not None:
        out["scenario_total"] = round(total * (1 + pct / 100), 2)
    return out


def forecast_online(category: str, pct: float | None) -> dict:
    if category not in CATEGORIES:
        raise KeyError(category)
    info = artifacts.forecaster_info()["daily"]
    wide = artifacts.daily()
    s = wide[category].to_numpy(np.float64)
    o = len(s) - 1
    x, scale = daily_origin(s, wide.index[0], CATEGORIES.index(category), o)
    raw = _predict("daily", x, DAILY_FEATURES)
    raw = np.expm1(raw + np.log1p(scale)) if info["target"] == "log" else raw * scale
    w = info["blend_weight"]
    units = w * raw.clip(0) * info["bias_factor"] + (1 - w) * daily_naive(s, o)
    lo, hi = info["daily_interval_log"]
    last = wide.index[-1]
    pts = [{"date": str((last + pd.Timedelta(days=h)).date()), "forecast": round(float(u), 1),
            "low": round(float(max(np.expm1(np.log1p(u) + lo), 0)), 1),
            "high": round(float(np.expm1(np.log1p(u) + hi)), 1)} for h, u in enumerate(units, 1)]
    hist = wide[category].tail(120)
    recent = float(s[-30:].sum())
    return {"dataset": "online_retail", "category": category, "unit": "units", "granularity": "daily",
            "last_observed": str(last.date()),
            "history": [{"date": str(d.date()), "actual": float(v)} for d, v in hist.items()],
            "forecast": _scaled(pts, pct) if pct is not None else pts,
            "seven_day": _block(pts, 7, info["interval_log"]["7"], pct),
            "thirty_day": _block(pts, DAILY_HORIZON, info["interval_log"]["30"], pct),
            "recent_30d_actual": round(recent, 1),
            "notes": [f"Online Retail II ends on {last.date()}, so this forecasts the 30 days after that date, not today.",
                      "Product categories are derived from description keywords."]}


def forecast_census(code: str, pct: float | None, today: date | None = None) -> dict:
    if code not in CENSUS_CATEGORIES:
        raise KeyError(code)
    today = today or date.today()
    info = artifacts.forecaster_info()["monthly"]
    df = artifacts.census()
    g = df[df["cat_code"] == code].set_index("date").sort_index()
    s, isr = g["sales_musd"].to_numpy(np.float64), g["inventory_sales_ratio"].to_numpy(np.float64)
    o = len(s) - 1
    x = monthly_origin(s, isr, g.index.month.to_numpy(), list(CENSUS_CATEGORIES).index(code), o)
    yoy = _predict("monthly", x, MONTHLY_FEATURES)
    months = [g.index[-1] + pd.DateOffset(months=h) for h in range(1, MONTHLY_HORIZON + 1)]
    values = [float(s[o + h - 12] * np.exp(yoy[h - 1])) for h in range(1, MONTHLY_HORIZON + 1)]
    pts, per_day = [], {}
    for h, (m, v) in enumerate(zip(months, values), 1):
        lo, hi = info["interval_log"][str(h)]
        pts.append({"date": str(m.date()), "forecast": round(v, 1),
                    "low": round(v * np.exp(lo), 1), "high": round(v * np.exp(hi), 1)})
        per_day[(m.year, m.month)] = (v / m.days_in_month, h)
    days = []
    for i in range(1, 31):
        d = today + timedelta(days=i)
        if (d.year, d.month) not in per_day:
            raise Stale(f"Census data ends {g.index[-1].date()}, so the forecast cannot reach {d}. "
                        "Update it from the backend folder with: python -m training.update_data")
        v, h = per_day[(d.year, d.month)]
        days.append({"date": str(d), "forecast": v, "h": h})
    widest = info["interval_log"][str(max(d["h"] for d in days))]
    inv = g["inventory_musd"].dropna()
    return {"dataset": "census", "category": CENSUS_CATEGORIES[code], "code": code,
            "unit": "USD million", "granularity": "monthly", "last_observed": str(g.index[-1].date()),
            "history": [{"date": str(d.date()), "actual": float(v)} for d, v in g["sales_musd"].tail(60).items()],
            "forecast": _scaled(pts, pct) if pct is not None else pts,
            "seven_day": _block(days, 7, widest, pct), "thirty_day": _block(days, 30, widest, pct),
            "recent_30d_actual": round(float(s[-1] / g.index[-1].days_in_month * 30), 1),
            "inventory": ({"latest_musd": float(inv.iloc[-1]), "month": str(inv.index[-1].date()),
                           "inventory_sales_ratio": float(g["inventory_sales_ratio"].dropna().iloc[-1]),
                           "source": "observed, US Census"} if len(inv) else None),
            "notes": ["Census data is monthly. The 7-day and 30-day figures spread each month's forecast evenly "
                      "over its days, so they ignore weekday and within-month patterns.",
                      "Figures are US sales in current dollars, so price changes are included."]}


def predict(dataset: str, category: str, analysis: dict | None) -> dict:
    code = category if dataset == "census" else GIFT_TO_CENSUS.get(category)
    if (dataset == "census" and code not in CENSUS_CATEGORIES) or (dataset != "census" and category not in CATEGORIES):
        raise KeyError(category)
    impact = pct = None
    if analysis is not None and code is not None:
        impact = next((r for r in analysis["affected_categories"] if r["code"] == code), None)
        pct = impact["impact_pct"] if impact else 0.0
    out = forecast_census(code, pct) if dataset == "census" else forecast_online(category, pct)
    # Model-only direction: next 30 days against the latest 30 observed days.
    change = out["thirty_day"]["total"] / out["recent_30d_actual"] - 1 if out["recent_30d_actual"] else 0.0
    lo = out["thirty_day"]["low"] / out["recent_30d_actual"] - 1 if out["recent_30d_actual"] else 0.0
    hi = out["thirty_day"]["high"] / out["recent_30d_actual"] - 1 if out["recent_30d_actual"] else 0.0
    out["direction"] = {"label": "Stable" if lo <= 0 <= hi else "Increase" if change > 0 else "Decrease",
                        "change_pct": round(100 * change, 2), "range_pct": [round(100 * lo, 2), round(100 * hi, 2)],
                        "basis": "Forecast of the next 30 days against the latest 30 observed days. 'Stable' means "
                                 "the 80% interval includes no change. Seasonal change is included."}
    m = artifacts.forecaster_info()["monthly" if dataset == "census" else "daily"]
    out["accuracy"] = {"test_period": m["test_period"], "metrics": m["metrics"],
                       "note": "Measured on real held-out sales, without news."}
    out["news_scenario"] = None if analysis is None else {
        "headline": analysis["headline"], "impact_pct": pct, "impact": impact,
        "matched_census_category": CENSUS_CATEGORIES.get(code, "none (category Unknown)"),
        "disclaimer": analysis["disclaimer"]}
    return out
