"""Phase 6 - train demand forecasters on real sales history (no news inputs).

Usage (from backend/):  python -m training.train_forecaster

Splits are by time: train -> validation (early stopping, interval calibration) -> test.
News is NOT a training feature: neither dataset pairs news with sales.
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost as xgb

from app.models.forecast_features import (DAILY_FEATURES, DAILY_HORIZON, MONTHLY_FEATURES,
                                          MONTHLY_HORIZON, daily_naive, daily_origin,
                                          monthly_origin)
from training.load_raw import BACKEND, PROCESSED
from training.preprocess import CATEGORIES, CENSUS_CATEGORIES

SAVED = BACKEND / "saved_models"  # same folder as training.train_vae, without loading PyTorch

PARAMS = {"objective": "reg:squarederror", "eta": 0.05, "max_depth": 5, "subsample": 0.8,
          "colsample_bytree": 0.8, "min_child_weight": 10, "tree_method": "hist",
          "nthread": 2, "seed": 42}
COVER = 0.80


def fit(xt, yt, xv, yv, names, **extra):
    dtr = xgb.DMatrix(xt, yt, feature_names=names)
    dva = xgb.DMatrix(xv, yv, feature_names=names)
    return xgb.train({**PARAMS, **extra}, dtr, 800, evals=[(dva, "val")],
                     early_stopping_rounds=40, verbose_eval=False)


def predict(model, x, names):
    return model.predict(xgb.DMatrix(x, feature_names=names),
                         iteration_range=(0, model.best_iteration + 1))


def wape(a, p):
    return float(np.abs(a - p).sum() / np.abs(a).sum())


def train_daily() -> dict:
    df = pd.read_csv(PROCESSED / "daily_category_sales.csv", parse_dates=["date"])
    wide = df.pivot(index="date", columns="category", values="units")[CATEGORIES].sort_index()
    start, n = wide.index[0], len(wide)
    # Last 30 origins are kept apart from validation by a full horizon, so no target is shared.
    test_o = np.arange(n - 1 - DAILY_HORIZON - 56, n - DAILY_HORIZON, 7)
    val_o = np.arange(test_o[0] - DAILY_HORIZON - 56, test_o[0] - DAILY_HORIZON + 1, 3)
    train_o = np.arange(84, val_o[0] - DAILY_HORIZON + 1, 2)

    def build(origins):
        X, y, sc, act, nai, hs, cat, org = [], [], [], [], [], [], [], []
        for c, name in enumerate(CATEGORIES):
            s = wide[name].to_numpy(np.float64)
            for o in origins:
                x, scale = daily_origin(s, start, c, int(o))
                a = s[o + 1: o + 1 + DAILY_HORIZON]
                X.append(x); sc.append(scale); act.append(a); nai.append(daily_naive(s, int(o)))
                y.append(np.log1p(a) - np.log1p(scale)); hs.append(np.arange(1, DAILY_HORIZON + 1))
                cat.append(np.full(DAILY_HORIZON, c)); org.append(np.full(DAILY_HORIZON, o))
        return [np.concatenate(v) for v in (X, y, sc, act, nai, hs, cat, org)]

    tr, va, te = build(train_o), build(val_o), build(test_o)
    # Target type and blend with the baseline are both chosen on validation only.
    candidates = {"log": {}, "ratio": {},
                  "tweedie": {"objective": "reg:tweedie", "tweedie_variance_power": 1.4}}

    def target(part, kind):
        return part[1] if kind == "log" else part[3] / part[2]

    def units(m, part, kind):
        raw = predict(m, part[0], DAILY_FEATURES)
        return (np.expm1(raw + np.log1p(part[2])) if kind == "log" else raw * part[2]).clip(0)

    best, choice_scores = None, {}
    for kind, extra in candidates.items():
        m = fit(tr[0], target(tr, kind), va[0], target(va, kind), DAILY_FEATURES, **extra)
        raw = units(m, va, kind)
        # exp(E[log]) underestimates totals, so only the log target gets a level factor.
        b = float(va[3].sum() / raw.sum()) if kind == "log" else 1.0
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            score = wape(va[3], w * raw * b + (1 - w) * va[4])
            choice_scores[f"{kind} w={w}"] = score
            if w > 0 and (best is None or score < best[0]):
                best = (score, kind, w, b, m)
    _, kind, w, bias, model = best
    pv = w * units(model, va, kind) * bias + (1 - w) * va[4]
    pt = w * units(model, te, kind) * bias + (1 - w) * te[4]

    def totals(part, pred, days):
        m = part[5] <= days
        g = pd.DataFrame({"c": part[6][m], "o": part[7][m], "a": part[3][m],
                          "p": pred[m], "n": part[4][m]}).groupby(["c", "o"]).sum()
        return g[g["a"] > 0]

    metrics, interval = {}, {}
    for days in (7, 30):
        gv, gt = totals(va, pv, days), totals(te, pt, days)
        lo, hi = np.quantile(np.log(gv["a"] / gv["p"]), [(1 - COVER) / 2, (1 + COVER) / 2])
        interval[str(days)] = [float(lo), float(hi)]
        r = np.log(gt["a"] / gt["p"])
        metrics[f"{days}_day_total"] = {
            "wape_model": wape(gt["a"], gt["p"]), "wape_baseline": wape(gt["a"], gt["n"]),
            "interval_target": COVER, "interval_test_coverage": float(((r >= lo) & (r <= hi)).mean()),
            "test_totals": int(len(gt))}
    rel = np.log1p(va[3]) - np.log1p(pv)
    daily_iv = [float(v) for v in np.quantile(rel, [(1 - COVER) / 2, (1 + COVER) / 2])]
    metrics["daily"] = {"wape_model": wape(te[3], pt), "wape_baseline": wape(te[3], te[4]),
                        "mae_model": float(np.abs(te[3] - pt).mean()),
                        "mae_baseline": float(np.abs(te[3] - te[4]).mean())}
    model.save_model(SAVED / "forecaster_daily.json")
    gain = model.get_score(importance_type="gain")
    return {"model": "XGBoost, global, direct multi-horizon", "data": "Online Retail II daily units",
            "baseline": "mean of last 4 same weekdays", "best_iteration": model.best_iteration,
            "rows": {"train": len(tr[1]), "val": len(va[1]), "test": len(te[1])},
            "test_period": [str((start + pd.Timedelta(days=int(test_o[0] + 1))).date()),
                            str(wide.index[-1].date())],
            "target": kind, "blend_weight": w, "validation_wape_by_choice": choice_scores,
            "selection_note": "A first log-target version was scored on this test period (daily WAPE 0.395, "
                              "7-day 0.260, 30-day 0.163) before this selection was added, so the test "
                              "result is not fully untouched.",
            "bias_factor": bias, "interval_log": interval, "daily_interval_log": daily_iv,
            "metrics": metrics, "importance": dict(sorted(gain.items(), key=lambda k: -k[1])[:8])}


def train_monthly() -> dict:
    df = pd.read_csv(PROCESSED / "census_monthly.csv", parse_dates=["date"], dtype={"cat_code": str})
    codes = list(CENSUS_CATEGORIES)
    series = {}
    for code in codes:
        g = df[df["cat_code"] == code].set_index("date").sort_index()
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="MS"))
        if g["sales_musd"].isna().any():
            raise ValueError(f"Gap in Census sales for {code}")
        series[code] = g
    dates = series[codes[0]].index
    n = len(dates)
    months = dates.month.to_numpy()
    H = MONTHLY_HORIZON
    test_o = np.arange(n - H - 33, n - H)
    val_o = np.arange(test_o[0] - H - 30, test_o[0] - H + 1)
    train_o = np.arange(30, val_o[0] - H + 1)

    def build(origins):
        X, y, act, base, hs, cat = [], [], [], [], [], []
        for c, code in enumerate(codes):
            s = series[code]["sales_musd"].to_numpy(np.float64)
            isr = series[code]["inventory_sales_ratio"].to_numpy(np.float64)
            for o in origins:
                t = o + np.arange(1, H + 1)
                X.append(monthly_origin(s, isr, months, c, int(o)))
                y.append(np.log(s[t]) - np.log(s[t - 12])); act.append(s[t])
                base.append(s[t - 12]); hs.append(np.arange(1, H + 1)); cat.append(np.full(H, c))
        return [np.concatenate(v) for v in (X, y, act, base, hs, cat)]

    tr, va, te = build(train_o), build(val_o), build(test_o)
    model = fit(tr[0], tr[1], va[0], va[1], MONTHLY_FEATURES)
    pv, pt = (predict(model, p[0], MONTHLY_FEATURES) for p in (va, te))
    yoy0 = te[0][:, MONTHLY_FEATURES.index("yoy0")]
    ape = lambda p: np.abs(te[2] - te[3] * np.exp(p)) / te[2]
    err, e_drift, e_naive = ape(pt), ape(yoy0), ape(np.zeros_like(pt))
    interval, cover = {}, {}
    for h in range(1, H + 1):
        lo, hi = np.quantile((va[1] - pv)[va[4] == h], [(1 - COVER) / 2, (1 + COVER) / 2])
        interval[str(h)] = [float(lo), float(hi)]
        r = (te[1] - pt)[te[4] == h]
        cover[str(h)] = float(((r >= lo) & (r <= hi)).mean())
    # Typical unexplained monthly movement per category: sets the scale of news scenarios.
    sigma = {}
    for c, code in enumerate(codes):
        r = (te[1] - pt)[(te[5] == c) & (te[4] == 1)]
        sigma[code] = float(np.std(r))
    model.save_model(SAVED / "forecaster_monthly.json")
    return {"model": "XGBoost, global, direct multi-horizon", "data": "US Census MRTS monthly sales (not adjusted)",
            "baseline": "same month last year; and same month last year x latest yearly growth",
            "best_iteration": model.best_iteration,
            "rows": {"train": len(tr[1]), "val": len(va[1]), "test": len(te[1])},
            "test_period": [str(dates[test_o[0] + 1].date()), str(dates[-1].date())],
            "last_observed": str(dates[-1].date()), "interval_log": interval,
            "residual_sigma": sigma,
            "metrics": {"mape_model": float(err.mean()), "mape_baseline_same_month_last_year": float(e_naive.mean()),
                        "mape_baseline_with_growth": float(e_drift.mean()),
                        "mape_by_horizon": {str(h): float(err[te[4] == h].mean()) for h in range(1, H + 1)},
                        "interval_target": COVER, "interval_test_coverage": cover,
                        "mape_by_category": {CENSUS_CATEGORIES[k]: float(err[te[5] == c].mean())
                                             for c, k in enumerate(codes)}}}


def main() -> None:
    SAVED.mkdir(exist_ok=True)
    out = {"trained_at": datetime.now().isoformat(timespec="seconds"),
           "news_used_in_training": False, "daily": train_daily(), "monthly": train_monthly()}
    (SAVED / "forecaster_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
