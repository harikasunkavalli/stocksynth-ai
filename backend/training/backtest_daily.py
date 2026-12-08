"""One final, frozen-configuration evaluation of the Online Retail II daily forecaster.

Usage (from backend/):  python -m training.backtest_daily

Why: the first test period (14 Sep - 8 Dec 2011) was seen once before the model type and blend
were chosen, so it is not a fully untouched test. Online Retail II ends on 8 Dec 2011, so no
later data exists. This script therefore uses the same season one year EARLIER (Sep - Dec 2010),
which no choice was based on:
* the configuration is frozen exactly as chosen (target type, blend weight, XGBoost settings);
* the model is retrained only on data before that period, with early stopping and the level
  factor set on the months just before it (the same procedure, shifted back 52 weeks);
* the result is recorded once, whatever it is. The production model is not changed.
Limits: only about 4 months of training history exist before Sep 2010, and the earlier XGBoost
settings were tuned while 2010 was part of the training data.
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from app.models.forecast_features import DAILY_FEATURES, DAILY_HORIZON, daily_naive, daily_origin
from training.load_raw import PROCESSED
from training.preprocess import CATEGORIES
from training.train_forecaster import SAVED, fit, predict, wape

SHIFT = 364  # 52 weeks, so every origin keeps its weekday


def main() -> None:
    metrics_path = SAVED / "forecaster_metrics.json"
    info = json.loads(metrics_path.read_text(encoding="utf-8"))
    frozen = info["daily"]
    kind, w = frozen["target"], frozen["blend_weight"]
    if kind != "log":
        raise SystemExit("This backtest reproduces the log-target configuration only.")

    df = pd.read_csv(PROCESSED / "daily_category_sales.csv", parse_dates=["date"])
    wide = df.pivot(index="date", columns="category", values="units")[CATEGORIES].sort_index()
    start, n = wide.index[0], len(wide)
    # Same layout as train_forecaster.train_daily, moved back 52 weeks.
    test_o = np.arange(n - 1 - DAILY_HORIZON - 56, n - DAILY_HORIZON, 7) - SHIFT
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
    model = fit(tr[0], tr[1], va[0], va[1], DAILY_FEATURES)

    def units(part):
        return np.expm1(predict(model, part[0], DAILY_FEATURES) + np.log1p(part[2])).clip(0)

    bias = float(va[3].sum() / units(va).sum())
    pt = w * units(te) * bias + (1 - w) * te[4]

    def totals(days):
        m = te[5] <= days
        g = pd.DataFrame({"c": te[6][m], "o": te[7][m], "a": te[3][m], "p": pt[m], "n": te[4][m]}).groupby(["c", "o"]).sum()
        return g[g["a"] > 0]

    day = lambda i: str((start + pd.Timedelta(days=int(i))).date())
    result = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "frozen configuration, retrained only on earlier data, same season one year earlier",
        "frozen": {"target": kind, "blend_weight": w},
        "train_period": [day(train_o[0] - 83), day(val_o[0] - DAILY_HORIZON)],
        "validation_period": [day(val_o[0] + 1), day(val_o[-1] + DAILY_HORIZON)],
        "test_period": [day(test_o[0] + 1), day(test_o[-1] + DAILY_HORIZON)],
        "rows": {"train": len(tr[1]), "val": len(va[1]), "test": len(te[1])},
        "metrics": {"daily": {"wape_model": wape(te[3], pt), "wape_baseline": wape(te[3], te[4])},
                    **{f"{d}_day_total": {"wape_model": wape(g["a"], g["p"]), "wape_baseline": wape(g["a"], g["n"]),
                                          "test_totals": int(len(g))}
                       for d, g in ((7, totals(7)), (30, totals(30)))}},
        "limits": ["Online Retail II ends on 8 Dec 2011, so no later data exists for a newer holdout.",
                   "Only about 4 months of training history exist before this test period.",
                   "XGBoost settings were tuned earlier while 2010 was part of the training data."],
    }
    info["daily"]["fresh_backtest"] = result
    metrics_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
