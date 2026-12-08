"""Rule-based what-if scenarios applied to VAE-generated weekly records (inventory stress testing).

The trained VAE produces the base records; nothing here changes the model. A scenario then adjusts the
rows whose week falls inside a chosen window, using the stated rules below. These are ASSUMPTIONS for
demonstration, not effects learned from data: Online Retail II labels no launches or disruptions, and
its inventory is itself ESTIMATED (it records sales, not stock).

Shared stock logic (every row, every scenario)
    baseline demand   = VAE units (what the VAE generated)
    baseline stock    = max(estimated inventory, baseline demand)
                        The VAE row's sales did happen, so stock is assumed to have covered them.
                        The original estimated inventory column is never changed.
    units sold        = min(scenario demand, available stock)      -> never more than the stock
    unmet demand      = scenario demand - units sold               -> lost sales, never negative
    ending stock      = available stock - units sold               -> never negative
Orders and customers follow units sold (they are completed purchases); revenue = units sold x price.

Rows are separate product-weeks, not one product followed over time, so stock depletion during a launch
is modelled per row from the launch curve: in launch week k the extra demand of weeks 0..k-1 has already
been taken from stock, assuming normal replenishment only covers normal (baseline) sales.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SCENARIOS = {
    "launch": {
        "label": "Product launch",
        "rule": "Demand rises during the launch window, peaking about a quarter of the way in and fading: "
                "demand = VAE units x (1 + intensity x launch curve). Estimated stock is NOT raised with demand. "
                "Normal replenishment is assumed to cover only normal sales, so each launch week's extra demand "
                "is taken from stock and later launch weeks have less left. Units sold cannot exceed available "
                "stock; the rest is recorded as unmet demand (possible stockout). Optional launch restock adds a "
                "separate, stated amount of stock at the start of the launch.",
        "max_intensity": 3.0,
    },
    "disruption": {
        "label": "Supply disruption",
        "rule": "Replenishment is cut: available estimated stock is reduced by the intensity (for example 40% "
                "less stock). Customer demand is unchanged, but half of the stock cut is assumed to become lost "
                "sales, so units sold fall by intensity / 2 (never more than the stock left). The difference is "
                "recorded as unmet demand.",
        "max_intensity": 0.9,
    },
    "seasonal": {
        "label": "Seasonal demand",
        "rule": "Extra seasonal demand (for example a holiday promotion) on top of the seasonality the VAE already "
                "learned: demand and available estimated stock are both multiplied by 1 + intensity, as if the "
                "retailer had stocked up for the season. Units sold cannot exceed available stock.",
        "max_intensity": 2.0,
    },
}
MAX_RESTOCK = 3.0  # launch restock, as a share of the baseline estimated inventory


def window_weeks(start: int, duration: int) -> list[int]:
    """Weeks 1-52 covered by the window, wrapping past week 52 into the new year."""
    return [((start - 1 + k) % 52) + 1 for k in range(duration)]


def launch_curve(duration: int) -> np.ndarray:
    k = np.arange(duration, dtype=float)
    peak, width = duration / 4, max(duration / 3, 0.75)
    return np.exp(-((k - peak) ** 2) / (2 * width ** 2))


def check(kind: str, intensity: float, restock: float = 0.0) -> None:
    if kind not in SCENARIOS:
        raise ValueError(f"Unknown scenario {kind!r}")
    if not 0 < intensity <= SCENARIOS[kind]["max_intensity"]:
        raise ValueError(f"{SCENARIOS[kind]['label']} intensity must be above 0% and at most "
                         f"{SCENARIOS[kind]['max_intensity']:.0%}.")
    if not 0 <= restock <= MAX_RESTOCK:
        raise ValueError(f"Launch restock must be between 0% and {MAX_RESTOCK:.0%}.")
    if restock and kind != "launch":
        raise ValueError("Launch restock only applies to the product launch scenario.")


def demand_multipliers(kind: str, start: int, duration: int, intensity: float) -> dict[int, float]:
    """Demand multiplier per week inside the window (disruption leaves demand unchanged)."""
    check(kind, intensity)
    weeks = window_weeks(start, duration)
    if kind == "launch":
        return dict(zip(weeks, 1 + intensity * launch_curve(duration)))
    return {w: (1.0 if kind == "disruption" else 1 + intensity) for w in weeks}


def apply(df: pd.DataFrame, kind: str, start: int, duration: int, intensity: float,
          restock: float = 0.0) -> pd.DataFrame:
    """Return a copy of VAE records with the scenario applied and the stock columns added."""
    check(kind, intensity, restock)
    weeks = window_weeks(start, duration)
    pos = {w: k for k, w in enumerate(weeks)}
    out = df.copy()
    wk = out["week_of_year"].astype(int)
    k = wk.map(pos)
    inside = k.notna().to_numpy()
    kk = k.fillna(0).astype(int).to_numpy()

    base = out["units"].to_numpy(dtype=float)
    inv = out["est_inventory_units"].to_numpy(dtype=float)
    stock0 = np.maximum(inv, base)
    demand, stock, sold = base.copy(), stock0.copy(), base.copy()

    if kind == "launch":
        m = 1 + intensity * launch_curve(duration)
        drawn = np.concatenate([[0.0], np.cumsum(m - 1)])[:-1]  # extra demand of earlier launch weeks
        demand[inside] = np.round(base[inside] * m[kk[inside]])
        avail = stock0 + restock * inv - drawn[kk] * base
        stock[inside] = np.maximum(np.floor(avail[inside]), 0)
        sold[inside] = np.minimum(demand[inside], stock[inside])
    elif kind == "disruption":
        stock[inside] = np.floor(stock0[inside] * (1 - intensity))
        sold[inside] = np.minimum(np.round(base[inside] * (1 - intensity / 2)), stock[inside])
    else:  # seasonal
        demand[inside] = np.round(base[inside] * (1 + intensity))
        # Rounded exactly like demand, so stock that covered baseline sales still covers them.
        stock[inside] = np.round(stock0[inside] * (1 + intensity))
        sold[inside] = np.minimum(demand[inside], stock[inside])

    ratio = np.divide(sold, base, out=np.ones_like(sold), where=base > 0)
    out["units"] = sold.astype("int64")
    out["orders"] = np.minimum(np.round(out["orders"].to_numpy() * ratio), sold).astype("int64")
    out.loc[(out["units"] > 0) & (out["orders"] < 1), "orders"] = 1
    out["customers"] = np.minimum(np.round(out["customers"].to_numpy() * ratio), out["orders"]).astype("int64")
    out["returned_units"] = np.minimum(out["returned_units"], out["units"])
    out["revenue"] = (out["units"] * out["avg_price"]).round(2)

    label = SCENARIOS[kind]["label"]
    out["scenario"] = label
    out["scenario_start_week"] = start
    out["scenario_duration_weeks"] = duration
    out["scenario_intensity"] = intensity
    out["scenario_restock_pct"] = restock if kind == "launch" else 0.0
    out["scenario_window"] = inside
    out["scenario_demand_multiplier"] = np.round(np.divide(demand, base, out=np.ones_like(demand), where=base > 0), 3)
    out["baseline_demand_units"] = base.astype("int64")
    out["demand_units"] = demand.astype("int64")
    out["available_stock_units_ESTIMATED"] = stock.astype("int64")
    out["ending_stock_units_ESTIMATED"] = (stock - sold).astype("int64")
    out["unmet_demand_units"] = (demand - sold).astype("int64")
    out["stockout"] = out["unmet_demand_units"] > 0
    return out


def summary(df: pd.DataFrame, out: pd.DataFrame) -> dict:
    """Window totals and a plain-language verdict on whether estimated stock was sufficient."""
    w = out["scenario_window"].to_numpy()
    base_demand = int(out.loc[w, "baseline_demand_units"].sum())
    demand = int(out.loc[w, "demand_units"].sum())
    sold = int(out.loc[w, "units"].sum())
    unmet = int(out.loc[w, "unmet_demand_units"].sum())
    rows = int(w.sum())
    stockouts = int(out.loc[w, "stockout"].sum())
    weeks_out = sorted(out.loc[w & out["stockout"].to_numpy(), "week_of_year"].unique().tolist())
    fill = sold / demand if demand else 1.0
    change = demand / base_demand - 1 if base_demand else 0.0
    if not rows:
        verdict = "No generated records fall inside the window, so nothing changed."
    elif unmet == 0:
        verdict = (f"Demand changed by {change:+.0%} in the window and estimated stock covered all of it: "
                   "no record ran out.")
    else:
        verdict = (f"Demand changed by {change:+.0%} in the window, but estimated stock was not sufficient: "
                   f"{stockouts} of {rows} records ({stockouts / rows:.0%}) ran out and {unmet:,} units of demand "
                   f"were unmet, so {fill:.0%} of demand was served.")
    return {"rows_affected": rows, "baseline_demand": base_demand, "scenario_demand": demand, "units_sold": sold,
            "unmet_demand": unmet, "fill_rate": fill, "demand_change": change,
            "stockout_rows": stockouts, "stockout_weeks": [int(x) for x in weeks_out],
            "baseline_stock": int(np.maximum(df.loc[w, "est_inventory_units"], df.loc[w, "units"]).sum()),
            "scenario_stock": int(out.loc[w, "available_stock_units_ESTIMATED"].sum()),
            "baseline_units_sold": int(df.loc[w, "units"].sum()),
            "sufficient": unmet == 0, "verdict": verdict}


def weekly_chart(df: pd.DataFrame, out: pd.DataFrame, weeks: list[int]) -> list[dict]:
    """Weekly totals of the same records, before (VAE only) and after the scenario."""
    base_stock = np.maximum(df["est_inventory_units"], df["units"])
    g = pd.DataFrame({"week": out["week_of_year"].astype(int), "baseline_demand": out["baseline_demand_units"],
                      "scenario_demand": out["demand_units"], "units_sold": out["units"],
                      "baseline_stock": base_stock, "scenario_stock": out["available_stock_units_ESTIMATED"],
                      "unmet": out["unmet_demand_units"], "window": out["scenario_window"]})
    agg = g.groupby("week").agg(baseline_demand=("baseline_demand", "sum"), scenario_demand=("scenario_demand", "sum"),
                                units_sold=("units_sold", "sum"), baseline_stock=("baseline_stock", "sum"),
                                scenario_stock=("scenario_stock", "sum"), unmet=("unmet", "sum"),
                                window=("window", "max")).reindex(range(1, 53))
    agg[["baseline_demand", "scenario_demand", "units_sold", "baseline_stock", "scenario_stock", "unmet"]] = \
        agg[["baseline_demand", "scenario_demand", "units_sold", "baseline_stock", "scenario_stock", "unmet"]].fillna(0)
    return [{"week": int(w), **{c: int(r[c]) for c in ("baseline_demand", "scenario_demand", "units_sold",
                                                       "baseline_stock", "scenario_stock", "unmet")},
             "in_window": int(w) in weeks} for w, r in agg.iterrows()]
