"""Score the category rules against the reference labels.

Usage (from backend/):  python -m training.check_categories
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

from training.load_raw import BACKEND, PROCESSED
from training.preprocess import UNKNOWN_CATEGORY, categorize

REF = BACKEND / "datasets" / "category_check" / "reference_labels.csv"
OLD = BACKEND / "saved_models_backup_v1" / "processed" / "preprocess.py"


def score(pred: pd.Series, label: pd.Series) -> dict:
    known = pred != UNKNOWN_CATEGORY
    return {"accuracy_all": float((pred == label).mean()),
            "coverage": float(known.mean()),
            "accuracy_when_assigned": float((pred[known] == label[known]).mean()) if known.any() else None,
            "wrong_category_share": float((known & (pred != label)).mean())}


HOLDOUT = BACKEND / "datasets" / "category_check" / "holdout_labels.csv"


def old_rules():
    """The first rule set, kept in the backup folder."""
    if not OLD.exists():
        return None
    spec = importlib.util.spec_from_file_location("old_rules", OLD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return lambda d: mod.categorize(d).replace("Other Gifts", UNKNOWN_CATEGORY)


def check(path: Path, old) -> dict:
    df = pd.read_csv(path, dtype=str)
    df["new"] = df["description"].map(categorize)
    out = {"products": int(len(df)), "new_rules": score(df["new"], df["label"])}
    if old:
        out["old_rules"] = score(df["description"].map(old), df["label"])
    out["mistakes"] = df.loc[df["new"] != df["label"], ["description", "label", "new"]].to_dict("records")
    return out


def main() -> None:
    old = old_rules()
    out = {
        "labels": "Random products labelled by an AI assistant from the description alone, before rules were run "
                  "on them. Not an independent human annotation.",
        "headline": "holdout",
        "holdout": {**check(HOLDOUT, old), "note": "100 products drawn and labelled after the rules were final. "
                                                   "The fair estimate."},
        "development": {**check(REF, old), "note": "150 products used to find rule mistakes, so new-rule scores "
                                                   "here are optimistic."},
    }
    (PROCESSED / "category_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for part in ("holdout", "development"):
        p = out[part]
        print(part, json.dumps({k: p[k] for k in ("products", "new_rules", "old_rules") if k in p}, indent=1))
    for m in out["holdout"]["mistakes"]:
        print(f"  {m['description']:40s} label={m['label']:25s} rules={m['new']}")


if __name__ == "__main__":
    main()
