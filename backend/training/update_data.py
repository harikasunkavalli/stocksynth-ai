"""Update the US Census data and retrain the Census demand forecaster, safely.

Usage (from backend/):
    python -m training.update_data            # download, check, retrain only if there is newer data
    python -m training.update_data --force    # retrain even if the data is not newer
    python -m training.update_data --file C:\\path\\MRTS.zip   # use a file you downloaded yourself

Steps: download -> check the file -> back up current files -> rebuild census_monthly.csv ->
retrain the monthly forecaster -> keep it only if it still beats the simple baseline,
otherwise restore every backed-up file. Each run is recorded in saved_models/update_log.json.

Not changed: Online Retail II (a fixed 2009-2011 dataset), its daily forecaster and the VAE.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd

from training import load_raw
from training.load_raw import BACKEND, CENSUS_ZIP, PROCESSED
from training.preprocess import CENSUS_CATEGORIES, census_table

SAVED = BACKEND / "saved_models"  # defined here so this command does not need to load PyTorch

CENSUS_URL = "https://www.census.gov/econ_getzippedfile/?programCode=MRTS"
MAX_BYTES = 50_000_000
BACKUP_ROOT = SAVED.parent / "update_backups"
LOG = SAVED / "update_log.json"
FILES = [CENSUS_ZIP, PROCESSED / "census_monthly.csv", SAVED / "forecaster_monthly.json",
         SAVED / "forecaster_metrics.json"]


class UpdateError(RuntimeError):
    pass


def download(dest: Path) -> None:
    """Stream the Census zip to ``dest``, refusing anything that is not a reasonable zip file."""
    try:
        with httpx.stream("GET", CENSUS_URL, timeout=httpx.Timeout(60, connect=30), follow_redirects=True) as r:
            if r.status_code != 200:
                raise UpdateError(f"Census returned HTTP {r.status_code}.")
            size = 0
            with open(dest, "wb") as fh:
                for chunk in r.iter_bytes():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise UpdateError("The download is far larger than expected; stopped.")
                    fh.write(chunk)
    except httpx.HTTPError as exc:
        raise UpdateError(f"Could not download the Census file ({type(exc).__name__}). "
                          f"Download it from {CENSUS_URL} and rerun with --file.") from exc


def check_zip(path: Path) -> pd.DataFrame:
    """Return the tidy Census table from ``path`` if it is a usable MRTS file."""
    if not zipfile.is_zipfile(path):
        raise UpdateError("The file is not a zip archive.")
    with zipfile.ZipFile(path) as zf:
        if "MRTS-mf.csv" not in zf.namelist():
            raise UpdateError("The zip does not contain MRTS-mf.csv.")
    old = load_raw.CENSUS_ZIP
    try:
        load_raw.CENSUS_ZIP = path  # read the candidate without touching the current file
        df = load_raw.load_census()
    except Exception as exc:
        raise UpdateError(f"The Census file could not be read: {exc}") from exc
    finally:
        load_raw.CENSUS_ZIP = old
    sales = df[(df["dt_code"] == "SM") & (df["is_adj"] == 0)]
    missing = set(CENSUS_CATEGORIES) - set(sales["cat_code"])
    if missing:
        raise UpdateError(f"The Census file has no sales for categories {sorted(missing)}.")
    return df


def last_month(df: pd.DataFrame) -> pd.Timestamp:
    """Latest month with sales for every category used here."""
    s = df[(df["dt_code"] == "SM") & (df["is_adj"] == 0) & df["cat_code"].isin(CENSUS_CATEGORIES)]
    return s.groupby("cat_code")["date"].max().min()


def passes(metrics: dict) -> tuple[bool, str]:
    """The new model must beat the better simple baseline on its own held-out months."""
    m = metrics["metrics"]
    model, base = m["mape_model"], min(m["mape_baseline_with_growth"], m["mape_baseline_same_month_last_year"])
    if model < base:
        return True, f"test error {model:.2%} beats the best simple baseline {base:.2%}"
    return False, f"test error {model:.2%} does not beat the best simple baseline {base:.2%}"


def backup(stamp: str) -> Path:
    folder = BACKUP_ROOT / stamp
    folder.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if f.exists():
            shutil.copy2(f, folder / f.name)
    return folder


def restore(folder: Path) -> None:
    for f in FILES:
        saved = folder / f.name
        if saved.exists():
            shutil.copy2(saved, f)


def log(entry: dict) -> None:
    runs = []
    if LOG.exists():
        try:
            runs = json.loads(LOG.read_text(encoding="utf-8"))
        except ValueError:
            runs = []
    runs.append(entry)
    LOG.write_text(json.dumps(runs[-30:], indent=2), encoding="utf-8")


def run(force: bool = False, file: Path | None = None) -> dict:
    from training.train_forecaster import train_monthly  # heavy import, only when needed

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    entry = {"started_at": datetime.now().isoformat(timespec="seconds"), "source": str(file) if file else CENSUS_URL}
    candidate = CENSUS_ZIP.with_name("MRTS_candidate.zip")
    try:
        if file:
            shutil.copy2(file, candidate)
        else:
            print("Downloading the latest Census file ...", flush=True)
            download(candidate)
        new = check_zip(candidate)
        cur_month = last_month(load_raw.load_census()) if CENSUS_ZIP.exists() else None
        new_month = last_month(new)
        entry.update(previous_last_month=str(cur_month.date()) if cur_month is not None else None,
                     new_last_month=str(new_month.date()), census_updated_on=new.attrs.get("updated_on"))
        print(f"Current data ends {entry['previous_last_month']}; downloaded data ends {entry['new_last_month']}.")
        if cur_month is not None and new_month <= cur_month and not force:
            entry.update(result="no_change", message="The downloaded data is not newer, so nothing was retrained.")
            return entry

        folder = backup(stamp)
        entry["backup"] = str(folder)
        old_metrics = json.loads((SAVED / "forecaster_metrics.json").read_text(encoding="utf-8"))
        try:
            shutil.move(candidate, CENSUS_ZIP)
            census_table().to_csv(PROCESSED / "census_monthly.csv", index=False)
            print("Retraining the Census forecaster ...", flush=True)
            monthly = train_monthly()
            ok, why = passes(monthly)
            entry.update(old_test_mape=old_metrics["monthly"]["metrics"]["mape_model"],
                         new_test_mape=monthly["metrics"]["mape_model"],
                         new_test_period=monthly["test_period"], check=why)
            if not ok:
                restore(folder)
                entry.update(result="rejected", message=f"New model rejected: {why}. Previous files restored.")
                return entry
            merged = {**old_metrics, "monthly": monthly,
                      "monthly_retrained_at": datetime.now().isoformat(timespec="seconds")}
            (SAVED / "forecaster_metrics.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
            entry.update(result="updated", message=f"Updated to data ending {entry['new_last_month']}: {why}.")
            return entry
        except Exception:
            restore(folder)
            raise
    except UpdateError as exc:
        entry.update(result="failed", message=str(exc))
        return entry
    except Exception as exc:
        entry.update(result="failed", message=f"{type(exc).__name__}: {exc}. Previous files are unchanged or restored.")
        return entry
    finally:
        candidate.unlink(missing_ok=True)
        entry["finished_at"] = datetime.now().isoformat(timespec="seconds")
        log(entry)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force", action="store_true", help="retrain even if the data is not newer")
    p.add_argument("--file", type=Path, help="use a Census MRTS zip you downloaded yourself")
    a = p.parse_args()
    entry = run(a.force, a.file)
    print(json.dumps(entry, indent=2))
    if entry["result"] in ("updated", "no_change"):
        print("Done. The running website picks up an updated model on the next forecast; no restart needed.")
    sys.exit(0 if entry["result"] in ("updated", "no_change") else 1)


if __name__ == "__main__":
    main()
