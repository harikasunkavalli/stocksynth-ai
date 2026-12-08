"""Phase 1 - read the raw downloads without loading them whole into memory.

Usage (from backend/):  python -m training.load_raw
Outputs datasets/processed/online_retail_ii_raw.csv and phase1_inspection.json
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parents[1]
RAW = BACKEND / "datasets" / "raw"
PROCESSED = BACKEND / "datasets" / "processed"
RETAIL_ZIP = RAW / "online_retail_ii" / "online_retail_ii.zip"
CENSUS_ZIP = RAW / "census_mrts" / "MRTS.zip"
RETAIL_CSV = PROCESSED / "online_retail_ii_raw.csv"

CENSUS_SECTIONS = {
    "CATEGORIES", "DATA TYPES", "ERROR TYPES", "GEO LEVELS",
    "TIME PERIODS", "NOTES", "DATA UPDATED ON", "DATA",
}


def convert_retail_to_csv(force: bool = False) -> dict:
    """Stream every sheet of the workbook into one CSV, row by row."""
    from openpyxl import load_workbook

    if not RETAIL_ZIP.exists():
        raise FileNotFoundError(
            f"{RETAIL_ZIP} is missing. Download it manually from "
            "https://archive.ics.uci.edu/dataset/502/online+retail+ii and save it there."
        )
    if RETAIL_CSV.exists() and not force:
        return {"skipped": True, "csv": RETAIL_CSV.name}

    PROCESSED.mkdir(parents=True, exist_ok=True)
    tmp = RETAIL_CSV.with_suffix(".part")
    sheets: dict[str, int] = {}
    header: list[str] | None = None
    with zipfile.ZipFile(RETAIL_ZIP) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".xlsx")]
        if len(names) != 1:
            raise ValueError(f"Expected one .xlsx in the archive, found {names}")
        # ZipExtFile is seekable, so nothing is extracted to disk.
        with zf.open(names[0]) as fh, open(tmp, "w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            wb = load_workbook(fh, read_only=True, data_only=True)
            for ws in wb.worksheets:
                rows = ws.iter_rows(values_only=True)
                head = [str(c).strip() for c in next(rows)]
                if header is None:
                    header = head
                    writer.writerow(head)
                elif head != header:
                    raise ValueError(f"Sheet {ws.title!r} has different columns: {head}")
                n = 0
                for row in rows:
                    if all(v is None for v in row):
                        continue
                    writer.writerow([
                        v.isoformat(sep=" ") if isinstance(v, datetime) else ("" if v is None else v)
                        for v in row
                    ])
                    n += 1
                sheets[ws.title] = n
                print(f"  {ws.title}: {n:,} rows", flush=True)
            wb.close()
    tmp.replace(RETAIL_CSV)
    return {"skipped": False, "columns": header, "rows_per_sheet": sheets}


def load_census() -> pd.DataFrame:
    """Return tidy Census MRTS estimates (no sampling-error rows)."""
    if not CENSUS_ZIP.exists():
        raise FileNotFoundError(
            f"{CENSUS_ZIP} is missing. Download it manually from "
            "https://www.census.gov/econ_getzippedfile/?programCode=MRTS and save it as MRTS.zip."
        )
    with zipfile.ZipFile(CENSUS_ZIP) as zf:
        lines = zf.read("MRTS-mf.csv").decode("utf-8-sig", errors="replace").splitlines()
    lines = [l.strip() for l in lines]
    marks = [(i, l) for i, l in enumerate(lines) if l in CENSUS_SECTIONS]
    sec = {}
    for k, (i, name) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(lines)
        sec[name] = [x for x in lines[i + 1:end] if x]

    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(io.StringIO("\n".join(sec[name])))

    data = read("DATA")
    # "(S)" = suppressed by Census, "Z" = rounds to zero: neither is a usable number.
    data["val"] = pd.to_numeric(data["val"], errors="coerce")
    data = data[(data["et_idx"] == 0) & data["val"].notna()]
    data = (
        data.merge(read("CATEGORIES")[["cat_idx", "cat_code", "cat_desc"]], on="cat_idx")
        .merge(read("DATA TYPES")[["dt_idx", "dt_code"]], on="dt_idx")
        .merge(read("TIME PERIODS"), on="per_idx")
    )
    data["date"] = pd.to_datetime(data["per_name"], format="%b-%Y")
    out = data[["date", "cat_code", "cat_desc", "dt_code", "is_adj", "val"]].reset_index(drop=True)
    out.attrs["updated_on"] = " ".join(sec.get("DATA UPDATED ON", []))
    return out


def inspect_retail() -> dict:
    """Profile the converted CSV in chunks."""
    rows = 0
    missing: dict[str, int] = {}
    neg_qty = nonpos_price = cancelled = 0
    codes: set[str] = set()
    customers: set[str] = set()
    countries: dict[str, int] = {}
    lo = hi = None
    for ch in pd.read_csv(RETAIL_CSV, chunksize=100_000, dtype=str, keep_default_na=False):
        rows += len(ch)
        for c in ch.columns:
            missing[c] = missing.get(c, 0) + int((ch[c].str.strip() == "").sum())
        qty = pd.to_numeric(ch["Quantity"], errors="coerce")
        price = pd.to_numeric(ch["Price"], errors="coerce")
        neg_qty += int((qty < 0).sum())
        nonpos_price += int((price <= 0).sum())
        cancelled += int(ch["Invoice"].str.upper().str.startswith("C").sum())
        codes.update(ch["StockCode"].str.strip())
        customers.update(c for c in ch["Customer ID"].str.strip() if c)
        for k, v in ch["Country"].value_counts().items():
            countries[k] = countries.get(k, 0) + int(v)
        d = pd.to_datetime(ch["InvoiceDate"])
        lo = d.min() if lo is None else min(lo, d.min())
        hi = d.max() if hi is None else max(hi, d.max())
    return {
        "rows": rows, "missing": missing, "negative_quantity": neg_qty,
        "nonpositive_price": nonpos_price, "cancelled_invoice_rows": cancelled,
        "unique_stock_codes": len(codes), "unique_customers": len(customers),
        "date_min": str(lo), "date_max": str(hi),
        "top_countries": dict(sorted(countries.items(), key=lambda kv: -kv[1])[:5]),
        "has_inventory_column": False,
    }


def inspect_census(df: pd.DataFrame) -> dict:
    base = df[df["is_adj"] == 0]
    inv = sorted(base.loc[base["dt_code"] == "IM", "cat_code"].unique())
    return {
        "rows": int(len(df)), "updated_on": df.attrs.get("updated_on"),
        "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()),
        "sales_categories": int(base.loc[base["dt_code"] == "SM", "cat_code"].nunique()),
        "inventory_category_codes": inv,
    }


def main() -> None:
    print("Converting Online Retail II ...", flush=True)
    conv = convert_retail_to_csv()
    print("Profiling ...", flush=True)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "conversion": conv,
        "online_retail_ii": inspect_retail(),
        "census_mrts": inspect_census(load_census()),
    }
    path = PROCESSED / "phase1_inspection.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
