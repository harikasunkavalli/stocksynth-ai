"""Phase 2 - clean the raw data and build modelling tables.

Usage (from backend/):  python -m training.preprocess

Derived (not observed) values, stated here and repeated in the app:
* ``category``             scored keyword rules over product descriptions; the source has no category.
                           "Unknown" when no item word matches or two categories tie.
                           Checked against labelled samples: python -m training.check_categories
* ``est_inventory_units``  ESTIMATE. Trailing 4-week mean units x the real Census
                           inventory/sales ratio (months of stock, general merchandise
                           stores, same month) x weeks per month. Online Retail II has no stock data.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

import numpy as np
import pandas as pd

from training.load_raw import PROCESSED, RETAIL_CSV, load_census

WEEKS_PER_MONTH = 365.25 / 12 / 7
INVENTORY_RATIO_CODE = "452"  # Census: General Merchandise Stores

# Scored keyword rules (all matched on whole words). STRONG words name what the product IS
# (3 points); WEAK words describe a motif or material (1 point). The highest score wins.
# Unknown: no strong word matched, or two categories tie for the top score.
CATEGORY_TERMS: dict[str, tuple[str, str]] = {
    "Festive & Seasonal": (
        r"christmas|xmas|advent|easter|halloween|valentines?|santa|reindeer|baubles?|nativity|wreath",
        r"snowflakes?|snowman|stocking|bunny|tree decoration|angel|star"),
    "Lighting & Candles": (
        r"candles?|candle ?holders?|candle ?pots?|candlepot|candle bowl|candlesticks?|t-?lights?|tea ?lights?|lanterns?|lamps?|lampshades?|chandeliers?|"
        r"fairy lights|string lights|night lights?|light garland|incense|oil burners?|led torch|torch|tlight|hldr|candleholder",
        r"glow|lights"),
    "Kitchen & Dining": (
        r"mugs?|cups?|saucers?|plates?|bowls?|teapots?|tea set|tea for one|cutlery|jugs?|egg cups?|aprons?|trays?|"
        r"jars?|recipe box|cake stand|cakestand|cake tins?|cake cases|baking (?:set|mould|cases)|cookie cutters?|jelly moulds?|"
        r"biscuit tins?|bread bins?|butter dish|frying pan|milk pan|straws|sugar dispenser|food covers?|food containers?|"
        r"washing up brush|lunch ?box|lunch bag|tea towels?|napkins?|coasters?|placemats?|tumblers?|beakers?|spoons?|ladle|"
        r"tea cosy|oven gloves?|chopping board|kitchen scales|storage jar|bottle opener|breakfast set|popcorn holder|tea strainer|"
        r"egg ?timer|salt|pepper|doilies|doily|doiley|cake|kitchen",
        r"pantry|tea|coffee|cafe|retrospot"),
    "Bags & Travel": (
        r"bags?|shoppers?|backpacks?|rucksacks?|purses?|wallets?|luggage tags?|passport covers?|suitcases?|tote|"
        r"cosmetics? bags?|wash bag|card holder|card wallet",
        r"travel|jumbo"),
    "Toys & Games": (
        r"toys?|games?|puzzles?|jigsaws?|dolls?|playhouse|crochet (?:bear|dog|rabbit|toy)|dominoes|skittles|teddy|teddy bear|soft toy|ludo|bingo|"
        r"snakes ?& ?ladders|spinning tops|crayons|modelling clay|stencil craft|knitting nancy|balloons?|playing cards|"
        r"magic drawing slate|gliders|paint set|tattoos|windmill|sandcastle|seaside bucket|sticker sheet|stickers|"
        r"building block word|marbles|kaleidoscope|yo-?yo|top trumps|bubbles|colouring|spinning|rocket|skipping rope|"
        r"party bunting|piggy bank|money box|craft",
        r"children'?s?|childs|kids|baby|spaceboy|dinosaurs?|circus|monsters?|dolly|feltcraft|pirate"),
    "Stationery & Gift Wrap": (
        r"cards?|greeting cards?|gift wrap|wrapping paper|wrap|ribbons?|notebooks?|pencils?|pens?|journals?|calendars?|"
        r"envelopes?|tape|chalk|memo|writing set|stationery set|erasers?|rubbers?|calculator|exercise books?|stamp set|"
        r"ruler|shopping list|tissues?|tissue box|sketchbook|diary|letter rack|sharpener|gift tags?|labels|stickers sheet|"
        r"photo album|scrapbook|notelets|postcards?|wall chart|blackboard|black board",
        r"paper|alphabet|vintage ticket"),
    "Jewellery & Accessories": (
        r"necklaces?|bracelets?|earrings?|rings?|brooch|bangles?|jewell?e?ry|jewel stand|jewel box|hair (?:clips?|slides?|band|grip|comb)|"
        r"hair|hairband|hair tie|hairclip|scarf|umbrellas?|gloves?|hats?|keyrings?|key rings?|key fob|charms?|pendant|hand warmer|"
        r"rain poncho|silk fan|fan|clips|lip gloss|compact mirror|sunglasses",
        r"beads?|crystal|diamante|pearl|shell|sequin"),
    "Garden & Outdoor": (
        r"garden (?:tools?|trowel|fork|spade|brush|marker|kneeling pad)|trowel|spade|watering can|plant pots?|planters?|"
        r"herb markers?|bird ?(?:house|feeder|table|bath)|birdhouse|plant labels|seed|seeds|hammock|parasol|"
        r"garden ornament|wind chime|picnic|gardening set|kneeling pad|plant cage|cloche",
        r"garden|bird|outdoor|herb|flower pot"),
    "Home Decor": (
        r"frames?|photo frame|clocks?|cushions?|cushion covers?|signs?|mirrors?|hooks?|boxes|trinket (?:box|pot|tray)|"
        r"baskets?|cabinet|drawers?|vases?|bunting|garland|doormats?|rugs?|quilts?|towels?|storage (?:box|tin)|"
        r"stools?|chairs?|tables?|bench|doorstops?|coat rack|magazine rack|filler pad|door hanger|wall art|"
        r"hanging (?:decoration|heart)|decoration|ornament|plaque|tins?|lightbox|magnets?|hot water bottle|"
        r"flying ducks|bath|knobs?|shelf|organiser|wall tidy|thermometer|feather duster|disco ball|"
        r"chalkboard|door mat|draught excluder|waste bin|laundry (?:box|basket)|hangers|mobile|letters",
        r"heart|metal|wooden|wood|wicker|hanging|rose|flower|vintage|enamel|porcelain|glass|zinc|cream|antique|union jack|box|holders?"),
}
UNKNOWN_CATEGORY = "Unknown"
CATEGORIES = list(CATEGORY_TERMS) + [UNKNOWN_CATEGORY]
_COMPILED = {c: (re.compile(rf"\b(?:{s})\b"), re.compile(rf"\b(?:{w})\b")) for c, (s, w) in CATEGORY_TERMS.items()}

# Census kinds of business used for demand modelling and for mapping news.
CENSUS_CATEGORIES = {
    "441": "Motor Vehicles & Parts", "4423X": "Furniture, Home & Electronics",
    "444": "Building & Garden", "445": "Food & Beverage", "446": "Health & Personal Care",
    "447": "Gasoline", "448": "Clothing & Accessories", "451": "Sporting Goods, Hobby & Books",
    "452": "General Merchandise", "454": "Online & Nonstore", "722": "Food Services",
}


FESTIVE_STRONG = 4  # seasonal items follow seasonal demand whatever the item is


def category_scores(description: str) -> dict[str, int]:
    text = re.sub(r"[^a-z0-9'&\- ]+", " ", (description or "").lower())
    scores = {}
    for name, (strong, weak) in _COMPILED.items():
        w = FESTIVE_STRONG if name == "Festive & Seasonal" else 3
        s = w * len({m.group(0) for m in strong.finditer(text)}) + len({m.group(0) for m in weak.finditer(text)})
        if s:
            scores[name] = s
    return scores


def categorize(description: str) -> str:
    scores = category_scores(description)
    if not scores:
        return UNKNOWN_CATEGORY
    ranked = sorted(scores.values(), reverse=True)
    if ranked[0] < 3 or (len(ranked) > 1 and ranked[0] == ranked[1]):
        return UNKNOWN_CATEGORY  # only motif words, or no clear winner
    return max(scores, key=scores.get)


def read_retail() -> pd.DataFrame:
    df = pd.read_csv(
        RETAIL_CSV,
        dtype={"Invoice": "string", "StockCode": "string", "Description": "string",
               "Customer ID": "string", "Country": "string",
               "Quantity": "int32", "Price": "float32"},
        parse_dates=["InvoiceDate"],
    )
    return df.rename(columns={"Invoice": "invoice", "StockCode": "stock_code",
                              "Description": "description", "Quantity": "quantity",
                              "InvoiceDate": "ts", "Price": "price",
                              "Customer ID": "customer", "Country": "country"})


def clean_retail(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (sales, returns, audit counts)."""
    audit = {"raw_rows": int(len(df))}
    df = df.drop_duplicates()
    audit["after_exact_dedup"] = int(len(df))
    df["stock_code"] = df["stock_code"].str.strip().str.upper()
    # Real products start with five digits; POST, DOT, M, BANK CHARGES etc. do not.
    df = df[df["stock_code"].str.match(r"^\d{5}", na=False)]
    audit["after_product_codes_only"] = int(len(df))
    cancelled = df["invoice"].str.upper().str.startswith("C", na=False)
    returns = df[cancelled & (df["quantity"] < 0)].copy()
    sales = df[~cancelled & (df["quantity"] > 0) & (df["price"] > 0)].copy()
    audit["sales_rows"] = int(len(sales))
    audit["return_rows"] = int(len(returns))
    # The final day stops around midday, so it would look like a false drop in demand.
    last_day = sales["ts"].max().normalize()
    sales = sales[sales["ts"] < last_day]
    returns = returns[returns["ts"] < last_day]
    audit["partial_last_day_removed"] = str(last_day.date())
    audit["sales_rows_final"] = int(len(sales))
    return sales, returns, audit


def assign_categories(sales: pd.DataFrame) -> pd.Series:
    """stock_code -> category, using each product's most common description."""
    counts = (sales.dropna(subset=["description"])
              .groupby(["stock_code", "description"], observed=True).size()
              .reset_index(name="n").sort_values("n", ascending=False))
    best = counts.drop_duplicates("stock_code").set_index("stock_code")["description"]
    return best.map(categorize)


def daily_by_category(sales: pd.DataFrame) -> pd.DataFrame:
    g = (sales.groupby([sales["ts"].dt.normalize().rename("date"), "category"], observed=True)
         .agg(units=("quantity", "sum"), revenue=("revenue", "sum"), orders=("invoice", "nunique"))
         .reset_index())
    days = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
    full = pd.MultiIndex.from_product([days, CATEGORIES], names=["date", "category"])
    # Days without a row are real zero-sales days (the shop rarely trades on Saturdays).
    return g.set_index(["date", "category"]).reindex(full, fill_value=0).reset_index()


def census_table() -> pd.DataFrame:
    raw = load_census()
    raw = raw[(raw["is_adj"] == 0) & raw["cat_code"].isin(CENSUS_CATEGORIES)
              & raw["dt_code"].isin(["SM", "IM", "IR"])]
    wide = (raw.pivot_table(index=["date", "cat_code"], columns="dt_code", values="val")
            .reset_index().rename(columns={"SM": "sales_musd", "IM": "inventory_musd",
                                           "IR": "inventory_sales_ratio"}))
    wide.columns.name = None
    wide.insert(2, "category", wide["cat_code"].map(CENSUS_CATEGORIES))
    return wide.sort_values(["cat_code", "date"]).reset_index(drop=True)


def product_weeks(sales: pd.DataFrame, returns: pd.DataFrame, census: pd.DataFrame) -> pd.DataFrame:
    """One row per product and calendar week with at least one sale."""
    def week(ts: pd.Series) -> pd.Series:
        d = ts.dt.normalize()
        return (d - pd.to_timedelta(d.dt.weekday, unit="D")).rename("week")

    w = (sales.groupby([week(sales["ts"]), "stock_code", "category"], observed=True)
         .agg(units=("quantity", "sum"), revenue=("revenue", "sum"),
              orders=("invoice", "nunique"), customers=("customer", "nunique"))
         .reset_index())
    # Keep complete Monday-Sunday weeks only.
    first, last = sales["ts"].min().normalize(), sales["ts"].max().normalize()
    w = w[(w["week"] >= first) & (w["week"] + pd.Timedelta(days=6) <= last)]
    ret = (returns.assign(returned_units=-returns["quantity"])
           .groupby([week(returns["ts"]), "stock_code"], observed=True)["returned_units"]
           .sum().reset_index())
    w = w.merge(ret, on=["week", "stock_code"], how="left")
    w["returned_units"] = w["returned_units"].fillna(0).astype("int64")
    w["avg_price"] = w["revenue"] / w["units"]

    # Trailing 4-calendar-week mean; weeks with no sale count as zero.
    w = w.sort_values(["stock_code", "week"]).reset_index(drop=True)
    weeks = pd.date_range(w["week"].min(), w["week"].max(), freq="7D")
    pos = pd.Series(np.arange(len(weeks)), index=weeks)
    codes, uniques = pd.factorize(w["stock_code"])
    grid = np.zeros((len(uniques), len(weeks)), dtype=np.float64)
    ix = pos.loc[w["week"]].to_numpy()
    np.add.at(grid, (codes, ix), w["units"].to_numpy(dtype=np.float64))
    cum = np.concatenate([np.zeros((len(uniques), 1)), grid.cumsum(axis=1)], axis=1)
    lo = np.maximum(ix - 3, 0)
    trailing = (cum[codes, ix + 1] - cum[codes, lo]) / (ix + 1 - lo)

    ratio = (census[census["cat_code"] == INVENTORY_RATIO_CODE]
             .set_index("date")["inventory_sales_ratio"].dropna())
    month = w["week"].dt.to_period("M").dt.to_timestamp()
    r = month.map(ratio)
    if r.isna().any():
        raise ValueError("Census inventory/sales ratio is missing for some weeks")
    w["est_inventory_units"] = np.round(trailing * r.to_numpy() * WEEKS_PER_MONTH).astype("int64")
    return w


def main() -> None:
    print("Reading retail CSV ...", flush=True)
    sales, returns, audit = clean_retail(read_retail())
    cat = assign_categories(sales)
    sales["category"] = sales["stock_code"].map(cat).fillna(UNKNOWN_CATEGORY)
    sales["revenue"] = sales["quantity"].astype("float64") * sales["price"].astype("float64")

    daily = daily_by_category(sales)
    census = census_table()
    weeks = product_weeks(sales, returns, census)

    daily.to_csv(PROCESSED / "daily_category_sales.csv", index=False)
    census.to_csv(PROCESSED / "census_monthly.csv", index=False)
    weeks.to_csv(PROCESSED / "product_week.csv.gz", index=False)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "audit": audit,
        "transactions_analyzed": audit["sales_rows_final"],
        "invoices": int(sales["invoice"].nunique()),
        "products": int(sales["stock_code"].nunique()),
        "total_units": int(sales["quantity"].sum()),
        "total_revenue_gbp": round(float(sales["revenue"].sum()), 2),
        "date_min": str(sales["ts"].min().date()), "date_max": str(sales["ts"].max().date()),
        "product_week_rows": int(len(weeks)), "daily_rows": int(len(daily)),
        "census_rows": int(len(census)),
        "census_date_max": str(census["date"].max().date()),
        "sales_rows_by_category": sales["category"].value_counts().to_dict(),
        "categories_are_derived": True, "inventory_is_estimated": True,
        "unknown_category_rows": int((sales["category"] == UNKNOWN_CATEGORY).sum()),
        "inventory_method": "ESTIMATED: trailing 4-week mean units x US Census inventory/sales ratio "
                            "(general merchandise stores, same month) x weeks per month. Online Retail II "
                            "contains no inventory quantities.",
    }
    (PROCESSED / "preprocess_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
