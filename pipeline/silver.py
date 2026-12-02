"""
SILVER: typed, validated tables built from one bronze batch. Rows that break a rule are
quarantined (kept, with the reason), never silently dropped.

    python -m pipeline.silver                  # from the latest bronze batch
    python -m pipeline.silver --batch <id>

Writes (BACKEND=azure: Blob container `silver`; BACKEND=local: data/lake/silver/):
    favorita/<version>/sales.csv.gz          date, store_nbr, family, sales, onpromotion, store_closed_day
    favorita/<version>/stores.csv.gz         store_nbr, city, state, store_type, store_cluster
    favorita/<version>/transactions.csv.gz   date, store_nbr, transactions
    favorita/<version>/oil.csv.gz            every calendar day: dcoilwtico (as published), oil_price (gaps filled)
    favorita/<version>/holidays.csv.gz       date, type, locale, locale_name, description, transferred
    favorita/<version>/quarantine/<table>.csv.gz   rejected rows + `reason`
    favorita/<version>/manifest.json         source bronze batch + checksums, rules, row counts in/out/quarantined
    favorita/latest.json

Silver is rebuildable: run it again on the same bronze batch and you get the same tables.
test.csv and sample_submission.csv stay in bronze only (no sales, nothing to clean for training).
"""

import argparse
import io
import sys

import numpy as np
import pandas as pd

from pipeline import lake

PREFIX = lake.DATASET
TABLES = ("sales", "stores", "transactions", "oil", "holidays")
HOLIDAY_TYPES = {"Holiday", "Transfer", "Additional", "Bridge", "Event", "Work Day"}
LOCALES = {"National", "Regional", "Local"}

RULES = {
    "stores": ["store_nbr is a unique integer", "city, state, type present", "cluster is an integer"],
    "sales": ["date is a valid YYYY-MM-DD", "store_nbr exists in stores", "family present",
              "sales is a number >= 0", "onpromotion is an integer >= 0", "one row per date+store+family",
              "missing dates (Dec 25, stores closed) re-inserted with sales 0 and store_closed_day 1"],
    "transactions": ["date valid", "store_nbr exists in stores", "transactions is an integer >= 0"],
    "oil": ["date valid", "price is a number when present", "every calendar day present, gaps filled forward"],
    "holidays": ["date valid", f"type in {sorted(HOLIDAY_TYPES)}", f"locale in {sorted(LOCALES)}",
                 "transferred is True/False"],
}


def _date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _split(df: pd.DataFrame, reasons: list[tuple[str, pd.Series]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply (reason, bad_mask) rules in order; return (good rows, quarantined rows with `reason`)."""
    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    for text, bad in reasons:
        reason = reason.mask(reason.isna() & bad.fillna(True), text)
    bad = reason.notna()
    return df[~bad].copy(), df[bad].assign(reason=reason[bad])


# ---------------------------------------------------------------- per-table rules
def clean_stores(raw: pd.DataFrame):
    nbr, cluster = _num(raw.store_nbr), _num(raw.cluster)
    good, bad = _split(raw, [
        ("store_nbr not an integer", nbr.isna() | (nbr % 1 != 0)),
        ("duplicate store_nbr", nbr.duplicated(keep="first")),
        ("missing city/state/type", raw[["city", "state", "type"]].isna().any(axis=1)),
        ("cluster not an integer", cluster.isna() | (cluster % 1 != 0)),
    ])
    out = pd.DataFrame({"store_nbr": _num(good.store_nbr).astype("int16"), "city": good.city,
                        "state": good.state, "store_type": good.type,
                        "store_cluster": _num(good.cluster).astype("int16")})
    return out.sort_values("store_nbr").reset_index(drop=True), bad


def clean_sales(raw: pd.DataFrame, store_ids: set):
    date, nbr = _date(raw.date), _num(raw.store_nbr)
    sales, promo = _num(raw.sales), _num(raw.onpromotion)
    good, bad = _split(raw, [
        ("invalid date", date.isna()),
        ("unknown store_nbr", ~nbr.isin(store_ids)),
        ("missing family", raw.family.isna() | (raw.family.str.strip() == "")),
        ("sales not a number >= 0", sales.isna() | (sales < 0)),
        ("onpromotion not an integer >= 0", promo.isna() | (promo < 0) | (promo % 1 != 0)),
        ("duplicate date+store+family", pd.concat([date, nbr, raw.family], axis=1).duplicated(keep="first")),
    ])
    df = pd.DataFrame({"date": _date(good.date), "store_nbr": _num(good.store_nbr).astype("int16"),
                       "family": good.family.astype("string"),
                       "sales": _num(good.sales).astype("float32"),
                       "onpromotion": _num(good.onpromotion).astype("int32")})
    # Re-insert the missing calendar days (Dec 25 every year, stores closed): sales 0, no promotion.
    idx = pd.MultiIndex.from_product([pd.date_range(df.date.min(), df.date.max()),
                                      np.sort(df.store_nbr.unique()), np.sort(df.family.unique())],
                                     names=["date", "store_nbr", "family"])
    df = df.set_index(["date", "store_nbr", "family"]).reindex(idx).reset_index()
    df["store_closed_day"] = df.sales.isna().astype("int8")
    df["sales"] = df.sales.fillna(0).astype("float32")
    df["onpromotion"] = df.onpromotion.fillna(0).astype("int32")
    return df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True), bad


def clean_transactions(raw: pd.DataFrame, store_ids: set):
    date, nbr, tx = _date(raw.date), _num(raw.store_nbr), _num(raw.transactions)
    good, bad = _split(raw, [
        ("invalid date", date.isna()),
        ("unknown store_nbr", ~nbr.isin(store_ids)),
        ("transactions not an integer >= 0", tx.isna() | (tx < 0) | (tx % 1 != 0)),
    ])
    out = pd.DataFrame({"date": _date(good.date), "store_nbr": _num(good.store_nbr).astype("int16"),
                        "transactions": _num(good.transactions).astype("int32")})
    return out.sort_values(["date", "store_nbr"]).reset_index(drop=True), bad


def clean_oil(raw: pd.DataFrame):
    date, price = _date(raw.date), _num(raw.dcoilwtico)
    good, bad = _split(raw, [
        ("invalid date", date.isna()),
        ("price present but not a number", raw.dcoilwtico.notna() & price.isna()),
    ])
    published = pd.Series(_num(good.dcoilwtico).to_numpy(), index=_date(good.date)).sort_index()
    days = pd.date_range(published.index.min(), published.index.max())
    published = published.reindex(days)
    filled = published.ffill().bfill()   # weekends/holidays: last known price
    out = pd.DataFrame({"date": days, "dcoilwtico": published.to_numpy(), "oil_price": filled.to_numpy(),
                        "oil_filled": published.isna().astype("int8").to_numpy()})
    return out, bad


def clean_holidays(raw: pd.DataFrame):
    date = _date(raw.date)
    good, bad = _split(raw, [
        ("invalid date", date.isna()),
        ("unknown type", ~raw.type.isin(HOLIDAY_TYPES)),
        ("unknown locale", ~raw.locale.isin(LOCALES)),
        ("transferred not True/False", ~raw.transferred.isin(["True", "False"])),
    ])
    out = pd.DataFrame({"date": _date(good.date), "type": good.type, "locale": good.locale,
                        "locale_name": good.locale_name, "description": good.description,
                        "transferred": good.transferred.eq("True")})
    return out.reset_index(drop=True), bad


def clean(raw: dict[str, pd.DataFrame]) -> tuple[dict, dict, dict]:
    """raw: {"train.csv": df_of_strings, ...} -> (tables, quarantine, counts)."""
    stores, q_stores = clean_stores(raw["stores.csv"])
    ids = set(stores.store_nbr.astype(int))
    sales, q_sales = clean_sales(raw["train.csv"], ids)
    tx, q_tx = clean_transactions(raw["transactions.csv"], ids)
    oil, q_oil = clean_oil(raw["oil.csv"])
    hol, q_hol = clean_holidays(raw["holidays_events.csv"])
    tables = {"sales": sales, "stores": stores, "transactions": tx, "oil": oil, "holidays": hol}
    quarantine = {"sales": q_sales, "stores": q_stores, "transactions": q_tx, "oil": q_oil, "holidays": q_hol}
    source = {"sales": "train.csv", "stores": "stores.csv", "transactions": "transactions.csv",
              "oil": "oil.csv", "holidays": "holidays_events.csv"}
    counts = {t: {"source_file": source[t], "rows_in": len(raw[source[t]]), "rows_out": len(tables[t]),
                  "quarantined": len(quarantine[t])} for t in TABLES}
    counts["sales"]["rows_reinserted_closed_days"] = int(sales.store_closed_day.sum())
    return tables, quarantine, counts


def read_raw_bytes(payloads: dict[str, bytes]) -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, na_values=[""])
            for name, data in payloads.items()}


# ---------------------------------------------------------------- read / write the layer
def build(batch: str = "latest") -> dict:
    """Read one bronze batch, clean it, write a new silver version. Returns the manifest."""
    from pipeline.bronze import PREFIX as BRONZE_PREFIX

    batch = lake.latest("bronze", BRONZE_PREFIX) if batch == "latest" else batch
    bronze_manifest = lake.get_json("bronze", f"{BRONZE_PREFIX}/{batch}/manifest.json")
    names = ["train.csv", "stores.csv", "transactions.csv", "oil.csv", "holidays_events.csv"]
    payloads = {}
    for n in names:
        data = lake.get("bronze", f"{BRONZE_PREFIX}/{batch}/{n}")
        if lake.sha256(data) != bronze_manifest["files"][n]["sha256"]:
            raise ValueError(f"bronze {batch}/{n} does not match its manifest checksum")
        payloads[n] = data
    tables, quarantine, counts = clean(read_raw_bytes(payloads))

    version = lake.now_version()
    files = {}
    for t, df in tables.items():
        loc, digest, rows = lake.put_csv("silver", f"{PREFIX}/{version}/{t}.csv.gz", df, date_format="%Y-%m-%d")
        files[t] = {"rows": rows, "sha256": digest}
    for t, df in quarantine.items():
        lake.put_csv("silver", f"{PREFIX}/{version}/quarantine/{t}.csv.gz", df)
    manifest = {
        "layer": "silver",
        "version": version,
        "created_at": lake.now_iso(),
        "source": {"bronze_batch": batch,
                   "files": {n: bronze_manifest["files"][n]["sha256"] for n in names}},
        "rules": RULES,
        "tables": counts,
        "files": files,
    }
    lake.put_json("silver", f"{PREFIX}/{version}/manifest.json", manifest)
    lake.set_latest("silver", PREFIX, {"version": version, "bronze_batch": batch, "created_at": manifest["created_at"]})
    return manifest


DTYPES = {
    "sales": {"store_nbr": "int16", "family": "string", "sales": "float32", "onpromotion": "int32",
              "store_closed_day": "int8"},
    "stores": {"store_nbr": "int16", "store_cluster": "int16"},
    "transactions": {"store_nbr": "int16", "transactions": "int32"},
    "oil": {"oil_filled": "int8"},
    "holidays": {},
}


def read(version: str = "latest") -> tuple[dict[str, pd.DataFrame], dict]:
    """Load every silver table of one version, typed. Returns (tables, manifest)."""
    version = lake.latest("silver", PREFIX) if version == "latest" else version
    manifest = lake.get_json("silver", f"{PREFIX}/{version}/manifest.json")
    tables = {}
    for t in TABLES:
        data = lake.get("silver", f"{PREFIX}/{version}/{t}.csv.gz")
        if lake.sha256(data) != manifest["files"][t]["sha256"]:
            raise ValueError(f"silver {version}/{t} does not match its manifest checksum")
        dates = ["date"] if t != "stores" else []
        tables[t] = pd.read_csv(io.BytesIO(data), compression="gzip", dtype=DTYPES[t], parse_dates=dates)
    return tables, manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the silver layer from a bronze batch.")
    ap.add_argument("--batch", default="latest")
    args = ap.parse_args()
    m = build(args.batch)
    print(f"silver {m['version']} (from bronze {m['source']['bronze_batch']}) -> "
          f"{lake.where('silver', f'{PREFIX}/{m['version']}/')}")
    for t, c in m["tables"].items():
        extra = f"  +{c['rows_reinserted_closed_days']:,} closed-day rows" if "rows_reinserted_closed_days" in c else ""
        print(f"  {t:13} {c['rows_in']:>10,} in  {c['rows_out']:>10,} out  {c['quarantined']:>5,} quarantined{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
