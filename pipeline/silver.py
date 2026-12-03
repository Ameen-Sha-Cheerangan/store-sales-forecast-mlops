"""
SILVER: the cleaned, preprocessed dataset, built from one bronze batch.
  1. cleaning: typed, validated tables; rows that break a rule are quarantined (kept, with the
     reason), never silently dropped; missing values handled (Dec 25 re-inserted, oil gaps filled)
  2. feature engineering: the leakage-safe model table (`features`, pipeline/feature_table.py)
     with lags, rolling means, calendar, oil, holiday and store features and the 70/20/10 split

    python -m pipeline.silver                  # from the latest bronze batch
    python -m pipeline.silver --batch <id>

Reads the bronze layer (Cosmos `favorita_bronze`) and writes one typed document per row to
Cosmos `favorita_silver` (BACKEND=local: data/lake/silver/), as tables:
    sales            date, store_nbr, family, sales, onpromotion, store_closed_day   (pk sales|<store>)
    stores           store_nbr, city, state, store_type, store_cluster
    transactions     date, store_nbr, transactions                                   (pk transactions|<store>)
    oil              every calendar day: dcoilwtico (as published), oil_price (gaps filled), oil_filled
    holidays         date, type, locale, locale_name, description, transferred
    quarantine_<t>   rejected rows, as text, + `reason`                              (pk quarantine|<t>)
    features         the model table: 33 columns incl. target `sales` and `split`    (pk store|<store>)
plus a manifest (source bronze batch, rules, rows in/out/quarantined, partitions) and a `latest` pointer.

Silver is rebuildable: run it again on the same bronze batch and you get the same tables.
test.csv and sample_submission.csv stay in bronze only (no sales, nothing to clean for training).
"""

import argparse
import io
import sys

import numpy as np
import pandas as pd

from pipeline import lake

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
def bronze_frames(batch: str) -> dict[str, pd.DataFrame]:
    """Source tables of one bronze batch, as text with empty cells as missing (what clean() expects)."""
    from pipeline import bronze

    names = ["train.csv", "stores.csv", "transactions.csv", "oil.csv", "holidays_events.csv"]
    return {n: bronze.read(batch, n).replace("", np.nan) for n in names}


def partition_key(table: str, df: pd.DataFrame) -> pd.Series:
    if table in ("sales", "transactions"):
        return table + "|" + df["store_nbr"].astype(str)
    if table.startswith("quarantine_"):
        return pd.Series("quarantine|" + table.removeprefix("quarantine_"), index=df.index)
    return pd.Series(table, index=df.index)


def build(batch: str = "latest", progress: bool = False, with_features: bool = True) -> dict:
    """Read one bronze batch from the bronze layer, clean it, write a new silver version. Returns the manifest."""
    batch = lake.latest("bronze") if batch == "latest" else batch
    bronze_manifest = lake.get_manifest("bronze", batch)
    tables, quarantine, counts = clean(bronze_frames(batch))

    version = lake.now_version()
    stored = {}
    for t, df in tables.items():
        res = lake.write_table("silver", version, t, df, partition_key(t, df), progress=progress)
        stored[t] = {"rows": res["rows"], "partitions": res["partitions"]}
    for t, df in quarantine.items():
        name = f"quarantine_{t}"
        if len(df):
            res = lake.write_table("silver", version, name, df, partition_key(name, df))
        else:
            res = {"rows": 0, "partitions": []}
        stored[name] = {"rows": res["rows"], "partitions": res["partitions"]}
    sales = tables["sales"]
    by_family = {str(k): int(v) for k, v in sales[sales.store_closed_day == 0].family.value_counts().items()}

    # feature engineering on the cleaned tables -> the model table, in the same silver version
    from pipeline import feature_table

    features_info = None
    if with_features:
        features, report = feature_table.build_features(tables, by_family)
        report["train_csv_rows_in_file"] = bronze_manifest["files"]["train.csv"]["rows"]
        features_info = feature_table.store(version, features, report, progress=progress)
    manifest = {
        "layer": "silver",
        "version": version,
        "created_at": lake.now_iso(),
        "source": {"bronze_batch": batch, "bronze_scope": bronze_manifest.get("scope"),
                   "train_csv_rows_in_file": bronze_manifest["files"]["train.csv"]["rows"]},
        "stored_in": lake.where("silver"),
        "rules": RULES,
        "tables": counts,
        "stored": stored,
        # source rows per family (re-inserted closed days excluded), for gold's build report
        "sales_source_rows_by_family": by_family,
        "features": features_info,
    }
    lake.put_manifest("silver", version, manifest)
    lake.set_latest("silver", {"version": version, "bronze_batch": batch, "created_at": manifest["created_at"]})
    return manifest


DTYPES = {
    "sales": {"store_nbr": "int16", "family": "string", "sales": "float32", "onpromotion": "int32",
              "store_closed_day": "int8"},
    "stores": {"store_nbr": "int16", "store_cluster": "int16"},
    "transactions": {"store_nbr": "int16", "transactions": "int32"},
    "oil": {"dcoilwtico": "float64", "oil_price": "float64", "oil_filled": "int8"},
    "holidays": {"transferred": "bool"},
}
SORT = {"sales": ["store_nbr", "family", "date"], "stores": ["store_nbr"], "transactions": ["date", "store_nbr"],
        "oil": ["date"], "holidays": ["date", "type", "locale", "locale_name", "description"]}


def read(version: str = "latest", families: list[str] | None = None, min_date: str | None = None
         ) -> tuple[dict[str, pd.DataFrame], dict]:
    """Load the silver tables of one version from the silver layer, typed and sorted.

    families / min_date filter the sales table at the source (a Cosmos query), so training reads
    only the rows it needs instead of all 3 million.
    """
    version = lake.latest("silver") if version == "latest" else version
    manifest = lake.get_manifest("silver", version)
    tables = {}
    for t in TABLES:
        where_sql, params, local_filter = "", None, None
        filtered = t == "sales" and bool(families or min_date)
        if filtered:
            clauses, params = [], []
            if families:
                clauses.append("ARRAY_CONTAINS(@fams, c.family)")
                params.append({"name": "@fams", "value": list(families)})
            if min_date:
                clauses.append("c.date >= @d")
                params.append({"name": "@d", "value": str(min_date)[:10]})
            where_sql = " AND " + " AND ".join(clauses)

            def local_filter(df, fams=families, d=min_date):
                keep = pd.Series(True, index=df.index)
                if fams:
                    keep &= df.family.isin(fams)
                if d:
                    keep &= df.date.astype(str) >= str(d)[:10]
                return keep
        df = lake.read_table("silver", version, t, manifest["stored"][t]["partitions"], where_sql=where_sql,
                             params=params, local_filter=local_filter)
        if not filtered and len(df) != manifest["stored"][t]["rows"]:
            raise ValueError(f"silver {version}/{t}: expected {manifest['stored'][t]['rows']} rows, read {len(df)}")
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        df = df.astype(DTYPES[t]) if len(df) else df
        tables[t] = df.sort_values(SORT[t]).reset_index(drop=True)
    return tables, manifest


def read_features(version: str = "latest") -> tuple[pd.DataFrame, dict]:
    """The model table of a silver version (checked against its sha256) and the silver manifest."""
    from pipeline import feature_table

    version = lake.latest("silver") if version == "latest" else version
    manifest = lake.get_manifest("silver", version)
    if not manifest.get("features"):
        raise FileNotFoundError(f"silver {version} has no feature table")
    return feature_table.load(version, manifest["features"]), manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the silver layer from a bronze batch.")
    ap.add_argument("--batch", default="latest")
    args = ap.parse_args()
    m = build(args.batch, progress=True)
    print(f"silver {m['version']} (from bronze {m['source']['bronze_batch']}) -> {m['stored_in']}")
    for t, c in m["tables"].items():
        extra = f"  +{c['rows_reinserted_closed_days']:,} closed-day rows" if "rows_reinserted_closed_days" in c else ""
        print(f"  {t:13} {c['rows_in']:>10,} in  {c['rows_out']:>10,} out  {c['quarantined']:>5,} quarantined{extra}")
    f = m["features"]
    if f:
        print(f"  {'features':13} {f['rows']:>10,} rows x {len(f['columns'])} columns  sha256 {f['sha256'][:12]}...")
    return 0


if __name__ == "__main__":
    from pipeline.telemetry import run_step

    sys.exit(run_step("silver", main))     # pushes the outcome to the Pushgateway if configured
