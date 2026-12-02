"""
GOLD: leakage-safe demand features, built from the silver tables.

build_features(silver_tables) -> (model table, report) is the only feature code in the project:
train.py --from-silver calls it on silver read from the lake, and `python -m pipeline.build_dataset`
calls it on silver built in memory from the local raw files. Both give the same table.

What it does:
  - keeps the 10 in-scope families (pipeline/scope.py) and enough history for the lags
  - sales history features, all at least HORIZON (16) days old
  - calendar, oil (lagged 16 days), holiday flags per store, store attributes
  - drops rows before a store opened and series that never sold; enforces the row budget
  - time-ordered 70/20/10 split on unique dates -> `split` = train / validation / test

write(df, report, lineage) stores it in the gold layer (Cosmos `favorita_gold`, table `features`,
one document per row, partition key store|<store_nbr>; BACKEND=local: data/lake/gold/), with a
manifest holding the build report, the lineage and a sha256 of the table. read(version) loads it
back in a fixed order and checks that sha256, so training is reproducible from the gold version.
"""

import numpy as np
import pandas as pd

from pipeline import lake
from pipeline.scope import (HORIZON, MODEL_FAMILIES, ROW_BUDGET, SPLITS, TEST_FRACTION, TRAIN_FRACTION,
                            TRAIN_START, VALIDATION_FRACTION)

LAGS = (HORIZON, HORIZON + 5, HORIZON + 12, HORIZON + 19)   # 16, 21, 28, 35 days
ROLL_WINDOWS = (7, 28)
HISTORY_DAYS = max(LAGS) + max(ROLL_WINDOWS) + 7             # history needed before TRAIN_START


# ----------------------------------------------------------------- context features
def oil_features(oil: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily oil price (silver has every calendar day, gaps filled), lagged so it is known at forecast time."""
    price = oil.set_index("date").oil_price
    out = pd.DataFrame({
        "oil_lag16": price.shift(HORIZON),
        "oil_ma28_lag16": price.rolling(28).mean().shift(HORIZON),
    })
    out["oil_change_28d"] = out.oil_lag16 / out.oil_lag16.shift(28) - 1
    return out.reindex(dates).rename_axis("date").reset_index()


def holiday_features(h: pd.DataFrame, stores: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Per (date, store) holiday flags. Holidays are published in advance, so no lag needed.

    - transferred=True rows are NOT days off (the matching 'Transfer' row is) -> dropped.
    - 'Work Day' is a weekend made into a working day -> its own flag, not a holiday.
    - National -> every store, Regional -> stores in that state, Local -> stores in that city.
    """
    h = h[~h.transferred].copy()
    h["kind"] = np.select(
        [h.type.isin(["Holiday", "Transfer", "Additional", "Bridge"]), h.type.eq("Event"),
         h.type.eq("Work Day")],
        ["holiday", "event", "workday"], "other")

    grid = (pd.MultiIndex.from_product([dates, stores.store_nbr], names=["date", "store_nbr"])
              .to_frame(index=False).merge(stores[["store_nbr", "city", "state"]]))
    flags = []
    nat = h[h.locale == "National"]
    for kind in ("holiday", "event", "workday"):
        d = set(nat.loc[nat.kind == kind, "date"])
        flags.append(grid.date.isin(d).rename(f"is_national_{kind}"))
    reg = h[(h.locale == "Regional") & (h.kind == "holiday")][["date", "locale_name"]].drop_duplicates()
    loc = h[(h.locale == "Local") & (h.kind == "holiday")][["date", "locale_name"]].drop_duplicates()
    reg_keys = set(zip(reg.date, reg.locale_name))
    loc_keys = set(zip(loc.date, loc.locale_name))
    flags.append(pd.Series([k in reg_keys for k in zip(grid.date, grid.state)], name="is_regional_holiday"))
    flags.append(pd.Series([k in loc_keys for k in zip(grid.date, grid.city)], name="is_local_holiday"))
    out = pd.concat([grid[["date", "store_nbr"]]] + [f.astype("int8") for f in flags], axis=1)
    out["is_any_holiday"] = out[["is_national_holiday", "is_regional_holiday",
                                 "is_local_holiday"]].max(axis=1)
    return out


# ----------------------------------------------------------------- sales + calendar features
def add_sales_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["store_nbr", "family"], sort=False).sales
    for lag in LAGS:
        df[f"sales_lag{lag}"] = g.shift(lag)
    shifted = g.shift(HORIZON)
    gs = shifted.groupby([df.store_nbr, df.family], sort=False)
    for w in ROLL_WINDOWS:
        df[f"sales_roll{w}_lag{HORIZON}"] = gs.transform(lambda s: s.rolling(w, min_periods=1).mean())
    # Same weekday, averaged over the 4 most recent known weeks (lags 21, 28, 35, 42 for horizon 16).
    same_dow = [g.shift(HORIZON + ((7 - HORIZON % 7) % 7) + 7 * k) for k in range(4)]
    df["sales_same_dow_mean4"] = pd.concat(same_dow, axis=1).mean(axis=1)
    return df


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    d = df.date.dt
    df["day_of_week"] = d.day_of_week.astype("int8")
    df["day_of_month"] = d.day.astype("int8")
    df["month"] = d.month.astype("int8")
    df["is_weekend"] = (df.day_of_week >= 5).astype("int8")
    # Public-sector wages are paid on the 15th and the last day of the month.
    df["is_payday"] = ((d.day == 15) | d.is_month_end).astype("int8")
    df["days_to_payday"] = np.where(d.day <= 15, 15 - d.day, d.days_in_month - d.day).astype("int8")
    return df


def add_split(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Time-ordered 70/20/10 split on unique dates (slide 11): train < validation < test."""
    udates = np.sort(df.date.unique())
    cut_valid = pd.Timestamp(udates[round(len(udates) * TRAIN_FRACTION)])
    cut_test = pd.Timestamp(udates[round(len(udates) * (TRAIN_FRACTION + VALIDATION_FRACTION))])
    df["split"] = np.select([df.date < cut_valid, df.date < cut_test], ["train", "validation"], "test")
    parts = {name: df[df.split == name] for name in SPLITS}
    assert parts["train"].date.max() < parts["validation"].date.min()
    assert parts["validation"].date.max() < parts["test"].date.min()
    report["split_fractions"] = {"train": TRAIN_FRACTION, "validation": VALIDATION_FRACTION, "test": TEST_FRACTION}
    for name, part in parts.items():
        report.update({
            f"{name}_rows": len(part),
            f"{name}_dates": int(part.date.nunique()),
            f"{name}_start": str(part.date.min().date()),
            f"{name}_end": str(part.date.max().date()),
        })
    return df


# ----------------------------------------------------------------- silver -> gold
def build_features(silver: dict[str, pd.DataFrame], source_rows_by_family: dict | None = None
                   ) -> tuple[pd.DataFrame, dict]:
    """silver: {"sales", "stores", "oil", "holidays", ...} typed tables -> (model table, report).

    source_rows_by_family (from the silver manifest) fills the report when `sales` was read
    already filtered to the model's families and dates.
    """
    report = {"model_families": list(MODEL_FAMILIES), "row_budget": ROW_BUDGET}
    sales = silver["sales"]
    if source_rows_by_family:
        report["rows_raw"] = int(sum(source_rows_by_family.values()))
        report["rows_in_scope_families"] = int(sum(source_rows_by_family.get(f, 0) for f in MODEL_FAMILIES))
    else:
        report["rows_raw"] = int((sales.store_closed_day == 0).sum())   # rows as published in train.csv

    # Keep only in-scope families before anything else, so no feature is built from the others.
    df = sales[sales.family.isin(MODEL_FAMILIES)]
    if not source_rows_by_family:
        report["rows_in_scope_families"] = int((df.store_closed_day == 0).sum())
    # Keep enough history before TRAIN_START for the lag features.
    df = df[df.date >= pd.Timestamp(TRAIN_START) - pd.Timedelta(days=HISTORY_DAYS)]
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    stores = silver["stores"]
    df = add_sales_features(df)
    df = add_calendar(df)
    dates = pd.DatetimeIndex(sorted(df.date.unique()))
    df = df.merge(oil_features(silver["oil"], dates), on="date", how="left")
    df = df.merge(holiday_features(silver["holidays"], stores, dates), on=["date", "store_nbr"], how="left")
    df = df.merge(stores[["store_nbr", "city", "state", "store_type", "store_cluster"]],
                  on="store_nbr", how="left")

    # Only now cut to the training window (history above was for lags only).
    df = df[df.date >= TRAIN_START]
    report["rows_in_window"] = len(df)

    # Drop rows with no signal: store not open yet, and series that never sold in the window.
    first_sale = df[df.sales > 0].groupby("store_nbr").date.min()
    pre_open = df.date < df.store_nbr.map(first_sale)
    dead = df.groupby(["store_nbr", "family"]).sales.transform("sum") == 0
    report["rows_dropped_pre_open"] = int(pre_open.sum())
    report["rows_dropped_dead_series"] = int((dead & ~pre_open).sum())
    report["dead_series"] = int(df[dead].groupby(["store_nbr", "family"]).ngroups)
    df = df[~pre_open & ~dead].copy()
    # Rows of a store's first weeks still lack full lag history: fill lags with 0 (truly no sales).
    lag_cols = [c for c in df.columns if c.startswith("sales_")]
    df[lag_cols] = df[lag_cols].fillna(0)

    # Enforce the row budget by dropping the oldest whole dates (keeps the latest behaviour).
    if len(df) > ROW_BUDGET:
        per_date = df.groupby("date").size().sort_index(ascending=False).cumsum()
        start = per_date[per_date <= ROW_BUDGET].index.min()
        report["rows_trimmed_for_budget"] = int((df.date < start).sum())
        df = df[df.date >= start].copy()
    assert len(df) <= ROW_BUDGET

    df = add_split(df, report)
    report.update({
        "rows_final": len(df),
        "families": int(df.family.nunique()),
        "stores": int(df.store_nbr.nunique()),
        "null_cells": int(df.drop(columns=["sales"]).isna().sum().sum()),
        "columns": list(df.columns),
    })
    return df.reset_index(drop=True), report


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    import io

    out = df.copy()
    out["date"] = out.date.dt.strftime("%Y-%m-%d")
    buf = io.BytesIO()
    out.to_csv(buf, index=False, float_format="%.4f", compression={"method": "gzip", "mtime": 0})
    return buf.getvalue()


ORDER = ["store_nbr", "family", "date"]


def canonical(df: pd.DataFrame) -> pd.DataFrame:
    """The stored form: 4-decimal floats (same as the CSV copy), fixed column and row order."""
    out = df.copy()
    floats = out.select_dtypes("float").columns
    # float32 -> float64 first, so 1234.567 is stored as 1234.567 (exactly what "%.4f" + parsing gives)
    out[floats] = out[floats].astype("float64").round(4)
    return out.sort_values(ORDER, kind="stable").reset_index(drop=True)


def table_sha256(df: pd.DataFrame) -> str:
    """Checksum of the table content, independent of where it is stored."""
    out = df.copy()
    out["date"] = pd.to_datetime(out.date).dt.strftime("%Y-%m-%d")
    data = out.to_csv(index=False, float_format="%.4f").encode()
    return lake.sha256(data)


def write(df: pd.DataFrame, report: dict, lineage: dict, progress: bool = False) -> dict:
    """Store the feature table in the gold layer as a new version. Returns {version, location, sha256, rows}."""
    version = lake.now_version()
    table = canonical(df)
    digest = table_sha256(table)
    res = lake.write_table("gold", version, "features", table, "store|" + table.store_nbr.astype(str),
                           progress=progress)
    manifest = {"layer": "gold", "version": version, "created_at": lake.now_iso(),
                "table": "features", "rows": res["rows"], "partitions": res["partitions"],
                "sha256": digest, "columns": list(table.columns), "lineage": lineage,
                "build_report": {k: v for k, v in report.items() if k != "columns"}}
    lake.put_manifest("gold", version, manifest)
    lake.set_latest("gold", {"version": version, "rows": res["rows"], "sha256": digest, **lineage})
    return {"version": version, "location": lake.where("gold", version, "features"), "sha256": digest,
            "rows": res["rows"]}


def read(version: str = "latest") -> tuple[pd.DataFrame, dict]:
    """Load one gold feature table, in its stored order, and verify its checksum."""
    version = lake.latest("gold") if version == "latest" else version
    manifest = lake.get_manifest("gold", version)
    df = lake.read_table("gold", version, "features", manifest["partitions"])
    df = df[manifest["columns"]]
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(ORDER, kind="stable").reset_index(drop=True)
    if len(df) != manifest["rows"] or table_sha256(df) != manifest["sha256"]:
        raise ValueError(f"gold {version}: content does not match its manifest (rows or sha256)")
    return df, manifest
