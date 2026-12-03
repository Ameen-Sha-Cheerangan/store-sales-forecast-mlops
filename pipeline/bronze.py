"""
BRONZE: the seven original Kaggle CSV files, landed in Blob Storage, then loaded into Cosmos DB
one document per row with the values unchanged, plus ingestion metadata.

    python -m pipeline.bronze                       # ingest store-sales-time-series-forecasting/
    python -m pipeline.bronze --raw <folder>
    python -m pipeline.bronze --all-rows            # load every raw row, not just the project scope

Steps
  1. Bronze checks (the batch is refused if any fails): every file present, exactly the expected columns.
  2. Land the complete files, byte for byte, in the one Blob container:  store-sales/raw/<batch>/<file>.csv
  3. Load the rows in the project's scope into Cosmos `favorita_bronze` as text, exactly as in the
     file, plus source_file, row_number, batch_id and ingested_at. Partition key: <file>|<store_nbr>.
     Scope (the ~3 lakh row dataset, never the full 3M): the 10 model families, from HISTORY_START
     (TRAIN_START minus the lag history the features need). stores, oil and holidays load in full.
  4. Write the batch manifest (sha256, bytes, rows in file, rows in scope = rows loaded, partitions).

Values are not changed here; typing and rules are silver's job.
"""

import argparse
import io
import sys
from pathlib import Path

import pandas as pd

from app.config import PROJECT_ROOT
from pipeline import lake
from pipeline.feature_table import HISTORY_DAYS
from pipeline.scope import MODEL_FAMILIES, TRAIN_START

# First date loaded into the layers: training start minus the lag history (35 + 28 + 7 days).
HISTORY_START = (pd.Timestamp(TRAIN_START) - pd.Timedelta(days=HISTORY_DAYS)).date().isoformat()

# The seven source files and the header each must have.
EXPECTED_COLUMNS = {
    "train.csv": ["id", "date", "store_nbr", "family", "sales", "onpromotion"],
    "test.csv": ["id", "date", "store_nbr", "family", "onpromotion"],
    "stores.csv": ["store_nbr", "city", "state", "type", "cluster"],
    "oil.csv": ["date", "dcoilwtico"],
    "holidays_events.csv": ["date", "type", "locale", "locale_name", "description", "transferred"],
    "transactions.csv": ["date", "store_nbr", "transactions"],
    "sample_submission.csv": ["id", "sales"],
}
INGEST_META = ["source_file", "row_number", "batch_id", "ingested_at"]


class BronzeCheckError(ValueError):
    pass


def check_file(name: str, data: bytes) -> dict:
    header = data.split(b"\n", 1)[0].decode("utf-8-sig").strip().split(",")
    if header != EXPECTED_COLUMNS[name]:
        raise BronzeCheckError(f"{name}: expected columns {EXPECTED_COLUMNS[name]}, got {header}")
    rows = data.count(b"\n") - (0 if data.endswith(b"\n") else -1) - 1
    return {"columns": header, "rows": rows, "bytes": len(data), "sha256": lake.sha256(data)}


def partition_key(name: str, df: pd.DataFrame) -> pd.Series:
    if "store_nbr" in df.columns:
        return name + "|" + df["store_nbr"].astype(str)
    return pd.Series(name, index=df.index)


def in_scope(name: str, df: pd.DataFrame, test_ids: set | None = None) -> pd.Series:
    """Which raw rows of a file belong to the project's dataset (values are still raw text here)."""
    keep = pd.Series(True, index=df.index)
    if "family" in df.columns:
        keep &= df["family"].isin(MODEL_FAMILIES)
    if name in ("train.csv", "transactions.csv"):
        keep &= df["date"] >= HISTORY_START          # ISO dates compare correctly as text
    if name == "sample_submission.csv" and test_ids is not None:
        keep &= df["id"].isin(test_ids)
    return keep


def ingest(raw_dir: Path, progress: bool = False, scoped: bool = True) -> dict:
    """Ingest the seven files from a local folder."""
    missing = [n for n in EXPECTED_COLUMNS if not (raw_dir / n).exists()]
    if missing:
        raise BronzeCheckError(f"missing source files in {raw_dir}: {missing}")
    payloads = {name: (raw_dir / name).read_bytes() for name in EXPECTED_COLUMNS}
    return ingest_files(payloads, source=raw_dir.name, progress=progress, scoped=scoped)


def ingest_files(payloads: dict[str, bytes], source: str = "upload", progress: bool = False,
                 scoped: bool = True) -> dict:
    """Ingest the seven files given as bytes (e.g. uploaded through the API): land in Blob, load bronze."""
    missing = [n for n in EXPECTED_COLUMNS if n not in payloads]
    if missing:
        raise BronzeCheckError(f"missing source files: {missing}")
    extra = sorted(set(payloads) - set(EXPECTED_COLUMNS))
    if extra:
        raise BronzeCheckError(f"unexpected files: {extra}; expected exactly {list(EXPECTED_COLUMNS)}")

    # Check everything before writing anything, so a bad batch leaves nothing behind.
    files = {name: check_file(name, data) for name, data in payloads.items()}

    batch_id = lake.now_version()
    ingested_at = lake.now_iso()
    for name, data in payloads.items():                          # 2. land the files in Blob
        lake.put_raw(batch_id, name, data, metadata={"sha256": files[name]["sha256"], "rows": files[name]["rows"],
                                                      "ingested_at": ingested_at})
    test_ids = None
    for name in EXPECTED_COLUMNS:                                # 3. one Cosmos document per row in scope
        data = lake.get_raw(batch_id, name)                      # read back what landed, not the local copy
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
        df["row_number"] = range(1, len(df) + 1)                 # position in the original file
        if scoped:
            df = df[in_scope(name, df, test_ids)].reset_index(drop=True)
            if name == "test.csv":
                test_ids = set(df["id"])
        df["source_file"] = name
        df["batch_id"] = batch_id
        df["ingested_at"] = ingested_at
        result = lake.write_table("bronze", batch_id, name, df, partition_key(name, df), progress=progress)
        files[name].update({"rows_in_scope": len(df), "rows_loaded": result["rows"],
                            "partitions": result["partitions"]})
        if result["rows"] != len(df):
            raise BronzeCheckError(f"{name}: {len(df)} rows in scope but {result['rows']} loaded")

    manifest = {
        "layer": "bronze",
        "version": batch_id,
        "batch_id": batch_id,
        "ingested_at": ingested_at,
        "source": "Kaggle: Store Sales - Time Series Forecasting (Corporacion Favorita)",
        "received_from": source,
        "landing": lake.raw_where(batch_id),
        "stored_in": lake.where("bronze"),
        "scope": ({"families": list(MODEL_FAMILIES), "from_date": HISTORY_START,
                   "full_tables": ["stores.csv", "oil.csv", "holidays_events.csv"]} if scoped else "all rows"),
        "checks": {"all_files_present": True, "schemas_match": True, "all_rows_in_scope_loaded": True},
        "files": files,
    }
    lake.put_manifest("bronze", batch_id, manifest)              # 4. manifest last = batch complete
    lake.set_latest("bronze", {"version": batch_id, "ingested_at": ingested_at})
    return manifest


def read(batch: str, name: str) -> pd.DataFrame:
    """One source file of a bronze batch as text (empty cells are empty strings), ingestion columns dropped."""
    manifest = lake.get_manifest("bronze", batch)
    info = manifest["files"][name]
    df = lake.read_table("bronze", batch, name, info["partitions"], str_columns=True)
    if len(df) != info["rows_loaded"]:
        raise ValueError(f"bronze {batch}/{name}: expected {info['rows_loaded']} rows, read {len(df)}")
    df = df.sort_values("row_number", key=lambda s: s.astype(int)).reset_index(drop=True)
    return df[EXPECTED_COLUMNS[name]]


def main() -> int:
    ap = argparse.ArgumentParser(description="Land the raw Kaggle files in Blob and load them into the bronze layer.")
    ap.add_argument("--raw", type=Path, default=PROJECT_ROOT / "store-sales-time-series-forecasting")
    ap.add_argument("--all-rows", action="store_true",
                    help="load every raw row into bronze (3M+ documents; hours on the local emulator)")
    args = ap.parse_args()
    try:
        m = ingest(args.raw, progress=True, scoped=not args.all_rows)
    except BronzeCheckError as e:
        print(f"BRONZE CHECK FAILED: {e}", file=sys.stderr)
        return 1
    print(f"bronze batch {m['batch_id']}: files in {m['landing']}, rows in {m['stored_in']}")
    for name, f in m["files"].items():
        print(f"  {name:24} {f['rows']:>10,} rows in file  {f['rows_loaded']:>8,} in scope -> Cosmos  "
              f"{f['bytes'] / 1e6:6.1f} MB  sha256 {f['sha256'][:12]}...")
    return 0


if __name__ == "__main__":
    from pipeline.telemetry import run_step

    sys.exit(run_step("ingest", main))     # pushes the outcome to the Pushgateway if configured
