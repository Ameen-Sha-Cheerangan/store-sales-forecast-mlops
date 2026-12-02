"""
BRONZE: the seven original Kaggle CSV files, unchanged, plus ingestion metadata.

    python -m pipeline.bronze                       # ingest store-sales-time-series-forecasting/
    python -m pipeline.bronze --raw <folder>

Writes (BACKEND=azure: Blob container `bronze`; BACKEND=local: data/lake/bronze/):
    favorita/<batch_id>/<file>.csv      byte-for-byte copy of each source file
    favorita/<batch_id>/manifest.json   batch id, ingestion time, per file: sha256, bytes, rows, columns
    favorita/latest.json                points at the newest batch

Bronze checks (the batch is refused if any fails): every file is present, and every file
has exactly the expected columns. Values are not touched here; that is silver's job.
"""

import argparse
import sys
from pathlib import Path

from app.config import PROJECT_ROOT
from pipeline import lake

PREFIX = lake.DATASET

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


class BronzeCheckError(ValueError):
    pass


def check_file(name: str, data: bytes) -> dict:
    header = data.split(b"\n", 1)[0].decode("utf-8-sig").strip().split(",")
    if header != EXPECTED_COLUMNS[name]:
        raise BronzeCheckError(f"{name}: expected columns {EXPECTED_COLUMNS[name]}, got {header}")
    rows = data.count(b"\n") - (0 if data.endswith(b"\n") else -1) - 1
    return {"columns": header, "rows": rows, "bytes": len(data), "sha256": lake.sha256(data)}


def ingest(raw_dir: Path) -> dict:
    missing = [n for n in EXPECTED_COLUMNS if not (raw_dir / n).exists()]
    if missing:
        raise BronzeCheckError(f"missing source files in {raw_dir}: {missing}")

    # Check everything before writing anything, so a bad batch leaves no partial copy.
    payloads = {name: (raw_dir / name).read_bytes() for name in EXPECTED_COLUMNS}
    files = {name: check_file(name, data) for name, data in payloads.items()}

    batch_id = lake.now_version()
    ingested_at = lake.now_iso()
    for name, data in payloads.items():
        lake.put("bronze", f"{PREFIX}/{batch_id}/{name}", data,
                 metadata={"sha256": files[name]["sha256"], "rows": files[name]["rows"],
                           "ingested_at": ingested_at, "source": name})
    manifest = {
        "layer": "bronze",
        "batch_id": batch_id,
        "ingested_at": ingested_at,
        "source": "Kaggle: Store Sales - Time Series Forecasting (Corporacion Favorita)",
        "source_folder": raw_dir.name,
        "checks": {"all_files_present": True, "schemas_match": True},
        "files": files,
    }
    lake.put_json("bronze", f"{PREFIX}/{batch_id}/manifest.json", manifest)
    lake.set_latest("bronze", PREFIX, {"version": batch_id, "ingested_at": ingested_at})
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest the raw Kaggle files into the bronze layer.")
    ap.add_argument("--raw", type=Path, default=PROJECT_ROOT / "store-sales-time-series-forecasting")
    args = ap.parse_args()
    try:
        m = ingest(args.raw)
    except BronzeCheckError as e:
        print(f"BRONZE CHECK FAILED: {e}", file=sys.stderr)
        return 1
    print(f"bronze batch {m['batch_id']} -> {lake.where('bronze', f'{PREFIX}/{m['batch_id']}/')}")
    for name, f in m["files"].items():
        print(f"  {name:24} {f['rows']:>10,} rows  {f['bytes'] / 1e6:7.1f} MB  sha256 {f['sha256'][:12]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
