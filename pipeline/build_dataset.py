"""Build the model table locally (raw files -> cleaned tables in memory -> features), no lake needed.

The real pipeline runs through the lake (Blob Storage with BACKEND=azure):
    python -m pipeline.bronze                      raw CSVs  -> Blob + bronze (Cosmos)
    python -m pipeline.silver                      bronze    -> silver (clean tables + model table)
    python train.py --from-silver --upload         silver    -> model -> gold (metrics + predictions) -> registry

This command uses the same silver rules (pipeline/silver.py) and the same feature code
(pipeline/feature_table.py), and writes a local copy for quick work, the CI sample and the tests:

Usage (from the repository root):
    python -m pipeline.build_dataset
    python -m pipeline.build_dataset --data store-sales-time-series-forecasting --out data/features

Outputs (in --out):
    model_table.csv.gz   one row per (date, store_nbr, family), features + target `sales`, `split`
    build_report.json    row counts at every step, split boundaries, silver row counts
"""
import argparse
import json
from pathlib import Path

from pipeline import feature_table, silver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="store-sales-time-series-forecasting")
    ap.add_argument("--out", default="data/features")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    names = ["train.csv", "stores.csv", "transactions.csv", "oil.csv", "holidays_events.csv"]
    raw = silver.read_raw_bytes({n: (data / n).read_bytes() for n in names})
    tables, quarantine, counts = silver.clean(raw)
    df, report = feature_table.build_features(tables)
    report["silver_tables"] = counts

    (out / "model_table.csv.gz").write_bytes(feature_table.to_csv_bytes(df))
    (out / "build_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("columns", "silver_tables")}, indent=2))
    print(f"{len(report['columns'])} columns -> {out / 'model_table.csv.gz'}")


if __name__ == "__main__":
    main()
