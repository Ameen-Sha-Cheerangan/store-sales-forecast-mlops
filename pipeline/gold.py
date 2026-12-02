"""
GOLD: the results of training, for reporting and the API.

Each training run writes one gold version, named after the model version, to Cosmos
`favorita_gold` (BACKEND=local: data/lake/gold/):
    table `predictions`   one document per validation and test row: date, store_nbr, family, split,
                          actual, predicted, baseline, reference_7day, abs_error
                          (partition key <split>|<store_nbr>)
    doc   metrics:<v>     the full metrics.json (scores, gate, split windows, lineage, approval)
    manifest:<v>          rows, partitions, the headline scores and the lineage; then `latest`

The API reads it through GET /gold/metrics and GET /gold/predictions.
"""

import pandas as pd

from pipeline import lake

COLUMNS = ["date", "store_nbr", "family", "split", "actual", "predicted", "baseline", "reference_7day", "abs_error"]


def write_results(version: str, metrics: dict, predictions: pd.DataFrame, progress: bool = False) -> dict:
    """Store one training run's metrics and validation/test predictions as gold version `version`."""
    preds = predictions[COLUMNS].copy()
    floats = preds.select_dtypes("float").columns
    preds[floats] = preds[floats].astype("float64").round(2)
    preds = preds.sort_values(["split", "store_nbr", "family", "date"], kind="stable").reset_index(drop=True)
    res = lake.write_table("gold", version, "predictions", preds,
                           preds["split"] + "|" + preds["store_nbr"].astype(str), progress=progress)
    lake.put_doc("gold", f"metrics:{version}", "metrics", {**metrics, "version": version, "table": "metrics"})
    manifest = {
        "layer": "gold", "version": version, "created_at": lake.now_iso(),
        "predictions": {"rows": res["rows"], "partitions": res["partitions"],
                        "by_split": {k: int(v) for k, v in preds.split.value_counts().items()}},
        "scores": {"test": metrics["model"], "validation": metrics["validation_scores"]["model"],
                   "baseline_test": {k: metrics["baseline"][k] for k in ("mae", "rmse", "r2", "wape")}},
        "gate": metrics["gate"], "approval": metrics.get("approval"), "lineage": metrics.get("lineage", {}),
    }
    lake.put_manifest("gold", version, manifest)
    lake.set_latest("gold", {"version": version, "test_mae": metrics["model"]["mae"],
                             "approval": metrics.get("approval")})
    return {"version": version, "rows": res["rows"], "location": lake.where("gold", version, "predictions")}


def read_metrics(version: str = "latest") -> dict:
    """The gold manifest of one training run (scores, gate, lineage, prediction counts)."""
    version = lake.latest("gold") if version == "latest" else version
    return lake.get_manifest("gold", version)


def query_predictions(version: str = "latest", split: str | None = None, store_nbr: int | None = None,
                      family: str | None = None, limit: int = 100) -> tuple[str, list[dict]]:
    """Validation/test predictions from gold, filtered. Returns (version, rows sorted by date)."""
    manifest = read_metrics(version)
    version = manifest["version"]
    parts = manifest["predictions"]["partitions"]
    if split:
        parts = [p for p in parts if p.startswith(f"{split}|")]
    if store_nbr is not None:
        parts = [p for p in parts if p.endswith(f"|{store_nbr}")]
    where, params = "", []
    if family:
        where, params = " AND c.family = @fam", [{"name": "@fam", "value": family}]

    def local_filter(df):
        keep = pd.Series(True, index=df.index)
        if split:
            keep &= df.split == split
        if store_nbr is not None:
            keep &= df.store_nbr == store_nbr
        if family:
            keep &= df.family == family
        return keep

    df = lake.read_table("gold", version, "predictions", parts, where_sql=where, params=params,
                         local_filter=local_filter)
    if df.empty:
        return version, []
    df = df[COLUMNS].sort_values(["date", "store_nbr", "family"]).head(limit)
    return version, df.to_dict("records")
