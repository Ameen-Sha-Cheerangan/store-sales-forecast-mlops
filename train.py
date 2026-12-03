"""Train the store x family x date sales model and check it against the deck's baseline.

Time-ordered 70/20/10 split on unique dates (the `split` column, from pipeline/scope.py):
    train       earliest 70%  - fit preprocessing, baseline and model
    validation  next 20%      - choose the number of trees: the count with the lowest validation MAE
    test        latest 10%    - scored once with the final model; the quality gate uses it

Baseline (deck slide 12): DummyRegressor(strategy="median"), which predicts the median training
sales for every row. Every team uses the same baseline, so results are comparable. The 7-day
average (sales_roll7_lag16) is also reported, for reference only.

Usage (from the repository root):
    python train.py --from-silver --upload   # the pipeline path: model table from silver (Cosmos) -> train
                                             #   -> metrics + validation/test predictions to gold (Cosmos)
                                             #   -> model registry (Blob)
    python train.py                          # from the local copy (data/features/model_table.csv.gz)
    python train.py --data <gold csv.gz> --out models     # e.g. the CI sample

Outputs (in --out):
    model.joblib    one scikit-learn Pipeline: ColumnTransformer -> HistGradientBoosting on log1p(sales).
                    Call .predict() on a DataFrame with the FEATURES columns; it returns sales in units.
    metrics.json    MAE / RMSE / R2 for model, baseline and 7-day reference on validation and test,
                    split dates, row counts, the selected number of trees, gate result.

Quality gate: test MAE < baseline test MAE, and the MAE improvement is at least --min-improvement-pct
(default 0, also settable with the GATE_MIN_IMPROVEMENT_PCT env var). Exits with code 1 if the gate fails.

With --upload, a model that passed the gate is also published to Azure Blob Storage
(same as running `python -m app.registry upload` afterwards).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from pipeline.features import CATEGORICAL, FEATURES, NUMERIC, REFERENCE_7DAY, TARGET
from pipeline.scope import SPLITS

RANDOM_STATE = 42
MAX_TREES = 800   # upper limit searched on the validation split


def build_pipeline(n_trees: int = MAX_TREES) -> Pipeline:
    # Categories become integer codes; unseen values at predict time become NaN, which
    # HistGradientBoosting treats as "missing" instead of failing.
    prep = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                encoded_missing_value=np.nan), CATEGORICAL),
         ("num", "passthrough", NUMERIC)],
        verbose_feature_names_out=False,
    )
    hgb = HistGradientBoostingRegressor(
        # The ColumnTransformer outputs the categorical columns first.
        categorical_features=list(range(len(CATEGORICAL))),
        learning_rate=0.08,
        max_iter=n_trees,
        max_leaf_nodes=63,
        min_samples_leaf=40,
        l2_regularization=1.0,
        # No internal random early-stopping slice: the time-ordered validation split chooses n_trees.
        early_stopping=False,
        random_state=RANDOM_STATE,
    )
    # Sales are heavily skewed across stores and families: fit on log1p(sales), predict in units.
    model = TransformedTargetRegressor(regressor=hgb, func=np.log1p, inverse_func=np.expm1,
                                       check_inverse=False)
    return Pipeline([("prep", prep), ("model", model)])


def to_units(log_pred: np.ndarray) -> np.ndarray:
    # expm1 of a small negative log prediction is slightly below 0; sales cannot be negative.
    return np.clip(np.expm1(log_pred), 0, None)


def select_n_trees(train: pd.DataFrame, valid: pd.DataFrame) -> tuple[int, list[float]]:
    """Fit MAX_TREES trees on train, then score every tree count on validation; return the best count."""
    search = build_pipeline(MAX_TREES).fit(train[FEATURES], train[TARGET])
    x_valid = search.named_steps["prep"].transform(valid[FEATURES])
    regressor = search.named_steps["model"].regressor_
    curve = [float(mean_absolute_error(valid[TARGET], to_units(p))) for p in regressor.staged_predict(x_valid)]
    return int(np.argmin(curve)) + 1, curve


def scores(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "wape": float(np.abs(y_true - y_pred).sum() / y_true.sum()),
    }


def window(part: pd.DataFrame) -> dict:
    return {
        "start": part.date.min().date().isoformat(),
        "end": part.date.max().date().isoformat(),
        "rows": int(len(part)),
        "dates": int(part.date.nunique()),
    }


def git_commit() -> str:
    if os.getenv("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                             cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() if out.returncode == 0 else "unknown (not a git repository yet)"
    except OSError:
        return "unknown (git not available)"


def load_from_silver(version: str = "latest") -> tuple[pd.DataFrame, dict]:
    """The preprocessed model table from the silver layer (checked against its sha256) + lineage."""
    from pipeline import silver

    t0 = time.perf_counter()
    df, manifest = silver.read_features(version)
    print(f"read silver {manifest['version']} features: {len(df):,} rows ({time.perf_counter() - t0:.0f}s)")
    return df, {"bronze_batch": manifest["source"]["bronze_batch"], "silver_version": manifest["version"],
                "features_sha256": manifest["features"]["sha256"],
                "features_location": lake_where("silver", manifest["version"], "features")}


def lake_where(*args) -> str:
    from pipeline import lake

    return lake.where(*args)


def train_model(df: pd.DataFrame, lineage: dict, out: Path, min_improvement_pct: float = 0.0
                ) -> tuple[dict, pd.DataFrame]:
    """Fit, select, evaluate and save. Returns (metrics, validation+test predictions)."""
    missing = set(FEATURES + [TARGET, "split"]) - set(df.columns)
    assert not missing, f"model table is missing columns: {sorted(missing)}"
    unknown = set(df.split) - set(SPLITS)
    assert not unknown, f"unexpected split values {sorted(unknown)}; rebuild with `python -m pipeline.build_dataset`"

    train, valid, test = (df[df.split == name] for name in SPLITS)
    assert len(train) and len(valid) and len(test), "train, validation or test split is empty"
    # Time-ordered split: train < validation < test, with no shared dates.
    assert train.date.max() < valid.date.min(), "train dates overlap validation"
    assert valid.date.max() < test.date.min(), "validation dates overlap test"

    # Baseline (deck slide 12): the median of the training target, predicted for every row.
    baseline = DummyRegressor(strategy="median").fit(train[FEATURES], train[TARGET])

    # Model selection on validation, then the final pipeline fitted on train only.
    t0 = time.perf_counter()
    n_trees, curve = select_n_trees(train, valid)
    pipe = build_pipeline(n_trees).fit(train[FEATURES], train[TARGET])
    fit_seconds = time.perf_counter() - t0

    predictions = []

    def evaluate(part: pd.DataFrame, name: str) -> dict:
        pred = np.clip(pipe.predict(part[FEATURES]), 0, None)
        base = baseline.predict(part[FEATURES])
        predictions.append(pd.DataFrame({
            "date": part.date.dt.strftime("%Y-%m-%d").to_numpy(), "store_nbr": part.store_nbr.to_numpy(),
            "family": part.family.to_numpy(), "split": name, "actual": part[TARGET].to_numpy(),
            "predicted": pred, "baseline": base, "reference_7day": part[REFERENCE_7DAY].to_numpy(),
            "abs_error": np.abs(part[TARGET].to_numpy() - pred)}))
        return {
            "model": scores(part[TARGET], pred),
            "baseline": scores(part[TARGET], base),
            "reference_7day": scores(part[TARGET], part[REFERENCE_7DAY].to_numpy()),
        }

    val_scores, test_scores = evaluate(valid, "validation"), evaluate(test, "test")
    improvement = 100 * (1 - test_scores["model"]["mae"] / test_scores["baseline"]["mae"])
    beats = test_scores["model"]["mae"] < test_scores["baseline"]["mae"]
    passed = beats and improvement >= min_improvement_pct

    metrics = {
        # Top-level scores are on the TEST split (scored once, used by the gate).
        "evaluated_on": "test",
        "model": test_scores["model"],
        "baseline": {"name": "DummyRegressor(strategy='median')",
                     "constant_prediction": float(baseline.constant_[0][0]), **test_scores["baseline"]},
        "reference_7day": {"name": f"7-day mean ({REFERENCE_7DAY}), for reference only, not the gate",
                           **test_scores["reference_7day"]},
        "mae_improvement_pct": round(improvement, 2),
        "beats_baseline_mae": bool(beats),
        "forecast_accuracy_pct": {"test": round(100 * (1 - test_scores["model"]["wape"]), 1),
                                  "validation": round(100 * (1 - val_scores["model"]["wape"]), 1),
                                  "baseline_test": round(100 * (1 - test_scores["baseline"]["wape"]), 1)},
        "gate": {
            "rule": "test MAE < baseline test MAE and improvement >= min_improvement_pct",
            "min_improvement_pct": min_improvement_pct,
            "passed": bool(passed),
        },
        "validation_scores": val_scores,
        "model_selection": {
            "rule": "number of trees with the lowest validation MAE (units)",
            "max_trees_searched": MAX_TREES,
            "selected_trees": n_trees,
            "validation_mae_at_selected": round(curve[n_trees - 1], 2),
            "validation_mae_at_max": round(curve[-1], 2),
        },
        "split_fractions": {"train": 0.7, "validation": 0.2, "test": 0.1},
        "train": window(train),
        "validation": window(valid),
        "test": window(test),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": TARGET,
        "target_transform": "log1p (predictions returned in units, clipped at 0)",
        "features": {"categorical": CATEGORICAL, "numeric": NUMERIC},
        "estimator": "HistGradientBoostingRegressor",
        "n_iter": int(pipe.named_steps["model"].regressor_.n_iter_),
        "fit_seconds": round(fit_seconds, 1),
        "sklearn_version": sklearn.__version__,
    }

    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out / "model.joblib")
    # Governance (slide 4): lineage back to the data, plus what identifies this exact model.
    metrics["lineage"] = {
        **lineage,
        "feature_version": hashlib.sha256(json.dumps(FEATURES).encode()).hexdigest()[:12],
        "git_commit": git_commit(),
        "model_sha256": hashlib.sha256((out / "model.joblib").read_bytes()).hexdigest(),
    }
    metrics["approval"] = ("approved: quality gate passed" if passed else "rejected: quality gate failed")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics, pd.concat(predictions, ignore_index=True)


def print_report(metrics: dict, out: Path) -> None:
    for name in SPLITS:
        w = metrics[name]
        print(f"{name:11}{w['start']} -> {w['end']}  {w['dates']:>3} days  {w['rows']:>7,} rows")
    ms = metrics["model_selection"]
    print(f"trees: {ms['selected_trees']} of {ms['max_trees_searched']} searched "
          f"(lowest validation MAE {ms['validation_mae_at_selected']:.1f})")
    print(f"\n{'':24}{'MAE':>10}{'RMSE':>10}{'R2':>8}{'WAPE':>8}")
    blocks = (("validation", metrics["validation_scores"]),
              ("test", {"model": metrics["model"], "baseline": metrics["baseline"],
                        "reference_7day": metrics["reference_7day"]}))
    for split_name, block in blocks:
        for label in ("baseline", "model", "reference_7day"):
            sc = block[label]
            name = {"reference_7day": "(7-day ref)"}.get(label, label)
            print(f"{split_name + ' ' + name:24}{sc['mae']:>10.1f}{sc['rmse']:>10.1f}{sc['r2']:>8.3f}{sc['wape']:>8.3f}")
    print(f"\nbaseline = DummyRegressor(median) = {metrics['baseline']['constant_prediction']:.1f} units for every row")
    print(f"forecast accuracy (1 - WAPE): test {metrics['forecast_accuracy_pct']['test']}%, "
          f"validation {metrics['forecast_accuracy_pct']['validation']}%")
    print(f"fit {metrics['fit_seconds']:.1f}s (selection + final); saved to {out.as_posix()}/")
    verdict = "PASS" if metrics["gate"]["passed"] else "FAIL"
    print(f"GATE {verdict}: test MAE improvement {metrics['mae_improvement_pct']:.1f}% vs baseline "
          f"(required: > 0 and >= {metrics['gate']['min_improvement_pct']}%)")


def run(from_silver: bool = True, silver_version: str = "latest", data: Path | None = None,
        out: Path = Path("models"), min_improvement_pct: float = 0.0, upload: bool = False) -> dict:
    """The whole training step: silver -> model -> gold (metrics + predictions) -> registry.
    Used by the command line and by the API (POST /pipeline/train). Returns a short summary."""
    if from_silver:
        df, lineage = load_from_silver(silver_version)
    else:
        df = pd.read_csv(data, parse_dates=["date"])
        with open(data, "rb") as f:
            lineage = {"features_location": Path(data).as_posix(),
                       "features_sha256": hashlib.sha256(f.read()).hexdigest()}
    metrics, predictions = train_model(df, lineage, out, min_improvement_pct)
    print_report(metrics, out)
    version = metrics["trained_at"].replace("-", "").replace(":", "")
    summary = {"model_version": version, "gate_passed": metrics["gate"]["passed"],
               "test_mae": round(metrics["model"]["mae"], 2), "baseline_mae": round(metrics["baseline"]["mae"], 2),
               "r2": round(metrics["model"]["r2"], 4), "forecast_accuracy_pct": metrics["forecast_accuracy_pct"]["test"],
               "published": False}
    if from_silver:
        from pipeline import gold

        written = gold.write_results(version, metrics, predictions, progress=True)
        print(f"gold {version}: metrics + {written['rows']:,} validation/test predictions -> {written['location']}")
        summary["gold_version"] = version
    if metrics["gate"]["passed"] and upload:
        from app.registry import upload as publish

        pointer = publish(out)
        print(f"published version {pointer['version']} to Azure Blob Storage")
        summary["published"] = True
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/features/model_table.csv.gz"))
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--min-improvement-pct", type=float,
                    default=float(os.getenv("GATE_MIN_IMPROVEMENT_PCT", "0")),
                    help="model test MAE must be at least this %% below the baseline test MAE (default 0)")
    ap.add_argument("--upload", action="store_true",
                    help="after a passing run, publish the model to Azure Blob Storage (app.registry)")
    ap.add_argument("--from-silver", action="store_true",
                    help="train on the model table in the silver layer and write results to the gold layer")
    ap.add_argument("--silver-version", default="latest")
    args = ap.parse_args()
    summary = run(args.from_silver, args.silver_version, args.data, args.out, args.min_improvement_pct, args.upload)
    return 0 if summary["gate_passed"] else 1


if __name__ == "__main__":
    from pipeline.telemetry import run_step

    sys.exit(run_step("train", main))     # pushes the outcome to the Pushgateway if configured
