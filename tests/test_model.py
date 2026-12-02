"""MODEL gate: beats the baseline on MAE, metrics file complete, artifact loads, startup checks."""

import json
import shutil

import numpy as np
import pytest
import sklearn

from app.model import ModelLoadError, load_model
from pipeline.features import FEATURES
from tests.conftest import ROOT

REQUIRED_METRIC_KEYS = {"model", "baseline", "mae_improvement_pct", "beats_baseline_mae", "gate",
                        "train", "validation", "test", "validation_scores", "model_selection",
                        "target", "features", "sklearn_version", "lineage", "approval"}
SCORE_KEYS = {"mae", "rmse", "r2"}


# ---------------------------------------------------------------
# training on the committed sample
# ---------------------------------------------------------------
def test_training_passes_the_gate(trained):
    code, _, output = trained
    assert code == 0, f"train.py failed the quality gate:\n{output}"


def test_model_beats_baseline_mae(trained):
    _, out, _ = trained
    m = json.loads((out / "metrics.json").read_text())
    assert m["baseline"]["name"] == "DummyRegressor(strategy='median')"
    assert m["model"]["mae"] < m["baseline"]["mae"]
    assert m["beats_baseline_mae"] is True and m["gate"]["passed"] is True


def test_metrics_file_complete(trained):
    _, out, _ = trained
    m = json.loads((out / "metrics.json").read_text())
    assert REQUIRED_METRIC_KEYS <= m.keys()
    for part in ("model", "baseline"):
        assert SCORE_KEYS <= m[part].keys()
        assert all(np.isfinite(m[part][k]) for k in SCORE_KEYS)
    assert m["evaluated_on"] == "test"
    assert m["train"]["end"] < m["validation"]["start"] and m["validation"]["end"] < m["test"]["start"]
    assert all(m[s]["rows"] > 0 for s in ("train", "validation", "test"))
    assert 1 <= m["model_selection"]["selected_trees"] <= m["model_selection"]["max_trees_searched"]
    assert m["lineage"]["model_sha256"] and m["approval"].startswith("approved")


def test_trained_artifact_loads_and_predicts(trained, sample_df):
    _, out, _ = trained
    loaded = load_model(out / "model.joblib", out / "metrics.json")
    pred = loaded.pipeline.predict(sample_df[FEATURES].head(50))
    assert pred.shape == (50,) and np.isfinite(pred).all()


# ---------------------------------------------------------------
# the committed artifact (what the API and Docker image serve)
# ---------------------------------------------------------------
def test_committed_artifact_loads():
    loaded = load_model(ROOT / "models" / "model.joblib", ROOT / "models" / "metrics.json")
    assert list(loaded.pipeline.feature_names_in_) == FEATURES
    assert loaded.metrics["gate"]["passed"] is True
    assert REQUIRED_METRIC_KEYS <= loaded.metrics.keys()


# ---------------------------------------------------------------
# startup refuses a missing or incompatible artifact (deck slide 15)
# ---------------------------------------------------------------
@pytest.fixture
def artifact_copy(tmp_path):
    for name in ("model.joblib", "metrics.json"):
        shutil.copy(ROOT / "models" / name, tmp_path / name)
    return tmp_path


def edit_metrics(folder, **changes):
    path = folder / "metrics.json"
    m = json.loads(path.read_text())
    m.update(changes)
    path.write_text(json.dumps(m))


def test_missing_artifact_is_rejected(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        load_model(tmp_path / "model.joblib", tmp_path / "metrics.json")


def test_sklearn_version_mismatch_is_rejected(artifact_copy):
    edit_metrics(artifact_copy, sklearn_version="0.0.1")
    with pytest.raises(ModelLoadError, match=f"trained with scikit-learn 0.0.1 but {sklearn.__version__}"):
        load_model(artifact_copy / "model.joblib", artifact_copy / "metrics.json")


def test_failed_gate_is_rejected(artifact_copy):
    edit_metrics(artifact_copy, gate={"passed": False})
    with pytest.raises(ModelLoadError, match="quality gate"):
        load_model(artifact_copy / "model.joblib", artifact_copy / "metrics.json")
