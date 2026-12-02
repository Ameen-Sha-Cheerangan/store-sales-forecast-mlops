"""
Load model.joblib once at startup and refuse to start if it is missing or incompatible.

Failing at startup is better than failing on the first live request (deck slide 15).

BACKEND=azure  the artifact is downloaded from Azure Blob Storage (app/registry.py) first.
BACKEND=local  the artifact is read from models/.
Either way the same checks run on the files before the API accepts requests.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import sklearn
from sklearn.pipeline import Pipeline

from pipeline.features import FEATURES


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadedModel:
    pipeline: Pipeline
    metrics: dict
    path: Path
    version: str
    source: str            # "blob:<container>/<name>/<version>" or "file:<path>"


def load_model(model_path: Path, metrics_path: Path, version: str | None = None, source: str | None = None) -> LoadedModel:
    if not model_path.exists():
        raise ModelLoadError(f"model artifact not found at {model_path} - run `python train.py` first")
    if not metrics_path.exists():
        raise ModelLoadError(f"metrics file not found at {metrics_path} - run `python train.py` first")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    trained_with = metrics.get("sklearn_version")
    if trained_with != sklearn.__version__:
        raise ModelLoadError(
            f"model was trained with scikit-learn {trained_with} but {sklearn.__version__} is installed; "
            "pin the same version or retrain"
        )
    if not metrics.get("gate", {}).get("passed"):
        raise ModelLoadError("metrics.json says the model failed the quality gate; refusing to serve it")

    pipe = joblib.load(model_path)
    if not isinstance(pipe, Pipeline):
        raise ModelLoadError(f"{model_path} holds a {type(pipe).__name__}, expected a scikit-learn Pipeline")
    expected = list(getattr(pipe, "feature_names_in_", []))
    if expected != FEATURES:
        raise ModelLoadError(
            f"model features do not match pipeline/features.py "
            f"(missing: {sorted(set(FEATURES) - set(expected))}, extra: {sorted(set(expected) - set(FEATURES))})"
        )
    version = version or metrics.get("trained_at", "unknown").replace("-", "").replace(":", "")
    return LoadedModel(pipeline=pipe, metrics=metrics, path=model_path, version=version,
                       source=source or f"file:{model_path}")


def load_configured_model(settings) -> LoadedModel:
    """Load from Blob Storage (BACKEND=azure) or from models/ (BACKEND=local)."""
    if not settings.azure:
        return load_model(settings.model_path, settings.metrics_path)

    from app import registry

    try:
        version, folder = registry.download(settings.model_version)
    except FileNotFoundError as e:
        raise ModelLoadError(str(e))
    except Exception as e:   # storage unreachable, bad credentials, ...
        raise ModelLoadError(f"could not download the model from Azure Blob Storage: {str(e).splitlines()[0]}")
    source = f"blob:{settings.blob_models_container}/{settings.model_name}/{version}"
    return load_model(folder / "model.joblib", folder / "metrics.json", version=version, source=source)
