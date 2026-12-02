"""
Model registry on Azure Blob Storage.

After `python train.py` passes the gate, publish the artifact:
    python -m app.registry upload              # models/ -> blob store-sales/models/<version>/
    python -m app.registry list
    python -m app.registry download            # latest -> MODEL_CACHE_DIR

Layout in the single Blob container (`store-sales`), next to the raw landing files:
    models/<version>/model.joblib
    models/<version>/metrics.json
    models/latest.json                         {"version": ..., "uploaded_at": ..., "mae": ...}

<version> is the training time from metrics.json, e.g. 20261202T071530Z. Uploading never
overwrites an existing version, and a model that failed the quality gate is refused, so
only gated models can reach the API.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings

FILES = ("model.joblib", "metrics.json")


def _prefix() -> str:
    return "models"


def version_of(metrics: dict) -> str:
    trained_at = metrics.get("trained_at")
    if not trained_at:
        raise ValueError("metrics.json has no trained_at; retrain with the current train.py")
    return trained_at.replace("-", "").replace(":", "")


def upload(model_dir: Path) -> dict:
    """Upload model_dir/{model.joblib,metrics.json} as a new version and point latest.json at it."""
    from azure.core.exceptions import ResourceExistsError
    from azure.storage.blob import ContentSettings

    from app.azure_clients import store_container

    for name in FILES:
        if not (model_dir / name).exists():
            raise FileNotFoundError(f"{model_dir / name} not found - run `python train.py` first")
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    if not metrics.get("gate", {}).get("passed"):
        raise ValueError("this model failed the quality gate; it will not be published")

    version = version_of(metrics)
    container = store_container()
    meta = {"mae": f"{metrics['model']['mae']:.2f}", "baseline_mae": f"{metrics['baseline']['mae']:.2f}",
            "sklearn": metrics.get("sklearn_version", "")}
    try:
        for name in FILES:
            ctype = "application/json" if name.endswith(".json") else "application/octet-stream"
            with open(model_dir / name, "rb") as f:
                container.upload_blob(f"{_prefix()}/{version}/{name}", f, overwrite=False, metadata=meta,
                                      content_settings=ContentSettings(content_type=ctype))
    except ResourceExistsError:
        raise ValueError(f"version {version} is already in the registry (retrain to make a new one)")

    pointer = {"version": version, "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "mae": metrics["model"]["mae"], "baseline_mae": metrics["baseline"]["mae"]}
    container.upload_blob(f"{_prefix()}/latest.json", json.dumps(pointer, indent=2), overwrite=True,
                          content_settings=ContentSettings(content_type="application/json"))
    return pointer


def resolve_version(version: str = "latest") -> str:
    from azure.core.exceptions import ResourceNotFoundError

    from app.azure_clients import store_container

    if version != "latest":
        return version
    try:
        data = store_container().download_blob(f"{_prefix()}/latest.json").readall()
    except ResourceNotFoundError:
        raise FileNotFoundError(
            f"no model in blob container {get_settings().blob_container!r} - "
            "run `python train.py` then `python -m app.registry upload`"
        )
    return json.loads(data)["version"]


def download(version: str = "latest", dest: Path | None = None) -> tuple[str, Path]:
    """Download one version into dest/<version>/. Returns (version, folder). Reuses a complete earlier download."""
    from azure.core.exceptions import ResourceNotFoundError

    from app.azure_clients import store_container

    version = resolve_version(version)
    folder = (dest or get_settings().model_cache_dir) / version
    if all((folder / name).exists() for name in FILES):
        return version, folder
    folder.mkdir(parents=True, exist_ok=True)
    container = store_container()
    for name in FILES:
        try:
            data = container.download_blob(f"{_prefix()}/{version}/{name}").readall()
        except ResourceNotFoundError:
            raise FileNotFoundError(f"{_prefix()}/{version}/{name} not found in the registry")
        tmp = folder / f".{name}.part"
        tmp.write_bytes(data)
        tmp.replace(folder / name)   # only complete files get the real name
    return version, folder


def list_versions() -> list[dict]:
    from app.azure_clients import store_container

    rows = {}
    for b in store_container().list_blobs(name_starts_with=f"{_prefix()}/", include=["metadata"]):
        parts = b.name.split("/")
        if len(parts) == 3 and parts[2] == "metrics.json":
            rows[parts[1]] = {"version": parts[1], "mae": (b.metadata or {}).get("mae"),
                              "uploaded": b.last_modified.strftime("%Y-%m-%d %H:%M:%S")}
    return sorted(rows.values(), key=lambda r: r["version"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Publish and fetch models in Azure Blob Storage.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upload")
    up.add_argument("--dir", type=Path, default=PROJECT_ROOT / "models")
    sub.add_parser("list")
    down = sub.add_parser("download")
    down.add_argument("--version", default="latest")
    args = ap.parse_args()

    s = get_settings()
    try:
        if args.cmd == "upload":
            p = upload(args.dir)
            print(f"uploaded version {p['version']} (MAE {p['mae']:.1f}) to blob container "
                  f"{s.blob_container!r} as models/{p["version"]}/; models/latest.json updated")
        elif args.cmd == "list":
            latest = None
            try:
                latest = resolve_version("latest")
            except FileNotFoundError:
                pass
            rows = list_versions()
            if not rows:
                print(f"no models in blob container {s.blob_container!r}")
            for r in rows:
                mark = "  <- latest" if r["version"] == latest else ""
                print(f"{r['version']}  MAE {r['mae']}  uploaded {r['uploaded']}{mark}")
        else:
            version, folder = download(args.version)
            print(f"downloaded version {version} to {folder}")
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
