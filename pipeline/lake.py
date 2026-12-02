"""
The medallion lake: one place to read and write the bronze, silver and gold layers.

BACKEND=azure  each layer is a Blob Storage container (`bronze`, `silver`, `gold`), the same
               containers Day 2 used; Day 3 writes under the `favorita/` prefix.
BACKEND=local  each layer is a folder under data/lake/ (gitignored), so tests and CI need no Azure.

Every write is a new, dated version folder; `<prefix>/latest.json` points at the current one.
Bronze and silver versions are never overwritten (immutable, rebuildable from the layer below).
"""

import hashlib
import io
import json
import time
from pathlib import Path

import pandas as pd

from app.config import get_settings

LAYERS = ("bronze", "silver", "gold")
DATASET = "favorita"


def now_version() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _container(layer: str) -> str:
    s = get_settings()
    return {"bronze": s.blob_bronze_container, "silver": s.blob_silver_container, "gold": s.blob_gold_container}[layer]


def _local(layer: str, path: str) -> Path:
    return get_settings().lake_dir / layer / path


def where(layer: str, path: str = "") -> str:
    """Human-readable location, e.g. blob:silver/favorita/2026.../sales.csv.gz"""
    if get_settings().azure:
        return f"blob:{_container(layer)}/{path}"
    return str(_local(layer, path))


def put(layer: str, path: str, data: bytes, metadata: dict | None = None, overwrite: bool = False) -> str:
    if get_settings().azure:
        from azure.core.exceptions import ResourceExistsError

        from app.azure_clients import blob_container

        try:
            blob_container(_container(layer)).upload_blob(
                path, data, overwrite=overwrite, metadata={k: str(v) for k, v in (metadata or {}).items()})
        except ResourceExistsError:
            raise FileExistsError(f"{where(layer, path)} already exists (layers are immutable)")
    else:
        target = _local(layer, path)
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} already exists (layers are immutable)")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return where(layer, path)


def get(layer: str, path: str) -> bytes:
    if get_settings().azure:
        from azure.core.exceptions import ResourceNotFoundError

        from app.azure_clients import blob_container

        try:
            return blob_container(_container(layer)).download_blob(path).readall()
        except ResourceNotFoundError:
            raise FileNotFoundError(f"{where(layer, path)} not found")
    target = _local(layer, path)
    if not target.exists():
        raise FileNotFoundError(f"{target} not found")
    return target.read_bytes()


def put_json(layer: str, path: str, obj: dict, overwrite: bool = False) -> str:
    return put(layer, path, json.dumps(obj, indent=2, default=str).encode(), overwrite=overwrite)


def get_json(layer: str, path: str) -> dict:
    return json.loads(get(layer, path))


def put_csv(layer: str, path: str, df: pd.DataFrame, **to_csv_kwargs) -> tuple[str, str, int]:
    """Write a DataFrame as gzipped CSV. Returns (location, sha256, rows)."""
    buf = io.BytesIO()
    df.to_csv(buf, index=False, compression={"method": "gzip", "mtime": 0}, **to_csv_kwargs)
    data = buf.getvalue()
    return put(layer, path, data, metadata={"rows": len(df), "sha256": sha256(data)}), sha256(data), len(df)


def get_csv(layer: str, path: str, **read_csv_kwargs) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(get(layer, path)), compression="gzip" if path.endswith(".gz") else None,
                       **read_csv_kwargs)


def set_latest(layer: str, prefix: str, info: dict) -> None:
    put_json(layer, f"{prefix}/latest.json", info, overwrite=True)


def latest(layer: str, prefix: str) -> str:
    try:
        return get_json(layer, f"{prefix}/latest.json")["version"]
    except FileNotFoundError:
        raise FileNotFoundError(f"nothing in {where(layer, prefix)} yet")
