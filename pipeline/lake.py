"""
Storage for the Favorita pipeline: one Blob container for files, Cosmos DB for the layers.

BACKEND=azure
    Blob Storage, ONE container (`store-sales`):
        raw/<batch>/<file>.csv        the 7 source files exactly as they landed
        models/<version>/...          the model registry (app/registry.py)
    Cosmos DB (database `day2_lab`), one container per medallion layer, partition key /pk:
        favorita_bronze               one document per raw row, values unchanged (strings)
        favorita_silver               one document per typed, validated row (+ quarantined rows)
        favorita_gold                 one document per feature row (+ model metrics)
    Every document: {"id", "pk", "version", "table", ...fields}. Each layer also holds
    {"id": "manifest:<version>", "pk": "manifest"} and a pointer {"id": "latest", "pk": "manifest"}.

BACKEND=local
    The same structure as files under data/lake/ (raw/, bronze/, silver/, gold/), so tests and
    CI run without Azure.

A version's manifest is written last and never overwritten, so a version is complete and
immutable once its manifest exists.
"""

import hashlib
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from app.config import get_settings

LAYERS = ("bronze", "silver", "gold")
DATASET = "favorita"
BATCH_SIZE = 100          # Cosmos transactional batch limit (same partition key)
META = {"id", "pk", "version", "table"}   # document fields Cosmos / this module reserve
WORKERS = 16


def now_version() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _azure() -> bool:
    return get_settings().azure


def _local_dir():
    return get_settings().lake_dir


# ================================================================ raw files (the one Blob container)
def raw_where(batch: str, name: str = "") -> str:
    if _azure():
        return f"blob:{get_settings().blob_container}/raw/{batch}/{name}"
    return str(_local_dir() / "raw" / batch / name)


def put_raw(batch: str, name: str, data: bytes, metadata: dict | None = None) -> str:
    if _azure():
        from azure.core.exceptions import ResourceExistsError

        from app.azure_clients import store_container

        try:
            store_container().upload_blob(f"raw/{batch}/{name}", data, overwrite=False,
                                          metadata={k: str(v) for k, v in (metadata or {}).items()})
        except ResourceExistsError:
            raise FileExistsError(f"{raw_where(batch, name)} already exists (raw files are immutable)")
    else:
        target = _local_dir() / "raw" / batch / name
        if target.exists():
            raise FileExistsError(f"{target} already exists (raw files are immutable)")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return raw_where(batch, name)


def get_raw(batch: str, name: str) -> bytes:
    if _azure():
        from azure.core.exceptions import ResourceNotFoundError

        from app.azure_clients import store_container

        try:
            return store_container().download_blob(f"raw/{batch}/{name}").readall()
        except ResourceNotFoundError:
            raise FileNotFoundError(f"{raw_where(batch, name)} not found")
    target = _local_dir() / "raw" / batch / name
    if not target.exists():
        raise FileNotFoundError(f"{target} not found")
    return target.read_bytes()


# ================================================================ layer tables
def where(layer: str, version: str = "", table: str = "") -> str:
    if _azure():
        s = get_settings()
        cid = {"bronze": s.cosmos_bronze_container, "silver": s.cosmos_silver_container,
               "gold": s.cosmos_gold_container}[layer]
        detail = f" (version {version}{', table ' + table if table else ''})" if version else ""
        return f"cosmos:{s.cosmos_database}/{cid}{detail}"
    return str(_local_dir() / layer / version / (f"{table}.csv.gz" if table else ""))


def _to_json_records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe dicts: NaN -> None, numpy scalars -> Python, dates -> YYYY-MM-DD."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    out = out.astype(object).where(out.notna(), None)
    return out.to_dict("records")


def write_table(layer: str, version: str, table: str, df: pd.DataFrame, pk: pd.Series,
                progress: bool = False) -> dict:
    """Write one table of a layer version. pk: partition key value per row. Returns {rows, partitions}."""
    pk = pk.astype(str).to_numpy()
    if not _azure():
        target = _local_dir() / layer / version / f"{table}.csv.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=False, compression={"method": "gzip", "mtime": 0}, date_format="%Y-%m-%d")
        return {"rows": len(df), "partitions": sorted(set(pk))}

    from app.azure_clients import layer as layer_container

    container = layer_container(layer)
    order = np.argsort(pk, kind="stable")
    keys, starts = np.unique(pk[order], return_index=True)
    bounds = list(zip(keys, starts, list(starts[1:]) + [len(order)]))
    written = [0]
    t0 = time.perf_counter()

    def write_partition(item):
        key, lo, hi = item
        idx = order[lo:hi]
        records = _to_json_records(df.iloc[idx])
        for i, rec in zip(idx, records):
            for col in META & rec.keys():      # e.g. train.csv's own `id` column: keep it, under src_id
                rec[f"src_{col}"] = rec.pop(col)
            rec.update({"id": f"{version}:{table}:{i}", "pk": key, "version": version, "table": table})
        for j in range(0, len(records), BATCH_SIZE):
            container.execute_item_batch([("upsert", (r,)) for r in records[j:j + BATCH_SIZE]], partition_key=key)
        return len(records)

    with ThreadPoolExecutor(WORKERS) as ex:
        for n in ex.map(write_partition, bounds):
            written[0] += n
            if progress:
                rate = written[0] / max(time.perf_counter() - t0, 1e-9)
                print(f"\r    {layer}/{table}: {written[0]:,}/{len(df):,} docs  ({rate:,.0f}/s)", end="", flush=True)
    if progress:
        print()
    return {"rows": len(df), "partitions": [str(k) for k in keys]}


def read_table(layer: str, version: str, table: str, partitions: list[str], dtype: dict | None = None,
               where_sql: str = "", params: list | None = None, local_filter=None,
               str_columns: bool = False) -> pd.DataFrame:
    """Read one table of a layer version (all partitions, optionally filtered)."""
    if not _azure():
        path = _local_dir() / layer / version / f"{table}.csv.gz"
        if str_columns:
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
        else:
            df = pd.read_csv(path)
        if local_filter is not None:
            df = df[local_filter(df)].reset_index(drop=True)
        return df.astype(dtype) if dtype else df

    from app.azure_clients import layer as layer_container

    container = layer_container(layer)
    query = f"SELECT * FROM c WHERE c.version = @v AND c.table = @t {where_sql}"
    parameters = [{"name": "@v", "value": version}, {"name": "@t", "value": table}, *(params or [])]

    def read_partition(key):
        rows = container.query_items(query, parameters=parameters, partition_key=key, max_item_count=5000)
        out = []
        for r in rows:
            row = {k: v for k, v in r.items() if k not in META and not k.startswith("_")}
            for col in META:                    # source columns stored as src_<name> get their name back
                if f"src_{col}" in row:
                    row[col] = row.pop(f"src_{col}")
            out.append(row)
        return out

    frames = []
    with ThreadPoolExecutor(WORKERS) as ex:
        for rows in ex.map(read_partition, partitions):
            if rows:
                frames.append(pd.DataFrame.from_records(rows))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if str_columns:
        df = df.fillna("").astype(str)
    return df.astype(dtype) if (dtype and len(df)) else df


# ================================================================ manifests and pointers
def _doc_container(layer: str):
    from app.azure_clients import layer as layer_container

    return layer_container(layer)


def put_manifest(layer: str, version: str, manifest: dict) -> str:
    """Write a version's manifest (last step of a write). Refuses to overwrite: versions are immutable."""
    body = json.loads(json.dumps(manifest, default=str))
    if _azure():
        from azure.core.exceptions import ResourceExistsError

        try:
            _doc_container(layer).create_item({**body, "id": f"manifest:{version}", "pk": "manifest",
                                               "version": version, "table": "manifest"})
        except ResourceExistsError:
            raise FileExistsError(f"{layer} version {version} already exists (layers are immutable)")
    else:
        target = _local_dir() / layer / version / "manifest.json"
        if target.exists():
            raise FileExistsError(f"{target} already exists (layers are immutable)")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(body, indent=2))
    return where(layer, version)


def get_manifest(layer: str, version: str) -> dict:
    if _azure():
        from azure.core.exceptions import ResourceNotFoundError

        try:
            doc = _doc_container(layer).read_item(f"manifest:{version}", partition_key="manifest")
        except ResourceNotFoundError:
            raise FileNotFoundError(f"{layer} version {version} not found in {where(layer)}")
        return {k: v for k, v in doc.items() if not k.startswith("_") and k not in ("id", "pk", "table")}
    target = _local_dir() / layer / version / "manifest.json"
    if not target.exists():
        raise FileNotFoundError(f"{target} not found")
    return json.loads(target.read_text())


def set_latest(layer: str, info: dict) -> None:
    body = json.loads(json.dumps(info, default=str))
    if _azure():
        _doc_container(layer).upsert_item({**body, "id": "latest", "pk": "manifest", "table": "pointer"})
    else:
        target = _local_dir() / layer / "latest.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(body, indent=2))


def latest(layer: str) -> str:
    try:
        if _azure():
            from azure.core.exceptions import ResourceNotFoundError

            try:
                return _doc_container(layer).read_item("latest", partition_key="manifest")["version"]
            except ResourceNotFoundError:
                raise FileNotFoundError
        return json.loads((_local_dir() / layer / "latest.json").read_text())["version"]
    except FileNotFoundError:
        raise FileNotFoundError(f"nothing in {where(layer)} yet - run the step before this one")


def put_doc(layer: str, doc_id: str, pk: str, body: dict) -> str:
    """A single extra document in a layer (e.g. model metrics in gold)."""
    body = json.loads(json.dumps(body, default=str))
    if _azure():
        _doc_container(layer).upsert_item({**body, "id": doc_id, "pk": pk})
        return f"{where(layer)} id={doc_id}"
    target = _local_dir() / layer / "docs" / f"{doc_id.replace(':', '_')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=2))
    return str(target)


def chunks(n: int, size: int) -> int:
    return math.ceil(n / size)
