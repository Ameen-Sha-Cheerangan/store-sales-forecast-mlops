"""
Pipeline and Gold endpoints.

Orchestration (admin only). Each call starts a background job and returns 202 with a job id;
GET /pipeline/jobs/{id} shows its status and result. One pipeline job runs at a time.
    POST /pipeline/ingest   upload the 7 CSVs (or use the server's raw folder) -> Blob -> Cosmos bronze
    POST /pipeline/silver   Cosmos bronze -> cleaning + feature engineering -> Cosmos silver
    POST /pipeline/train    Cosmos silver -> train + evaluate -> Cosmos gold (metrics + predictions)
                            -> publish to the Blob registry -> the API reloads the new model
    POST /pipeline/run      all three, in order
    GET  /pipeline/jobs, /pipeline/jobs/{id}, /pipeline/status

Gold queries (viewer or admin, like /predict):
    GET /gold/metrics       scores, gate, split windows and lineage of a training run
    GET /gold/predictions   validation/test predictions next to the actual sales, filterable

Jobs are stored in Cosmos `pipeline_jobs` (BACKEND=local: <LAKE_DIR>/jobs/*.json).
"""

import json
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, Request, UploadFile

from app.auth import require_roles
from app.config import PROJECT_ROOT, get_settings

router = APIRouter()
admin_only = require_roles("admin")
_lock = threading.Lock()          # one pipeline job at a time
STEPS = ("ingest", "silver", "train", "run")


# ---------------------------------------------------------------- job store
def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _jobs_dir() -> Path:
    return get_settings().lake_dir / "jobs"


def save_job(job: dict) -> None:
    if get_settings().azure:
        from app.azure_clients import pipeline_jobs

        pipeline_jobs().upsert_item(job)
    else:
        _jobs_dir().mkdir(parents=True, exist_ok=True)
        (_jobs_dir() / f"{job['id']}.json").write_text(json.dumps(job, indent=2, default=str))


def get_job(job_id: str) -> dict | None:
    if get_settings().azure:
        from azure.core.exceptions import ResourceNotFoundError

        from app.azure_clients import pipeline_jobs

        try:
            doc = pipeline_jobs().read_item(job_id, partition_key=job_id)
        except ResourceNotFoundError:
            return None
        return {k: v for k, v in doc.items() if not k.startswith("_")}
    path = _jobs_dir() / f"{job_id}.json"
    return json.loads(path.read_text()) if path.exists() else None


def list_jobs(limit: int) -> list[dict]:
    if get_settings().azure:
        from app.azure_clients import pipeline_jobs

        q = "SELECT TOP @n c.id, c.step, c.status, c.requested_by, c.created_at, c.finished_at, c.error FROM c ORDER BY c.created_at DESC"
        return list(pipeline_jobs().query_items(q, parameters=[{"name": "@n", "value": limit}],
                                                enable_cross_partition_query=True))
    if not _jobs_dir().exists():
        return []
    jobs = [json.loads(p.read_text()) for p in _jobs_dir().glob("*.json")]
    return sorted(jobs, key=lambda j: j["created_at"], reverse=True)[:limit]


# ---------------------------------------------------------------- the steps
def step_ingest(payloads: dict[str, bytes] | None, all_rows: bool = False) -> dict:
    from pipeline import bronze

    if payloads is None:
        m = bronze.ingest(get_settings().raw_dir, scoped=not all_rows)
    else:
        m = bronze.ingest_files(payloads, source="api upload", scoped=not all_rows)
    return {"bronze_batch": m["batch_id"], "landing": m["landing"],
            "rows_loaded": {n: f["rows_loaded"] for n, f in m["files"].items()}}


def step_silver(batch: str) -> dict:
    from pipeline import silver

    m = silver.build(batch)
    return {"silver_version": m["version"], "bronze_batch": m["source"]["bronze_batch"],
            "quarantined": {t: c["quarantined"] for t, c in m["tables"].items()},
            "features_rows": m["features"]["rows"]}


def step_train(app, silver_version: str, min_improvement_pct: float, publish: bool, job_id: str) -> dict:
    import train
    from app.model import load_configured_model, load_model

    s = get_settings()
    out = s.model_cache_dir / f"trained-{job_id}"           # never overwrites the committed models/ folder
    summary = train.run(from_silver=True, silver_version=silver_version, out=out,
                        min_improvement_pct=min_improvement_pct, upload=publish and s.azure)
    if summary["gate_passed"]:
        # serve the new model straight away
        app.state.model = (load_configured_model(s) if summary["published"]
                           else load_model(out / "model.joblib", out / "metrics.json"))
        summary["now_serving"] = app.state.model.version
    return summary


def run_job(app, job: dict, payloads: dict[str, bytes] | None) -> None:
    """Runs in the background: executes the step(s), records the outcome on the job."""
    job.update(status="running", started_at=_now())
    save_job(job)
    started = time.monotonic()
    try:
        p = job["params"]
        result = {}
        if job["step"] in ("ingest", "run"):
            result["ingest"] = step_ingest(payloads, p.get("all_rows", False))
        if job["step"] in ("silver", "run"):
            batch = result["ingest"]["bronze_batch"] if "ingest" in result else p.get("batch", "latest")
            result["silver"] = step_silver(batch)
        if job["step"] in ("train", "run"):
            version = result["silver"]["silver_version"] if "silver" in result else p.get("silver_version", "latest")
            result["train"] = step_train(app, version, p.get("min_improvement_pct", 0.0), p.get("publish", True),
                                         job["id"])
        job.update(status="succeeded", result=result)
    except Exception as e:  # recorded on the job, visible through GET /pipeline/jobs/{id}
        job.update(status="failed", error=f"{type(e).__name__}: {e}",
                   traceback=traceback.format_exc(limit=3)[-2000:])
    finally:
        job["finished_at"] = _now()
        from app.metrics import record_job

        record_job(job["step"], job["status"], time.monotonic() - started)
        save_job(job)
        _lock.release()


def start_job(request: Request, background: BackgroundTasks, user: dict, step: str, params: dict,
              payloads: dict[str, bytes] | None = None) -> dict:
    if not _lock.acquire(blocking=False):
        raise HTTPException(409, "another pipeline job is running - check GET /pipeline/jobs")
    job = {"id": str(uuid.uuid4()), "step": step, "status": "queued", "params": params,
           "requested_by": user["username"], "created_at": _now()}
    try:
        save_job(job)
    except Exception:
        _lock.release()
        raise
    background.add_task(run_job, request.app, job, payloads)
    return {"job_id": job["id"], "step": step, "status": "queued", "status_url": f"/pipeline/jobs/{job['id']}"}


async def read_uploads(files: list[UploadFile | str] | None) -> dict[str, bytes] | None:
    # Swagger UI sends a text value (e.g. "string" or "") for an empty file picker: that means no upload.
    files = [f for f in files or [] if not isinstance(f, str)]
    if not files:
        if not get_settings().raw_dir.exists():
            raise HTTPException(400, f"no files uploaded and the server's raw folder {get_settings().raw_dir} "
                                     "does not exist - upload the 7 CSV files")
        return None
    payloads = {}
    for f in files:
        name = Path(f.filename or "").name
        if not name.lower().endswith(".csv"):
            raise HTTPException(400, f"{name!r}: only .csv files are accepted")
        payloads[name] = await f.read()
    from pipeline.bronze import EXPECTED_COLUMNS, BronzeCheckError, check_file

    missing = sorted(set(EXPECTED_COLUMNS) - set(payloads))
    if missing:
        raise HTTPException(400, f"missing files: {missing} (upload all of {list(EXPECTED_COLUMNS)})")
    try:
        for name, data in payloads.items():
            if name in EXPECTED_COLUMNS:
                check_file(name, data)
    except BronzeCheckError as e:
        raise HTTPException(400, str(e))
    return payloads


# ---------------------------------------------------------------- endpoints: orchestration
@router.post("/pipeline/ingest", status_code=202, tags=["pipeline (admin)"])
async def ingest(request: Request, background: BackgroundTasks,
                 files: list[UploadFile | str] | None = File(None, description="the 7 Kaggle CSVs; omit to use the server's raw folder"),
                 all_rows: bool = Query(False, description="load every raw row, not just the project scope"),
                 user: dict = Depends(admin_only)):
    """Raw CSVs -> Blob `store-sales/raw/<batch>/` -> Cosmos bronze (rows in scope, or all rows, unchanged)."""
    payloads = await read_uploads(files)
    return start_job(request, background, user, "ingest",
                     {"source": "upload" if payloads else str(get_settings().raw_dir), "all_rows": all_rows}, payloads)


@router.post("/pipeline/silver", status_code=202, tags=["pipeline (admin)"])
def build_silver(request: Request, background: BackgroundTasks, batch: str = "latest",
                 user: dict = Depends(admin_only)):
    """Cosmos bronze -> cleaning + feature engineering -> Cosmos silver."""
    return start_job(request, background, user, "silver", {"batch": batch})


@router.post("/pipeline/train", status_code=202, tags=["pipeline (admin)"])
def train_model(request: Request, background: BackgroundTasks, silver_version: str = "latest",
                min_improvement_pct: float = Query(0.0, ge=0, le=100), publish: bool = True,
                user: dict = Depends(admin_only)):
    """Cosmos silver -> train + evaluate (70/20/10) -> Cosmos gold (metrics + validation/test predictions)
    -> Blob registry if the gate passes -> the API serves the new model."""
    return start_job(request, background, user, "train",
                     {"silver_version": silver_version, "min_improvement_pct": min_improvement_pct, "publish": publish})


@router.post("/pipeline/run", status_code=202, tags=["pipeline (admin)"])
async def run_all(request: Request, background: BackgroundTasks,
                  files: list[UploadFile | str] | None = File(None, description="the 7 Kaggle CSVs; omit to use the server's raw folder"),
                  min_improvement_pct: float = Query(0.0, ge=0, le=100), publish: bool = True,
                  user: dict = Depends(admin_only)):
    """ingest -> silver -> train, in one job."""
    payloads = await read_uploads(files)
    return start_job(request, background, user, "run",
                     {"source": "upload" if payloads else str(get_settings().raw_dir),
                      "min_improvement_pct": min_improvement_pct, "publish": publish}, payloads)


@router.get("/pipeline/jobs", tags=["pipeline (admin)"], dependencies=[Depends(admin_only)])
def jobs(limit: int = Query(20, ge=1, le=200)):
    return list_jobs(limit)


@router.get("/pipeline/jobs/{job_id}", tags=["pipeline (admin)"], dependencies=[Depends(admin_only)])
def job_status(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(404, f"job {job_id!r} not found")
    return job


@router.get("/pipeline/status", tags=["pipeline (admin)"], dependencies=[Depends(admin_only)])
def status(request: Request):
    """The latest version of each layer and the model being served."""
    from pipeline import lake

    out = {}
    for layer in ("bronze", "silver", "gold"):
        try:
            out[layer] = lake.latest(layer)
        except FileNotFoundError:
            out[layer] = None
    out["serving_model"] = request.app.state.model.version
    return out


# ---------------------------------------------------------------- endpoints: gold
def _gold_or_404(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))


def gold_router(allowed) -> APIRouter:
    r = APIRouter(tags=["gold"], dependencies=[Depends(allowed)])

    @r.get("/gold/metrics")
    def gold_metrics(version: str = "latest"):
        """Scores, gate, approval, prediction counts and lineage of a training run (from Cosmos gold)."""
        from pipeline import gold

        return _gold_or_404(gold.read_metrics, version)

    @r.get("/gold/predictions")
    def gold_predictions(version: str = "latest",
                         split: str | None = Query(None, pattern="^(validation|test)$"),
                         store_nbr: int | None = Query(None, ge=1, le=54), family: str | None = None,
                         limit: int = Query(100, ge=1, le=5000)):
        """Validation/test predictions next to the actual sales, from Cosmos gold."""
        from pipeline import gold

        version, rows = _gold_or_404(gold.query_predictions, version, split, store_nbr, family, limit)
        return {"version": version, "count": len(rows), "rows": rows}

    return r
