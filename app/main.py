"""
Store sales prediction API.

Run (from the repository root):
    BACKEND=azure (default): start Day 2's emulators, then
        python train.py --upload            # train, gate, publish model to Blob Storage
        uvicorn app.main:app --reload
    BACKEND=local:
        python train.py
        BACKEND=local uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request
from fastapi.openapi.utils import get_openapi

from app.auth import require_roles
from app.auth import router as auth_router
from app.pipeline_api import gold_router
from app.pipeline_api import router as pipeline_router
from app.config import DEV_JWT_SECRET, get_settings
from app.model import LoadedModel, load_configured_model
from app.schemas import PredictRequest, PredictResponse
from pipeline.features import FEATURES

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    if s.azure:
        from app.users import ensure_bootstrap_admin

        try:
            ensure_bootstrap_admin()   # same as Day 2: first admin is created in Cosmos
        except Exception as e:
            raise RuntimeError(f"could not reach Cosmos DB at {s.cosmos_endpoint}: {str(e).splitlines()[0]}") from e
    # Load once. If the artifact is missing or incompatible this raises and the server does not start.
    app.state.model = load_configured_model(s)
    log.info("backend=%s, loaded model %s from %s (test MAE %.1f)", s.backend, app.state.model.version,
             app.state.model.source, app.state.model.metrics["model"]["mae"])
    if s.jwt_secret == DEV_JWT_SECRET:
        log.warning("JWT_SECRET is the dev default - set a real secret for anything shared")
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Store Sales Forecast API",
    description=(
        "Predicts units sold for one store × product family × day, 16 days ahead "
        "(Favorita: GROCERY I and BEVERAGES). Log in at `POST /auth/token`, then call `POST /predict`. "
        "Admins run the pipeline with `POST /pipeline/ingest | silver | train | run` "
        "(raw CSV -> Blob -> Cosmos bronze -> silver -> model -> Cosmos gold); "
        "`GET /gold/metrics` and `GET /gold/predictions` read the results. "
        "With BACKEND=azure, users come from Cosmos DB, the model from Azure Blob Storage, "
        "and every prediction is logged to Cosmos DB."
    ),
    version="1.1.0",
)
app.include_router(auth_router)

allowed_to_predict = require_roles(*get_settings().predict_roles)
admin_only = require_roles("admin")
app.include_router(pipeline_router)
app.include_router(gold_router(allowed_to_predict))


def _file_fields_as_binary(node):
    """Swagger UI shows a file picker only for `format: binary`. FastAPI's OpenAPI 3.1 schema marks
    uploads with `contentMediaType` and wraps optional lists in anyOf[..., null], which Swagger shows
    as a text box. Rewrite those spots so /docs offers real file pickers (the API itself is unchanged)."""
    if isinstance(node, dict):
        if node.get("type") == "string" and node.get("contentMediaType") == "application/octet-stream":
            node.pop("contentMediaType")
            node["format"] = "binary"
        options = node.get("anyOf")
        if options and {"type": "null"} in options:
            files = [o for o in options if o.get("type") == "array"
                     and o.get("items", {}).get("contentMediaType") == "application/octet-stream"]
            if len(files) == 1 and len(options) == 2:
                node.pop("anyOf")
                node.update(files[0])
        for value in node.values():
            _file_fields_as_binary(value)
    elif isinstance(node, list):
        for value in node:
            _file_fields_as_binary(value)


def custom_openapi():
    if app.openapi_schema is None:
        schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)
        _file_fields_as_binary(schema)
        app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi


def get_model(request: Request) -> LoadedModel:
    return request.app.state.model


@app.get("/", tags=["health"])
def root():
    return {"service": app.title, "docs": "/docs", "health": "/health", "login": "/auth/token",
            "backend": get_settings().backend}


@app.get("/health", tags=["health"])
def health(model: LoadedModel = Depends(get_model)):
    s = get_settings()
    checks = {"model": {"ok": True, "version": model.version, "source": model.source}}
    if s.azure:
        from app.azure_clients import blob_service, cosmos_database

        try:
            blob_service().get_account_information()
            checks["blob_storage"] = {"ok": True, "account": blob_service().account_name,
                                      "container": s.blob_container}
        except Exception as e:
            checks["blob_storage"] = {"ok": False, "error": str(e).splitlines()[0]}
        try:
            cosmos_database().read()
            checks["cosmos_db"] = {"ok": True, "database": s.cosmos_database}
        except Exception as e:
            checks["cosmos_db"] = {"ok": False, "error": str(e).splitlines()[0]}
    healthy = all(c["ok"] for c in checks.values())
    body = {"status": "healthy" if healthy else "unhealthy", "backend": s.backend, "checks": checks}
    if not healthy:
        raise HTTPException(503, body)
    return body


@app.get("/model", tags=["model"], dependencies=[Depends(allowed_to_predict)])
def model_info(model: LoadedModel = Depends(get_model)):
    """Holdout metrics, split dates, features and source of the loaded model."""
    m = model.metrics
    keys = ("model", "baseline", "reference_7day", "beats_baseline_mae", "mae_improvement_pct", "gate",
            "validation_scores", "model_selection", "split_fractions", "train", "validation", "test",
            "trained_at", "target", "target_transform", "features", "estimator", "sklearn_version",
            "lineage", "approval")
    return {"version": model.version, "source": model.source, **{k: m[k] for k in keys if k in m}}


def log_prediction(doc: dict) -> None:
    """Write one prediction to Cosmos DB. Runs after the response is sent; a failure is logged, not raised."""
    from app.azure_clients import predictions

    try:
        predictions().create_item(doc)
    except Exception as e:
        log.warning("could not log prediction %s to Cosmos DB: %s", doc["id"], str(e).splitlines()[0])


@app.post("/predict", response_model=PredictResponse, tags=["model"])
def predict(
    body: PredictRequest,
    background: BackgroundTasks,
    user: dict = Depends(allowed_to_predict),
    model: LoadedModel = Depends(get_model),
):
    """Forecast sales (units) for one store, family and day. Requires a **viewer** or **admin** token."""
    features = body.model_dump()
    row = pd.DataFrame([features])[FEATURES]
    # Sales can't be negative; expm1 of a small negative log prediction can be.
    value = round(float(np.clip(model.pipeline.predict(row)[0], 0, None)), 2)
    if get_settings().azure:
        background.add_task(log_prediction, {
            "id": str(uuid.uuid4()),
            "username": user["username"],
            "role": user["role"],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_version": model.version,
            "store_nbr": features["store_nbr"],
            "family": features["family"],
            "prediction": value,
            "features": features,
        })
    return PredictResponse(prediction=value)


@app.get("/predictions", tags=["model"], dependencies=[Depends(admin_only)])
def recent_predictions(limit: int = Query(20, ge=1, le=200), username: str | None = None):
    """Most recent predictions from the Cosmos DB log (BACKEND=azure). Requires **admin**."""
    if not get_settings().azure:
        raise HTTPException(409, "the prediction log is only kept with BACKEND=azure")
    from app.azure_clients import predictions

    query = "SELECT TOP @n c.id, c.username, c.created_at, c.model_version, c.store_nbr, c.family, c.prediction FROM c"
    params = [{"name": "@n", "value": limit}]
    if username:
        query += " WHERE c.username = @u"
        params.append({"name": "@u", "value": username})
    query += " ORDER BY c.created_at DESC"
    return list(predictions().query_items(query, parameters=params, enable_cross_partition_query=True))
