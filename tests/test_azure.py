"""
AZURE: the API with BACKEND=azure against the local emulators (Azurite + Cosmos DB).
Run with `pytest -m azure` after `docker compose up -d` in the Day 2 folder.

Uses its own Cosmos database (day3_test, holding the test users, predictions and the
bronze/silver/gold layer containers) and its own blob container, both deleted afterwards, so it
never touches the real day2_lab data, the real layers or the published models.
"""

import json
import os
import shutil

import pytest

from app.schemas import EXAMPLE
from tests.conftest import ROOT

pytestmark = pytest.mark.azure

TEST_ENV = {
    "BACKEND": "azure",
    "COSMOS_DATABASE": "day3_test",
    "BLOB_CONTAINER": "test-store-sales",
    "BOOTSTRAP_ADMIN_PASSWORD": "azure-admin-pass",
}
PASSWORD = "azure-pass-123"


def reset_caches():
    from app.azure_clients import reset_clients
    from app.config import get_settings

    get_settings.cache_clear()
    reset_clients()


@pytest.fixture(scope="module")
def azure_env(tmp_path_factory):
    saved = {k: os.environ.get(k) for k in [*TEST_ENV, "MODEL_CACHE_DIR"]}
    os.environ.update(TEST_ENV)
    os.environ["MODEL_CACHE_DIR"] = str(tmp_path_factory.mktemp("model-cache"))
    reset_caches()

    from app.azure_clients import blob_service, cosmos_client, cosmos_database

    try:
        blob_service().get_account_information()
        cosmos_database().read()
    except Exception as e:
        restore(saved)
        pytest.skip(f"emulators not reachable - run `docker compose up -d` in the Day 2 folder: {str(e).splitlines()[0]}")
    yield
    try:
        blob_service().delete_container(TEST_ENV["BLOB_CONTAINER"])
    except Exception:
        pass
    try:
        cosmos_client().delete_database(TEST_ENV["COSMOS_DATABASE"])
    except Exception:
        pass
    restore(saved)


def restore(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    reset_caches()


@pytest.fixture(scope="module")
def published(azure_env):
    """Publish the committed model to the test container."""
    from app import registry

    return registry.upload(ROOT / "models")


@pytest.fixture(scope="module")
def azure_client(published):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.users import add_user

    with TestClient(app) as c:   # startup: bootstrap admin in Cosmos + model download from Blob
        for role in ("viewer", "analyst"):
            add_user(f"az-{role}", PASSWORD, role)
        yield c


def token(client, username, password):
    r = client.post("/auth/token", data={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


# ---------------------------------------------------------------
# Blob Storage model registry
# ---------------------------------------------------------------
def test_upload_and_download_roundtrip(published, tmp_path):
    from app import registry

    version, folder = registry.download("latest", dest=tmp_path)
    assert version == published["version"]
    assert (folder / "model.joblib").read_bytes() == (ROOT / "models" / "model.joblib").read_bytes()
    assert [r["version"] for r in registry.list_versions()] == [version]


def test_same_version_is_not_overwritten(published):
    from app import registry

    with pytest.raises(ValueError, match="already in the registry"):
        registry.upload(ROOT / "models")


def test_failed_gate_is_not_published(azure_env, tmp_path):
    from app import registry

    for name in ("model.joblib", "metrics.json"):
        shutil.copy(ROOT / "models" / name, tmp_path / name)
    m = json.loads((tmp_path / "metrics.json").read_text())
    m["gate"]["passed"] = False
    (tmp_path / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="failed the quality gate"):
        registry.upload(tmp_path)


# ---------------------------------------------------------------
# the API with BACKEND=azure
# ---------------------------------------------------------------
def test_health_reports_blob_and_cosmos(azure_client, published):
    body = azure_client.get("/health").json()
    assert body["backend"] == "azure" and body["status"] == "healthy"
    assert body["checks"]["blob_storage"]["ok"] and body["checks"]["cosmos_db"]["ok"]
    assert body["checks"]["model"]["source"].startswith("blob:test-store-sales/models/")
    assert body["checks"]["model"]["version"] == published["version"]


def test_bootstrap_admin_is_created_in_cosmos(azure_client):
    from app.azure_clients import users

    assert users().read_item("admin", partition_key="admin")["role"] == "admin"
    token(azure_client, "admin", TEST_ENV["BOOTSTRAP_ADMIN_PASSWORD"])


def test_cosmos_user_predicts_and_is_logged(azure_client):
    from app.azure_clients import predictions

    r = azure_client.post("/predict", json=EXAMPLE, headers=token(azure_client, "az-viewer", PASSWORD))
    assert r.status_code == 200
    logged = list(predictions().query_items(
        "SELECT * FROM c WHERE c.username = 'az-viewer'", enable_cross_partition_query=True))
    assert logged and logged[-1]["prediction"] == r.json()["prediction"]
    assert logged[-1]["features"]["family"] == "BEVERAGES"


def test_cosmos_roles_apply(azure_client):
    r = azure_client.post("/predict", json=EXAMPLE, headers=token(azure_client, "az-analyst", PASSWORD))
    assert r.status_code == 403


def test_prediction_log_endpoint_is_admin_only(azure_client):
    admin = token(azure_client, "admin", TEST_ENV["BOOTSTRAP_ADMIN_PASSWORD"])
    rows = azure_client.get("/predictions", headers=admin).json()
    assert any(row["username"] == "az-viewer" for row in rows)
    viewer = token(azure_client, "az-viewer", PASSWORD)
    assert azure_client.get("/predictions", headers=viewer).status_code == 403


def test_user_deleted_in_cosmos_loses_access_immediately(azure_client):
    from app.users import add_user, remove_user

    add_user("az-temp", PASSWORD, "viewer")
    headers = token(azure_client, "az-temp", PASSWORD)
    assert azure_client.post("/predict", json=EXAMPLE, headers=headers).status_code == 200
    remove_user("az-temp")
    r = azure_client.post("/predict", json=EXAMPLE, headers=headers)
    assert r.status_code == 401 and "no longer exists" in r.json()["detail"]


def test_day2_style_user_document_can_log_in(azure_client):
    """A user written exactly as the Day 2 API writes it works in Day 3 (shared users container)."""
    from app.auth_core import hash_password
    from app.azure_clients import users

    users().upsert_item({"id": "day2-user", "role": "viewer", "password_hash": hash_password(PASSWORD),
                         "created_at": "2026-11-30T10:00:00Z"})
    r = azure_client.post("/predict", json=EXAMPLE, headers=token(azure_client, "day2-user", PASSWORD))
    assert r.status_code == 200


# ---------------------------------------------------------------
# one Blob container + the medallion layers in Cosmos DB
# ---------------------------------------------------------------
def test_raw_in_blob_layers_in_cosmos(azure_env, tmp_path):
    from app.azure_clients import cosmos_database, layer, store_container
    from pipeline import bronze, feature_table, gold, lake, silver
    from tests.test_lakehouse import BAD_SALES, GOOD_SALES, raw_files, small_features, small_results, write_raw

    # raw files land in the one Blob container
    b = bronze.ingest(write_raw(tmp_path / "raw", raw_files(GOOD_SALES + BAD_SALES)), scoped=False)
    blobs = [x.name for x in store_container().list_blobs(name_starts_with=f"raw/{b['batch_id']}/")]
    assert f"raw/{b['batch_id']}/train.csv" in blobs and len(blobs) == 7

    # bronze: one Cosmos document per raw row, text unchanged, with ingestion metadata
    doc = list(layer("bronze").query_items(
        "SELECT * FROM c WHERE c.table = 'train.csv' AND c.row_number = 5 AND c.batch_id = @b",
        parameters=[{"name": "@b", "value": b["batch_id"]}], enable_cross_partition_query=True))[0]
    assert (doc["sales"], doc["pk"], doc["batch_id"]) == ("-3", "train.csv|1", b["batch_id"])
    assert doc["src_id"] == "5"                       # the file's own `id` column survives under src_id
    assert bronze.read(b["batch_id"], "train.csv").id.tolist()[:2] == ["1", "2"]   # ...and reads back as `id`

    # silver: typed documents + quarantined rows with a reason (2013 rows: before the feature window)
    m = silver.build(b["batch_id"], with_features=False)
    tables, manifest = silver.read(m["version"])
    assert manifest["source"]["bronze_batch"] == b["batch_id"]
    assert len(tables["sales"]) == 6 and m["tables"]["sales"]["quarantined"] == len(BAD_SALES)
    reasons = [d["reason"] for d in layer("silver").query_items(
        "SELECT c.reason FROM c WHERE c.table = 'quarantine_sales'", enable_cross_partition_query=True)]
    assert "invalid date" in reasons

    # silver feature table: documents read back in order and checked against the sha256
    info = feature_table.store("feat-test", small_features(), {})
    assert len(feature_table.load("feat-test", info)) == 3

    # gold: metrics + predictions, queryable
    metrics, preds = small_results()
    gold.write_results("gold-test", metrics, preds)
    assert gold.read_metrics("gold-test")["predictions"]["rows"] == 3
    assert len(gold.query_predictions("gold-test", split="test")[1]) == 2
    names = [c["id"] for c in cosmos_database().list_containers()]
    assert {"favorita_bronze", "favorita_silver", "favorita_gold"} <= set(names)
    assert lake.where("gold").startswith("cosmos:day3_test/favorita_gold")


def test_full_pipeline_through_the_api_on_azure(azure_client):
    """POST /pipeline/run with uploaded CSVs: Blob -> Cosmos bronze -> silver -> model -> Cosmos gold -> served."""
    from app.azure_clients import pipeline_jobs, store_container
    from tests.synthetic import make_raw_files

    admin = token(azure_client, "admin", TEST_ENV["BOOTSTRAP_ADMIN_PASSWORD"])
    original = azure_client.app.state.model
    try:
        files = [("files", (n, d, "text/csv")) for n, d in make_raw_files().items()]
        r = azure_client.post("/pipeline/run", files=files, headers=admin)
        assert r.status_code == 202, r.text
        job = azure_client.get(r.json()["status_url"], headers=admin).json()
        assert job["status"] == "succeeded", job.get("error")
        res = job["result"]
        batch, model_version = res["ingest"]["bronze_batch"], res["train"]["model_version"]
        assert len(list(store_container().list_blobs(name_starts_with=f"raw/{batch}/"))) == 7
        assert res["train"]["published"] and res["train"]["now_serving"] == model_version
        assert pipeline_jobs().read_item(job["id"], partition_key=job["id"])["status"] == "succeeded"

        viewer = token(azure_client, "az-viewer", PASSWORD)
        m = azure_client.get("/gold/metrics", headers=viewer).json()
        assert m["version"] == model_version and m["gate"]["passed"]
        p = azure_client.get("/gold/predictions", params={"split": "test", "store_nbr": 1, "limit": 3},
                             headers=viewer).json()
        assert p["count"] == 3 and p["rows"][0]["split"] == "test"
        assert azure_client.get("/health").json()["checks"]["model"]["source"].endswith(model_version)
    finally:
        azure_client.app.state.model = original
