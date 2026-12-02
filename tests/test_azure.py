"""
AZURE: the API with BACKEND=azure against the local emulators (Azurite + Cosmos DB).
Run with `pytest -m azure` after `docker compose up -d` in the Day 2 folder.

Uses its own Cosmos database and blob container (deleted afterwards), so it never touches
the real day2_lab data or the published models.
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
    "BLOB_MODELS_CONTAINER": "test-models",
    "BLOB_BRONZE_CONTAINER": "test-day3-bronze",
    "BLOB_SILVER_CONTAINER": "test-day3-silver",
    "BLOB_GOLD_CONTAINER": "test-day3-gold",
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
    for key in ("BLOB_MODELS_CONTAINER", "BLOB_BRONZE_CONTAINER", "BLOB_SILVER_CONTAINER", "BLOB_GOLD_CONTAINER"):
        try:
            blob_service().delete_container(TEST_ENV[key])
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
    assert body["checks"]["model"]["source"].startswith("blob:test-models/")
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
# medallion layers in Blob Storage
# ---------------------------------------------------------------
def test_bronze_and_silver_in_blob(azure_env, tmp_path):
    from app.azure_clients import blob_container
    from pipeline import bronze, lake, silver
    from tests.test_lakehouse import BAD_SALES, GOOD_SALES, raw_files, write_raw

    b = bronze.ingest(write_raw(tmp_path / "raw", raw_files(GOOD_SALES + BAD_SALES)))
    names = [x.name for x in blob_container(TEST_ENV["BLOB_BRONZE_CONTAINER"]).list_blobs()]
    assert f"favorita/{b['batch_id']}/train.csv" in names and f"favorita/{b['batch_id']}/manifest.json" in names
    assert lake.where("bronze", "x").startswith("blob:test-day3-bronze/")

    m = silver.build()
    tables, manifest = silver.read()
    assert manifest["source"]["bronze_batch"] == b["batch_id"]
    assert len(tables["sales"]) == 6 and m["tables"]["sales"]["quarantined"] == len(BAD_SALES)
    silver_names = [x.name for x in blob_container(TEST_ENV["BLOB_SILVER_CONTAINER"]).list_blobs()]
    assert f"favorita/{m['version']}/quarantine/sales.csv.gz" in silver_names
