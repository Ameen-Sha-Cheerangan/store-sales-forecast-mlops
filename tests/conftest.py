"""
Shared fixtures. Nothing here needs Azure, Cosmos or the full dataset:
  - data and training tests use tests/data/sample_model_table.csv.gz (5 stores, 28k rows)
  - API tests load the real artifact in models/ (the one the Docker image ships)
  - users live in a throwaway users.json in a temp folder (BACKEND=local)
  - tests/test_azure.py (`pytest -m azure`) uses the Azurite + Cosmos emulators instead
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "tests" / "data" / "sample_model_table.csv.gz"
PASSWORD = "role-pass-123"
ADMIN_PASSWORD = "test-admin-pass"

# Must be set before the app (and its cached settings) are imported.
# The default tests run with BACKEND=local (no Azure needed); tests/test_azure.py switches to azure.
os.environ.update({
    "BACKEND": "local",
    "JWT_SECRET": "test-secret",
    "USERS_FILE": str(Path(tempfile.mkdtemp(prefix="day3-tests-")) / "users.json"),
    "BOOTSTRAP_ADMIN_USERNAME": "admin",
    "BOOTSTRAP_ADMIN_PASSWORD": ADMIN_PASSWORD,
    "PREDICT_ROLES": "viewer,admin",
    "MODEL_PATH": str(ROOT / "models" / "model.joblib"),
    "METRICS_PATH": str(ROOT / "models" / "metrics.json"),
    # pipeline runs in tests write here, never into the repo's data/lake or models/
    "LAKE_DIR": str(Path(tempfile.mkdtemp(prefix="day3-lake-"))),
    "MODEL_CACHE_DIR": str(Path(tempfile.mkdtemp(prefix="day3-models-"))),
})


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    return pd.read_csv(SAMPLE, parse_dates=["date"])


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Run train.py on the sample once. Returns (exit code, output folder, console output)."""
    out = tmp_path_factory.mktemp("model")
    result = subprocess.run(
        [sys.executable, "train.py", "--data", str(SAMPLE), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, env=os.environ.copy(),
    )
    return result.returncode, out, result.stdout + result.stderr


@pytest.fixture(scope="session")
def client():
    """TestClient with the app started (model loaded) and one user per role."""
    from fastapi.testclient import TestClient

    from app.main import app
    from app.users import add_user, load_users

    existing = load_users()
    for role in ("viewer", "analyst", "ingestor"):
        if f"test-{role}" not in existing:
            add_user(f"test-{role}", PASSWORD, role)
    with TestClient(app) as c:
        yield c


def login(client, username: str, password: str) -> dict:
    r = client.post("/auth/token", data={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture(scope="session")
def headers(client) -> dict:
    """{"viewer": {...Authorization...}, "analyst": ..., "ingestor": ..., "admin": ...}"""
    h = {role: login(client, f"test-{role}", PASSWORD) for role in ("viewer", "analyst", "ingestor")}
    h["admin"] = login(client, "admin", ADMIN_PASSWORD)
    return h
