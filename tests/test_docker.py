"""
DOCKER gate: the image builds, the artifact is inside, no secret is copied, and the
container answers /predict. Run with `pytest -m docker` (needs a running Docker daemon).
"""

import json
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest

from app.schemas import EXAMPLE
from tests.conftest import ROOT

pytestmark = pytest.mark.docker

IMAGE = "store-sales-api:test"
PORT = 8799
ADMIN_PASSWORD = "docker-admin-pass"


def docker(*args, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


@pytest.fixture(scope="module")
def image():
    if shutil.which("docker") is None or docker("info", check=False).returncode != 0:
        pytest.skip("Docker daemon not available")
    build = docker("build", "-t", IMAGE, str(ROOT), check=False)
    assert build.returncode == 0, f"docker build failed:\n{build.stderr[-3000:]}"
    return IMAGE


@pytest.fixture(scope="module")
def container(image):
    name = "store-sales-api-test"
    docker("rm", "-f", name, check=False)
    # BACKEND=local: the CI runner has no Azure emulators, so serve the model baked into the image.
    docker("run", "-d", "--name", name, "-p", f"{PORT}:8000", "-e", "BACKEND=local",
           "-e", "JWT_SECRET=docker-test-secret", "-e", f"BOOTSTRAP_ADMIN_PASSWORD={ADMIN_PASSWORD}", image)
    base = f"http://127.0.0.1:{PORT}"
    for _ in range(60):
        try:
            urllib.request.urlopen(f"{base}/health", timeout=2)
            break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(1)
    else:
        logs = docker("logs", name, check=False)
        docker("rm", "-f", name, check=False)
        pytest.fail(f"container did not become healthy:\n{logs.stdout}{logs.stderr}")
    yield base
    docker("rm", "-f", name, check=False)


def files_in_image(image) -> list[str]:
    out = docker("run", "--rm", "--entrypoint", "find", image, "/app", "-type", "f")
    return out.stdout.split()


def test_artifact_present(image):
    files = files_in_image(image)
    assert "/app/models/model.joblib" in files
    assert "/app/models/metrics.json" in files


def test_no_secrets_or_data_copied(image):
    files = files_in_image(image)
    forbidden = [f for f in files if f.endswith((".env", "users.json", ".csv", ".csv.gz", ".pptx", ".zip"))
                 or "/tests/" in f or "/data/" in f]
    assert not forbidden, f"should not be in the image: {forbidden}"
    env = json.loads(docker("image", "inspect", image, "--format", "{{json .Config.Env}}").stdout)
    assert not [e for e in env if e.startswith(("JWT_SECRET", "BOOTSTRAP_ADMIN_PASSWORD"))]


def test_runs_as_non_root(image):
    assert docker("run", "--rm", "--entrypoint", "whoami", image).stdout.strip() != "root"


def request(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_container_predicts(container):
    status, token = request(f"{container}/auth/token",
                            data=urllib.parse.urlencode({"username": "admin", "password": ADMIN_PASSWORD}).encode())
    assert status == 200
    body = json.dumps(EXAMPLE).encode()
    auth = {"Authorization": f"Bearer {token['access_token']}", "Content-Type": "application/json"}
    status, result = request(f"{container}/predict", data=body, headers=auth)
    assert status == 200 and result["prediction"] > 0


def test_container_rejects_missing_token(container):
    status, _ = request(f"{container}/predict", data=json.dumps(EXAMPLE).encode(),
                        headers={"Content-Type": "application/json"})
    assert status == 401


def test_compose_runs_the_whole_pipeline():
    """docker-compose.yml: emulators, init, API, and the ingest -> silver -> train chain in that order."""
    if shutil.which("docker") is None:
        pytest.skip("docker not installed")
    out = docker("compose", "config", "--format", "json", check=False)   # no profile: the pipeline runs by default
    if out.returncode != 0:
        pytest.fail(out.stderr)
    services = json.loads(out.stdout)["services"]
    assert {"azurite", "cosmos", "init", "api", "ingest", "silver", "train",
            "pushgateway", "prometheus", "grafana"} <= set(services)
    for name, needs in {"api": "init", "ingest": "init", "silver": "ingest", "train": "silver"}.items():
        assert services[name]["depends_on"][needs]["condition"] == "service_completed_successfully"
    for name in ("init", "api", "ingest", "silver", "train"):
        env = services[name]["environment"]
        assert env["COSMOS_ENDPOINT"] == "http://cosmos:8081"
        assert "BlobEndpoint=http://azurite:10000/" in env["AZURE_STORAGE_CONNECTION_STRING"]
        assert env["PUSHGATEWAY_URL"] == "http://pushgateway:9091"
