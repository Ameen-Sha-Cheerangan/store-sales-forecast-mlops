"""
PIPELINE API: the whole flow through FastAPI, on a small synthetic copy of the raw files.

    POST /pipeline/run (upload 7 CSVs) -> Blob + bronze -> silver (clean + features) -> train
    -> gold (metrics + validation/test predictions) -> the API serves the new model
    GET /pipeline/jobs/{id}, /pipeline/status, /gold/metrics, /gold/predictions

Runs with BACKEND=local (the same code as Azure, with files under a temp LAKE_DIR).
"""

import pytest

from app.schemas import EXAMPLE
from tests.synthetic import make_raw_files


def files_payload(raw: dict[str, bytes]):
    return [("files", (name, data, "text/csv")) for name, data in raw.items()]


@pytest.fixture(scope="module")
def raw():
    return make_raw_files()


@pytest.fixture(scope="module")
def pipeline_run(client, headers, raw):
    """Run the whole pipeline once through the API; restore the served model afterwards."""
    original = client.app.state.model
    r = client.post("/pipeline/run", files=files_payload(raw), headers=headers["admin"])
    assert r.status_code == 202, r.text
    job = client.get(r.json()["status_url"], headers=headers["admin"]).json()
    yield job
    client.app.state.model = original


# ---------------------------------------------------------------
# access
# ---------------------------------------------------------------
@pytest.mark.parametrize("path", ["/pipeline/silver", "/pipeline/train"])
def test_pipeline_needs_admin(client, headers, path):
    assert client.post(path).status_code == 401
    for role in ("viewer", "analyst"):
        assert client.post(path, headers=headers[role]).status_code == 403


def test_gold_needs_a_predict_role(client, headers):
    assert client.get("/gold/metrics").status_code == 401
    assert client.get("/gold/metrics", headers=headers["analyst"]).status_code == 403


def test_ingest_rejects_incomplete_or_wrong_uploads(client, headers, raw):
    some = {k: v for k, v in raw.items() if k != "oil.csv"}
    r = client.post("/pipeline/ingest", files=files_payload(some), headers=headers["admin"])
    assert r.status_code == 400 and "oil.csv" in r.json()["detail"]
    bad = {**raw, "oil.csv": b"day,price\n2017-01-01,50\n"}
    r = client.post("/pipeline/ingest", files=files_payload(bad), headers=headers["admin"])
    assert r.status_code == 400 and "expected columns" in r.json()["detail"]


# ---------------------------------------------------------------
# the full run
# ---------------------------------------------------------------
def test_run_job_succeeds_through_every_layer(pipeline_run):
    job = pipeline_run
    assert job["status"] == "succeeded", job.get("error")
    res = job["result"]
    assert res["ingest"]["rows_loaded"]["train.csv"] > 0                 # raw -> Blob -> bronze
    assert res["silver"]["features_rows"] > 0                            # bronze -> silver (clean + features)
    assert res["silver"]["quarantined"]["sales"] == 0
    train = res["train"]                                                 # silver -> model -> gold
    assert train["gate_passed"] and train["test_mae"] < train["baseline_mae"]
    assert train["gold_version"] == train["model_version"] == train["now_serving"]


def test_bronze_keeps_only_the_project_scope(pipeline_run, raw):
    from pipeline import bronze

    loaded = pipeline_run["result"]["ingest"]["rows_loaded"]["train.csv"]
    rows = bronze.read(pipeline_run["result"]["ingest"]["bronze_batch"], "train.csv")
    assert len(rows) == loaded and "BOOKS" not in set(rows.family)       # out-of-scope family stays in Blob only


def test_status_and_job_list(client, headers, pipeline_run):
    status = client.get("/pipeline/status", headers=headers["admin"]).json()
    assert status["silver"] == pipeline_run["result"]["silver"]["silver_version"]
    assert status["gold"] == status["serving_model"] == pipeline_run["result"]["train"]["model_version"]
    ids = [j["id"] for j in client.get("/pipeline/jobs", headers=headers["admin"]).json()]
    assert pipeline_run["id"] in ids


def test_gold_metrics(client, headers, pipeline_run):
    m = client.get("/gold/metrics", headers=headers["viewer"]).json()
    assert m["version"] == pipeline_run["result"]["train"]["model_version"]
    assert m["gate"]["passed"] and m["scores"]["test"]["mae"] < m["scores"]["baseline_test"]["mae"]
    assert set(m["predictions"]["by_split"]) == {"validation", "test"}
    assert m["lineage"]["silver_version"] == pipeline_run["result"]["silver"]["silver_version"]


def test_gold_predictions_query(client, headers, pipeline_run):
    r = client.get("/gold/predictions", params={"split": "validation", "store_nbr": 2, "family": "BEVERAGES",
                                                "limit": 5}, headers=headers["viewer"])
    body = r.json()
    assert r.status_code == 200 and body["count"] == 5
    row = body["rows"][0]
    assert (row["split"], row["store_nbr"], row["family"]) == ("validation", 2, "BEVERAGES")
    assert {"actual", "predicted", "baseline", "abs_error"} <= row.keys()
    assert client.get("/gold/predictions", params={"split": "train"}, headers=headers["viewer"]).status_code == 422


def test_api_serves_the_newly_trained_model(client, headers, pipeline_run):
    assert client.get("/health").json()["checks"]["model"]["version"] == pipeline_run["result"]["train"]["model_version"]
    r = client.post("/predict", json={**EXAMPLE, "store_nbr": 2, "city": "Guayaquil", "state": "Guayas"},
                    headers=headers["viewer"])
    assert r.status_code == 200 and r.json()["prediction"] > 0


def test_failed_job_is_recorded(client, headers, pipeline_run):
    r = client.post("/pipeline/train", params={"silver_version": "does-not-exist"}, headers=headers["admin"])
    assert r.status_code == 202
    job = client.get(r.json()["status_url"], headers=headers["admin"]).json()
    assert job["status"] == "failed" and "does-not-exist" in job["error"]


@pytest.mark.parametrize("path", ["/pipeline/ingest", "/pipeline/run"])
def test_docs_show_file_pickers_for_uploads(client, path):
    """Swagger UI shows a file picker only for `format: binary`, not a text box."""
    spec = client.get("/openapi.json").json()
    ref = spec["paths"][path]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]["$ref"]
    files = spec["components"]["schemas"][ref.rsplit("/", 1)[1]]["properties"]["files"]
    assert files["type"] == "array"
    assert files["items"] == {"type": "string", "format": "binary"}


@pytest.mark.parametrize("placeholder", ["string", ""])
def test_empty_swagger_file_picker_means_no_upload(client, headers, placeholder, monkeypatch, tmp_path):
    """Swagger sends a text value for an empty picker; it must not be treated as a bad upload (422)."""
    import dataclasses

    from app import pipeline_api

    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(pipeline_api, "start_job", lambda *a, **k: {"job_id": "x", "source": a[4]["source"]})
    settings = dataclasses.replace(pipeline_api.get_settings(), raw_dir=raw)
    monkeypatch.setattr(pipeline_api, "get_settings", lambda: settings)
    r = client.post("/pipeline/ingest", headers=headers["admin"], data={"files": placeholder})
    assert r.status_code == 202, r.text
    assert r.json()["source"] == str(raw)
