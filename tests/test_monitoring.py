"""
MONITORING: the API's /metrics, the pipeline steps' Pushgateway pushes, and the Grafana/Prometheus
configuration that Docker Compose mounts. Runs offline (no Prometheus or Grafana needed).
"""

import json
import re
from pathlib import Path

import pytest
import yaml

from app.schemas import EXAMPLE
from pipeline import telemetry

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "monitoring" / "grafana" / "dashboards" / "store-sales.json"


def metrics_text(client) -> str:
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    return r.text


# ---------------------------------------------------------------- API /metrics
def test_metrics_endpoint_is_public_and_hidden_from_the_docs(client):
    assert client.get("/metrics").status_code == 200                  # Prometheus scrapes without a token
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


def test_metrics_describe_the_serving_model(client):
    text = metrics_text(client)
    version = client.app.state.model.version
    assert f'store_sales_model_info{{trained_at="' in text and f'version="{version}"' in text
    mae = client.app.state.model.metrics["model"]["mae"]
    assert re.search(rf"^store_sales_model_test_mae {mae:.4f}", text, re.M)
    assert re.search(r"^store_sales_model_gate_passed 1\.0", text, re.M)


def test_predictions_and_requests_are_counted(client, headers):
    family = EXAMPLE["family"]
    before = metrics_text(client)
    r = client.post("/predict", json=EXAMPLE, headers=headers["viewer"])
    assert r.status_code == 200
    client.post("/predict", json=EXAMPLE)                               # 401
    after = metrics_text(client)

    def value(text, pattern):
        m = re.search(pattern, text, re.M)
        return float(m.group(1)) if m else 0.0

    pred = rf'^store_sales_predictions_total{{family="{family}"}} (\S+)'
    assert value(after, pred) == value(before, pred) + 1
    ok = r'^store_sales_http_requests_total{method="POST",route="/predict",status="200"} (\S+)'
    unauth = r'^store_sales_http_requests_total{method="POST",route="/predict",status="401"} (\S+)'
    assert value(after, ok) == value(before, ok) + 1
    assert value(after, unauth) == value(before, unauth) + 1
    assert 'store_sales_http_request_duration_seconds_bucket{le="0.005",method="POST",route="/predict"}' in after


def test_routes_are_templates_not_raw_paths(client, headers):
    client.get("/pipeline/jobs/does-not-exist", headers=headers["admin"])
    text = metrics_text(client)
    assert 'route="/pipeline/jobs/{job_id}"' in text
    assert "does-not-exist" not in text


# ---------------------------------------------------------------- pipeline steps -> Pushgateway
def test_push_is_skipped_without_a_pushgateway(monkeypatch):
    monkeypatch.delenv("PUSHGATEWAY_URL", raising=False)
    assert telemetry.push_step("ingest", True, 1.0) is False


def test_push_sends_the_step_outcome(monkeypatch):
    import prometheus_client

    sent = []
    monkeypatch.setattr(prometheus_client, "push_to_gateway",
                        lambda url, job, grouping_key, registry, timeout: sent.append(
                            (url, job, grouping_key, {m.name: m.samples[0].value for m in registry.collect()})))
    assert telemetry.push_step("silver", True, 42.0, url="http://pushgateway:9091") is True
    url, job, key, values = sent[0]
    assert (url, job, key) == ("http://pushgateway:9091", "store_sales_pipeline", {"step": "silver"})
    assert values["store_sales_pipeline_step_duration_seconds"] == 42.0
    assert values["store_sales_pipeline_step_success"] == 1.0
    assert "store_sales_pipeline_step_last_success_timestamp_seconds" in values


def test_failed_step_keeps_its_last_success_time(monkeypatch):
    import prometheus_client

    calls = []
    monkeypatch.setattr(prometheus_client, "pushadd_to_gateway",
                        lambda url, job, grouping_key, registry, timeout: calls.append(
                            {m.name for m in registry.collect()}))
    assert telemetry.push_step("train", False, 3.0, url="http://pushgateway:9091") is True
    assert "store_sales_pipeline_step_last_success_timestamp_seconds" not in calls[0]   # not overwritten


def test_an_unreachable_pushgateway_never_fails_the_step(monkeypatch):
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://127.0.0.1:9")          # nothing listens here
    assert telemetry.run_step("ingest", lambda: 0) == 0
    assert telemetry.run_step("ingest", lambda: 1) == 1


# ---------------------------------------------------------------- config mounted by Docker Compose
def test_prometheus_scrapes_the_api_and_the_pushgateway():
    cfg = yaml.safe_load((ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text())
    jobs = {j["job_name"]: j for j in cfg["scrape_configs"]}
    assert jobs["store-sales-api"]["static_configs"][0]["targets"] == ["api:8000"]
    assert jobs["store-sales-api"]["metrics_path"] == "/metrics"
    assert jobs["pushgateway"]["honor_labels"] is True


def test_dashboard_queries_only_metrics_that_exist():
    from app import metrics as app_metrics

    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    known = set(re.findall(r"store_sales_\w+", Path(app_metrics.__file__).read_text()))
    known |= set(re.findall(r"store_sales_\w+", Path(telemetry.__file__).read_text()))
    known |= {f"{n}{s}" for n in list(known) for s in ("_bucket", "_sum", "_count")}
    panels = [p for p in dash["panels"] if p["type"] != "row"]
    assert len(panels) >= 15
    for p in panels:
        assert p["datasource"]["uid"] == "prometheus", p["title"]
        for t in p["targets"]:
            for name in re.findall(r"store_sales_\w+", t["expr"]):
                assert name in known, f"{p['title']}: unknown metric {name}"


def test_dashboard_file_is_what_the_builder_produces():
    from monitoring.build_dashboard import dashboard

    assert json.loads(DASHBOARD.read_text(encoding="utf-8")) == dashboard, \
        "run: python monitoring/build_dashboard.py"


def test_grafana_datasource_matches_the_dashboard():
    ds = yaml.safe_load((ROOT / "monitoring" / "grafana" / "provisioning" / "datasources" / "prometheus.yml")
                        .read_text())["datasources"][0]
    assert ds["uid"] == "prometheus" and ds["url"] == "http://prometheus:9090"


@pytest.mark.parametrize("name", ["store_sales_model_test_mae", "store_sales_pipeline_step_success"])
def test_dashboard_shows_model_and_pipeline(name):
    assert name in DASHBOARD.read_text(encoding="utf-8")
