"""
Prometheus metrics for the API, exposed at GET /metrics (scraped by Prometheus, shown in Grafana).

HTTP         store_sales_http_requests_total{method,route,status}
             store_sales_http_request_duration_seconds{method,route}        histogram
Predictions  store_sales_predictions_total{family}
             store_sales_prediction_units{family}                           histogram of forecast values
Model        store_sales_model_info{version,trained_at}                     1 for the model being served
             store_sales_model_test_mae / _baseline_mae / _r2 / _forecast_accuracy_pct / _gate_passed
Pipeline     store_sales_api_pipeline_jobs_total{step,status}               jobs run through /pipeline/*
             store_sales_api_pipeline_job_duration_seconds{step}            histogram

`route` is the route template (e.g. /pipeline/jobs/{job_id}), never the raw path, so the number of
series stays small. The pipeline containers (ingest, silver, train) push their own metrics to the
Pushgateway instead (pipeline/telemetry.py), because they exit before Prometheus could scrape them.
"""

import time

from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily
from starlette.requests import Request
from starlette.responses import Response

HTTP_REQUESTS = Counter("store_sales_http_requests_total", "HTTP requests handled by the API",
                        ["method", "route", "status"])
HTTP_LATENCY = Histogram("store_sales_http_request_duration_seconds", "Time to handle an HTTP request",
                         ["method", "route"],
                         buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
PREDICTIONS = Counter("store_sales_predictions_total", "Forecasts served by POST /predict", ["family"])
PREDICTION_UNITS = Histogram("store_sales_prediction_units", "Forecast values served (units)", ["family"],
                             buckets=(0, 100, 500, 1000, 2500, 5000, 7500, 10000, 15000, 20000, 50000))
PIPELINE_JOBS = Counter("store_sales_api_pipeline_jobs_total", "Pipeline jobs run through the API",
                        ["step", "status"])
PIPELINE_JOB_SECONDS = Histogram("store_sales_api_pipeline_job_duration_seconds",
                                 "Duration of pipeline jobs run through the API", ["step"],
                                 buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1200, 2400))

SKIP_ROUTES = {"/metrics"}


class ModelCollector:
    """Reads the model the app is serving at scrape time, so a reload after training shows up at once."""

    def __init__(self, app):
        self.app = app

    def collect(self):
        model = getattr(self.app.state, "model", None)
        if model is None:
            return
        m = model.metrics
        info = GaugeMetricFamily("store_sales_model_info", "The model being served (value is always 1)",
                                 labels=["version", "trained_at"])
        info.add_metric([model.version, str(m.get("trained_at", ""))], 1)
        yield info
        values = {
            "store_sales_model_test_mae": ("Serving model: MAE on the test window (units)", m["model"]["mae"]),
            "store_sales_model_baseline_mae": ("Median baseline: MAE on the test window (units)", m["baseline"]["mae"]),
            "store_sales_model_r2": ("Serving model: R2 on the test window", m["model"].get("r2")),
            "store_sales_model_forecast_accuracy_pct": ("Serving model: 1 - WAPE on the test window, %",
                                                        m.get("forecast_accuracy_pct", {}).get("test")),
            "store_sales_model_gate_passed": ("1 if the serving model passed the quality gate",
                                              1.0 if m.get("gate", {}).get("passed") else 0.0),
        }
        for name, (doc, value) in values.items():
            if value is not None:
                yield GaugeMetricFamily(name, doc, value=float(value))


def install(app) -> None:
    """Register the model collector, the request middleware and GET /metrics on the app."""
    REGISTRY.register(ModelCollector(app))

    @app.middleware("http")
    async def record_request(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            template = getattr(route, "path", None) or "unmatched"
            if template not in SKIP_ROUTES:
                HTTP_REQUESTS.labels(request.method, template, str(status)).inc()
                HTTP_LATENCY.labels(request.method, template).observe(time.perf_counter() - start)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


def record_prediction(family: str, units: float) -> None:
    PREDICTIONS.labels(family).inc()
    PREDICTION_UNITS.labels(family).observe(units)


def record_job(step: str, status: str, seconds: float) -> None:
    PIPELINE_JOBS.labels(step, status).inc()
    PIPELINE_JOB_SECONDS.labels(step).observe(seconds)
