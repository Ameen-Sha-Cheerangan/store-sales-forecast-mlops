"""
Builds monitoring/grafana/dashboards/store-sales.json (the Grafana dashboard) from the panel list
below, so the JSON stays consistent. Run after changing a panel:

    python monitoring/build_dashboard.py
"""

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
OUT = Path(__file__).parent / "grafana" / "dashboards" / "store-sales.json"


def target(expr, legend="", instant=False, fmt="time_series"):
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": "A",
            "instant": instant, "range": not instant, "format": fmt}


def stat(title, expr, x, y, w=4, h=4, unit="none", decimals=None, legend="", mappings=None,
         thresholds=None, text_mode="value", description=""):
    defaults = {"unit": unit, "mappings": mappings or [],
                "thresholds": thresholds or {"mode": "absolute", "steps": [{"color": "blue", "value": None}]}}
    if decimals is not None:
        defaults["decimals"] = decimals
    return {"type": "stat", "title": title, "description": description, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "targets": [target(expr, legend, instant=True)],
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "textMode": text_mode, "colorMode": "value", "graphMode": "none",
                        "justifyMode": "center", "orientation": "auto"}}


def series(title, targets, x, y, w=12, h=8, unit="none", description="", stack=False):
    return {"type": "timeseries", "title": title, "description": description, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "targets": [dict(t, refId=chr(65 + i)) for i, t in enumerate(targets)],
            "fieldConfig": {"defaults": {"unit": unit, "custom": {
                "drawStyle": "line", "lineWidth": 2, "fillOpacity": 12, "showPoints": "never",
                "stacking": {"mode": "normal" if stack else "none"}}}, "overrides": []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"},
                        "tooltip": {"mode": "multi", "sort": "desc"}}}


def bars(title, expr, legend, x, y, w=8, h=8, unit="none", description="", mappings=None, thresholds=None):
    defaults = {"unit": unit, "mappings": mappings or [], "min": 0,
                "thresholds": thresholds or {"mode": "absolute", "steps": [{"color": "blue", "value": None}]}}
    return {"type": "bargauge", "title": title, "description": description, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "targets": [target(expr, legend, instant=True)],
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "orientation": "horizontal", "displayMode": "basic", "showUnfilled": True}}


def row(title, y):
    return {"type": "row", "title": title, "collapsed": False, "gridPos": {"x": 0, "y": y, "w": 24, "h": 1},
            "panels": []}


PASS_FAIL = [{"type": "value", "options": {"0": {"text": "FAILED", "color": "red", "index": 0},
                                           "1": {"text": "PASSED", "color": "green", "index": 1}}}]
OK_FAIL = [{"type": "value", "options": {"0": {"text": "failed", "color": "red", "index": 0},
                                         "1": {"text": "succeeded", "color": "green", "index": 1}}}]
GREEN_RED = {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": 1}]}

panels = [
    row("Serving model (from the model the API has loaded)", 0),
    stat("Model version", "store_sales_model_info", 0, 1, w=6, legend="{{version}}", text_mode="name",
         description="Version of the model in memory: the Blob registry's latest when the API started or after a training job."),
    stat("Test MAE (units)", "store_sales_model_test_mae", 6, 1, decimals=1,
         description="Mean absolute error on the untouched test weeks."),
    stat("Baseline MAE (units)", "store_sales_model_baseline_mae", 10, 1, decimals=1,
         description="DummyRegressor(median) on the same weeks: the bar the gate compares against."),
    stat("Forecast accuracy", "store_sales_model_forecast_accuracy_pct", 14, 1, unit="percent", decimals=1,
         description="1 - WAPE on the test weeks: the share of total units forecast correctly."),
    stat("R²", "store_sales_model_r2", 18, 1, w=3, decimals=3),
    stat("Quality gate", "store_sales_model_gate_passed", 21, 1, w=3, mappings=PASS_FAIL, thresholds=GREEN_RED),

    row("API traffic", 5),
    series("Requests per second by route",
           [target("sum by (route) (rate(store_sales_http_requests_total[1m]))", "{{route}}")],
           0, 6, unit="reqps"),
    series("Latency p95 by route",
           [target("histogram_quantile(0.95, sum by (le, route) "
                   "(rate(store_sales_http_request_duration_seconds_bucket[5m])))", "{{route}}")],
           12, 6, unit="s", description="95% of requests finished faster than this."),
    series("Responses by status code",
           [target("sum by (status) (rate(store_sales_http_requests_total[1m]))", "{{status}}")],
           0, 14, unit="reqps", stack=True,
           description="2xx ok, 401 no/invalid token, 403 wrong role, 422 invalid body, 409 a pipeline job already running."),
    bars("Refused requests (last 1h)",
         'sum by (status) (increase(store_sales_http_requests_total{status=~"401|403|409|422"}[1h]))',
         "{{status}}", 12, 14, w=12, unit="short",
         description="Security and validation working: 401 unauthenticated, 403 forbidden, 422 invalid body, 409 busy."),

    row("Predictions", 22),
    stat("Forecasts served (since API start)", "sum(store_sales_predictions_total)", 0, 23, w=6, h=8, unit="short"),
    series("Forecasts per minute by family",
           [target("sum by (family) (rate(store_sales_predictions_total[5m])) * 60", "{{family}}")],
           6, 23, w=9, unit="short"),
    series("Average forecast (units) by family",
           [target("sum by (family) (rate(store_sales_prediction_units_sum[5m])) / "
                   "sum by (family) (rate(store_sales_prediction_units_count[5m]))", "{{family}}")],
           15, 23, w=9, unit="short", description="Mean of the values returned by /predict over 5 minutes."),

    row("Pipeline (ingest -> silver -> train containers, pushed to the Pushgateway)", 31),
    bars("Last run", "store_sales_pipeline_step_success", "{{step}}", 0, 32, w=6,
         mappings=OK_FAIL, thresholds=GREEN_RED, description="Outcome of each step's most recent run."),
    bars("Last run duration", "store_sales_pipeline_step_duration_seconds", "{{step}}", 6, 32, w=6, unit="s"),
    bars("Time since last success", "time() - store_sales_pipeline_step_last_success_timestamp_seconds",
         "{{step}}", 12, 32, w=6, unit="s"),
    bars("Pipeline jobs run through the API", "sum by (step, status) (store_sales_api_pipeline_jobs_total)",
         "{{step}} {{status}}", 18, 32, w=6, unit="short",
         description="POST /pipeline/ingest | silver | train | run, since the API started."),
]

dashboard = {
    "uid": "store-sales-mlops",
    "title": "Store Sales Forecast",
    "description": "Serving model, API traffic, predictions and pipeline runs (Prometheus).",
    "tags": ["store-sales", "mlops"],
    "timezone": "browser",
    "refresh": "10s",
    "time": {"from": "now-1h", "to": "now"},
    "schemaVersion": 39,
    "version": 1,
    "editable": True,
    "panels": [dict(p, id=i + 1) for i, p in enumerate(panels)],
}

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dashboard, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(panels)} panels)")
