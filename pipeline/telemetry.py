"""
Pipeline-step metrics for Prometheus, pushed to the Pushgateway.

The ingest, silver and train containers run once and exit, so Prometheus can't scrape them. Each
step pushes its outcome when it finishes; Prometheus scrapes the Pushgateway, Grafana shows it.

    store_sales_pipeline_step_duration_seconds{step}
    store_sales_pipeline_step_success{step}                    1 = last run succeeded, 0 = failed
    store_sales_pipeline_step_last_run_timestamp_seconds{step}
    store_sales_pipeline_step_last_success_timestamp_seconds{step}   (only pushed on success)

Pushing happens only when PUSHGATEWAY_URL is set (Docker Compose sets it). A push that fails is
logged and ignored: monitoring must never fail the pipeline.
"""

import os
import sys
import time

STEPS = ("ingest", "silver", "train")
JOB = "store_sales_pipeline"


def push_step(step: str, succeeded: bool, seconds: float, url: str | None = None) -> bool:
    """Push one step's outcome. Returns True if it was pushed."""
    url = url if url is not None else os.getenv("PUSHGATEWAY_URL", "")
    if not url:
        return False
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    reg = CollectorRegistry()
    now = time.time()
    Gauge("store_sales_pipeline_step_duration_seconds", "Duration of the last run of a pipeline step",
          registry=reg).set(seconds)
    Gauge("store_sales_pipeline_step_success", "1 if the last run of the step succeeded, else 0",
          registry=reg).set(1 if succeeded else 0)
    Gauge("store_sales_pipeline_step_last_run_timestamp_seconds", "When the step last finished (unix time)",
          registry=reg).set(now)
    if succeeded:
        Gauge("store_sales_pipeline_step_last_success_timestamp_seconds",
              "When the step last finished successfully (unix time)", registry=reg).set(now)
    try:
        # grouping key = step: each step keeps its own series; a failed run keeps the last success time
        if succeeded:
            push_to_gateway(url, job=JOB, grouping_key={"step": step}, registry=reg, timeout=5)
        else:
            from prometheus_client import pushadd_to_gateway

            pushadd_to_gateway(url, job=JOB, grouping_key={"step": step}, registry=reg, timeout=5)
        return True
    except Exception as e:  # never let monitoring break the pipeline
        print(f"metrics: could not push to {url}: {str(e).splitlines()[0] if str(e) else type(e).__name__}",
              file=sys.stderr)
        return False


def run_step(step: str, main) -> int:
    """Run a step's main(), push its outcome, return its exit code."""
    start = time.monotonic()
    code = 1
    try:
        code = main()
        return code
    finally:
        push_step(step, code == 0, time.monotonic() - start)
