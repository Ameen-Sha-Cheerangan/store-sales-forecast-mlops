# Serving image for the store sales model: the API code, pinned runtime packages and the
# trained artifact. No training data, no users file and no secrets are copied in
# (.dockerignore is an allowlist). Pass JWT_SECRET and passwords at `docker run` time.
FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

# The API code, the pipeline it can run (POST /pipeline/*), and the trained model. No data.
COPY pipeline/ pipeline/
COPY train.py .
COPY app/ app/
COPY models/model.joblib models/metrics.json models/

# Don't run as root.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
