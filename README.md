# Store Sales Forecast: Azure medallion pipeline + ML + FastAPI

An end-to-end data engineering and machine learning project on the Kaggle **Store Sales – Time Series Forecasting** data (Corporación Favorita, Ecuador):

**raw CSV → Azure Blob Storage → Cosmos DB bronze → silver → model → Cosmos DB gold**, orchestrated and served through a JWT-protected **FastAPI** backend, packaged in **Docker**, and guarded by a **GitHub Actions** quality gate.

The model predicts **units sold for one store × product family × day, 16 days ahead**, so an inventory manager can plan stock. It's a supervised regression problem, and the model must beat a simple baseline before it can be served.

Built for Day 3 ("Model Serving and CI Quality Gates") of an MLOps course, on top of the course's Day 2 data platform, whose login code and Cosmos `users` container this project reuses.

| | |
|---|---|
| Data in the pipeline | 49,950 model rows: GROCERY I + BEVERAGES (52% of all sales), 54 stores, May 2016 → Aug 2017 |
| Split | time-ordered 70/20/10 on unique dates (train / validation / test) |
| Model | scikit-learn Pipeline: ColumnTransformer + HistGradientBoostingRegressor on `log1p(sales)` |
| Test result | MAE **499.2** vs 1,882.6 for the baseline (−73.5%) · R² **0.915** · forecast accuracy **87.9%** |
| Tests | 91 (74 core, 12 against the Azure emulators, 5 Docker) |

## Contents

- [Assignment checklist](#assignment-checklist)
- [Architecture](#architecture)
- [Getting started](#getting-started)
- [API](#api)
- [Data and scope](#data-and-scope)
- [The model table](#the-model-table-silver-features)
- [Results](#results)
- [Scope and design choices](#scope-and-design-choices)
- [Docker](#docker)
- [Monitoring (Prometheus + Grafana)](#monitoring-prometheus--grafana)
- [Tests](#tests)
- [CI (GitHub Actions)](#ci-github-actions)
- [Repository layout](#repository-layout)

## Assignment checklist

| Requirement | Where it's done |
|---|---|
| **1. Raw → Blob → Bronze.** Upload the raw CSV to Blob; a script reads it **from Blob** and loads the raw records into Cosmos Bronze | `POST /pipeline/ingest` (upload the 7 CSVs, or use the server's raw folder) or `python -m pipeline.bronze`. Files land in Blob `store-sales/raw/<batch>/`. [`pipeline/bronze.py`](pipeline/bronze.py) reads them **back from Blob** and writes one document per raw row, as text, unchanged, to Cosmos `favorita_bronze`. It loads the rows in the project scope by default; use `--all-rows` / `?all_rows=true` for every row ([why](#scope-and-design-choices)). |
| **2. Bronze → Silver.** Pull from Bronze, clean, transform, feature-engineer, push to Silver | `POST /pipeline/silver` or `python -m pipeline.silver`. It reads bronze from Cosmos, then does:<br/>• **cleaning:** types, business rules, a quarantine with reasons, and missing values (Dec 25 re-inserted, oil gaps filled)<br/>• **feature engineering:** lags, rolling means, calendar, oil, holidays, store attributes, and the 70/20/10 split ([`pipeline/feature_table.py`](pipeline/feature_table.py))<br/>It writes the cleaned tables + the model table `features` to Cosmos `favorita_silver`. Encoding (OrdinalEncoder) and the target transform (log1p) sit inside the saved model Pipeline, so they run the same way at prediction time. Scaling isn't needed for tree models. |
| **3. Silver → ML → Gold.** Train on Silver; push metrics + validation predictions to Gold | `POST /pipeline/train` or `python train.py --from-silver --upload`. It reads `features` from Cosmos silver; validation picks the number of trees; test is scored once; the gate checks against the baseline. It writes the **metrics** document and **every validation and test prediction** (actual, predicted, baseline, error) to Cosmos `favorita_gold` ([`pipeline/gold.py`](pipeline/gold.py)), and publishes the model to Blob. |
| **4. FastAPI.** Endpoints that trigger ingestion/ETL/training, serve real-time predictions and query Gold | **Orchestrate** (admin): `POST /pipeline/ingest`, `/pipeline/silver`, `/pipeline/train`, `/pipeline/run`, with `GET /pipeline/jobs/{id}` and `/pipeline/status`. **Predict** (viewer/admin): `POST /predict`. **Query Gold** (viewer/admin): `GET /gold/metrics`, `GET /gold/predictions?split=&store_nbr=&family=`. See [`app/pipeline_api.py`](app/pipeline_api.py) and [`app/main.py`](app/main.py). |

## Architecture

Raw files land in **one Blob container**. The **bronze, silver and gold layers are Cosmos DB containers**, with one document per row. Each step reads the layer before it.

```mermaid
flowchart LR
    CSV["7 Kaggle CSV files"] -->|"POST /pipeline/ingest<br/>python -m pipeline.bronze"| RAW

    subgraph BLOB["Azure Blob Storage: container store-sales"]
        RAW["raw/&lt;batch&gt;/*.csv<br/>complete, byte for byte"]
        REG["models/&lt;version&gt;/<br/>model.joblib + metrics.json<br/>models/latest.json"]
    end

    subgraph COSMOS["Azure Cosmos DB: database day2_lab"]
        BR["favorita_bronze<br/>raw rows as text<br/>+ ingestion metadata"]
        SC["favorita_silver: cleaned<br/>typed tables<br/>+ quarantine with reasons"]
        SF["favorita_silver: features<br/>49,950-row model table<br/>lags, calendar, oil, holidays<br/>70/20/10 split"]
        GD["favorita_gold<br/>metrics + every validation<br/>and test prediction"]
        LOG["users · predictions log<br/>pipeline_jobs"]
    end

    RAW -->|"read back from Blob"| BR
    BR -->|"POST /pipeline/silver<br/>clean + validate"| SC
    SC -->|"feature engineering"| SF
    SF -->|"POST /pipeline/train"| TR{{"train + evaluate<br/>HistGradientBoosting<br/>gate: beat the median baseline"}}
    TR -->|"metrics + predictions"| GD
    TR -->|"gate passed: publish"| REG
    TR -.->|"gate failed: not published"| X["model rejected"]

    REG -->|"loaded at startup<br/>and after training"| API["FastAPI<br/>JWT login + roles"]
    API -->|"POST /predict"| LOG
    GD -->|"GET /gold/metrics<br/>GET /gold/predictions"| API
```

| Layer | Rules / checks | Code |
|---|---|---|
| Raw (Blob) | all 7 files present with the exact expected columns; stored byte for byte; never overwritten | `pipeline/bronze.py` |
| Bronze (Cosmos) | rows loaded as text, unchanged, plus `source_file`, `row_number`, `batch_id`, `ingested_at`; loaded count must equal the selected count; manifest written last | `pipeline/bronze.py` |
| Silver (Cosmos) | **Cleaning:** dates valid, store exists, sales and promotions numeric and ≥ 0, one row per date+store+family; failures become `quarantine_<table>` documents with a reason; Dec 25 re-inserted as closed days; oil gaps filled (the published value is kept too). **Features:** every history feature ≥ 16 days old, row budget, 70/20/10 split; stored rounded to 4 decimals with a sha256, read back in a fixed order and verified, so training is reproducible | `pipeline/silver.py`, `pipeline/feature_table.py` |
| Gold (Cosmos) | one version per training run, named after the model version: the metrics document (scores, gate, approval, lineage) and one prediction document per validation and test row | `pipeline/gold.py` |
| Model (Blob) | gate on test MAE; `metrics.json` carries lineage: bronze batch, silver version, features sha256, feature version, git commit, model sha256, approval | `train.py`, `app/registry.py` |

Where things live (`BACKEND` picks the mode):

| | `BACKEND=azure` (default) | `BACKEND=local` (tests, CI, offline) |
|---|---|---|
| Raw files | Blob container **`store-sales`**, under `raw/<batch>/` | `data/lake/raw/` |
| Layers | Cosmos DB **`favorita_bronze`, `favorita_silver`, `favorita_gold`** | `data/lake/<layer>/` |
| Model | Blob **`store-sales/models/<version>/`**, with `models/latest.json` pointing at the current version | `models/` folder |
| Users | Cosmos DB **`users`** (the same container and document shape as the Day 2 platform) | `users.json` |
| Prediction log, pipeline jobs | Cosmos DB **`predictions`**, **`pipeline_jobs`** | not logged / `data/lake/jobs/` |

The Cosmos database is `day2_lab` by default (shared with the Day 2 platform); set `COSMOS_DATABASE` to use another. Against **real Azure**, set `AZURE_STORAGE_CONNECTION_STRING`, `COSMOS_ENDPOINT` and `COSMOS_KEY` (see [`.env.example`](.env.example)). The code stays the same.

## Getting started

**Prerequisites:** Python 3.15, Docker Desktop, and the Kaggle data.

```bash
git clone https://github.com/Ameen-Sha-Cheerangan/store-sales-forecast-mlops.git
cd store-sales-forecast-mlops

# 1. Python environment
py -3.15 -m venv .venv                     # Linux/macOS: python3.15 -m venv .venv
.venv\Scripts\Activate.ps1                 # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dev.txt

# 2. Local Azure: Azurite (Blob) + Cosmos DB emulator. Wait ~1 minute for Cosmos.
docker compose up -d azurite cosmos        # or run everything in Docker: see "Docker" below

# 3. The raw data (not in the repo; train.csv is over GitHub's 100 MB limit)
#    Download the 7 CSVs from https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data
#    into ./store-sales-time-series-forecasting/   (or set RAW_DIR)

# 4. Start the API: the first admin (admin / admin123, dev only) is created in Cosmos
uvicorn app.main:app --reload              # http://127.0.0.1:8000/docs
```

On a fresh clone, the API starts only once a model is in the Blob registry. Either:
- publish the committed model first: `python -m app.registry upload`, or
- start offline: `BACKEND=local uvicorn app.main:app` (PowerShell: `$env:BACKEND="local"`).

**Run the pipeline** (about 20 minutes on the local emulator, which writes ~330 documents/s) in either of two ways:

```bash
# through the API (admin): ingest -> silver -> train in one background job
TOKEN=$(curl -s -X POST localhost:8000/auth/token -d "username=admin&password=admin123" | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")
curl -X POST localhost:8000/pipeline/run -H "Authorization: Bearer $TOKEN"     # uses ./store-sales-time-series-forecasting
curl localhost:8000/pipeline/jobs/<job_id> -H "Authorization: Bearer $TOKEN"   # status + result of each step

# or step by step from the command line
python -m pipeline.bronze                  # ~5 min: raw CSVs -> Blob -> Cosmos bronze
python -m pipeline.silver                  # ~8 min: cleaned tables + quarantine + feature table -> Cosmos silver
python train.py --from-silver --upload     # ~2 min: model -> Cosmos gold (metrics + predictions) -> Blob registry
```

**Browse the data:**
- **Cosmos DB:** the emulator's Data Explorer at http://localhost:1234.
- **Blob Storage:** VS Code's Azure extension → Attached Storage Accounts → Local Emulator → Blob Containers → `store-sales`. Azure Storage Explorer works too.
- **Terminal:** `python -m app.registry list` and `python -m app.users list`.

## API

Interactive docs at `/docs`. Log in with `POST /auth/token` (form fields), then send `Authorization: Bearer <token>`.

| Endpoint | Access | |
|---|---|---|
| `GET /`, `GET /health`, `GET /docs` | public | `/health` checks the model, Blob Storage and Cosmos DB |
| `POST /auth/token` | public | `username`, `password` → bearer token (HS256 JWT) |
| `GET /auth/me` | any valid token | role, and whether it can predict |
| `POST /predict`, `GET /model` | **viewer or admin** | a forecast for one store × family × day; the loaded model's metrics |
| `GET /predictions` | **admin** | the live request log in Cosmos (`?limit=`, `?username=`) |
| `POST /pipeline/ingest`, `/pipeline/silver`, `/pipeline/train`, `/pipeline/run` | **admin** | start a background job (202 + job id); one job at a time (409 otherwise). `ingest`/`run` accept the 7 CSVs as uploads; `ingest` takes `?all_rows=true` |
| `GET /pipeline/jobs`, `/pipeline/jobs/{id}`, `/pipeline/status` | **admin** | job status, result or error; the latest version of each layer and the model being served |
| `GET /gold/metrics`, `GET /gold/predictions` | **viewer or admin** | scores, gate and lineage of a training run; validation/test predictions (`?split=`, `?store_nbr=`, `?family=`, `?limit=`) |

```bash
curl -X POST localhost:8000/predict -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" -d @sample_request.json
# -> {"prediction": 9288.92}      (store 44, BEVERAGES, 2017-08-01; actual sales 10,808)
curl localhost:8000/gold/metrics -H "Authorization: Bearer $TOKEN"
curl "localhost:8000/gold/predictions?split=validation&store_nbr=44&family=BEVERAGES&limit=10" -H "Authorization: Bearer $TOKEN"
python -m app.users add vera --role viewer      # more users (stored in Cosmos)
```

How a `POST /predict` request is checked:

```mermaid
flowchart TD
    R["POST /predict"] --> T{"Bearer token<br/>present?"}
    T -- no --> E401a["401 Unauthorized"]
    T -- yes --> V{"Signature valid, not expired,<br/>user still in Cosmos?"}
    V -- no --> E401b["401 Unauthorized"]
    V -- yes --> ROLE{"Role is viewer<br/>or admin?"}
    ROLE -- no --> E403["403 Forbidden"]
    ROLE -- yes --> BODY{"29 fields present,<br/>typed and in range?"}
    BODY -- no --> E422["422 Unprocessable"]
    BODY -- yes --> P["model.predict, clip at 0"]
    P --> OK["200 {prediction}"]
    P -.->|"after the response"| L["log to Cosmos predictions"]
```

How a pipeline job runs through the API:

```mermaid
sequenceDiagram
    actor Admin
    participant API as FastAPI
    participant Jobs as Cosmos pipeline_jobs
    participant Blob as Blob store-sales
    participant Cosmos as Cosmos bronze / silver / gold
    Admin->>API: POST /pipeline/run (7 CSVs)
    API->>API: check token, admin role, file schemas
    API->>Jobs: job queued
    API-->>Admin: 202 {job_id, status_url}
    Note over API,Cosmos: runs in the background, one job at a time
    API->>Blob: land raw/BATCH/*.csv
    API->>Blob: read the files back
    API->>Cosmos: bronze rows
    API->>Cosmos: silver: cleaned tables + features
    API->>Cosmos: read silver features, train, evaluate
    API->>Cosmos: gold: metrics + predictions
    API->>Blob: publish models/VERSION/ (if the gate passed)
    API->>API: serve the new model
    API->>Jobs: job succeeded + result
    Admin->>API: GET /pipeline/jobs/{job_id}
    API-->>Admin: status, versions, test MAE, accuracy
    Admin->>API: GET /gold/predictions?split=validation
    API->>Cosmos: query gold
    API-->>Admin: actual vs predicted rows
```

**Auth.**
- **Roles:** the JWT/PBKDF2 login and the four roles (viewer < analyst < ingestor < admin) come from the Day 2 data platform. The code is copied into [`app/auth_core.py`](app/auth_core.py).
- **Role checks:** a user's role is read from Cosmos on every request, so a role change or deletion takes effect immediately.
- **Who can predict:** `/predict` is an allowlist (viewer or admin), not a minimum rank, so analysts and ingestors get 403.
- **Status codes:** 200 for a valid token and body; 401 for a missing, bad or expired token, or a deleted user; 403 for a role outside the allowlist; 422 for a missing, extra, wrongly typed or out-of-range field. Login is checked before the body.

**Startup checks.** The app refuses to start if any of these fail:
- it can reach Cosmos DB and download the model from Blob
- `model.joblib` and `metrics.json` exist
- the scikit-learn version matches the one used for training
- the model's features match [`pipeline/features.py`](pipeline/features.py)
- the model passed the gate

The registry also refuses to publish a model that failed the gate.

## Data and scope

Source: Kaggle "Store Sales – Time Series Forecasting". Download the files into `store-sales-time-series-forecasting/` (gitignored):

| File | Rows | Content |
|---|---|---|
| train.csv | 3,000,888 | daily sales + onpromotion per store × family, 2013-01-01 → 2017-08-15 |
| test.csv | 28,512 | the next 16 days, no sales |
| stores.csv | 54 | city, state, type, cluster |
| oil.csv | 1,218 | daily oil price (43 gaps, no weekends) |
| holidays_events.csv | 350 | national / regional / local holidays and events |
| transactions.csv | 83,488 | receipts per store per day (train period only) |
| sample_submission.csv | 28,512 | Kaggle submission format |

What profiling found ([`analysis/family_analysis.py`](analysis/family_analysis.py), results in `analysis/out/`):
- 1,782 series (54 stores × 33 families), and 31% of rows have zero sales.
- Dec 25 is missing every year, because stores are closed.
- Several families are only recorded from 2014.
- 8 stores open part-way through the period.

Decisions, all set in [`pipeline/scope.py`](pipeline/scope.py):
1. **Families:** the top 2 product families by total sales, GROCERY I and BEVERAGES (52% of all sales), in all 54 stores. The other 31 families are excluded.
2. **Row budget:** ~50k rows (`ROW_BUDGET = 50_000`), from `TRAIN_START = "2016-05-01"`. That's about 15 months, a full year of weekly, payday and holiday patterns. If there are more rows, the oldest dates are dropped first.
3. **No look-ahead:** every sales and oil feature is lagged by at least 16 days (the forecast horizon), so the model only uses values known on the day the forecast is made.
4. **Transactions aren't used,** because they aren't known for future dates.
5. **Model:** HistGradientBoostingRegressor on `log1p(sales)`. It fits 50k rows in seconds and handles categories and missing values natively.

## The model table (silver `features`)

| | |
|---|---|
| Rows | **49,950** (2 families × 54 stores), 33 columns, no missing values |
| Train (70%) | 2016-05-04 → 2017-03-27 · 328 days · 34,768 rows |
| Validation (20%) | 2017-03-28 → 2017-06-29 · 94 days · 10,106 rows |
| Test (10%) | 2017-06-30 → 2017-08-15 · 47 days · 5,076 rows |

| Group | Columns |
|---|---|
| Keys | `date`, `store_nbr`, `family` |
| Target | `sales` (units; fractional for items sold by weight) |
| Promotion | `onpromotion` |
| Sales history | `sales_lag16`, `sales_lag21`, `sales_lag28`, `sales_lag35`, `sales_roll7_lag16`, `sales_roll28_lag16`, `sales_same_dow_mean4` |
| Calendar | `day_of_week`, `day_of_month`, `month`, `is_weekend`, `is_payday` (15th and month end), `days_to_payday` |
| Oil | `oil_lag16`, `oil_ma28_lag16`, `oil_change_28d` |
| Holidays | `is_national_holiday`, `is_national_event`, `is_national_workday`, `is_regional_holiday`, `is_local_holiday`, `is_any_holiday` |
| Store | `city`, `state`, `store_type`, `store_cluster` |
| Info only (not features) | `store_closed_day`, `split` |

A local copy is committed at [`data/features/model_table.csv.gz`](data/features/model_table.csv.gz), with the row count after each step in `build_report.json`. `python -m pipeline.build_dataset` rebuilds it from the raw files with the same cleaning and feature code. It's identical to the silver table (same sha256).

```python
import pandas as pd
df = pd.read_csv("data/features/model_table.csv.gz", parse_dates=["date"])
train, valid, test = (df[df.split == s] for s in ("train", "validation", "test"))
```

## Results

How the splits are used:
- **Train (70%):** fits the preprocessing, the baseline and the model.
- **Validation (20%):** picks the number of trees. 800 were searched, and **218** gave the lowest validation MAE.
- **Test (10%):** scored once, by the final model. The gate uses that score.

**The gate:** test MAE must be below the deck's `DummyRegressor(strategy="median")` baseline, the same baseline every team uses. **Forecast accuracy** is reported as 1 − WAPE, the share of total units forecast correctly, because classification accuracy doesn't apply to regression.

| Test window (5,076 rows) | MAE | RMSE | R² | WAPE | Forecast accuracy |
|---|---|---|---|---|---|
| **Baseline (gate):** median = 3,141.5 units for every row | 1,882.6 | 2,867.7 | −0.137 | 0.455 | 54.5% |
| **Model** | **499.2** | **785.5** | **0.915** | **0.121** | **87.9%** |
| Reference only: 7-day mean (`sales_roll7_lag16`) | 887.3 | 1,356.7 | 0.746 | 0.214 | 78.6% |

| Validation window (10,106 rows) | MAE | RMSE | R² | Forecast accuracy |
|---|---|---|---|---|
| Baseline | 1,962.4 | 3,111.9 | −0.125 | 53.0% |
| Model | **570.6** | **1,052.0** | **0.871** | **86.3%** |
| Reference only: 7-day mean | 1,083.8 | 1,746.4 | 0.646 | 74.1% |

**What this means:**
- **Error size:** on the untouched test weeks, the forecast for a store and family is off by **499 units on average**. A typical row sells about 3,100–4,700 units.
- **Fit:** the model explains **91.5%** of the variation in sales.
- **Volume:** it gets **87.9%** of total sales volume right.
- **Against the baselines:** it cuts MAE by **73.5%** against the gate baseline, and by 43.7% against the 7-day mean.

Last run on the local emulators:

| Layer | Version | Contents |
|---|---|---|
| Raw + bronze | `20261202T105502Z` | 7 files in Blob; bronze documents: train 58,428 · transactions 28,555 · test 1,728 · sample_submission 1,728 · stores 54 · oil 1,218 · holidays 350 |
| Silver | `20261202T162948Z` | sales 58,536 (incl. 108 re-inserted Dec 25 rows) · stores 54 · transactions 28,555 · oil 1,704 days · holidays 350 · 0 quarantined · features 49,950 rows |
| Gold + model | `20261202T164049Z` | metrics + 15,182 predictions (validation 10,106 · test 5,076); model published to the Blob registry |

## Scope and design choices

These are deliberate deviations from a literal reading of the assignment, with the reasons:

- **Bronze holds the project's rows, not all 3 million.** The complete raw files are in Blob, byte for byte, and the bronze manifest records each file's total rows and sha256. Bronze then loads the rows the project uses (the 2 families from 2016-02-21, including lag history; the small tables in full). The local Cosmos emulator writes about 330 documents per second, so loading every row into bronze and silver would take 5–6 hours. `python -m pipeline.bronze --all-rows` or `POST /pipeline/ingest?all_rows=true` loads every row, for a real Cosmos account.
- **Encoding and scaling are in the model, not in Silver.** Silver stores human-readable cleaned values and features. The categorical encoding (OrdinalEncoder) and the log1p target transform are steps of the saved scikit-learn Pipeline, so the API applies exactly the same transformation to every request. Tree models don't need feature scaling.
- **Gold has validation *and* test predictions.** The assignment asks for validation predictions. Test predictions are stored as well, because the gate is scored on the untouched test window.
- **CI runs without Azure.** GitHub's runner has no emulators, so CI runs the same code with `BACKEND=local` (files instead of Blob and Cosmos). The Azure path, including a full pipeline run through the API, is covered by `pytest -m azure` against the emulators.

## Docker

### Everything in Docker Compose

[`docker-compose.yml`](docker-compose.yml) runs the whole project in containers. Every app service uses the same image; only the command differs.

```mermaid
flowchart LR
    AZ[("azurite<br/>Blob :10000")]
    CO[("cosmos<br/>emulator :8081")]
    IN["init<br/>wait for emulators,<br/>seed the model registry"]
    API["api<br/>FastAPI :8000"]
    subgraph P["pipeline (one-shot containers, start after init)"]
        I1["ingest<br/>raw CSV -> Blob -> bronze"] --> S1["silver<br/>clean + features"] --> T1["train<br/>gate -> gold + registry"]
    end
    AZ --- IN
    CO --- IN
    IN -->|"completed"| API
    IN -->|"completed"| I1
```

```bash
docker compose up -d --build                  # emulators -> init -> ingest -> silver -> train, plus the API
docker compose ps -a                          # ingest/silver/train: "Exited (0)" when done (~15-20 min)
docker compose logs -f ingest silver train    # watch the pipeline
docker compose restart api                    # serve the model the pipeline just published
docker compose up -d api                      # only emulators + init + API, without a pipeline run
docker compose logs -f api                    # follow a service
docker compose down                           # stop (data stays in the named volumes)
```

| Service | Command | What it does |
|---|---|---|
| `azurite`, `cosmos` | emulator images | Blob Storage and Cosmos DB, with data in named volumes |
| `init` | `python -m app.stack_init` | waits until both emulators answer; publishes the model baked into the image if the registry is empty, so the API can always start |
| `api` | `uvicorn app.main:app` | `/predict`, `/gold/*` and `/pipeline/*`. `POST /pipeline/run` runs the pipeline inside this container and reloads the model by itself |
| `ingest` | `python -m pipeline.bronze --raw /data/raw` | raw CSVs -> Blob `store-sales/raw/<batch>/` -> read back -> Cosmos `favorita_bronze` |
| `silver` | `python -m pipeline.silver` | bronze -> cleaned tables, quarantine, feature table -> Cosmos `favorita_silver` |
| `train` | `python train.py --from-silver --upload` | silver -> model + gate -> Cosmos `favorita_gold` + Blob registry |

- The containers reach the emulators by service name (`http://azurite:10000`, `http://cosmos:8081`), not `localhost`.
- The Kaggle folder `./store-sales-time-series-forecasting` is mounted read-only at `/data/raw`; it is never copied into the image.
- Ports are the same as the Day 2 data platform's emulators, so stop those first. To reuse their data, add `AZURITE_VOLUME=data_platform_azurite_data` and `COSMOS_VOLUME=data_platform_cosmos_data` to a `.env` file next to the compose file.
- Set `JWT_SECRET` and `BOOTSTRAP_ADMIN_PASSWORD` in `.env` for anything shared; the defaults are for local development only.

### The reference architecture, container by container

The architecture from class: the client's data goes to Blob, then one Docker container per stage moves it through bronze, silver and gold, and the model weights are served for prediction. The compose services map onto it one to one:

```mermaid
flowchart LR
    C["Client<br/>7 Kaggle CSVs"] -->|data| B[("Blob<br/>store-sales/raw/&lt;batch&gt;/")]
    B --> D1["Docker 1<br/>ingest"]
    D1 --> BR[("Bronze<br/>favorita_bronze")]
    BR -.-> D2["Docker 2<br/>silver"]
    D2 --> SI[("Silver<br/>favorita_silver")]
    SI -.-> D3["Docker 3<br/>train (ML)"]
    D3 --> GO[("Gold<br/>favorita_gold")]
    D3 -->|"model weights<br/>(Blob registry)"| P["predict<br/>api container"]
    D1 -. "completes, then" .-> D2
    D2 -. "completes, then" .-> D3
```

| Architecture | Compose service | Reads | Writes |
|---|---|---|---|
| Client → data → Blob | `ingest` (landing step), or `POST /pipeline/ingest` with uploads | the 7 CSVs | Blob `store-sales/raw/<batch>/`, byte for byte |
| Docker 1 → Bronze | `ingest` | the files **back from Blob** | Cosmos `favorita_bronze` |
| Docker 2 → Silver | `silver` | Cosmos bronze | Cosmos `favorita_silver` (clean tables, quarantine, features) |
| Docker 3 → ML → Gold | `train` | Cosmos silver | Cosmos `favorita_gold` (metrics + validation/test predictions) |
| Model weights → predict | `train` → `api` | Blob `models/<version>/model.joblib` | `/predict` responses, logged to Cosmos `predictions` |

Each container starts only after the previous one has finished successfully (`depends_on: condition: service_completed_successfully`). In this project the landing of the client's files and the bronze load run in the same `ingest` container: it uploads the CSVs to Blob, then loads bronze from the copy in Blob, never from the local files.

### The image on its own

```bash
docker build -t store-sales-api .

# against the emulators on this machine (inside a container, "localhost" is the container itself)
docker run --rm -p 8000:8000 -e JWT_SECRET=<long-random-string> \
  -e "AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;BlobEndpoint=http://host.docker.internal:10000/devstoreaccount1;" \
  -e COSMOS_ENDPOINT=http://host.docker.internal:8081 \
  store-sales-api

# offline: the model baked into the image, users from the env bootstrap admin
docker run --rm -p 8000:8000 -e BACKEND=local -e JWT_SECRET=<long-random-string> -e BOOTSTRAP_ADMIN_PASSWORD=<password> store-sales-api
```

**What's in the image** (~770 MB, mostly scikit-learn, SciPy and the Azure SDKs):
- the API code, the pipeline code (for `/pipeline/*`) and `train.py`
- the pinned packages
- the committed model in `models/`

It runs as a non-root user and has a health check. An allowlist `.dockerignore` keeps out the data, `.env`, `users.json` and any secrets. The emulator key above is the public, documented default.

## Monitoring (Prometheus + Grafana)

Docker Compose also starts the monitoring stack. Nothing has to be clicked: the Grafana data source and dashboard are provisioned from [`monitoring/`](monitoring/).

| Service | URL | Role |
|---|---|---|
| `prometheus` | http://localhost:9090 | scrapes the API's `/metrics` and the Pushgateway every 10 s, keeps 15 days |
| `pushgateway` | http://localhost:9091 | the pipeline containers run once and exit, so each pushes its outcome here when it finishes |
| `grafana` | http://localhost:3000 | dashboard **Store Sales Forecast** (home page). Anonymous viewing is on; `admin` / `admin` to edit (set `GRAFANA_ADMIN_PASSWORD` in `.env`) |

```mermaid
flowchart LR
    API["api<br/>GET /metrics"] -->|scraped every 10 s| PR[("Prometheus")]
    I["ingest"] -->|push on exit| PG["Pushgateway"]
    S["silver"] -->|push on exit| PG
    T["train"] -->|push on exit| PG
    PG -->|scraped| PR
    PR --> G["Grafana<br/>Store Sales Forecast"]
```

**What is measured**

| Metric | From | Meaning |
|---|---|---|
| `store_sales_model_info{version}`, `_test_mae`, `_baseline_mae`, `_r2`, `_forecast_accuracy_pct`, `_gate_passed` | API | the model being served, read at scrape time, so a reload after training shows at once |
| `store_sales_http_requests_total{method,route,status}` | API | traffic and errors per route (route templates such as `/pipeline/jobs/{job_id}`, never raw paths) |
| `store_sales_http_request_duration_seconds` | API | latency histogram, for p95 per route |
| `store_sales_predictions_total{family}`, `store_sales_prediction_units{family}` | API | forecasts served and the values returned |
| `store_sales_api_pipeline_jobs_total{step,status}`, `_duration_seconds` | API | pipeline jobs run through `/pipeline/*` |
| `store_sales_pipeline_step_success{step}`, `_duration_seconds`, `_last_run_timestamp_seconds`, `_last_success_timestamp_seconds` | Pushgateway | each `ingest` / `silver` / `train` container's last run |

**The dashboard** has four rows:
- **Serving model:** version, test MAE vs baseline MAE, forecast accuracy, R², gate PASSED/FAILED.
- **API traffic:** requests/s and p95 latency per route, responses by status, and refused requests (401, 403, 409, 422).
- **Predictions:** forecasts served, forecasts per minute and average forecast per family.
- **Pipeline:** last outcome, duration and time since last success of each step, and jobs run through the API.

`/metrics` needs no token so Prometheus can scrape it; it is published on 127.0.0.1 only, like every port in the compose file. A failed push never fails a pipeline step. To change a panel, edit [`monitoring/build_dashboard.py`](monitoring/build_dashboard.py) and run it; a test checks the JSON matches.

## Tests

```bash
pytest              # 92 tests, ~2 min, no Docker or Azure needed (BACKEND=local)
pytest -m azure     # 12 tests against the emulators, incl. the full pipeline through the API
pytest -m docker    # 6 tests: builds the image, calls the running container, checks the compose file
```

| Group | What it proves | File |
|---|---|---|
| Data | required columns, no missing target, 70/20/10 time order, `sales_lag16` really is 16 days old | `tests/test_data.py` |
| Lakehouse | bronze scope and schema checks, silver rules + quarantine, feature sha256, gold results, immutability | `tests/test_lakehouse.py` |
| Model | retraining on the sample beats the baseline, metrics complete, the artifact loads, startup refuses bad artifacts | `tests/test_model.py` |
| API + RBAC | 200 / 401 / 403 / 422, schema = features | `tests/test_api.py`, `tests/test_auth.py` |
| Pipeline API | upload 7 synthetic CSVs → ingest → silver → train → gold → served; `/gold/*` queries; admin only; failed jobs recorded | `tests/test_pipeline_api.py`, `tests/synthetic.py` |
| Azure | Blob raw files + registry, Cosmos layers, users, prediction log, the full pipeline through the API | `tests/test_azure.py` |
| Docker | image builds, model inside, no secrets, non-root, the container predicts; compose order and settings | `tests/test_docker.py` |
| Monitoring | `/metrics` counts requests and predictions, describes the serving model, uses route templates; pushes from the pipeline steps (and a dead Pushgateway never fails a step); dashboard queries only real metrics | `tests/test_monitoring.py` |

## CI (GitHub Actions)

[`.github/workflows/quality-gate.yml`](.github/workflows/quality-gate.yml) runs on every pull request to `main`:
1. **quality-gate:** installs the pinned packages, runs `pytest`, retrains on the sample, and uploads the evidence (JUnit XML, logs, metrics).
2. **docker-build:** runs only if step 1 passes. It runs `pytest -m docker` and uploads its evidence.

`main` is protected by the ruleset "main quality gate": a pull request is required, and both checks must pass before merging.

```mermaid
flowchart LR
    PR["Pull request to main"] --> QG["quality-gate job<br/>pytest: data, lakehouse, model,<br/>API/RBAC, pipeline API<br/>+ retrain on the sample"]
    QG -->|"passed"| DB["docker-build job<br/>build image, run container,<br/>/health + /predict"]
    QG -->|"failed"| SKIP["docker-build skipped"]
    DB -->|"passed"| GREEN["both checks green"]
    DB -->|"failed"| RED
    SKIP --> RED["merge blocked<br/>by the main ruleset"]
    GREEN --> MERGE["merge allowed"]
```

**Red → green demo:** set `GATE_MIN_IMPROVEMENT_PCT: "99"` in the workflow and push. Four model tests fail ("GATE FAIL: test MAE improvement 73.5% … required ≥ 99%"), `docker-build` is skipped and the merge is blocked. Set it back to `"0"`, push, and both jobs go green.
- **Recorded runs:** [red run](https://github.com/Ameen-Sha-Cheerangan/store-sales-forecast-mlops/actions/runs/46870159602) · [green run](https://github.com/Ameen-Sha-Cheerangan/store-sales-forecast-mlops/actions/runs/46870540097) · [PR #2](https://github.com/Ameen-Sha-Cheerangan/store-sales-forecast-mlops/pull/2)
- **Other ways to make it red:** remove a column from the sample (data test), rename a request field (API test), or drop a line from `requirements.txt` (Docker test).

## Repository layout

```
store-sales-forecast-mlops/
├── app/
│   ├── main.py              FastAPI app: /predict, /predictions, /model, /health; loads the model at startup
│   ├── pipeline_api.py      /pipeline/* (ingest, silver, train, run, jobs, status) and /gold/* endpoints
│   ├── schemas.py           typed request (one field per feature) and response {prediction}
│   ├── model.py             loads the model (Blob or models/) + startup checks
│   ├── registry.py          model registry in Blob Storage + `python -m app.registry`
│   ├── stack_init.py        Docker Compose start-up: wait for the emulators, seed the model registry
│   ├── metrics.py           Prometheus metrics + GET /metrics
│   ├── azure_clients.py     Blob Storage and Cosmos DB clients
│   ├── auth.py, auth_core.py   JWT + PBKDF2 login, role allowlist
│   ├── users.py             users in Cosmos (or users.json) + `python -m app.users`
│   └── config.py            settings from env / .env; BACKEND=azure|local
├── pipeline/
│   ├── scope.py             families, row budget, start date, 16-day horizon, 70/20/10 fractions
│   ├── lake.py              storage: raw files in the Blob container, layers as Cosmos documents (or data/lake/)
│   ├── bronze.py            raw CSVs -> Blob raw/ -> Cosmos bronze (unchanged)
│   ├── silver.py            Cosmos bronze -> Cosmos silver (cleaned tables, quarantine, feature table)
│   ├── feature_table.py     feature engineering (the only feature code) + store/load with sha256
│   ├── gold.py              gold results: metrics + validation/test predictions, and the /gold queries
│   ├── features.py          feature lists + target: the contract shared by train.py and the API
│   ├── build_dataset.py     local wrapper: raw -> cleaned + features (in memory) -> data/features/
│   └── telemetry.py         pipeline steps push their outcome to the Pushgateway
├── train.py                 silver features -> model (70/20/10, gate, lineage) -> gold results (+ Blob)
├── models/                  the committed model.joblib + metrics.json (used by tests and the image)
├── data/features/           local copy of the model table + build report
├── analysis/                family profiling script and its outputs
├── monitoring/              prometheus.yml, Grafana provisioning + dashboard, build_dashboard.py
├── tests/                   110 tests (see above), the CI sample, the synthetic raw-data generator
├── .github/workflows/quality-gate.yml
├── docker-compose.yml       the whole stack: emulators, init, API, pipeline steps, Prometheus, Grafana
├── Dockerfile, .dockerignore
├── requirements.txt, requirements-dev.txt   pinned packages
├── .env.example             every setting, with the emulator defaults
├── sample_request.json      a valid /predict body
└── pytest.ini
```

Not in the repo (gitignored): the raw Kaggle files, `.venv/`, `.env`, `users.json` and `data/lake/`.
