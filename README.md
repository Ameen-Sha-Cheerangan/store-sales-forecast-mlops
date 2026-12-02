# Day 3: Store Sales Demand Forecast

Day 3 extends the Day 2 data platform (FastAPI + Azurite Blob + Cosmos DB, bronze/silver/gold medallion pipeline) into a model-serving project. The course deck is `Day-3-Model-Serving-and-CI-Quality-Gates-v4.pptx`.

## Goal (from the deck)

Predict **sales for one store × product family × date** (supervised regression), so an inventory manager can plan stock.

- **70/20/10 split** on **unique dates**, time-ordered: train < validation < test, asserted in code.
- The model must **beat the baseline on MAE** (quality gate). The baseline is the deck's `DummyRegressor(strategy="median")`, the same for every team. Also report RMSE and R².
- Save one scikit-learn `Pipeline` (preprocessing + model) as `model.joblib`, with `metrics.json` beside it.
- Serve it on JWT-protected `POST /predict`, reusing the Day 2 auth and roles. Tests cover 200, 401, 403 and 422.
- Package it as a Docker image. A GitHub Actions quality gate blocks the merge on failure, and a red → green failure run is part of the demo.

## Source data

Kaggle "Store Sales – Time Series Forecasting" (Favorita, Ecuador), in `store-sales-time-series-forecasting/`:

| File | Rows | Content |
|---|---|---|
| train.csv | 3,000,888 | daily sales + onpromotion per store × family, 2013-01-01 → 2017-08-15 |
| test.csv | 28,512 | the next 16 days, no sales |
| stores.csv | 54 | city, state, type, cluster |
| oil.csv | 1,218 | daily oil price (43 gaps, no weekends) |
| holidays_events.csv | 350 | national / regional / local holidays and events |
| transactions.csv | 83,488 | receipts per store per day (train period only) |

Things found while profiling:
- There are 1,782 series (54 stores × 33 families), and 31% of rows have zero sales.
- Dec 25 is missing every year (stores closed).
- Several families are only recorded from 2014-01-01.
- 8 stores open part-way through the period.

## Decisions

1. **Scope: the top 2 product families by total sales, GROCERY I and BEVERAGES** (52% of all sales; same ranking as the trainer's EDA chart), in all 54 stores. They're sold daily in every store, so there's plenty of signal. The scope was cut from the top 10 families (3 lakh rows) to ~50k rows so that all three medallion layers fit in the local Cosmos DB emulator, which writes ~330 documents/s. **The other 31 families are excluded.**
2. **Row budget: ~50k rows.** Set as `ROW_BUDGET = 50_000` with `TRAIN_START = "2016-05-01"`, which gives about 15 months, enough for a full year of weekly, payday and holiday patterns. If more rows are available, the oldest dates are dropped first.
3. **Window starts in May 2016.** Earlier dates are used only as history for the lag features, not as training rows.
4. **No look-ahead.** Every sales and oil feature is lagged by at least 16 days (the forecast horizon), so the model uses only values already known on the day the forecast is made.
5. **Transactions are not used.** They are not available for future dates.
6. **Model choice: HistGradientBoostingRegressor** (trained on `log1p(sales)`). It fits 300k rows in ~10 s on a laptop, so Colab isn't needed. RandomForest was ~10× slower.

## Medallion architecture: one Blob container, the layers in Cosmos DB

Raw files land in **one Blob container**. The **bronze, silver and gold layers are Cosmos DB containers**, with one document per row. Each step reads the layer before it from Cosmos, and **the model is trained from silver**.

```
Kaggle CSVs ─► BLOB  store-sales/raw/<batch>/*.csv          the 7 files, complete and byte-for-byte (landing zone)
                │  python -m pipeline.bronze
                ▼
            COSMOS favorita_bronze   one document per raw row, text unchanged + source_file, row_number,
                │                    batch_id, ingested_at          (pk: <file>|<store_nbr>)
                │  python -m pipeline.silver
                ▼
            COSMOS favorita_silver   typed sales, stores, transactions, oil, holidays
                │                    + quarantine_<table> rows with a reason        (pk: sales|<store_nbr>, ...)
                │  python train.py --from-silver --upload
                ▼
            COSMOS favorita_gold     leakage-safe feature rows (49,950) + model metrics     (pk: store|<store_nbr>)
                │                    -> model trained on exactly these rows (70/20/10, gate on test)
                ▼
            BLOB  store-sales/models/<version>/model.joblib + metrics.json   (registry; too big for a document)
SERVING ─► FastAPI (JWT) loads the model from Blob; Cosmos also holds `users` and `predictions`
```

**Scope.** Cosmos holds the project's ~50k row dataset, never the full 3 million rows:
- `train.csv` rows for the 2 model families, from 2016-02-21, which adds the 70 days of lag history before 2016-05-01.
- `transactions.csv` rows from the same date.
- `test.csv` and `sample_submission.csv` rows for the 2 families.
- `stores.csv`, `oil.csv` and `holidays_events.csv` in full.

The complete raw files stay in Blob, and the bronze manifest records each file's total rows, its rows in scope, and its sha256.

| Layer | Rules / checks | Code |
|---|---|---|
| Raw (Blob) | all 7 files present with the exact expected columns; stored byte for byte; never overwritten | `pipeline/bronze.py` |
| Bronze (Cosmos) | rows in scope loaded as text, unchanged; loaded count must equal the in-scope count; manifest written last | `pipeline/bronze.py` |
| Silver (Cosmos) | dates valid, store exists, sales and promotions numeric and ≥ 0, one row per date+store+family; failures become `quarantine_<table>` documents with a reason; Dec 25 re-inserted as closed days; oil gaps filled (published value kept); row counts checked against the manifest | `pipeline/silver.py` |
| Gold (Cosmos) | the 2 model families, features ≥ 16 days old, row budget, 70/20/10 split; stored rounded to 4 decimals with a sha256; read back in a fixed order and verified, so the model trains on exactly what gold holds | `pipeline/gold.py` |
| Model | gate on test MAE; `metrics.json` (also stored in gold) carries lineage: bronze batch, silver version, gold version + sha256, feature version, git commit, model sha256, approval | `train.py` |

Why the full data isn't in Cosmos: the local Cosmos emulator writes about 330 documents per second, so 6 million rows would take 5–6 hours. The ~50k scope (about 90k bronze and 90k silver documents) loads in about 15 minutes in total.

Current run:

| Layer | Version | Contents |
|---|---|---|
| Raw + Bronze | `20261202T105502Z` | 7 files in Blob (`train.csv` 3,000,888 rows, 121.8 MB). Bronze documents: train 58,428 · transactions 28,555 · test 1,728 · sample_submission 1,728 · stores 54 · oil 1,218 · holidays 350 |
| Silver | `20261202T105951Z` | sales 58,536 (58,428 + 108 re-inserted Dec 25 rows) · stores 54 · transactions 28,555 · oil 1,704 days · holidays 350 · **0 quarantined** |
| Gold | `20261202T110335Z` | 49,950 feature documents × 33 columns, identical to the local `data/gold` table |
| Model | `20261202T110614Z` | test MAE 499.2, forecast accuracy 87.9%, gate passed, `latest` in the registry |

The local wrapper `python -m pipeline.build_dataset` runs the same silver rules and gold code in memory on the full raw files and writes `data/gold/`. That copy is used for quick work and to cut the CI sample. Both paths give the same 49,950-row table.

## The model table (gold)

| | |
|---|---|
| Rows | **49,950** (2 families × 54 stores), 33 columns, no missing values |
| Train (70%) | 2016-05-04 → 2017-03-27 · 328 days · 34,768 rows (`split = "train"`) |
| Validation (20%) | 2017-03-28 → 2017-06-29 · 94 days · 10,106 rows (`split = "validation"`) |
| Test (10%) | 2017-06-30 → 2017-08-15 · 47 days · 5,076 rows (`split = "test"`) |
| Size | ~2.1 MB gzipped CSV |

Columns (target is `sales`):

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

What the build does:
- Re-inserts the missing Dec 25 rows as sales 0.
- Drops store rows from before each store opened.
- Forward-fills oil over weekends and gaps.
- Holidays:
  - Moved holidays count on the day they were moved to.
  - National holidays apply to all stores, regional ones to stores in that state, local ones to stores in that city.

`data/gold/build_report.json` records the row count after each step and the split dates.

## Result (`python train.py --from-silver`, 70/20/10 split)

How the three splits are used:
- **train (70%):** fits the preprocessing, the baseline and the model.
- **validation (20%):** chooses the number of trees. 800 were searched, and **218** gave the lowest validation MAE.
- **test (10%):** the final model is scored once on it, and the gate uses that score.

**Forecast accuracy.** This is regression, so classification accuracy doesn't apply. Retail forecasting reports accuracy as **1 − WAPE**: the share of total units sold that the forecast got right.

| Test window (2017-06-30 → 2017-08-15, 5,076 rows) | MAE | RMSE | R² | WAPE | **Forecast accuracy** |
|---|---|---|---|---|---|
| **Baseline (gate):** `DummyRegressor(strategy="median")`, 3,141.5 units for every row | 1,882.6 | 2,867.7 | −0.137 | 0.455 | 54.5% |
| **Model:** Pipeline (ColumnTransformer + HistGradientBoosting on `log1p(sales)`) | **499.2** | **785.5** | **0.915** | **0.121** | **87.9%** |
| Reference only: 7-day mean (`sales_roll7_lag16`) | 887.3 | 1,356.7 | 0.746 | 0.214 | 78.6% |

| Validation window (2017-03-28 → 2017-06-29, 10,106 rows) | MAE | RMSE | R² | Forecast accuracy |
|---|---|---|---|---|
| Baseline | 1,962.4 | 3,111.9 | −0.125 | 53.0% |
| Model | **570.6** | **1,052.0** | **0.871** | **86.3%** |
| Reference only: 7-day mean | 1,083.8 | 1,746.4 | 0.646 | 74.1% |

In plain terms: on the untouched test weeks, the model's daily forecast for a store and family is off by **499 units on average**. These two families are large: a typical row sells about 3,100–4,700 units. The model explains **91.5%** of the variation in sales (R²) and gets **87.9%** of total sales volume right, where the median baseline gets 54.5%. It cuts test MAE by **73.5%** against the gate baseline, and by 43.7% against the 7-day mean.

## Files

```
day 3/
  README.md                      this summary
  pipeline/scope.py              families, row budget, start date, horizon, 70/20/10 split fractions
  pipeline/lake.py               storage: raw files in the one Blob container, layers as Cosmos documents (or data/lake/)
  pipeline/bronze.py             raw CSVs -> Blob raw/ (complete) -> Cosmos bronze (rows in scope, unchanged)
  pipeline/silver.py             Cosmos bronze -> Cosmos silver (typed tables, rules, quarantine)
  pipeline/gold.py               silver -> gold features (the only feature code); Cosmos write/read with sha256
  pipeline/build_dataset.py      local wrapper: raw -> silver (in memory) -> data/gold/
  pipeline/features.py           feature lists + target: the contract shared by train.py and the API
  analysis/family_analysis.py    profiles all 33 families -> analysis/out/*.csv
  analysis/out/family_profile.csv
  analysis/out/row_budget.csv
  data/gold/model_table.csv.gz   the shared dataset
  data/gold/build_report.json
  train.py                       --from-silver: silver -> gold -> model; 70/20/10, gate, lineage -> models/ (+ Blob)
  models/                        output of train.py
  app/main.py                    FastAPI app: /predict, /predictions, /model, /health; loads the model at startup
  app/schemas.py                 typed request (one field per feature) and response {prediction}
  app/model.py                   loads the model (Blob or models/) + startup checks: sklearn version, features, gate
  app/registry.py                model registry in Azure Blob Storage + `python -m app.registry` CLI
  app/azure_clients.py           Blob Storage and Cosmos DB clients (same approach as Day 2)
  app/auth.py, app/auth_core.py  Day 2 JWT + PBKDF2 code, role allowlist for /predict
  app/users.py                   users in Cosmos DB (shared with Day 2) or users.json + `python -m app.users` CLI
  app/config.py                  settings from env / .env (see .env.example); BACKEND=azure|local
  requirements.txt               pinned runtime packages (requirements-dev.txt adds pytest, httpx)
  sample_request.json            a valid /predict body (store 44, BEVERAGES, 2017-08-01)
  Dockerfile, .dockerignore      serving image; .dockerignore is an allowlist
  pytest.ini                     test settings; Docker tests only run with `-m docker`
  tests/data/sample_model_table.csv.gz   the full 49,950-row gold table (small enough for CI to retrain in ~10 s)
  tests/test_data.py             DATA gate: columns, no missing target, 70/20/10 time order, lag16 really 16 days old
  tests/test_lakehouse.py        scope, bronze checks, silver rules + quarantine, gold sha256, immutability
  tests/test_model.py            MODEL gate: retrain on sample beats baseline, metrics complete, artifact loads
  tests/test_auth.py, test_api.py   API + RBAC gate: 200 / 401 / 403 / 422, schema = features
  tests/test_docker.py           DOCKER gate: image builds, artifact inside, no secrets, container predicts
  tests/test_azure.py            AZURE: registry, raw in Blob + layers in Cosmos, users, prediction log (needs emulators)
  .github/workflows/quality-gate.yml   CI: quality-gate job, then docker-build job
```

Load the local gold copy:

```python
import pandas as pd
df = pd.read_csv("data/gold/model_table.csv.gz", parse_dates=["date"])
train, valid, test = (df[df.split == s] for s in ("train", "validation", "test"))
```

## Azure: where things live

Day 3 uses the same local Azure services as Day 2: **Azurite** (Blob Storage) and the **Cosmos DB emulator**, started by Day 2's `docker-compose.yml`. The `BACKEND` setting picks the mode:

| | `BACKEND=azure` (default) | `BACKEND=local` (tests, CI, offline) |
|---|---|---|
| Raw files | the one Blob container **`store-sales`**, under `raw/<batch>/` | `data/lake/raw/` |
| Layers | Cosmos DB **`day2_lab` → `favorita_bronze`, `favorita_silver`, `favorita_gold`** (one document per row) | `data/lake/<layer>/` |
| Model | Downloaded at startup from **`store-sales/models/<version>/`** (`model.joblib` + `metrics.json`), with `models/latest.json` pointing at the current version | `models/` folder |
| Users | Cosmos DB **`day2_lab` → `users`**, the same container and document shape as Day 2, so Day 2 users can log in here | `users.json` |
| Predictions | Every `/predict` call is logged to Cosmos DB **`day2_lab` → `predictions`** (user, time, model version, inputs, result) | not logged |

- **Where to look:** Cosmos Data Explorer at http://localhost:1234 → `day2_lab` → `favorita_bronze` / `favorita_silver` / `favorita_gold`. For Blob, use the Azure extension in VS Code: Azure icon → Workspace → Attached Storage Accounts → Local Emulator → Blob Containers → `store-sales` (click ↻ first).
- **Real Azure:** set `AZURE_STORAGE_CONNECTION_STRING`, `COSMOS_ENDPOINT` and `COSMOS_KEY` to your Azure account (see `.env.example`). The code stays the same.

## Run the API

```bash
# 1. start the Azure emulators (once; they keep running)
cd "../day 2 Local Azure-style Data platform/data_platform" && docker compose up -d && cd -

# 2. the lakehouse: bronze -> silver -> (train from silver) gold -> model -> registry
python -m pipeline.bronze                         # ~5 min: raw CSVs into Blob, rows in scope into Cosmos bronze
python -m pipeline.silver                         # ~5 min: typed rows + quarantine into Cosmos silver
python train.py --from-silver --upload            # ~4 min: gold rows into Cosmos, model into Blob store-sales/models/
python -m app.registry list                       # model versions in the registry

# 3. users live in Cosmos (the bootstrap admin is created at startup)
python -m app.users add vera --role viewer
python -m app.users list

# 4. serve
uvicorn app.main:app --reload                     # docs at http://127.0.0.1:8000/docs
```

Without Azure: `python train.py`, then `BACKEND=local uvicorn app.main:app --reload` (PowerShell: `$env:BACKEND="local"`).

Get a token, then predict (`sample_request.json` is store 44, BEVERAGES, 2017-08-01; actual sales were 10,808):

```bash
TOKEN=$(curl -s -X POST localhost:8000/auth/token -d "username=admin&password=admin123" | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")
curl -X POST localhost:8000/predict -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" -d @sample_request.json
# -> {"prediction": 9288.92}
curl localhost:8000/predictions -H "Authorization: Bearer $TOKEN"     # the Cosmos prediction log (admin)
```

| Endpoint | Access | |
|---|---|---|
| `GET /`, `GET /health`, `GET /docs` | public | `/health` checks the model, Blob Storage and Cosmos DB |
| `POST /auth/token` | public | form fields `username`, `password` → bearer token (Day 2 format) |
| `GET /auth/me` | any valid token | shows role and whether it can predict |
| `POST /predict`, `GET /model` | **viewer or admin** (`PREDICT_ROLES`) | analyst / ingestor → 403 |
| `GET /predictions` | **admin** | latest predictions from Cosmos DB (`?limit=`, `?username=`) |

Auth decisions:
- **Same as Day 2:** the JWT and password-hashing code, the roles and the login form are all Day 2's. Users are in the same Cosmos container. The role is read from Cosmos on every request, so a role change or deletion takes effect immediately. Use the same `JWT_SECRET` as Day 2 and Day 2 tokens work here too.
- **Who can predict:** the deck makes `/predict` an allowlist (viewer or admin), not a minimum rank.

Status codes: 200 (valid token + valid body), 401 (missing / bad / expired token, or deleted user), 403 (role not in the allowlist), 422 (missing, extra, wrongly typed or out-of-range field, e.g. a family outside the 2 model families). Auth is checked before the body, so a request with no token and a bad body gets 401.

The app does not start if:
- it cannot reach Cosmos DB, or cannot download the model from Blob Storage (`BACKEND=azure`)
- `model.joblib` or `metrics.json` is missing
- the scikit-learn version differs from the one used for training
- the model's features differ from `pipeline/features.py`
- the model failed the baseline gate

The registry also refuses to publish a model that failed the gate.

## Docker

```bash
docker build -t store-sales-api .

# With Azure (the emulators on your machine; inside a container "localhost" is the container itself,
# so point at host.docker.internal):
docker run --rm -p 8000:8000 -e JWT_SECRET=<long-random-string> \
  -e "AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;BlobEndpoint=http://host.docker.internal:10000/devstoreaccount1;" \
  -e COSMOS_ENDPOINT=http://host.docker.internal:8081 \
  store-sales-api

# Without Azure (uses the model baked into the image and the env bootstrap admin):
docker run --rm -p 8000:8000 -e BACKEND=local -e JWT_SECRET=<long-random-string> -e BOOTSTRAP_ADMIN_PASSWORD=<password> store-sales-api
```

The image (~770 MB, mostly scikit-learn/scipy and the Azure SDKs) has only the API code, pinned packages and `models/` (the fallback for `BACKEND=local`). It runs as a non-root user and has a health check. No data, `.env`, `users.json` or secret is copied in.

## Tests

```bash
pytest              # data, lakehouse, model, API/RBAC: 61 tests, ~50 s, no Docker or Azure needed (BACKEND=local)
pytest -m azure     # Blob raw + registry, Cosmos layers, users, prediction log: 11 tests (needs the emulators)
pytest -m docker    # builds the image and tests the running container: 5 tests
```

## CI (GitHub Actions)

`.github/workflows/quality-gate.yml` runs on every pull request to `main`:
The runner has no Azure emulators, so CI uses `BACKEND=local`. The Azure path is covered by `pytest -m azure` on your machine.

1. **quality-gate:** installs the pinned packages, runs `pytest`, retrains on the sample, and uploads the evidence (JUnit XML, logs, metrics).
2. **docker-build:** runs only if step 1 passes. It runs `pytest -m docker` and uploads its evidence.

`main` is protected by the ruleset "main quality gate": a pull request is required, and both `quality-gate` and `docker-build` must pass before merging.

**Red → green demo (slide 24):** set `GATE_MIN_IMPROVEMENT_PCT: "99"` in the workflow and push. Four model tests fail ("GATE FAIL: test MAE improvement 73.5% … required ≥ 99%") and `docker-build` is skipped. Set it back to `"0"`, push, and both jobs go green. Other ways to make it red: remove a column from the sample (data test), change a request field (API test), or remove a line from `requirements.txt` (Docker test).

Commit `models/model.joblib` and `models/metrics.json`: the API tests and the Docker image use them. The raw Kaggle files are gitignored (`train.csv` is over GitHub's 100 MB limit).

## Next steps (deck slides 11–27)

1. ~~`train.py`~~ **done**: trains from silver; 70/20/10; test MAE 499.2 vs `DummyRegressor(median)` 1,882.6 (forecast accuracy 87.9%); exits 1 if the gate fails.
2. ~~FastAPI `POST /predict`~~ **done**: see "Azure" and "Run the API". Users in Cosmos DB, model from Blob Storage, predictions logged to Cosmos.
3. ~~Dockerfile + `.dockerignore`~~ **done**: see "Docker".
4. ~~pytest~~ **done**: 77 tests (four gate groups + lakehouse + Azure); see "Tests".
5. ~~GitHub Actions~~ **done**: [PR #2](https://github.com/Ameen-Sha-Cheerangan/store-sales-forecast-mlops/pull/2) merged into `main`, which the "main quality gate" ruleset protects (a PR is required, and `quality-gate` + `docker-build` must pass). [Red run](https://github.com/Ameen-Sha-Cheerangan/store-sales-forecast-mlops/actions/runs/46870159602): gate raised to 99%, so `quality-gate` failed (4 model tests), `docker-build` was skipped and the merge was blocked. [Green run](https://github.com/Ameen-Sha-Cheerangan/store-sales-forecast-mlops/actions/runs/46870540097): both checks passed.
