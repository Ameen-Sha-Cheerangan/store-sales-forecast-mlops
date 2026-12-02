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

1. **Scope: the top 10 product families by total sales** (higher sales = more signal, same ranking as the trainer's EDA chart). The model covers GROCERY I, BEVERAGES, PRODUCE, CLEANING, DAIRY, BREAD/BAKERY, POULTRY, MEATS, PERSONAL CARE and DELI. Together they are 93% of all sales, and every store sells them daily. **The other 23 families are excluded.**
2. **Row budget: ~3 lakh rows** (course requirement). Set as `ROW_BUDGET = 300_000`. If more rows are available, the oldest dates are dropped first.
3. **Window starts in 2016.** 2013–2015 is used only as history for lag features, not as training rows.
4. **No look-ahead.** Every sales and oil feature is lagged by at least 16 days (the forecast horizon), so the model uses only values already known on the day the forecast is made.
5. **Transactions are not used.** They are not available for future dates.
6. **Model choice: HistGradientBoostingRegressor** (trained on `log1p(sales)`). It fits 300k rows in ~10 s on a laptop, so Colab isn't needed. RandomForest was ~10× slower.

## Medallion lakehouse (deck slide 4)

Blob Storage holds the governed layers, and Cosmos DB holds only the small serving projection. **The model is trained from silver.**

```
raw Kaggle CSVs ──python -m pipeline.bronze──► BRONZE  blob bronze/favorita/<batch>/
                                                 7 original CSVs, unchanged + manifest.json (schema check, sha256, rows, time)
                ──python -m pipeline.silver──► SILVER  blob silver/favorita/<version>/
                                                 typed sales, stores, transactions, oil, holidays + quarantine/ (rejected rows + reason)
                ──python train.py --from-silver──► GOLD  blob gold/favorita/features/<version>/model_table.csv.gz
                                                 leakage-safe features + build_report.json (lineage)
                                               ► model trained on that gold version, 70/20/10 split, gate on test
                                               ► gold/favorita/metrics/<version>/metrics.json
                                               ► models/store-sales/<version>/model.joblib (registry, --upload)
SERVING ──► FastAPI (JWT) loads the model from Blob; Cosmos DB holds users + one document per prediction
```

| Layer | Rules / checks | Code |
|---|---|---|
| Bronze | all 7 files present, exact expected columns; bytes stored unchanged; never overwritten | `pipeline/bronze.py` |
| Silver | dates valid, store exists, sales and promotions numeric and ≥ 0, one row per date+store+family; failures go to `quarantine/` with a reason; Dec 25 re-inserted as closed days; oil gaps filled (published value kept); checksums verified against bronze | `pipeline/silver.py` |
| Gold | top 10 families, features ≥ 16 days old, row budget, 70/20/10 split; the model trains on exactly the stored gold bytes | `pipeline/gold.py` |
| Model | gate on test MAE; metrics carry lineage: bronze batch, silver version, gold version + sha256, feature version, git commit, model sha256, approval | `train.py` |

Current run:

| Layer | Version | Contents |
|---|---|---|
| Bronze | `20261202T095446Z` | 7 files; `train.csv` is 3,000,888 rows (121.8 MB) |
| Silver | `20261202T095520Z` | sales 3,008,016 rows (3,000,888 + 7,128 re-inserted Dec 25 rows), stores 54, transactions 83,488, oil 1,704 days, holidays 350; **0 rows quarantined** |
| Gold | `20261202T095650Z` | 299,570 rows × 33 columns, identical to the local `data/gold` table |
| Model | `20261202T095736Z` | test MAE 180.7, gate passed, `latest` in the registry |

The local wrapper `python -m pipeline.build_dataset` runs the same silver rules and gold code in memory and writes `data/gold/` (used for quick work and to cut the CI sample). Both paths give identical tables.

## The model table (gold)

| | |
|---|---|
| Rows | **299,570** (10 families × 54 stores), 33 columns, no missing values |
| Train (70%) | 2016-01-31 → 2017-02-27 · 394 days · 208,820 rows (`split = "train"`) |
| Validation (20%) | 2017-02-28 → 2017-06-20 · 113 days · 60,510 rows (`split = "validation"`) |
| Test (10%) | 2017-06-21 → 2017-08-15 · 56 days · 30,240 rows (`split = "test"`) |
| Size | ~12.8 MB gzipped CSV |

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

## Result (`python train.py --from-silver`)

How the three splits are used:
- **train (70%):** fits the preprocessing, the baseline and the model.
- **validation (20%):** chooses the number of trees. 800 were searched, and **89** gave the lowest validation MAE (232.5).
- **test (10%):** the final model is scored once on it, and the gate uses that score.

| Test window (2017-06-21 → 2017-08-15, 30,240 rows) | MAE | RMSE | R² | WAPE |
|---|---|---|---|---|
| **Baseline (gate):** `DummyRegressor(strategy="median")`, 610.7 units for every row | 1,162.5 | 2,205.4 | −0.173 | 0.798 |
| **Model:** Pipeline (ColumnTransformer + HistGradientBoosting on `log1p(sales)`) | **180.7** | **426.1** | **0.956** | **0.124** |
| Reference only: 7-day mean (`sales_roll7_lag16`) | 345.2 | 732.5 | 0.871 | 0.237 |

The model cuts test MAE by **84.5%** against the gate baseline, and by 47.7% against the 7-day mean. On validation the model scores MAE 232.5, against the baseline's 1,221.5.

## Files

```
day 3/
  README.md                      this summary
  pipeline/scope.py              families, row budget, start date, horizon, 70/20/10 split fractions
  pipeline/lake.py               read/write the bronze, silver, gold layers (Blob containers, or data/lake/ locally)
  pipeline/bronze.py             raw CSVs -> bronze (unchanged + manifest, schema checks)
  pipeline/silver.py             bronze -> silver (typed tables, rules, quarantine)
  pipeline/gold.py               silver -> gold features (the only feature code)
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
  tests/data/sample_model_table.csv.gz   5 stores (one per store type), 28,150 rows, for fast CI training
  tests/test_data.py             DATA gate: columns, no missing target, 70/20/10 time order, lag16 really 16 days old
  tests/test_lakehouse.py        bronze checks, silver rules + quarantine, lineage, checksums, immutability
  tests/test_model.py            MODEL gate: retrain on sample beats baseline, metrics complete, artifact loads
  tests/test_auth.py, test_api.py   API + RBAC gate: 200 / 401 / 403 / 422, schema = features
  tests/test_docker.py           DOCKER gate: image builds, artifact inside, no secrets, container predicts
  tests/test_azure.py            AZURE: registry, Cosmos users, prediction log, bronze/silver in Blob (needs emulators)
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
| Lake layers | Blob containers **`bronze`**, **`silver`**, **`gold`** (prefix `favorita/`), the same container names as Day 2 | `data/lake/` folder |
| Model | Downloaded at startup from Blob container **`models`**: `store-sales/<version>/model.joblib` + `metrics.json`, with `store-sales/latest.json` pointing at the current version | `models/` folder |
| Users | Cosmos DB **`day2_lab` → `users`**, the same container and document shape as Day 2, so Day 2 users can log in here | `users.json` |
| Predictions | Every `/predict` call is logged to Cosmos DB **`day2_lab` → `predictions`** (user, time, model version, inputs, result) | not logged |

- **Where to look:** Cosmos Data Explorer at http://localhost:1234. For Blob, use the Azure extension in VS Code: Azure icon → Workspace → Attached Storage Accounts → Local Emulator → Blob Containers → `models` (click ↻ first).
- **Real Azure:** set `AZURE_STORAGE_CONNECTION_STRING`, `COSMOS_ENDPOINT` and `COSMOS_KEY` to your Azure account (see `.env.example`). The code stays the same.

## Run the API

```bash
# 1. start the Azure emulators (once; they keep running)
cd "../day 2 Local Azure-style Data platform/data_platform" && docker compose up -d && cd -

# 2. the lakehouse: bronze -> silver -> (train from silver) gold -> model -> registry
python -m pipeline.bronze                         # ~15 s: 7 raw CSVs into blob `bronze`
python -m pipeline.silver                         # ~35 s: typed tables + quarantine into blob `silver`
python train.py --from-silver --upload            # ~60 s: gold features + metrics into `gold`, model into `models`
python -m app.registry list                       # versions in the `models` container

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
# -> {"prediction": 8527.19}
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

Status codes: 200 (valid token + valid body), 401 (missing / bad / expired token, or deleted user), 403 (role not in the allowlist), 422 (missing, extra, wrongly typed or out-of-range field, e.g. a family outside the top 10). Auth is checked before the body, so a request with no token and a bad body gets 401.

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
pytest              # data, lakehouse, model, API/RBAC: 56 tests, ~30 s, no Docker or Azure needed (BACKEND=local)
pytest -m azure     # Blob layers + registry, Cosmos users, prediction log: 11 tests (needs the emulators)
pytest -m docker    # builds the image and tests the running container: 5 tests
```

## CI (GitHub Actions)

`.github/workflows/quality-gate.yml` runs on every pull request to `main`:
The runner has no Azure emulators, so CI uses `BACKEND=local`. The Azure path is covered by `pytest -m azure` on your machine.

1. **quality-gate:** installs the pinned packages, runs `pytest`, retrains on the sample, and uploads the evidence (JUnit XML, logs, metrics).
2. **docker-build:** runs only if step 1 passes. It runs `pytest -m docker` and uploads its evidence.

In the GitHub branch rule, make `docker-build` a required check so a red run blocks the merge.

**Red → green demo (slide 24):** set `GATE_MIN_IMPROVEMENT_PCT: "99"` in the workflow and push. The model tests fail ("GATE FAIL: test MAE improvement 85.2% … required ≥ 99%") and `docker-build` is skipped. Set it back to `"0"`, push, and both jobs go green. Other ways to make it red: remove a column from the sample (data test), change a request field (API test), or remove a line from `requirements.txt` (Docker test).

Commit `models/model.joblib` and `models/metrics.json`: the API tests and the Docker image use them. The raw Kaggle files are gitignored (`train.csv` is over GitHub's 100 MB limit).

## Next steps (deck slides 11–27)

1. ~~`train.py`~~ **done**: trains from silver; 70/20/10; test MAE 180.7 vs `DummyRegressor(median)` 1,162.5; exits 1 if the gate fails.
2. ~~FastAPI `POST /predict`~~ **done**: see "Azure" and "Run the API". Users in Cosmos DB, model from Blob Storage, predictions logged to Cosmos.
3. ~~Dockerfile + `.dockerignore`~~ **done**: see "Docker".
4. ~~pytest~~ **done**: 72 tests (four gate groups + lakehouse + Azure); see "Tests".
5. ~~GitHub Actions workflow~~ **written**, not yet run on GitHub: needs a repo, a `feature/model-ci` branch and a PR (slide 22), then one red run and the green fix.
