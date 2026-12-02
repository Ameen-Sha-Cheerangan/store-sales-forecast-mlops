"""
LAKEHOUSE: raw landing, bronze checks, silver rules and quarantine, gold integrity, immutability.

Runs with BACKEND=local against a throwaway folder, on small synthetic source files, so it needs
neither Azure nor the 120 MB Kaggle data. The same code against Blob Storage + Cosmos DB is
covered in tests/test_azure.py.
"""

import pandas as pd
import pytest

from pipeline import bronze, feature_table, gold, lake, silver

HEADERS = bronze.EXPECTED_COLUMNS


def raw_files(train_rows: list[str]) -> dict[str, str]:
    """Tiny but valid copies of the seven source files; train.csv rows are given by the test."""
    return {
        "train.csv": "\n".join([",".join(HEADERS["train.csv"]), *train_rows]) + "\n",
        "test.csv": ",".join(HEADERS["test.csv"]) + "\n1,2017-08-16,1,DAIRY,0\n",
        "stores.csv": ",".join(HEADERS["stores.csv"]) + "\n1,Quito,Pichincha,D,13\n2,Quito,Pichincha,A,1\n",
        "oil.csv": "date,dcoilwtico\n2013-12-23,98.0\n2013-12-24,\n2013-12-27,99.5\n",
        "holidays_events.csv": ",".join(HEADERS["holidays_events.csv"])
        + "\n2013-12-25,Holiday,National,Ecuador,Navidad,False\n2013-12-26,Bridge,National,Ecuador,Puente,True\n",
        "transactions.csv": "date,store_nbr,transactions\n2013-12-24,1,1500\n2013-12-24,99,10\n",
        "sample_submission.csv": "id,sales\n1,0.0\n",
    }


GOOD_SALES = [
    "1,2013-12-24,1,DAIRY,10.5,0",
    "2,2013-12-26,1,DAIRY,12,1",          # Dec 25 missing -> re-inserted as closed
    "3,2013-12-24,2,DAIRY,7,0",
    "4,2013-12-26,2,DAIRY,8,0",
]
BAD_SALES = [
    "5,2013-12-24,1,DAIRY,-3,0",          # negative sales
    "6,2013-13-40,1,DAIRY,3,0",           # invalid date
    "7,2013-12-24,99,DAIRY,3,0",          # unknown store
    "8,2013-12-24,1,DAIRY,abc,0",         # not a number
    "9,2013-12-24,2,DAIRY,1,0",           # duplicate of row 3's key
]


@pytest.fixture
def local_lake(tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("BACKEND", "local")
    monkeypatch.setenv("LAKE_DIR", str(tmp_path / "lake"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def write_raw(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text)
    return folder


def ingest(tmp, rows=GOOD_SALES):
    # The synthetic rows are from 2013, before the project's scope, so load them unscoped.
    return bronze.ingest(write_raw(tmp / "raw", raw_files(rows)), scoped=False)


# ---------------------------------------------------------------
# raw landing + bronze
# ---------------------------------------------------------------
def test_raw_files_land_unchanged(local_lake):
    m = ingest(local_lake)
    assert set(m["files"]) == set(HEADERS) and len(HEADERS) == 7
    landed = lake.get_raw(m["batch_id"], "train.csv")
    assert landed == (local_lake / "raw" / "train.csv").read_bytes()
    assert m["files"]["train.csv"]["sha256"] == lake.sha256(landed)


def test_bronze_rows_keep_raw_values(local_lake):
    m = ingest(local_lake)
    rows = bronze.read(m["batch_id"], "train.csv")
    assert list(rows.columns) == HEADERS["train.csv"]
    assert rows.iloc[0].tolist() == GOOD_SALES[0].split(",")          # text, exactly as in the file
    oil = bronze.read(m["batch_id"], "oil.csv")
    assert oil.dcoilwtico.tolist() == ["98.0", "", "99.5"]           # the empty cell stays empty
    assert m["files"]["train.csv"]["rows_loaded"] == len(GOOD_SALES)
    assert lake.latest("bronze") == m["batch_id"]


def test_bronze_loads_only_the_project_scope(local_lake):
    """Blob keeps the complete file; Cosmos bronze gets the model families from HISTORY_START."""
    from pipeline.scope import MODEL_FAMILIES

    fam = MODEL_FAMILIES[0]
    start = bronze.HISTORY_START
    day_before = (pd.Timestamp(start) - pd.Timedelta(days=1)).date().isoformat()
    rows = [f"1,{start},1,{fam},5,0", f"2,{day_before},1,{fam},5,0", f"3,{start},1,BOOKS,1,0"]
    files = raw_files(rows)
    files["test.csv"] = ",".join(HEADERS["test.csv"]) + f"\n10,2017-08-16,1,{fam},0\n11,2017-08-16,1,BOOKS,0\n"
    files["sample_submission.csv"] = "id,sales\n10,0.0\n11,0.0\n"
    m = bronze.ingest(write_raw(local_lake / "raw", files))
    assert lake.get_raw(m["batch_id"], "train.csv") == (local_lake / "raw" / "train.csv").read_bytes()  # complete
    kept = bronze.read(m["batch_id"], "train.csv")
    assert kept.id.tolist() == ["1"]                                                  # in scope only
    assert m["files"]["train.csv"]["rows"] == 3 and m["files"]["train.csv"]["rows_loaded"] == 1
    assert bronze.read(m["batch_id"], "sample_submission.csv").id.tolist() == ["10"]
    assert len(bronze.read(m["batch_id"], "stores.csv")) == 2                         # small tables in full


def test_bronze_refuses_wrong_schema(local_lake):
    files = raw_files(GOOD_SALES)
    files["oil.csv"] = "day,price\n2013-01-01,90\n"
    with pytest.raises(bronze.BronzeCheckError, match="oil.csv: expected columns"):
        bronze.ingest(write_raw(local_lake / "raw", files))


def test_bronze_refuses_missing_file(local_lake):
    raw = write_raw(local_lake / "raw", raw_files(GOOD_SALES))
    (raw / "stores.csv").unlink()
    with pytest.raises(bronze.BronzeCheckError, match="missing source files"):
        bronze.ingest(raw)


# ---------------------------------------------------------------
# silver
# ---------------------------------------------------------------
def test_silver_quarantines_bad_rows_with_reasons(local_lake):
    ingest(local_lake, GOOD_SALES + BAD_SALES)
    m = silver.build(with_features=False)
    q = lake.read_table("silver", m["version"], "quarantine_sales", m["stored"]["quarantine_sales"]["partitions"])
    assert sorted(q.reason) == sorted(["sales not a number >= 0", "invalid date", "unknown store_nbr",
                                       "sales not a number >= 0", "duplicate date+store+family"])
    assert m["tables"]["sales"]["quarantined"] == len(BAD_SALES)
    tq = lake.read_table("silver", m["version"], "quarantine_transactions",
                         m["stored"]["quarantine_transactions"]["partitions"])
    assert list(tq.reason) == ["unknown store_nbr"]


def test_silver_types_and_reinserts_closed_days(local_lake):
    ingest(local_lake)
    silver.build(with_features=False)
    tables, manifest = silver.read()
    sales = tables["sales"]
    assert str(sales.sales.dtype) == "float32" and str(sales.store_nbr.dtype) == "int16"
    dec25 = sales[sales.date == "2013-12-25"]
    assert len(dec25) == 2 and (dec25.store_closed_day == 1).all() and (dec25.sales == 0).all()
    assert manifest["tables"]["sales"]["rows_reinserted_closed_days"] == 2
    assert manifest["sales_source_rows_by_family"] == {"DAIRY": 4}


def test_silver_filtered_read(local_lake):
    ingest(local_lake)
    silver.build(with_features=False)
    tables, _ = silver.read(families=["DAIRY"], min_date="2013-12-25")
    assert tables["sales"].date.min() == pd.Timestamp("2013-12-25") and len(tables["sales"]) == 4


def test_silver_fills_oil_gaps_but_keeps_the_published_value(local_lake):
    ingest(local_lake)
    silver.build(with_features=False)
    oil = silver.read()[0]["oil"].set_index("date")
    assert len(oil) == 5                                   # Dec 23..27, every calendar day
    assert pd.isna(oil.loc["2013-12-25", "dcoilwtico"]) and oil.loc["2013-12-25", "oil_price"] == 98.0
    assert oil.loc["2013-12-25", "oil_filled"] == 1


def test_silver_records_lineage_to_bronze(local_lake):
    b = ingest(local_lake)
    m = silver.build(with_features=False)
    assert m["source"]["bronze_batch"] == b["batch_id"]


def test_silver_detects_missing_rows(local_lake):
    ingest(local_lake)
    m = silver.build(with_features=False)
    path = local_lake / "lake" / "silver" / m["version"] / "stores.csv.gz"
    pd.read_csv(path).head(1).to_csv(path, index=False, compression="gzip")    # lose a row
    with pytest.raises(ValueError, match="expected 2 rows"):
        silver.read()


# ---------------------------------------------------------------
# gold integrity + immutability
# ---------------------------------------------------------------
def small_features():
    return pd.DataFrame({"date": pd.to_datetime(["2017-01-02", "2017-01-01", "2017-01-01"]),
                         "store_nbr": [1, 1, 2], "family": ["DAIRY", "DAIRY", "DAIRY"],
                         "sales": [10.12346, 12.0, 7.5], "split": ["train", "train", "test"]})


def test_feature_table_roundtrip_is_ordered_rounded_and_checksummed(local_lake):
    info = feature_table.store("v1", small_features(), {"rows_final": 3})
    df = feature_table.load("v1", info)
    assert list(df.date.dt.day) == [1, 2, 1]                        # store, family, date order
    assert df.sales.iloc[0] == 12.0 and df.sales.iloc[1] == 10.1235  # 4 decimals, like the CSV copy
    assert info["rows"] == 3 and len(info["sha256"]) == 64


def test_feature_table_detects_changed_content(local_lake):
    info = feature_table.store("v1", small_features(), {})
    path = local_lake / "lake" / "silver" / "v1" / "features.csv.gz"
    df = pd.read_csv(path)
    df.loc[0, "sales"] = 999
    df.to_csv(path, index=False, compression="gzip")
    with pytest.raises(ValueError, match="sha256"):
        feature_table.load("v1", info)


def test_silver_without_feature_window_has_no_features(local_lake):
    ingest(local_lake)
    silver.build(with_features=False)
    with pytest.raises(FileNotFoundError, match="no feature table"):
        silver.read_features()


def small_results():
    metrics = {"model": {"mae": 1.0, "rmse": 1.0, "r2": 0.9, "wape": 0.1},
               "baseline": {"mae": 2.0, "rmse": 2.0, "r2": 0.0, "wape": 0.5},
               "validation_scores": {"model": {"mae": 1.5}}, "gate": {"passed": True}, "approval": "approved"}
    preds = pd.DataFrame({"date": ["2017-01-02", "2017-01-01", "2017-01-01"], "store_nbr": [1, 1, 2],
                          "family": ["DAIRY", "DAIRY", "DAIRY"], "split": ["test", "test", "validation"],
                          "actual": [10.0, 12.0, 7.0], "predicted": [11.004, 12.5, 6.0], "baseline": [5.0, 5.0, 5.0],
                          "reference_7day": [9.0, 9.0, 9.0], "abs_error": [1.004, 0.5, 1.0]})
    return metrics, preds


def test_gold_stores_metrics_and_predictions(local_lake):
    metrics, preds = small_results()
    gold.write_results("m1", metrics, preds)
    m = gold.read_metrics()
    assert m["version"] == "m1" and m["predictions"]["by_split"] == {"test": 2, "validation": 1}
    assert m["scores"]["test"]["mae"] == 1.0
    version, rows = gold.query_predictions(split="test", store_nbr=1)
    assert version == "m1" and [r["date"] for r in rows] == ["2017-01-01", "2017-01-02"]
    assert rows[1]["predicted"] == 11.0                               # rounded to 2 decimals
    assert gold.query_predictions(family="BOOKS")[1] == []


def test_versions_and_raw_files_are_immutable(local_lake):
    lake.put_manifest("silver", "v1", {"a": 1})
    with pytest.raises(FileExistsError):
        lake.put_manifest("silver", "v1", {"a": 2})
    lake.put_raw("b1", "x.csv", b"a")
    with pytest.raises(FileExistsError):
        lake.put_raw("b1", "x.csv", b"b")
