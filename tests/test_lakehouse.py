"""
LAKEHOUSE: bronze checks, silver rules and quarantine, versioning and checksums.

Runs with BACKEND=local against a throwaway lake folder, on small synthetic source files,
so it needs neither Azure nor the 120 MB Kaggle data. (The same code against Blob Storage
is covered in tests/test_azure.py.)
"""

import pandas as pd
import pytest

from pipeline import bronze, lake, silver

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


# ---------------------------------------------------------------
# bronze
# ---------------------------------------------------------------
def test_bronze_copies_files_unchanged_with_metadata(local_lake):
    raw = write_raw(local_lake / "raw", raw_files(GOOD_SALES))
    m = bronze.ingest(raw)
    assert set(m["files"]) == set(HEADERS) and len(HEADERS) == 7
    stored = lake.get("bronze", f"favorita/{m['batch_id']}/train.csv")
    assert stored == (raw / "train.csv").read_bytes()                     # unchanged bytes
    assert m["files"]["train.csv"]["sha256"] == lake.sha256(stored)
    assert m["files"]["train.csv"]["rows"] == len(GOOD_SALES)
    assert lake.latest("bronze", "favorita") == m["batch_id"]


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
    bronze.ingest(write_raw(local_lake / "raw", raw_files(GOOD_SALES + BAD_SALES)))
    m = silver.build()
    q = lake.get_csv("silver", f"favorita/{m['version']}/quarantine/sales.csv.gz")
    assert sorted(q.reason) == sorted(["sales not a number >= 0", "invalid date", "unknown store_nbr",
                                       "sales not a number >= 0", "duplicate date+store+family"])
    assert m["tables"]["sales"]["quarantined"] == len(BAD_SALES)
    tq = lake.get_csv("silver", f"favorita/{m['version']}/quarantine/transactions.csv.gz")
    assert list(tq.reason) == ["unknown store_nbr"]


def test_silver_types_and_reinserts_closed_days(local_lake):
    bronze.ingest(write_raw(local_lake / "raw", raw_files(GOOD_SALES)))
    silver.build()
    tables, manifest = silver.read()
    sales = tables["sales"]
    assert str(sales.sales.dtype) == "float32" and str(sales.store_nbr.dtype) == "int16"
    dec25 = sales[sales.date == "2013-12-25"]
    assert len(dec25) == 2 and (dec25.store_closed_day == 1).all() and (dec25.sales == 0).all()
    assert manifest["tables"]["sales"]["rows_reinserted_closed_days"] == 2


def test_silver_fills_oil_gaps_but_keeps_the_published_value(local_lake):
    bronze.ingest(write_raw(local_lake / "raw", raw_files(GOOD_SALES)))
    silver.build()
    oil = silver.read()[0]["oil"].set_index("date")
    assert len(oil) == 5                                   # Dec 23..27, every calendar day
    assert pd.isna(oil.loc["2013-12-25", "dcoilwtico"]) and oil.loc["2013-12-25", "oil_price"] == 98.0
    assert oil.loc["2013-12-25", "oil_filled"] == 1


def test_silver_records_lineage_to_bronze(local_lake):
    b = bronze.ingest(write_raw(local_lake / "raw", raw_files(GOOD_SALES)))
    m = silver.build()
    assert m["source"]["bronze_batch"] == b["batch_id"]
    assert m["source"]["files"]["train.csv"] == b["files"]["train.csv"]["sha256"]


def test_silver_detects_tampering(local_lake):
    bronze.ingest(write_raw(local_lake / "raw", raw_files(GOOD_SALES)))
    m = silver.build()
    lake.put("silver", f"favorita/{m['version']}/sales.csv.gz", b"tampered", overwrite=True)
    with pytest.raises(ValueError, match="checksum"):
        silver.read()


def test_layers_are_immutable(local_lake):
    lake.put("bronze", "favorita/x/file.csv", b"a")
    with pytest.raises(FileExistsError):
        lake.put("bronze", "favorita/x/file.csv", b"b")
