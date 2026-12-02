"""DATA gate: required columns, no missing target, valid time order, no look-ahead in features."""

import pandas as pd

from pipeline.features import FEATURES, TARGET
from pipeline.scope import HORIZON, MODEL_FAMILIES

KEYS = ["date", "store_nbr", "family"]


def test_required_columns(sample_df):
    missing = set(KEYS + FEATURES + [TARGET, "split"]) - set(sample_df.columns)
    assert not missing, f"missing columns: {sorted(missing)}"


def test_no_missing_target_or_features(sample_df):
    assert sample_df[TARGET].notna().all(), "target has missing values"
    assert (sample_df[TARGET] >= 0).all(), "negative sales"
    nulls = sample_df[FEATURES].isna().sum()
    assert not nulls.any(), f"null features: {nulls[nulls > 0].to_dict()}"


def test_one_row_per_store_family_date(sample_df):
    assert not sample_df.duplicated(KEYS).any()


def test_only_in_scope_families(sample_df):
    assert set(sample_df.family) == set(MODEL_FAMILIES)


def test_split_is_time_ordered(sample_df):
    train, valid, test = (sample_df[sample_df.split == s] for s in ("train", "validation", "test"))
    assert set(sample_df.split) == {"train", "validation", "test"}
    assert train.date.max() < valid.date.min(), "train dates overlap validation"
    assert valid.date.max() < test.date.min(), "validation dates overlap test"
    # 70/20/10 on unique dates (pipeline/scope.py)
    n = sample_df.date.nunique()
    for part, expected in ((train, 0.7), (valid, 0.2), (test, 0.1)):
        share = part.date.nunique() / n
        assert abs(share - expected) < 0.02, f"{part.split.iloc[0]} has {share:.1%} of dates, expected {expected:.0%}"


def test_lag16_is_really_16_days_old(sample_df):
    """sales_lag16 must equal the same series' sales 16 days earlier (no look-ahead)."""
    df = sample_df[KEYS + [TARGET, "sales_lag16"]]
    past = df[KEYS + [TARGET]].assign(date=df.date + pd.Timedelta(days=HORIZON))
    joined = df.merge(past, on=KEYS, suffixes=("", "_16d_ago"))
    assert len(joined) > 10_000
    diff = (joined.sales_lag16 - joined[f"{TARGET}_16d_ago"]).abs()
    assert (diff < 1e-3).all(), f"{(diff >= 1e-3).sum()} rows where sales_lag16 != sales 16 days earlier"
