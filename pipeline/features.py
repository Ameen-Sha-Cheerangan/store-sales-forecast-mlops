"""The model's input contract: which columns are features, which is the target.

train.py fits on exactly these columns, and the API's request schema must accept exactly these.
"""

TARGET = "sales"
# Reported for reference only; the quality gate uses the deck's DummyRegressor(median) baseline.
REFERENCE_7DAY = "sales_roll7_lag16"   # mean sales of the 7 days ending 16 days before the target date

CATEGORICAL = ["store_nbr", "family", "city", "state", "store_type", "store_cluster"]
NUMERIC = [
    "onpromotion",
    "sales_lag16", "sales_lag21", "sales_lag28", "sales_lag35",
    "sales_roll7_lag16", "sales_roll28_lag16", "sales_same_dow_mean4",
    "day_of_week", "day_of_month", "month", "is_weekend", "is_payday", "days_to_payday",
    "oil_lag16", "oil_ma28_lag16", "oil_change_28d",
    "is_national_holiday", "is_national_event", "is_national_workday",
    "is_regional_holiday", "is_local_holiday", "is_any_holiday",
]
FEATURES = CATEGORICAL + NUMERIC   # `date`, `store_closed_day` and `split` are not features
