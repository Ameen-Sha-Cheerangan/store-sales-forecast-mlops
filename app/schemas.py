"""
Request and response contract for POST /predict.

The request has one typed field per model feature (pipeline/features.py). A missing field,
an unknown field, a wrong type or an out-of-range value is rejected with 422 before the
model runs.

Every sales and oil history field must be at least 16 days old relative to the date being
forecast (the forecast horizon), exactly as in training.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from pipeline.scope import MODEL_FAMILIES

Flag = Annotated[int, Field(ge=0, le=1, description="0 or 1")]
Sales = Annotated[float, Field(ge=0, description="units, at least 16 days before the forecast date")]

EXAMPLE = {   # store 44, BEVERAGES, 2017-08-01 (test-window row; actual sales were 10,808)
    "store_nbr": 44, "family": "BEVERAGES", "city": "Quito", "state": "Pichincha",
    "store_type": "A", "store_cluster": 5,
    "onpromotion": 27,
    "sales_lag16": 16317.0, "sales_lag21": 7982.0, "sales_lag28": 7573.0, "sales_lag35": 7440.0,
    "sales_roll7_lag16": 11501.86, "sales_roll28_lag16": 10627.5, "sales_same_dow_mean4": 8001.5,
    "day_of_week": 1, "day_of_month": 1, "month": 8, "is_weekend": 0, "is_payday": 0, "days_to_payday": 14,
    "oil_lag16": 46.53, "oil_ma28_lag16": 44.73, "oil_change_28d": 0.0402,
    "is_national_holiday": 0, "is_national_event": 0, "is_national_workday": 0,
    "is_regional_holiday": 0, "is_local_holiday": 0, "is_any_holiday": 0,
}


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    # store and product
    store_nbr: int = Field(ge=1, le=54)
    family: Literal[MODEL_FAMILIES]
    city: str = Field(min_length=1)
    state: str = Field(min_length=1)
    store_type: Literal["A", "B", "C", "D", "E"]
    store_cluster: int = Field(ge=1)
    # promotion
    onpromotion: float = Field(ge=0, description="items in the family on promotion that day")
    # sales history
    sales_lag16: Sales
    sales_lag21: Sales
    sales_lag28: Sales
    sales_lag35: Sales
    sales_roll7_lag16: Sales
    sales_roll28_lag16: Sales
    sales_same_dow_mean4: Sales
    # calendar
    day_of_week: int = Field(ge=0, le=6, description="0 = Monday")
    day_of_month: int = Field(ge=1, le=31)
    month: int = Field(ge=1, le=12)
    is_weekend: Flag
    is_payday: Flag
    days_to_payday: int = Field(ge=0, le=16)
    # oil
    oil_lag16: float = Field(gt=0)
    oil_ma28_lag16: float = Field(gt=0)
    oil_change_28d: float = Field(gt=-1)
    # holidays
    is_national_holiday: Flag
    is_national_event: Flag
    is_national_workday: Flag
    is_regional_holiday: Flag
    is_local_holiday: Flag
    is_any_holiday: Flag


class PredictResponse(BaseModel):
    prediction: float = Field(description="forecast sales in units for this store, family and day")
