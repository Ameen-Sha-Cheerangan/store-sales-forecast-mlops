"""
A small synthetic copy of the seven Kaggle files, shaped like the real ones, so the whole
pipeline (ingest -> bronze -> silver -> train -> gold) can run through the API in seconds
without the 120 MB raw data (which isn't committed).

2 stores x the model families (+ one out-of-scope family), every day from 2015-10-01 to
2017-08-15, with a weekly pattern, payday bumps, promotions and noise.
"""

import numpy as np
import pandas as pd

from pipeline.scope import MODEL_FAMILIES

START, END = "2015-10-01", "2017-08-15"


def make_raw_files(seed: int = 7) -> dict[str, bytes]:
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, END)
    days = days[~((days.month == 12) & (days.day == 25))]            # stores closed on Dec 25, as in Kaggle
    stores = pd.DataFrame({"store_nbr": [1, 2], "city": ["Quito", "Guayaquil"], "state": ["Pichincha", "Guayas"],
                           "type": ["D", "A"], "cluster": [13, 5]})
    families = list(MODEL_FAMILIES) + ["BOOKS"]
    rows = []
    for s, scale in ((1, 1.0), (2, 2.5)):
        for f_i, fam in enumerate(families):
            base = (0 if fam == "BOOKS" else 800 + 300 * f_i) * scale
            weekly = 1 + 0.35 * (days.day_of_week >= 5) + 0.15 * (days.day.isin([1, 15, 16]))
            promo = rng.integers(0, 12, len(days))
            sales = np.maximum(0, base * weekly * (1 + 0.02 * promo) + rng.normal(0, 0.05 * base + 1, len(days)))
            rows.append(pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "store_nbr": s, "family": fam,
                                      "sales": np.round(sales, 3), "onpromotion": promo}))
    train = pd.concat(rows).sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    train.insert(0, "id", range(len(train)))
    test_days = pd.date_range("2017-08-16", "2017-08-31").strftime("%Y-%m-%d")
    test = pd.DataFrame([(d, s, f) for d in test_days for s in (1, 2) for f in families],
                        columns=["date", "store_nbr", "family"])
    test.insert(0, "id", range(len(train), len(train) + len(test)))
    test["onpromotion"] = 0
    oil_days = pd.date_range(START, END)
    oil_days = oil_days[oil_days.day_of_week < 5]
    oil = pd.DataFrame({"date": oil_days.strftime("%Y-%m-%d"),
                        "dcoilwtico": np.round(45 + np.cumsum(rng.normal(0, 0.4, len(oil_days))), 2)})
    oil.loc[oil.sample(frac=0.03, random_state=seed).index, "dcoilwtico"] = np.nan   # gaps, as in Kaggle
    holidays = pd.DataFrame({"date": ["2016-01-01", "2016-11-02", "2017-01-01", "2017-05-24", "2016-07-24"],
                             "type": ["Holiday", "Holiday", "Holiday", "Transfer", "Holiday"],
                             "locale": ["National", "National", "National", "National", "Local"],
                             "locale_name": ["Ecuador", "Ecuador", "Ecuador", "Ecuador", "Guayaquil"],
                             "description": ["Primer dia del ano", "Dia de Difuntos", "Primer dia del ano",
                                             "Batalla de Pichincha", "Fundacion de Guayaquil"],
                             "transferred": ["False", "False", "False", "False", "False"]})
    tx = pd.DataFrame([(d.strftime("%Y-%m-%d"), s, int(rng.integers(800, 2500))) for d in days for s in (1, 2)],
                      columns=["date", "store_nbr", "transactions"])
    sub = pd.DataFrame({"id": test.id, "sales": 0.0})
    frames = {"train.csv": train, "test.csv": test, "stores.csv": stores, "oil.csv": oil,
              "holidays_events.csv": holidays, "transactions.csv": tx, "sample_submission.csv": sub}
    return {name: df.to_csv(index=False).encode() for name, df in frames.items()}
