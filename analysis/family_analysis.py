"""Profile the 33 product families in train.csv and size the training set.

Usage (from the repository root):
    python analysis/family_analysis.py
    python analysis/family_analysis.py --data store-sales-time-series-forecasting --out analysis/out

Writes family_profile.csv and row_budget.csv to --out and prints a summary.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--data", default="store-sales-time-series-forecasting")
p.add_argument("--out", default="analysis/out")
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

tr = pd.read_csv(
    Path(args.data) / "train.csv",
    parse_dates=["date"],
    dtype={"store_nbr": "int8", "family": "category", "onpromotion": "int16", "sales": "float32"},
)
end = tr.date.max()
recent = tr[tr.date > end - pd.Timedelta(days=365)]  # last 12 months

# ---------------------------------------------------------------- families
def profile(df):
    g = df.groupby("family", observed=True)
    total = g.sales.sum()
    return pd.DataFrame({
        "total_sales": total,
        "share_pct": 100 * total / total.sum(),
        "mean_daily_per_store": g.sales.mean(),
        "zero_rows_pct": 100 * g.sales.apply(lambda s: (s == 0).mean()),
        "fractional_pct": 100 * g.sales.apply(lambda s: ((s % 1) != 0).mean()),  # sold by weight?
        "promo_rows_pct": 100 * g.onpromotion.apply(lambda s: (s > 0).mean()),
    })

all_time = profile(tr)
last12 = profile(recent).add_prefix("last12_")

# Stores that sold the family at least once in the last 12 months
stores_selling = recent[recent.sales > 0].groupby("family", observed=True).store_nbr.nunique()

# Data-quality signal: long zero stretch inside the history (product not stocked / not recorded)
daily_fam = tr.groupby(["family", "date"], observed=True).sales.sum().unstack(0)
first_sale = daily_fam.gt(0).idxmax()
zero_days_after_first = (daily_fam.eq(0) & (daily_fam.index.values[:, None] >= first_sale.values)).sum()

# Volatility of the chain-level daily series over the last 12 months
d12 = daily_fam[daily_fam.index > end - pd.Timedelta(days=365)]
cv = d12.std() / d12.mean()

# Year-on-year growth (last 12 months vs the 12 before)
prev = daily_fam[(daily_fam.index <= end - pd.Timedelta(days=365)) & (daily_fam.index > end - pd.Timedelta(days=730))]
yoy = 100 * (d12.sum() / prev.sum().replace(0, np.nan) - 1)

fam = all_time.join(last12[["last12_share_pct", "last12_zero_rows_pct"]])
fam["stores_selling_last12"] = stores_selling
fam["first_sale_date"] = first_sale.dt.date
fam["zero_days_chainwide_after_first"] = zero_days_after_first
fam["daily_cv_last12"] = cv
fam["yoy_growth_pct"] = yoy
fam = fam.sort_values("total_sales", ascending=False)
fam["cum_share_pct"] = fam.share_pct.cumsum()


def suggest(r):
    if r.last12_zero_rows_pct > 70:
        return "DROP: sparse (mostly zeros) -> serve 0 / rule"
    if r.zero_days_chainwide_after_first > 60:
        return "REVIEW: long gaps in history"
    if r.cum_share_pct > 99.5:
        return "OPTIONAL: tiny volume"
    return "KEEP"


fam["suggestion"] = fam.apply(suggest, axis=1)
fam.round(2).to_csv(out / "family_profile.csv")

pd.set_option("display.width", 250, "display.max_columns", 30)
cols = ["share_pct", "cum_share_pct", "mean_daily_per_store", "zero_rows_pct", "last12_zero_rows_pct",
        "stores_selling_last12", "first_sale_date", "zero_days_chainwide_after_first",
        "fractional_pct", "daily_cv_last12", "yoy_growth_pct", "suggestion"]
print("\n=== FAMILY PROFILE (sorted by total sales) ===")
print(fam[cols].round(2).to_string())

# ---------------------------------------------------------------- row budget
print("\n=== ROWS PER YEAR ===")
print(tr.groupby(tr.date.dt.year).size().to_string())

keep = fam.index[~fam.suggestion.str.startswith("DROP")]
n_keep = len(keep)
budget = []
for label, days in [("last 3 months", 91), ("last 6 months", 182), ("last 12 months", 365),
                    ("last 18 months", 548), ("last 24 months", 730), ("all (55 months)", 10_000)]:
    w = tr[tr.date > end - pd.Timedelta(days=days)]
    wk = w[w.family.isin(keep)]
    budget.append({"window": label, "start": w.date.min().date(), "days": w.date.nunique(),
                   "rows_all_33_families": len(w), f"rows_{n_keep}_kept_families": len(wk),
                   "approx_feature_mb_30cols": round(len(wk) * 30 * 4 / 1e6)})
budget = pd.DataFrame(budget)
budget.to_csv(out / "row_budget.csv", index=False)
print("\n=== ROW BUDGET (1,782 series x days; float32 feature matrix ~30 cols) ===")
print(budget.to_string(index=False))
# ---------------------------------------------------------------- noise rows
# Rows that carry no signal: series that never sold, and store rows before the store opened.
w = tr[tr.date >= "2016-01-01"]
series_total = w.groupby(["store_nbr", "family"], observed=True).sales.transform("sum")
store_open = tr[tr.sales > 0].groupby("store_nbr").date.min()
pre_open = w.date < w.store_nbr.map(store_open)
dead_series = series_total == 0
dropped_fam = w.family.isin(fam.index[fam.suggestion.str.startswith("DROP")])
print("\n=== NOISE ROWS in window 2016-01-01 .. end ===")
print(f"rows in window:                 {len(w):>9,}")
print(f"all-zero store x family series: {dead_series.sum():>9,}  "
      f"({w[dead_series].groupby(['store_nbr','family'], observed=True).ngroups} series)")
print(f"store rows before opening:      {(pre_open & ~dead_series).sum():>9,}")
print(f"rows of DROP families:          {(dropped_fam & ~dead_series & ~pre_open).sum():>9,}")
clean = w[~dead_series & ~pre_open & ~dropped_fam]
print(f"rows left for modelling:        {len(clean):>9,}")
dates = pd.DatetimeIndex(np.sort(clean.date.unique()))
cut = dates[int(len(dates) * 0.8)]
print(f"80/20 date split -> train {dates[0]:%Y-%m-%d}..{dates[int(len(dates)*0.8)-1]:%Y-%m-%d} "
      f"({(clean.date < cut).sum():,} rows), holdout {cut:%Y-%m-%d}..{dates[-1]:%Y-%m-%d} "
      f"({(clean.date >= cut).sum():,} rows)")

print(f"\nWrote {out/'family_profile.csv'} and {out/'row_budget.csv'}")
