"""Single source of truth for what the model covers.

Change the values here; build_dataset.py, the API and the tests all read them.
"""

# Product families the model forecasts: the top 10 families by total sales
# (93% of all sales, see analysis/out/family_profile.csv), all sold daily in every
# store with under 3% zero days. Any family not listed is excluded.
MODEL_FAMILIES = (
    "GROCERY I",
    "BEVERAGES",
    "PRODUCE",
    "CLEANING",
    "DAIRY",
    "BREAD/BAKERY",
    "POULTRY",
    "MEATS",
    "PERSONAL CARE",
    "DELI",
)

# Upper limit on modelling rows (course requirement: ~3 lakh). If the window holds
# more rows than this, the earliest dates are trimmed so the most recent data is kept.
ROW_BUDGET = 300_000

# Earliest date for training rows. 2013 is skipped (several families were not recorded yet);
# history before this date is still used for lag features.
TRAIN_START = "2016-01-01"

# Forecast horizon in days (Kaggle test = 16 days). Every lag/rolling feature is
# shifted by at least this much so it is known at prediction time.
HORIZON = 16

# Time-ordered 70/20/10 split on unique dates:
#   train       earliest 70%  - fit preprocessing, baseline and model
#   validation  next 20%      - choose the number of trees (model selection)
#   test        latest 10%    - scored once at the end; the quality gate uses it
TRAIN_FRACTION = 0.7
VALIDATION_FRACTION = 0.2
TEST_FRACTION = 0.1
SPLITS = ("train", "validation", "test")
