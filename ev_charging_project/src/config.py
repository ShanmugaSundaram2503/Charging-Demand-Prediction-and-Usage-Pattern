"""
Central settings for the whole project.
Change a value here and every step picks it up automatically.
"""
from pathlib import Path

# ---------- Folders ----------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _folder in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

# ---------- Files ----------
SAMPLE_FILE = DATA_RAW / "sample_charging_record.csv"
CLEAN_FILE = DATA_PROCESSED / "clean_data.csv"
FEATURE_FILE = DATA_PROCESSED / "features.csv"
DAILY_FILE = DATA_PROCESSED / "daily_demand.csv"
FEATURE_LISTS_FILE = MODELS_DIR / "feature_lists.json"
META_FILE = MODELS_DIR / "meta.json"

# ---------- General ----------
RANDOM_STATE = 42
TEST_SIZE = 0.20                 # last 20% of sessions (by time) are used for testing

# ---------- Data cleaning ----------
DATETIME_DAYFIRST = False        # set True if your dates look like 31-12-2023
OUTLIER_CAP_QUANTILE = 0.99      # values above the 99th percentile are capped

# ---------- Features ----------
# Duration is only known AFTER a session ends, so using it to predict Demand
# is "data leakage". Keep False for an honest model; set True to see the effect.
USE_DURATION_AS_FEATURE = False

# ---------- Classification ----------
IMBALANCE_THRESHOLD = 0.40       # minority class share below this = "imbalanced"
RESAMPLER = "auto"               # "auto", "none", "ros", "smote" or "adasyn"
SVM_MAX_TRAIN_ROWS = 10000       # SVM is slow on big data, so it trains on a sample

# ---------- Time series ----------
FORECAST_DAYS = 30
SEASONAL_PERIOD = 7              # weekly pattern for daily data

# ---------- Explainability ----------
SHAP_SAMPLE_SIZE = 1500
LIME_INSTANCES = 5
