"""Small helper functions shared by many steps."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

PEAK_HOURS = [7, 8, 9, 10, 17, 18, 19, 20, 21]


def time_of_day(hour):
    """Turn an hour (0-23) into a label such as 'Morning'."""
    if hour <= 5:
        return "Night"
    if hour <= 11:
        return "Morning"
    if hour <= 16:
        return "Afternoon"
    if hour <= 20:
        return "Evening"
    return "Late Night"


def find_raw_file():
    """Use the first real CSV in data/raw; otherwise use the sample file."""
    real_files = sorted(
        p for p in config.DATA_RAW.glob("*.csv") if not p.name.startswith("sample_")
    )
    return real_files[0] if real_files else config.SAMPLE_FILE


def load_features():
    """Read the feature table made in step 3 (sorted by time)."""
    return pd.read_csv(config.FEATURE_FILE, parse_dates=["StartDatetime"])


def load_feature_lists():
    """Return (categorical_columns, numeric_columns) saved in step 3."""
    with open(config.FEATURE_LISTS_FILE) as f:
        lists = json.load(f)
    return lists["categorical"], lists["numeric"]


def time_split(df):
    """Past sessions -> train, most recent sessions -> test (no peeking at the future)."""
    return df[df["is_train"]], df[~df["is_train"]]


def build_preprocessor(cat_cols, num_cols, scale=False):
    """One-hot encode text columns; optionally scale numbers (needed by linear/KNN/SVM)."""
    num_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", num_step, num_cols),
        ]
    )


def make_pipeline(model, cat_cols, num_cols, scale=False):
    """Preprocessing + model in one object, so the dashboard can predict from raw columns."""
    return Pipeline(
        [("pre", build_preprocessor(cat_cols, num_cols, scale)), ("model", model)]
    )


def clean_feature_names(pipeline):
    """Readable feature names after one-hot encoding."""
    names = pipeline.named_steps["pre"].get_feature_names_out()
    return [n.split("__", 1)[1] if "__" in n else n for n in names]


def group_feature(name, cat_cols):
    """'Location_Airport' -> 'Location' so one-hot columns can be summed back together."""
    for col in cat_cols:
        if name.startswith(col + "_"):
            return col
    return name


def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }
