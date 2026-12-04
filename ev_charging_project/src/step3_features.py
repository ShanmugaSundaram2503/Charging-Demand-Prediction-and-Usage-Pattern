"""
STEP 3 - Feature engineering
Creates time features + "history" features (using ONLY the past) and the
High/Normal demand label. Saves data/processed/features.csv
Run:  python -m src.step3_features
"""
import json

import numpy as np
import pandas as pd

from . import config, utils


def add_previous_average(df, key, prefix):
    """For every session: how many earlier sessions and their average demand (past only)."""
    grouped = df.groupby(key)["Demand"]
    n_before = grouped.cumcount()
    sum_before = grouped.cumsum() - df["Demand"]          # sum of EARLIER sessions only
    df[f"{prefix}_prev_avg_demand"] = sum_before / n_before.replace(0, np.nan)
    if prefix == "user":
        df["user_prev_sessions"] = n_before
    return df


def sessions_in_last_days(df, key, days):
    """Count earlier sessions of the same charger/location within the last N days."""
    times = df["StartDatetime"].to_numpy().astype("datetime64[ns]")
    window = np.timedelta64(days, "D")
    result = np.zeros(len(df))
    for _, positions in df.groupby(key).indices.items():
        t = times[positions]                               # already sorted by time
        first_in_window = np.searchsorted(t, t - window, side="left")
        result[positions] = np.arange(len(positions)) - first_in_window
    return result


def main():
    print("STEP 3: feature engineering")
    df = pd.read_csv(config.CLEAN_FILE, parse_dates=["StartDatetime"])
    df = df.sort_values("StartDatetime").reset_index(drop=True)   # oldest -> newest

    # ----- Time features -----
    dt = df["StartDatetime"].dt
    df["hour"] = dt.hour
    df["day"] = dt.day
    df["month"] = dt.month
    df["dayofweek"] = dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_peak_hour"] = df["hour"].isin(utils.PEAK_HOURS).astype(int)
    df["TimeOfDay"] = df["hour"].map(utils.time_of_day)

    # ----- History (usage-based) features: only information from BEFORE each session -----
    global_prev_avg = (df["Demand"].cumsum() - df["Demand"]) / np.maximum(np.arange(len(df)), 1)
    global_prev_avg.iloc[0] = df["Demand"].median()

    df = add_previous_average(df, "ChargerID", "charger")
    df = add_previous_average(df, "Location", "location")
    history_numeric = ["charger_prev_avg_demand", "location_prev_avg_demand"]
    if "UserID" in df.columns:
        df = add_previous_average(df, "UserID", "user")
        history_numeric = ["user_prev_sessions", "user_prev_avg_demand"] + history_numeric
    for col in [c for c in history_numeric if c.endswith("avg_demand")]:
        df[col] = df[col].fillna(global_prev_avg)       # first-ever session of a group

    df["charger_sessions_last_7d"] = sessions_in_last_days(df, "ChargerID", 7)
    df["location_sessions_last_24h"] = sessions_in_last_days(df, "Location", 1)
    history_numeric += ["charger_sessions_last_7d", "location_sessions_last_24h"]

    # ----- Train / test split by TIME (the last 20% of sessions are the "future") -----
    n_train = int(len(df) * (1 - config.TEST_SIZE))
    df["is_train"] = np.arange(len(df)) < n_train

    # ----- Classification target: High Demand if Demand >= median (median of TRAIN data) -----
    threshold = float(df.loc[df["is_train"], "Demand"].median())
    df["HighDemand"] = (df["Demand"] >= threshold).astype(int)

    # ----- Which columns will the models use? -----
    categorical = ["ChargerCompany", "Location", "ChargerType", "TimeOfDay"]
    numeric = ["hour", "day", "month", "dayofweek", "is_weekend", "is_peak_hour"] + history_numeric
    if config.USE_DURATION_AS_FEATURE and "Duration" in df.columns:
        numeric.append("Duration")
        print("  WARNING: Duration is used as a feature (data leakage - results look too good).")

    extra = [c for c in ["ChargerID", "UserID", "Duration"] if c in df.columns]
    out_cols = list(dict.fromkeys(
        extra + ["StartDatetime", "Demand", "HighDemand", "is_train"] + categorical + numeric
    ))
    df[out_cols].to_csv(config.FEATURE_FILE, index=False)

    with open(config.FEATURE_LISTS_FILE, "w") as f:
        json.dump({"categorical": categorical, "numeric": numeric}, f, indent=2)
    with open(config.META_FILE, "w") as f:
        json.dump({"demand_median_threshold": threshold, "n_train": int(n_train),
                   "n_test": int(len(df) - n_train)}, f, indent=2)

    print(f"  - Features used: {len(categorical) + len(numeric)}  ({categorical + numeric})")
    print(f"  - Train rows: {n_train:,}   Test rows: {len(df) - n_train:,}")
    print(f"  - High-demand threshold (median demand of train data): {threshold:.2f}")
    print(f"Saved: {config.FEATURE_FILE}")


if __name__ == "__main__":
    main()
