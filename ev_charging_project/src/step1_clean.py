"""
STEP 1 - Data understanding & cleaning
Reads the raw CSV, fixes problems and saves data/processed/clean_data.csv
Run:  python -m src.step1_clean
"""
import numpy as np
import pandas as pd

from . import config, utils

REQUIRED_COLUMNS = ["ChargerID", "ChargerCompany", "Location", "ChargerType", "Demand"]


def load_raw():
    """Load the real dataset, or create a sample one if no CSV is found."""
    path = utils.find_raw_file()
    if not path.exists():
        print("No dataset found in data/raw -> creating a FAKE sample dataset for testing.")
        from .make_sample_data import generate
        generate().to_csv(path, index=False)
    print(f"Reading file: {path.name}")
    return pd.read_csv(path), path


def duration_to_hours(series):
    """Duration may be a number (hours) or text like '01:30:00'. Return hours."""
    numbers = pd.to_numeric(series, errors="coerce")
    if numbers.notna().mean() > 0.8:
        return numbers
    return pd.to_timedelta(series, errors="coerce").dt.total_seconds() / 3600


def parse_datetime(df, prefix):
    """Build StartDatetime / EndDatetime. Falls back to Day + Time columns if needed."""
    col = f"{prefix}Datetime"
    parsed = pd.Series(pd.NaT, index=df.index)
    if col in df.columns:
        parsed = pd.to_datetime(df[col], errors="coerce", dayfirst=config.DATETIME_DAYFIRST)
    day_col, time_col = f"{prefix}Day", f"{prefix}Time"
    if parsed.isna().mean() > 0.5 and {day_col, time_col} <= set(df.columns):
        combined = df[day_col].astype(str) + " " + df[time_col].astype(str)
        parsed = pd.to_datetime(combined, errors="coerce", dayfirst=config.DATETIME_DAYFIRST)
    return parsed


def clean(df):
    log = []

    def note(text):
        print("  - " + text)
        log.append(text)

    df.columns = [c.strip() for c in df.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"These required columns are missing: {missing_cols}\n"
            f"Columns found in your file: {list(df.columns)}\n"
            "Rename them in the CSV (or edit REQUIRED_COLUMNS in step1_clean.py)."
        )
    note(f"Rows at start: {len(df):,}   Columns: {df.shape[1]}")

    # 1. Remove extra spaces in text columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    # 2. Duplicates
    before = len(df)
    df = df.drop_duplicates().copy()
    note(f"Duplicate rows removed: {before - len(df):,}")

    # 3. Dates and times
    df["StartDatetime"] = parse_datetime(df, "Start")
    df["EndDatetime"] = parse_datetime(df, "End")
    before = len(df)
    df = df.dropna(subset=["StartDatetime"]).copy()
    note(f"Rows dropped (start date could not be read): {before - len(df):,}")
    if df.empty:
        raise ValueError("No valid dates found. Check StartDatetime (or try DATETIME_DAYFIRST=True).")

    # 4. Numbers
    df["Demand"] = pd.to_numeric(df["Demand"], errors="coerce")
    if "Duration" in df.columns:
        df["Duration"] = duration_to_hours(df["Duration"])
    elif df["EndDatetime"].notna().any():
        df["Duration"] = (df["EndDatetime"] - df["StartDatetime"]).dt.total_seconds() / 3600

    # 5. Missing values
    before = len(df)
    df = df.dropna(subset=["Demand"]).copy()
    note(f"Rows dropped (Demand missing): {before - len(df):,}")
    for col in ["ChargerCompany", "Location", "ChargerType"]:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            df[col] = df[col].fillna("Unknown")
            note(f"{col}: {n_missing:,} missing values filled with 'Unknown'")
    if "Duration" in df.columns and df["Duration"].isna().any():
        n_missing = int(df["Duration"].isna().sum())
        by_type = df.groupby("ChargerType")["Duration"].transform("median")
        df["Duration"] = df["Duration"].fillna(by_type).fillna(df["Duration"].median())
        note(f"Duration: {n_missing:,} missing values filled with the median of the charger type")

    # 6. Impossible values
    before = len(df)
    df = df[df["Demand"] > 0]
    note(f"Rows dropped (Demand <= 0): {before - len(df):,}")
    before = len(df)
    bad_end = df["EndDatetime"].notna() & (df["EndDatetime"] < df["StartDatetime"])
    df = df[~bad_end].copy()
    note(f"Rows dropped (end time before start time): {before - len(df):,}")

    # 7. Outliers: cap extreme values at the 99th percentile
    for col in ["Demand", "Duration"]:
        if col in df.columns:
            cap = df[col].quantile(config.OUTLIER_CAP_QUANTILE)
            n_capped = int((df[col] > cap).sum())
            df[col] = df[col].clip(upper=cap)
            note(f"{col}: {n_capped:,} outliers capped at {cap:.2f}")

    note(f"Rows at end: {len(df):,}")
    keep = ["UserID", "ChargerID", "ChargerCompany", "Location", "ChargerType",
            "StartDatetime", "EndDatetime", "Duration", "Demand"]
    return df[[c for c in keep if c in df.columns]].reset_index(drop=True), log


def main():
    print("STEP 1: cleaning data")
    raw, _ = load_raw()
    print("\nFirst look at the raw data:")
    print(raw.head(3).to_string())
    print("\nCleaning log:")
    clean_df, log = clean(raw)
    clean_df.to_csv(config.CLEAN_FILE, index=False)
    (config.REPORTS_DIR / "cleaning_report.txt").write_text("\n".join(log))
    print(f"\nSaved: {config.CLEAN_FILE}")


if __name__ == "__main__":
    main()
