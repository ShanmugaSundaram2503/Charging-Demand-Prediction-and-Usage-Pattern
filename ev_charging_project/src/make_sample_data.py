"""
Creates a FAKE EV charging dataset with the same columns as the real one.
It is only used so you can test the project when the real CSV is not available.
Run:  python -m src.make_sample_data
"""
import numpy as np
import pandas as pd

from . import config


def generate(n_sessions=72000, seed=42):
    rng = np.random.default_rng(seed)

    companies = ["ChargeNova", "VoltWay", "GreenPlug", "EcoCharge", "PowerGrid+"]
    locations = ["Airport", "City Mall", "Tech Park", "Highway Plaza",
                 "University", "Hospital", "Railway Station", "Residential Hub"]
    location_p = [0.10, 0.18, 0.17, 0.10, 0.12, 0.08, 0.10, 0.15]
    power_kw = {"AC Slow": 7.4, "AC Fast": 22, "DC Fast": 60, "DC Ultra": 120}
    base_hours = {"AC Slow": 3.5, "AC Fast": 1.8, "DC Fast": 0.8, "DC Ultra": 0.5}

    # ----- chargers (each charger has one company / location / type) -----
    n_chargers = 150
    chargers = pd.DataFrame({
        "ChargerID": [f"CH{1000 + i}" for i in range(n_chargers)],
        "ChargerCompany": rng.choice(companies, n_chargers),
        "Location": rng.choice(locations, n_chargers, p=location_p),
        "ChargerType": rng.choice(list(power_kw), n_chargers, p=[0.40, 0.30, 0.22, 0.08]),
    })
    popularity = rng.lognormal(0, 0.6, n_chargers)
    popularity /= popularity.sum()

    # ----- when sessions start: 2 years, growing trend, evening/morning peaks -----
    start_date = pd.Timestamp("2023-01-01")
    n_days = 730
    day_index = np.arange(n_days)
    day_weight = 1 + 0.8 * day_index / n_days                      # demand grows over time
    weekday = (start_date + pd.to_timedelta(day_index, "D")).dayofweek
    day_weight = day_weight * np.where(weekday >= 5, 1.15, 1.0)    # busier weekends
    day_weight = day_weight / day_weight.sum()
    hour_weight = np.array([1, 0.7, 0.5, 0.5, 0.7, 1.5, 3, 5, 7, 7, 6, 5,
                            5, 5, 5, 5.5, 6, 7, 8.5, 9, 8, 6, 4, 2], dtype=float)
    hour_weight /= hour_weight.sum()

    days = rng.choice(n_days, n_sessions, p=day_weight)
    hours = rng.choice(24, n_sessions, p=hour_weight)
    start = (start_date + pd.to_timedelta(days, "D") + pd.to_timedelta(hours, "h")
             + pd.to_timedelta(rng.integers(0, 60, n_sessions), "m")
             + pd.to_timedelta(rng.integers(0, 60, n_sessions), "s"))

    # ----- session details -----
    picked = chargers.iloc[rng.choice(n_chargers, n_sessions, p=popularity)].reset_index(drop=True)
    df = picked.copy()
    df["UserID"] = [f"U{u}" for u in rng.integers(1, 4001, n_sessions)]

    duration = df["ChargerType"].map(base_hours).to_numpy() * rng.lognormal(0, 0.45, n_sessions)
    overnight = (df["Location"] == "Residential Hub").to_numpy() & ((hours >= 22) | (hours <= 5))
    duration = np.where(overnight, duration * 2.5, duration)
    duration = np.where(df["Location"] == "Hospital", duration * 1.4, duration)
    duration = np.clip(duration, 0.1, 14)

    power = df["ChargerType"].map(power_kw).to_numpy()
    battery_limit = rng.uniform(30, 80, n_sessions)
    demand = np.minimum(power * duration * rng.uniform(0.5, 0.9, n_sessions), battery_limit)
    demand = np.round(demand * rng.normal(1, 0.08, n_sessions), 2).clip(0.5)
    end = start + pd.to_timedelta(duration, "h")

    out = pd.DataFrame({
        "UserID": df["UserID"],
        "ChargerID": df["ChargerID"],
        "ChargerCompany": df["ChargerCompany"],
        "Location": df["Location"],
        "ChargerType": df["ChargerType"],
        "StartDay": start.day_name(),
        "StartTime": start.strftime("%H:%M:%S"),
        "EndDay": end.day_name(),
        "EndTime": end.strftime("%H:%M:%S"),
        "StartDatetime": start.strftime("%Y-%m-%d %H:%M:%S"),
        "EndDatetime": end.strftime("%Y-%m-%d %H:%M:%S"),
        "Duration": np.round(duration, 3),
        "Demand": demand,
    })

    # ----- make it a little "dirty" on purpose, so cleaning has something to do -----
    out.loc[rng.choice(n_sessions, 350, replace=False), "Location"] = np.nan
    out.loc[rng.choice(n_sessions, 200, replace=False), "Demand"] = np.nan
    out.loc[rng.choice(n_sessions, 150, replace=False), "Duration"] = np.nan
    out.loc[rng.choice(n_sessions, 30, replace=False), "Demand"] *= 10     # outliers
    out = pd.concat([out, out.sample(150, random_state=seed)], ignore_index=True)  # duplicates
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    df = generate()
    df.to_csv(config.SAMPLE_FILE, index=False)
    print(f"Sample data saved: {config.SAMPLE_FILE}  ({len(df):,} rows)")


if __name__ == "__main__":
    main()
