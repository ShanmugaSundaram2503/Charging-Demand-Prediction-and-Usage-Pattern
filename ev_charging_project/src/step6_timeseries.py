"""
STEP 6 - Time series: analyse daily demand and forecast the future
Trend / seasonality / noise, stationarity test, Moving Average, Exponential Smoothing.
Run:  python -m src.step6_timeseries
"""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

from . import config

warnings.filterwarnings("ignore")
PERIOD = config.SEASONAL_PERIOD


def make_daily_series():
    """Total demand per day (days with no sessions count as 0)."""
    df = pd.read_csv(config.CLEAN_FILE, parse_dates=["StartDatetime"])
    daily = df.set_index("StartDatetime")["Demand"].resample("D").agg(["sum", "count"])
    daily.columns = ["demand", "sessions"]
    daily.index.name = "date"
    daily.to_csv(config.DAILY_FILE)
    return daily


def stationarity_report(series):
    """ADF test: p-value < 0.05 means the series is stationary."""
    lines = []
    p_value = adfuller(series)[1]
    lines.append(f"ADF test on daily demand: p-value = {p_value:.4f} -> "
                 + ("stationary" if p_value < 0.05 else "NOT stationary (has trend/seasonality)"))
    if p_value >= 0.05:
        p_diff = adfuller(series.diff().dropna())[1]
        lines.append(f"ADF test after 1st differencing: p-value = {p_diff:.4f} -> "
                     + ("stationary" if p_diff < 0.05 else "still not stationary"))
    return lines


def forecast_all(train, steps):
    """Four simple forecasting methods, each returns 'steps' future values."""
    out = {}
    out["Moving Average (7d)"] = np.repeat(train.iloc[-7:].mean(), steps)
    out["Simple Exp. Smoothing"] = SimpleExpSmoothing(
        train, initialization_method="estimated").fit().forecast(steps).to_numpy()
    out["Holt-Winters (trend+weekly)"] = ExponentialSmoothing(
        train, trend="add", damped_trend=True, seasonal="add", seasonal_periods=PERIOD,
        initialization_method="estimated").fit().forecast(steps).to_numpy()
    last_week = train.iloc[-PERIOD:].to_numpy()
    out["Seasonal Naive (repeat last week)"] = np.resize(last_week, steps)
    return out


def main():
    print("STEP 6: time series analysis")
    daily = make_daily_series()
    series = daily["demand"].astype(float)
    print(f"  Daily series: {len(series)} days ({series.index.min().date()} to {series.index.max().date()})")

    # ----- 1. Trend, seasonality, noise -----
    decomposition = seasonal_decompose(series, model="additive", period=PERIOD)
    fig = decomposition.plot()
    fig.set_size_inches(11, 8)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "ts_decomposition.png", dpi=110)
    plt.close(fig)

    # ----- 2. Stationarity -----
    report = stationarity_report(series)
    for line in report:
        print("  - " + line)
    (config.REPORTS_DIR / "ts_stationarity.txt").write_text("\n".join(report))

    # ----- 3. Hold-out test: hide the last N days, forecast them, compare -----
    horizon = config.FORECAST_DAYS if len(series) > 4 * config.FORECAST_DAYS else max(PERIOD, len(series) // 5)
    train, test = series.iloc[:-horizon], series.iloc[-horizon:]
    holdout = forecast_all(train, horizon)
    rows = []
    for name, pred in holdout.items():
        error = test.to_numpy() - pred
        rows.append({"Model": name, "MAE": np.abs(error).mean(), "RMSE": float(np.sqrt((error ** 2).mean()))})
    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    results.round(2).to_csv(config.REPORTS_DIR / "ts_results.csv", index=False)
    print("\n  Forecast accuracy on the last", horizon, "days:")
    print(results.round(2).to_string(index=False))

    holdout_df = pd.DataFrame({"date": test.index, "Actual": test.values, **holdout})
    holdout_df.to_csv(config.REPORTS_DIR / "ts_holdout_forecasts.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(train.index[-60:], train.iloc[-60:], color="grey", label="History")
    ax.plot(test.index, test.values, color="black", linewidth=2, label="Actual")
    for name, pred in holdout.items():
        ax.plot(test.index, pred, linestyle="--", label=name)
    ax.set_title("Forecast test on the last days of data")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "ts_holdout_forecast.png", dpi=120)
    plt.close(fig)

    # ----- 4. Forecast the real future with the best method -----
    best = results.loc[0, "Model"]
    future_values = forecast_all(series, config.FORECAST_DAYS)[best]
    future_dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=config.FORECAST_DAYS)
    band = 1.96 * results.loc[0, "RMSE"]
    forecast = pd.DataFrame({"date": future_dates, "forecast": future_values,
                             "lower": np.maximum(future_values - band, 0), "upper": future_values + band})
    forecast.round(2).to_csv(config.REPORTS_DIR / "ts_forecast.csv", index=False)
    (config.REPORTS_DIR / "ts_best_model.txt").write_text(best)
    print(f"\n  Best method: {best}  -> next {config.FORECAST_DAYS} days forecast saved.")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(series.index[-120:], series.iloc[-120:], label="History", color="#264653")
    ax.plot(forecast["date"], forecast["forecast"], label=f"Forecast ({best})", color="#e76f51")
    ax.fill_between(forecast["date"], forecast["lower"], forecast["upper"], alpha=0.2, color="#e76f51")
    ax.set_title("Future charging demand forecast")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "ts_future_forecast.png", dpi=120)
    plt.close(fig)

    # ----- 5. Increasing / decreasing periods (average daily demand per month) -----
    monthly = series.resample("MS").mean().to_frame("avg_daily_demand")
    monthly["change_%"] = monthly["avg_daily_demand"].pct_change() * 100
    monthly["trend"] = np.where(monthly["change_%"] > 0, "Increasing",
                                np.where(monthly["change_%"] < 0, "Decreasing", "-"))
    monthly.index.name = "month"
    monthly.round(2).to_csv(config.REPORTS_DIR / "ts_monthly_trend.csv")
    valid = monthly.dropna()
    print(f"  Fastest growing month: {valid['change_%'].idxmax():%b %Y} ({valid['change_%'].max():+.1f}%)")
    print(f"  Biggest drop month:    {valid['change_%'].idxmin():%b %Y} ({valid['change_%'].min():+.1f}%)")

    # Rolling average chart
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(series.index, series, color="lightgrey", label="Daily demand")
    ax.plot(series.rolling(30).mean(), color="#e76f51", linewidth=2, label="30-day moving average")
    ax.set_title("Long-term trend")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "ts_trend.png", dpi=120)
    plt.close(fig)
    print("Saved time-series results in reports/")


if __name__ == "__main__":
    main()
