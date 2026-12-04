"""
EV Charging Demand Dashboard
Run:  streamlit run app/streamlit_app.py
(first run the pipeline once:  python run_pipeline.py)
"""
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config, utils

st.set_page_config(page_title="EV Charging Demand Dashboard", page_icon="⚡", layout="wide")
REPORTS, FIGURES = config.REPORTS_DIR, config.FIGURES_DIR


# ------------------------------------------------------------------ loading helpers
@st.cache_data
def load_features():
    return utils.load_features()


@st.cache_data
def load_report(name):
    path = REPORTS / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource
def load_model(name):
    return joblib.load(config.MODELS_DIR / name)


def show_image(name, caption=None):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.info(f"Chart not found: {name}. Run the pipeline first.")


if not config.FEATURE_FILE.exists() or not (config.MODELS_DIR / "regression_best.joblib").exists():
    st.title("⚡ EV Charging Demand Dashboard")
    st.error("No results found yet. Open a terminal in the project folder and run:  `python run_pipeline.py`")
    st.stop()

df = load_features()
cat_cols, num_cols = utils.load_feature_lists()

# ------------------------------------------------------------------ sidebar filters
st.sidebar.title("🔎 Filters")
min_date, max_date = df["StartDatetime"].dt.date.min(), df["StartDatetime"].dt.date.max()
date_range = st.sidebar.date_input("Date range", (min_date, max_date), min_value=min_date, max_value=max_date)
if len(date_range) != 2:
    st.info("Select both a start and an end date in the sidebar.")
    st.stop()
locations = st.sidebar.multiselect("Location", sorted(df["Location"].unique()), default=sorted(df["Location"].unique()))
types = st.sidebar.multiselect("Charger type", sorted(df["ChargerType"].unique()), default=sorted(df["ChargerType"].unique()))
companies = st.sidebar.multiselect("Company", sorted(df["ChargerCompany"].unique()), default=sorted(df["ChargerCompany"].unique()))
st.sidebar.caption("Filters apply to the Overview tab.")

mask = (
    (df["StartDatetime"].dt.date >= date_range[0]) & (df["StartDatetime"].dt.date <= date_range[1])
    & df["Location"].isin(locations) & df["ChargerType"].isin(types) & df["ChargerCompany"].isin(companies)
)
view = df[mask]

st.title("⚡ EV Charging Demand Dashboard")
tab_overview, tab_predict, tab_ts, tab_models, tab_explain = st.tabs(
    ["📊 Overview", "🔮 Predictions", "📈 Time Series", "🏁 Model Comparison", "🔍 Explainability"])

# ------------------------------------------------------------------ TAB 1: overview
with tab_overview:
    if view.empty:
        st.warning("No sessions match the filters.")
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Charging sessions", f"{len(view):,}")
        k2.metric("Total demand", f"{view['Demand'].sum():,.0f}")
        k3.metric("Avg demand / session", f"{view['Demand'].mean():.1f}")
        k4.metric("Active chargers", f"{view['ChargerID'].nunique():,}")
        k5.metric("High-demand sessions", f"{view['HighDemand'].mean():.0%}")

        c1, c2 = st.columns(2)
        by_loc = view.groupby("Location")["Demand"].agg(["mean", "sum"]).reset_index().sort_values("sum", ascending=False)
        c1.plotly_chart(px.bar(by_loc, x="Location", y="sum", title="Total demand by location",
                               labels={"sum": "Total demand"}))
        by_type = view.groupby("ChargerType")["Demand"].mean().reset_index()
        c2.plotly_chart(px.bar(by_type, x="ChargerType", y="Demand", title="Average demand by charger type",
                               color="ChargerType"))

        c3, c4 = st.columns(2)
        by_hour = view.groupby("hour")["Demand"].agg(["size", "mean"]).reset_index()
        c3.plotly_chart(px.bar(by_hour, x="hour", y="size", title="Sessions by hour of day",
                               labels={"size": "Sessions"}))
        by_company = view.groupby("ChargerCompany")["Demand"].agg(["size", "mean"]).reset_index()
        c4.plotly_chart(px.bar(by_company, x="ChargerCompany", y="mean", title="Average demand by company",
                               labels={"mean": "Avg demand"}))

        trend = view.set_index("StartDatetime")["Demand"].resample("W").sum().reset_index()
        st.plotly_chart(px.line(trend, x="StartDatetime", y="Demand", title="Weekly total demand"))

# ------------------------------------------------------------------ TAB 2: predictions
with tab_predict:
    st.subheader("Predict a future charging session")
    st.caption("Pick a charger and a time. The usage-history values are filled from your data - change them if you like.")
    left, right = st.columns(2)
    charger_id = left.selectbox("Charger ID", sorted(df["ChargerID"].unique()))
    charger_rows = df[df["ChargerID"] == charger_id]
    latest = charger_rows.iloc[-1]
    left.write(f"**Company:** {latest['ChargerCompany']}  |  **Location:** {latest['Location']}  |  **Type:** {latest['ChargerType']}")
    day = right.date_input("Date", max_date + dt.timedelta(days=1))
    time_of_session = right.time_input("Start time", dt.time(18, 0))

    with st.expander("Usage history (auto-filled)"):
        h1, h2, h3 = st.columns(3)
        user_sessions = h1.number_input("User's earlier sessions", 0, 10000, int(df["user_prev_sessions"].median()) if "user_prev_sessions" in df else 0)
        user_avg = h2.number_input("User's average demand", 0.0, 1000.0, float(df["Demand"].mean()))
        charger_avg = h3.number_input("Charger's average demand", 0.0, 1000.0, float(charger_rows["Demand"].mean()))
        h4, h5, h6 = st.columns(3)
        location_avg = h4.number_input("Location's average demand", 0.0, 1000.0, float(df[df["Location"] == latest["Location"]]["Demand"].mean()))
        charger_7d = h5.number_input("Charger sessions in last 7 days", 0, 1000, int(latest["charger_sessions_last_7d"]))
        location_24h = h6.number_input("Location sessions in last 24 hours", 0, 1000, int(latest["location_sessions_last_24h"]))
        duration = h1.number_input("Duration (hours)", 0.0, 24.0, 1.0) if "Duration" in num_cols else None

    when = pd.Timestamp.combine(day, time_of_session)
    row = {
        "ChargerCompany": latest["ChargerCompany"], "Location": latest["Location"],
        "ChargerType": latest["ChargerType"], "TimeOfDay": utils.time_of_day(when.hour),
        "hour": when.hour, "day": when.day, "month": when.month, "dayofweek": when.dayofweek,
        "is_weekend": int(when.dayofweek >= 5), "is_peak_hour": int(when.hour in utils.PEAK_HOURS),
        "user_prev_sessions": user_sessions, "user_prev_avg_demand": user_avg,
        "charger_prev_avg_demand": charger_avg, "location_prev_avg_demand": location_avg,
        "charger_sessions_last_7d": charger_7d, "location_sessions_last_24h": location_24h,
        "Duration": duration,
    }
    X_new = pd.DataFrame([row])[cat_cols + num_cols]

    reg_model, clf_model = load_model("regression_best.joblib"), load_model("classification_best.joblib")
    predicted_demand = float(reg_model.predict(X_new)[0])
    type_avg = float(df[df["ChargerType"] == latest["ChargerType"]]["Demand"].mean())
    if hasattr(clf_model, "predict_proba"):
        prob_high = float(clf_model.predict_proba(X_new)[0, 1])
    else:
        prob_high = float(clf_model.predict(X_new)[0])
    is_high = clf_model.predict(X_new)[0] == 1

    r1, r2 = st.columns(2)
    with r1:
        st.markdown("#### Regression: predicted demand")
        st.metric("Predicted demand", f"{predicted_demand:.1f}", f"{predicted_demand - type_avg:+.1f} vs {latest['ChargerType']} average")
    with r2:
        st.markdown("#### Classification: high-demand session?")
        st.metric("Prediction", "🔴 High demand" if is_high else "🟢 Normal demand", f"probability of high demand: {prob_high:.0%}", delta_color="off")
    st.caption(f"High demand means demand >= {json.loads(config.META_FILE.read_text())['demand_median_threshold']:.1f} (median of the training data).")

    st.markdown("#### How well did the best regression model do on the test period?")
    test_pred = load_report("regression_test_predictions.csv")
    if test_pred is not None:
        test_pred["StartDatetime"] = pd.to_datetime(test_pred["StartDatetime"])
        daily_pred = test_pred.set_index("StartDatetime").resample("D").mean().reset_index()
        fig = go.Figure()
        fig.add_scatter(x=daily_pred["StartDatetime"], y=daily_pred["Actual"], name="Actual (daily avg)")
        fig.add_scatter(x=daily_pred["StartDatetime"], y=daily_pred["Predicted"], name="Predicted (daily avg)")
        st.plotly_chart(fig)

# ------------------------------------------------------------------ TAB 3: time series
with tab_ts:
    daily = pd.read_csv(config.DAILY_FILE)
    forecast, ts_results = load_report("ts_forecast.csv"), load_report("ts_results.csv")
    monthly = load_report("ts_monthly_trend.csv")
    if forecast is None:
        st.info("Run the pipeline first (step 6).")
    else:
        daily["date"] = pd.to_datetime(daily["date"])
        forecast["date"] = pd.to_datetime(forecast["date"])
        best_name = (REPORTS / "ts_best_model.txt").read_text()
        st.subheader(f"Next {len(forecast)} days forecast  ({best_name})")
        fig = go.Figure()
        recent = daily.tail(120)
        fig.add_scatter(x=recent["date"], y=recent["demand"], name="History")
        fig.add_scatter(x=forecast["date"], y=forecast["upper"], line=dict(width=0), showlegend=False)
        fig.add_scatter(x=forecast["date"], y=forecast["lower"], fill="tonexty", line=dict(width=0), name="Likely range")
        fig.add_scatter(x=forecast["date"], y=forecast["forecast"], name="Forecast", line=dict(color="#e76f51"))
        st.plotly_chart(fig)
        c1, c2 = st.columns(2)
        c1.markdown("**Forecast accuracy (last days held back)**")
        c1.dataframe(ts_results)
        stationarity = REPORTS / "ts_stationarity.txt"
        if stationarity.exists():
            c2.markdown("**Stationarity check**")
            c2.text(stationarity.read_text())
        st.markdown("**Is demand going up or down? (average daily demand per month)**")
        if monthly is not None:
            fig = px.bar(monthly, x="month", y="avg_daily_demand", color="trend",
                         color_discrete_map={"Increasing": "#2a9d8f", "Decreasing": "#e76f51", "-": "grey"})
            st.plotly_chart(fig)
        show_image("ts_decomposition.png", "Trend, seasonality and noise")

# ------------------------------------------------------------------ TAB 4: model comparison
with tab_models:
    reg_results, clf_results = load_report("regression_results.csv"), load_report("classification_results.csv")
    st.subheader("Regression models (lower RMSE is better)")
    if reg_results is not None:
        st.dataframe(reg_results)
        st.plotly_chart(px.bar(reg_results, x="Model", y="RMSE", color="Model"))
    st.subheader("Classification models (higher ROC-AUC is better)")
    if clf_results is not None:
        st.dataframe(clf_results)
        st.plotly_chart(px.bar(clf_results.melt(id_vars="Model", value_vars=["Accuracy", "F1", "ROC_AUC"]),
                               x="Model", y="value", color="variable", barmode="group"))
    show_image("classification_comparison.png")
    st.subheader("Class-imbalance techniques")
    resampling = load_report("classification_resampling.csv")
    if resampling is not None:
        st.dataframe(resampling)

# ------------------------------------------------------------------ TAB 5: explainability
with tab_explain:
    task = st.radio("Which model?", ["regression", "classification"], horizontal=True,
                    format_func=lambda t: "Regression (demand amount)" if t == "regression" else "Classification (high demand)")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Feature importance (from the model)**")
        show_image(f"feature_importance_{task}.png")
    with e2:
        st.markdown("**SHAP importance (impact on predictions)**")
        show_image(f"shap_importance_{task}.png")
    st.markdown("**SHAP summary** - each dot is a session; red = high feature value; right = pushes prediction up")
    show_image(f"shap_summary_{task}.png")

    st.markdown("### LIME: why did the model predict this for one session?")
    lime_meta = load_report(f"lime_{task}_meta.csv")
    lime_table = load_report(f"lime_{task}_contributions.csv")
    if lime_meta is not None:
        choice = st.selectbox("Pick a session", lime_meta["instance"],
                              format_func=lambda i: f"#{i}  {lime_meta.loc[i, 'Location']} | {lime_meta.loc[i, 'ChargerType']} | {lime_meta.loc[i, 'StartDatetime']}")
        st.write(f"Actual: **{lime_meta.loc[choice, 'Actual']}**   |   Model predicted: **{lime_meta.loc[choice, 'Predicted']}**")
        show_image(f"lime_{task}_{choice}.png")
        st.dataframe(lime_table[lime_table["instance"] == choice].drop(columns="instance"))
