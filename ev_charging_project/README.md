# ⚡ EV Charging Demand Prediction and Usage Pattern Analysis

An end-to-end machine learning project that analyses EV charging sessions, predicts
charging demand, classifies high-demand sessions, forecasts future demand, explains the
models with SHAP and LIME, and shows everything in a Streamlit dashboard.

**Flow:** Data Cleaning → EDA → Feature Engineering → Regression → Classification →
Time Series → Explainability (SHAP/LIME) → Streamlit Dashboard

## 1. Project structure

```
ev_charging_project/
├── data/
│   ├── raw/              <- PUT YOUR CSV HERE
│   └── processed/        <- cleaned data + features (created automatically)
├── src/
│   ├── config.py         <- all settings in one place
│   ├── utils.py          <- shared helper functions
│   ├── make_sample_data.py   <- creates FAKE data for testing only
│   ├── step1_clean.py        <- data cleaning
│   ├── step2_eda.py          <- charts + insights
│   ├── step3_features.py     <- feature engineering
│   ├── step4_regression.py   <- 6 regression models
│   ├── step5_classification.py <- 7 classifiers + imbalance handling
│   ├── step6_timeseries.py   <- trend, seasonality, forecasting
│   ├── step7_explain.py      <- feature importance, SHAP, LIME
│   └── step8_summary.py      <- auto-written results summary
├── app/streamlit_app.py  <- the dashboard
├── models/               <- saved models (created automatically)
├── reports/              <- result tables, charts, summary (created automatically)
├── notebooks/            <- optional: your own experiments
├── run_pipeline.py       <- runs all steps in order
└── requirements.txt
```

## 2. Setup (one time)

You need Python 3.10 or newer.

```bash
# 1. open a terminal inside the project folder
python -m venv venv

# 2. activate it
#    Windows:      venv\Scripts\activate
#    Mac / Linux:  source venv/bin/activate

# 3. install the libraries
pip install -r requirements.txt
```

## 3. Add the dataset

Download the **Charging Record** CSV (link is in the project PDF) and copy it into
`data/raw/`. Expected columns:

`UserID, ChargerID, ChargerCompany, Location, ChargerType, StartDay, StartTime, EndDay, EndTime, StartDatetime, EndDatetime, Duration, Demand`

> No CSV yet? Skip this step. The project creates a **fake** sample dataset so you can test
> that everything runs. Results on fake data are not real findings.

## 4. Run the project

```bash
python run_pipeline.py          # runs all 8 steps (about 5-15 minutes)
streamlit run app/streamlit_app.py   # opens the dashboard in your browser
```

You can also run one step at a time, e.g. `python run_pipeline.py 4 5`
or `python -m src.step4_regression`.

## 5. What each step produces

| Step | What it does | Main outputs |
|------|--------------|--------------|
| 1 | Removes duplicates, fixes dates/types, fills missing values, caps outliers | `data/processed/clean_data.csv`, `reports/cleaning_report.txt` |
| 2 | EDA charts by charger type, location, company, hour, weekday, month | `reports/figures/eda_*.png`, `reports/eda_insights.txt` |
| 3 | Time features + usage-history features, High/Normal target, time-based train/test split | `data/processed/features.csv` |
| 4 | Linear Reg, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM (MAE, MSE, RMSE, R²) | `reports/regression_results.csv`, `models/regression_best.joblib` |
| 5 | Logistic Reg, Decision Tree, Random Forest, KNN, SVM, XGBoost, LightGBM (Accuracy, Precision, Recall, F1, ROC-AUC) + Random Oversampling / SMOTE / ADASYN | `reports/classification_results.csv`, `reports/classification_resampling.csv` |
| 6 | Decomposition, ADF stationarity test, Moving Average, Exponential Smoothing, Holt-Winters (MAE, RMSE), 30-day forecast | `reports/ts_*.csv`, `reports/figures/ts_*.png` |
| 7 | Feature importance, SHAP, LIME for the best regression and classification models | `reports/figures/shap_*.png`, `lime_*.png` |
| 8 | Writes a draft of your documentation | `reports/results_summary.md` |

## 6. Important design choices (good to mention in your viva)

- **No data leakage.** The train/test split is by time (older sessions train, newest 20% test).
  History features (e.g. a charger's earlier average demand) use only sessions that happened *before*
  each session. `Duration` and end times are not used as features, because they are only known
  after charging finishes (switch `USE_DURATION_AS_FEATURE` in `src/config.py` to see the effect).
- **High Demand = Demand ≥ median** of the training data (as in the project brief), so the classes
  are naturally balanced. Step 5 checks this, and still demonstrates Random Oversampling, SMOTE and
  ADASYN on an artificially imbalanced training set. Oversampling is applied to training data only.
- **Outliers** are capped at the 99th percentile (`OUTLIER_CAP_QUANTILE`).
- **SVM** trains on a sample of 10,000 rows (it is very slow on large data).

## 7. Troubleshooting

| Problem | Fix |
|---------|-----|
| `required columns are missing` | Column names in your CSV differ. Rename them or edit `REQUIRED_COLUMNS` in `src/step1_clean.py` |
| `No valid dates found` | Set `DATETIME_DAYFIRST = True` in `src/config.py` |
| Dashboard says "No results found yet" | Run `python run_pipeline.py` first |
| Pipeline is slow | Normal on a laptop. Reduce `n_estimators` in steps 4/5 or run fewer steps |
| `ModuleNotFoundError` | Activate the virtual environment and run `pip install -r requirements.txt` |

## 8. Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, imbalanced-learn, statsmodels,
SHAP, LIME, Matplotlib, Seaborn, Plotly, Streamlit.
