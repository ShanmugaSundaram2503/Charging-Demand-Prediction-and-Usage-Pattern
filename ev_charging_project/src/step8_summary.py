"""
STEP 8 - Writes reports/results_summary.md (a ready-made draft for your project documentation).
Run:  python -m src.step8_summary
"""
import json

import pandas as pd

from . import config


def read_csv(name):
    path = config.REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def to_md(df, digits=3):
    return df.round(digits).to_markdown(index=False) if df is not None else "_not available_"


def main():
    print("STEP 8: writing results summary")
    reg, clf = read_csv("regression_results.csv"), read_csv("classification_results.csv")
    ts, resampling = read_csv("ts_results.csv"), read_csv("classification_resampling.csv")
    shap_reg, shap_clf = read_csv("shap_importance_regression.csv"), read_csv("shap_importance_classification.csv")
    meta = json.loads(config.META_FILE.read_text()) if config.META_FILE.exists() else {}
    cleaning = (config.REPORTS_DIR / "cleaning_report.txt")
    insights = (config.REPORTS_DIR / "eda_insights.txt")
    stationarity = (config.REPORTS_DIR / "ts_stationarity.txt")

    lines = ["# Results Summary (auto-generated)\n"]
    lines += ["## 1. Data cleaning\n"] + [f"- {l}" for l in cleaning.read_text().splitlines()] if cleaning.exists() else []
    lines += ["\n## 2. EDA insights\n"] + [f"- {l}" for l in insights.read_text().splitlines()] if insights.exists() else []
    lines += [f"\n## 3. Train / test split\n",
              f"- Train sessions (older): {meta.get('n_train', '?'):,}",
              f"- Test sessions (newest): {meta.get('n_test', '?'):,}",
              f"- High-demand threshold (median demand of train data): {meta.get('demand_median_threshold', 0):.2f}"]
    lines += ["\n## 4. Regression results (sorted by RMSE)\n", to_md(reg)]
    if shap_reg is not None:
        lines.append("\nTop factors for demand (SHAP): " + ", ".join(shap_reg.iloc[:5, 0]))
    lines += ["\n## 5. Classification results (sorted by ROC-AUC)\n", to_md(clf)]
    if shap_clf is not None:
        lines.append("\nTop factors for high-demand sessions (SHAP): " + ", ".join(shap_clf.iloc[:5, 0]))
    lines += ["\n### Class-imbalance techniques\n", to_md(resampling)]
    lines += ["\n## 6. Time series (forecast on the last days, sorted by RMSE)\n", to_md(ts)]
    if stationarity.exists():
        lines += ["\n" + stationarity.read_text().replace("\n", "\n\n")]
    (config.REPORTS_DIR / "results_summary.md").write_text("\n".join(lines))
    print("Saved: reports/results_summary.md")


if __name__ == "__main__":
    main()
