"""
STEP 7 - Explainable AI: Feature importance, SHAP and LIME
Explains the best tree model of the regression AND the classification task.
Run:  python -m src.step7_explain
"""
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from . import config, utils

RS = config.RANDOM_STATE
warnings.filterwarnings("ignore", category=UserWarning)


def shap_values_for(model, X):
    """SHAP values as a 2-D array (rows x features), for the 'High Demand' class if classification."""
    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):          # older SHAP: one array per class
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:                  # newer SHAP: rows x features x classes
        values = values[:, :, -1]
    return values


def grouped_importance(values, names, cat_cols):
    """Add the one-hot columns of one feature back together (Location_A + Location_B -> Location)."""
    groups = [utils.group_feature(n, cat_cols) for n in names]
    frame = pd.DataFrame(values, columns=groups)
    summed = frame.T.groupby(level=0).sum().T          # per-row sum for each original feature
    return summed.abs().mean().sort_values(ascending=False)


def bar_chart(series, title, filename, color):
    top = series.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top.values, color=color)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / filename, dpi=120)
    plt.close(fig)


def explain_task(task):
    """task = 'regression' or 'classification'."""
    print(f"\n  Explaining the {task} model")
    df = utils.load_features()
    cat, num = utils.load_feature_lists()
    train, test = utils.time_split(df)
    pipe = joblib.load(config.MODELS_DIR / f"{task}_best_tree.joblib")
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    names = utils.clean_feature_names(pipe)

    sample = test.sample(min(config.SHAP_SAMPLE_SIZE, len(test)), random_state=RS)
    X_sample = pre.transform(sample[cat + num])

    # ----- 1. Built-in feature importance -----
    if hasattr(model, "feature_importances_"):
        importance = grouped_importance(
            np.asarray(model.feature_importances_, dtype=float).reshape(1, -1), names, cat)
        importance.to_csv(config.REPORTS_DIR / f"feature_importance_{task}.csv", header=["importance"])
        bar_chart(importance, f"Feature importance ({task})", f"feature_importance_{task}.png", "#2a9d8f")

    # ----- 2. SHAP -----
    shap_vals = shap_values_for(model, X_sample)
    plt.figure()
    shap.summary_plot(shap_vals, X_sample, feature_names=names, show=False, max_display=15)
    plt.title(f"SHAP summary ({task})")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / f"shap_summary_{task}.png", dpi=120)
    plt.close()

    shap_importance = grouped_importance(shap_vals, names, cat)
    shap_importance.to_csv(config.REPORTS_DIR / f"shap_importance_{task}.csv", header=["mean_abs_shap"])
    bar_chart(shap_importance, f"SHAP importance by feature ({task})",
              f"shap_importance_{task}.png", "#e76f51")
    print("  Top factors (SHAP): " + ", ".join(shap_importance.head(5).index))

    # ----- 3. LIME: explain a few single predictions -----
    mode = "regression" if task == "regression" else "classification"
    background = pre.transform(train[cat + num].sample(min(3000, len(train)), random_state=RS))
    predict_fn = model.predict if mode == "regression" else model.predict_proba
    try:
        explainer = LimeTabularExplainer(background, feature_names=names, mode=mode,
                                         discretize_continuous=True, random_state=RS)
        explainer.explain_instance(X_sample[0], predict_fn, num_features=5, num_samples=200)
    except Exception:   # fall back to simple (non-discretised) LIME
        explainer = LimeTabularExplainer(background, feature_names=names, mode=mode,
                                         discretize_continuous=False, random_state=RS)

    meta_rows, contribution_rows = [], []
    actual_col = "Demand" if task == "regression" else "HighDemand"
    for i in range(min(config.LIME_INSTANCES, len(sample))):
        row = sample.iloc[i]
        explanation = explainer.explain_instance(X_sample[i], predict_fn, num_features=10, num_samples=1500)
        fig = explanation.as_pyplot_figure()
        fig.set_size_inches(8, 4.5)
        fig.tight_layout()
        fig.savefig(config.FIGURES_DIR / f"lime_{task}_{i}.png", dpi=110)
        plt.close(fig)
        if mode == "regression":
            predicted = float(model.predict(X_sample[i:i + 1])[0])
        else:
            predicted = float(model.predict_proba(X_sample[i:i + 1])[0, 1])
        meta_rows.append({"instance": i, "StartDatetime": row["StartDatetime"], "Location": row["Location"],
                          "ChargerType": row["ChargerType"], "Actual": row[actual_col], "Predicted": round(predicted, 3)})
        for feature, weight in explanation.as_list():
            contribution_rows.append({"instance": i, "feature_rule": feature, "weight": round(weight, 4)})
    pd.DataFrame(meta_rows).to_csv(config.REPORTS_DIR / f"lime_{task}_meta.csv", index=False)
    pd.DataFrame(contribution_rows).to_csv(config.REPORTS_DIR / f"lime_{task}_contributions.csv", index=False)
    print(f"  LIME explanations saved for {len(meta_rows)} sessions")


def main():
    print("STEP 7: explainability (feature importance, SHAP, LIME)")
    explain_task("regression")
    explain_task("classification")
    print("\nSaved charts in reports/figures")


if __name__ == "__main__":
    main()
