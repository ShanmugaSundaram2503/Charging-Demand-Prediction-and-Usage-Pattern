"""
STEP 4 - Regression: predict the Demand of a charging session
Trains 6 models, compares them with MAE / MSE / RMSE / R2 and saves the best ones.
Run:  python -m src.step4_regression
"""
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from . import config, utils

RS = config.RANDOM_STATE

# name -> (model, needs_scaling). Tree models do not need scaling.
MODELS = {
    "Linear Regression": (LinearRegression(), True),
    "Decision Tree": (DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=RS), False),
    "Random Forest": (RandomForestRegressor(n_estimators=150, max_depth=12, min_samples_leaf=5,
                                            n_jobs=-1, random_state=RS), False),
    "Gradient Boosting": (GradientBoostingRegressor(n_estimators=150, max_depth=4, random_state=RS), False),
    "XGBoost": (XGBRegressor(n_estimators=300, learning_rate=0.08, max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, n_jobs=-1, random_state=RS, verbosity=0), False),
    "LightGBM": (LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                               colsample_bytree=0.8, n_jobs=-1, random_state=RS, verbose=-1), False),
}
TREE_MODELS = ["Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM"]


def main():
    print("STEP 4: regression (predict demand)")
    df = utils.load_features()
    cat, num = utils.load_feature_lists()
    train, test = utils.time_split(df)
    X_train, y_train = train[cat + num], train["Demand"]
    X_test, y_test = test[cat + num], test["Demand"]

    rows, fitted, predictions = [], {}, {}
    for name, (model, scale) in MODELS.items():
        start = time.time()
        pipe = utils.make_pipeline(model, cat, num, scale)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        scores = utils.regression_metrics(y_test, pred)
        rows.append({"Model": name, **scores, "Seconds": round(time.time() - start, 1)})
        fitted[name], predictions[name] = pipe, pred
        print(f"  - {name:<18} MAE={scores['MAE']:.3f}  RMSE={scores['RMSE']:.3f}  R2={scores['R2']:.3f}")

    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    results.round(4).to_csv(config.REPORTS_DIR / "regression_results.csv", index=False)

    best = results.loc[0, "Model"]
    best_tree = results[results["Model"].isin(TREE_MODELS)].iloc[0]["Model"]
    joblib.dump(fitted[best], config.MODELS_DIR / "regression_best.joblib")
    joblib.dump(fitted[best_tree], config.MODELS_DIR / "regression_best_tree.joblib")
    (config.MODELS_DIR / "regression_best_name.txt").write_text(f"{best}\n{best_tree}")
    print(f"\nBest model: {best}   (best tree model used for SHAP/LIME: {best_tree})")

    # Predictions of the best model on the test period (used by the dashboard)
    pd.DataFrame({"StartDatetime": test["StartDatetime"].values, "Actual": y_test.values,
                  "Predicted": predictions[best]}).to_csv(
        config.REPORTS_DIR / "regression_test_predictions.csv", index=False)

    # Charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.barplot(data=results, x="RMSE", y="Model", ax=axes[0], color="#2a9d8f")
    axes[0].set_title("Regression models - RMSE (lower is better)")
    sample = pd.DataFrame({"Actual": y_test.values, "Predicted": predictions[best]}).sample(
        min(2500, len(y_test)), random_state=RS)
    axes[1].scatter(sample["Actual"], sample["Predicted"], s=6, alpha=0.4, color="#264653")
    top = max(sample["Actual"].max(), sample["Predicted"].max())
    axes[1].plot([0, top], [0, top], color="red", linestyle="--")
    axes[1].set_title(f"{best}: actual vs predicted")
    axes[1].set_xlabel("Actual demand")
    axes[1].set_ylabel("Predicted demand")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "regression_comparison.png", dpi=120)
    plt.close(fig)
    print("Saved: reports/regression_results.csv and models/regression_best.joblib")


if __name__ == "__main__":
    main()
