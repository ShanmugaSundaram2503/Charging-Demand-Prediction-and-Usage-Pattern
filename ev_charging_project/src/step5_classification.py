"""
STEP 5 - Classification: is a session High Demand (1) or Normal Demand (0)?
Trains 7 models, checks class imbalance, tries Random Oversampling / SMOTE / ADASYN.
Run:  python -m src.step5_classification
"""
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from . import config, utils

RS = config.RANDOM_STATE

# name -> (model, needs_scaling)
MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=1000), True),
    "Decision Tree": (DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=RS), False),
    "Random Forest": (RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5,
                                             n_jobs=-1, random_state=RS), False),
    "KNN": (KNeighborsClassifier(n_neighbors=15, n_jobs=-1), True),
    "SVM": (SVC(kernel="rbf", C=1.0, random_state=RS), True),
    "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.08, max_depth=6, subsample=0.8,
                              colsample_bytree=0.8, n_jobs=-1, random_state=RS, verbosity=0,
                              eval_metric="logloss"), False),
    "LightGBM": (LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                colsample_bytree=0.8, n_jobs=-1, random_state=RS, verbose=-1), False),
}
TREE_MODELS = ["Decision Tree", "Random Forest", "XGBoost", "LightGBM"]


def get_sampler(kind):
    samplers = {"ros": RandomOverSampler(random_state=RS), "smote": SMOTE(random_state=RS),
                "adasyn": ADASYN(random_state=RS)}
    return samplers.get(kind)


def build_pipeline(model, cat, num, scale, sampler=None):
    """Preprocess -> (optional oversampling, training data only) -> model."""
    steps = [("pre", utils.build_preprocessor(cat, num, scale))]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return ImbPipeline(steps)


def get_scores(pipe, X):
    """Probability of class 1 (SVM has no probabilities, so use its decision score)."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def classification_metrics(y_true, y_pred, score):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, score),
    }


def resampling_comparison(X_train, y_train, X_test, y_test, cat, num, note):
    """Compare: no resampling vs Random Oversampling vs SMOTE vs ADASYN (using LightGBM)."""
    rows = []
    for label, kind in [("No resampling", None), ("Random Oversampling", "ros"),
                        ("SMOTE", "smote"), ("ADASYN", "adasyn")]:
        model = LGBMClassifier(n_estimators=200, learning_rate=0.05, n_jobs=-1,
                               random_state=RS, verbose=-1)
        pipe = build_pipeline(model, cat, num, False, get_sampler(kind) if kind else None)
        try:
            pipe.fit(X_train, y_train)
            scores = classification_metrics(y_test, pipe.predict(X_test), get_scores(pipe, X_test))
            rows.append({"Method": label, **scores, "Data": note})
        except Exception as error:  # e.g. ADASYN cannot run on perfectly balanced data
            rows.append({"Method": label, "Data": note, "Error": str(error)[:80]})
    return pd.DataFrame(rows)


def main():
    print("STEP 5: classification (High vs Normal demand)")
    df = utils.load_features()
    cat, num = utils.load_feature_lists()
    train, test = utils.time_split(df)
    X_train, y_train = train[cat + num], train["HighDemand"]
    X_test, y_test = test[cat + num], test["HighDemand"]

    # ----- 1. Check class balance -----
    share = y_train.value_counts(normalize=True)
    minority_share = float(share.min())
    imbalanced = minority_share < config.IMBALANCE_THRESHOLD
    print(f"  Class balance in training data: High={share.get(1, 0):.1%}  Normal={share.get(0, 0):.1%}")
    print("  -> " + ("IMBALANCED: oversampling will be used." if imbalanced
                     else "Classes are balanced (expected, because the threshold is the median)."))
    kind = config.RESAMPLER
    if kind == "auto":
        kind = "smote" if imbalanced else "none"
    sampler_kind = None if kind == "none" else kind

    # ----- 2. Train and compare models -----
    rows, fitted, curves = [], {}, {}
    for name, (model, scale) in MODELS.items():
        start = time.time()
        Xt, yt = X_train, y_train
        if name == "SVM" and len(X_train) > config.SVM_MAX_TRAIN_ROWS:   # SVM is slow -> sample
            idx = X_train.sample(config.SVM_MAX_TRAIN_ROWS, random_state=RS).index
            Xt, yt = X_train.loc[idx], y_train.loc[idx]
        pipe = build_pipeline(model, cat, num, scale, get_sampler(sampler_kind) if sampler_kind else None)
        pipe.fit(Xt, yt)
        pred, score = pipe.predict(X_test), get_scores(pipe, X_test)
        scores = classification_metrics(y_test, pred, score)
        rows.append({"Model": name, **scores, "Seconds": round(time.time() - start, 1)})
        fitted[name], curves[name] = pipe, roc_curve(y_test, score)[:2]
        print(f"  - {name:<20} Accuracy={scores['Accuracy']:.3f}  F1={scores['F1']:.3f}  AUC={scores['ROC_AUC']:.3f}")

    results = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    results.round(4).to_csv(config.REPORTS_DIR / "classification_results.csv", index=False)

    best = results.loc[0, "Model"]
    best_tree = results[results["Model"].isin(TREE_MODELS)].iloc[0]["Model"]
    joblib.dump(fitted[best], config.MODELS_DIR / "classification_best.joblib")
    joblib.dump(fitted[best_tree], config.MODELS_DIR / "classification_best_tree.joblib")
    (config.MODELS_DIR / "classification_best_name.txt").write_text(f"{best}\n{best_tree}")
    print(f"\nBest model: {best}   (best tree model used for SHAP/LIME: {best_tree})")

    # ----- 3. Charts: ROC curves + confusion matrix of the best model -----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, (fpr, tpr) in curves.items():
        axes[0].plot(fpr, tpr, label=name)
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set_title("ROC curves")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].legend(fontsize=8)
    ConfusionMatrixDisplay.from_predictions(
        y_test, fitted[best].predict(X_test), display_labels=["Normal", "High"],
        ax=axes[1], colorbar=False, cmap="Blues")
    axes[1].set_title(f"Confusion matrix - {best}")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "classification_comparison.png", dpi=120)
    plt.close(fig)

    # ----- 4. Class-imbalance techniques -----
    print("\nComparing oversampling methods (LightGBM)...")
    if imbalanced:
        demo = resampling_comparison(X_train, y_train, X_test, y_test, cat, num,
                                     "Real training data (imbalanced)")
    else:
        # Make an artificially imbalanced training set (25% High) just to demonstrate the methods.
        keep_high = train[train["HighDemand"] == 1].sample(
            n=int((y_train == 0).sum() / 3), random_state=RS)
        small = pd.concat([train[train["HighDemand"] == 0], keep_high])
        demo = resampling_comparison(small[cat + num], small["HighDemand"], X_test, y_test, cat, num,
                                     "DEMO: training set made 25% High on purpose")
    demo.round(4).to_csv(config.REPORTS_DIR / "classification_resampling.csv", index=False)
    cols = [c for c in ["Method", "Accuracy", "Recall", "F1", "ROC_AUC", "Error"] if c in demo.columns]
    print(demo[cols].round(3).to_string(index=False))
    print("Saved: reports/classification_results.csv and models/classification_best.joblib")


if __name__ == "__main__":
    main()
