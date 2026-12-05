"""Step 4: Data Testing.

Generates predictions and cancellation probabilities on the held-out test set,
compares model performance across classification metrics, prints the Random
Forest confusion matrix, and plots the precision-recall threshold curve.
"""

from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# clone creates an unfitted copy of the Random Forest for learning-curve evaluation;
# StratifiedGroupKFold keeps duplicate/group bookings together across CV folds.
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score, #added by Naoufal (AI-assisted): for PR-AUC
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler

# Import FIGURES_DIR so diagnostic plots save to output/figures/ alongside other charts
from step1_data_understanding import FIGURES_DIR
from step2_data_preparation import (
    ARTIFACTS_DIR,
    PREPARED_DATA_PATH,
    compute_feature_groups,
)
from step3_data_modeling import CV_RESULTS_PATH, TRAINED_MODELS_PATH, print_cv_summary

TEST_RESULTS_PATH = ARTIFACTS_DIR / "test_results.joblib"


def test_models(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Run predictions and compute test metrics for each trained model."""
    results: dict[str, dict[str, Any]] = {}

    print("\nModel Comparison & Accuracy Justification")
    for name, model in models.items():
        preds = model.predict(X_test)
        probas = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "f1": f1_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, probas),
            "pr_auc": average_precision_score(y_test, probas), #added by Naoufal (AI-assisted): PR-AUC on test set
        }
        print(
            f"{name:20s} | Acc: {metrics['accuracy']:.4f} | "
            f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1']:.4f} | AUC: {metrics['roc_auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f}" #added by Naoufal (AI-assisted): PR-AUC column
        )

        results[name] = {
            "preds": preds,
            "probas": probas,
            "metrics": metrics,
        }

    rf_preds = results["Random Forest"]["preds"]
    print("\nRandom Forest Confusion Matrix:\n", confusion_matrix(y_test, rf_preds))
    return results


def plot_precision_recall_threshold(
    y_test: pd.Series,
    rf_probas: Any,
    show_plots: bool = True,
) -> None:
    """Plot Random Forest precision and recall across decision thresholds."""
    precision, recall, thresholds = precision_recall_curve(y_test, rf_probas)

    plt.figure()
    plt.plot(thresholds, precision[:-1], label="Precision")
    plt.plot(thresholds, recall[:-1], label="Recall")
    plt.xlabel("Threshold")
    plt.title("Random Forest Precision & Recall vs. Threshold")
    plt.legend()
    plt.tight_layout()
    if show_plots:
        plt.show()
    plt.close()


def plot_learning_curve(
    rf_model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series | None = None,
    scale_per_fold: bool = True,
    n_splits: int = 5,
    random_state: int = 87,
    show_plots: bool = True,
) -> None:
    """Plot and save Random Forest learning curve using 5-fold StratifiedGroupKFold CV."""
    # Derive group IDs if missing (e.g., when loading older prepared_data.joblib artifacts)
    if groups_train is None:
        groups_train = compute_feature_groups(X_train)

    # Use an explicit 5-fold StratifiedGroupKFold loop rather than sklearn's learning_curve()
    # because grouped folds have slightly unequal sizes and fitting 25x1500 trees with n_jobs=1
    # can stall for several minutes without progress output.
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(cv.split(X_train, y_train, groups_train))
    train_fractions = np.linspace(0.2, 1.0, 5)

    train_sizes: list[int] = []
    train_scores_list: list[list[float]] = []
    val_scores_list: list[list[float]] = []

    print("\nComputing Random Forest learning curve (5-fold StratifiedGroupKFold)...")
    for frac in train_fractions:
        fold_train_aucs: list[float] = []
        fold_val_aucs: list[float] = []
        fold_sizes: list[int] = []

        for fold_idx, (tr_idx, val_idx) in enumerate(folds):
            # Sample `frac` of this fold's training rows randomly (avoids taking a time-ordered prefix)
            rng = np.random.default_rng(random_state + fold_idx)
            n_samples = max(1, int(round(len(tr_idx) * frac)))
            sub_idx = rng.choice(tr_idx, size=n_samples, replace=False) if frac < 1.0 else tr_idx
            fold_sizes.append(len(sub_idx))

            X_tr_fold = X_train.iloc[sub_idx]
            y_tr_fold = y_train.iloc[sub_idx]
            X_val_fold = X_train.iloc[val_idx]
            y_val_fold = y_train.iloc[val_idx]

            # Scale strictly inside each fold when using unscaled X_train
            if scale_per_fold:
                scaler = MinMaxScaler().set_output(transform="pandas")
                X_tr_fold = scaler.fit_transform(X_tr_fold)
                X_val_fold = scaler.transform(X_val_fold)

            # Clone Random Forest settings and cap trees at 250 for the diagnostic curve so
            # all 25 fits complete quickly while preserving the same bias/variance trend.
            lc_rf = clone(rf_model)
            lc_rf.set_params(n_estimators=min(rf_model.n_estimators, 250))
            lc_rf.fit(X_tr_fold, y_tr_fold)

            fold_train_aucs.append(roc_auc_score(y_tr_fold, lc_rf.predict_proba(X_tr_fold)[:, 1]))
            fold_val_aucs.append(roc_auc_score(y_val_fold, lc_rf.predict_proba(X_val_fold)[:, 1]))

        mean_size = int(round(float(np.mean(fold_sizes))))
        train_sizes.append(mean_size)
        train_scores_list.append(fold_train_aucs)
        val_scores_list.append(fold_val_aucs)
        print(
            f"  Train size {mean_size:,} ({frac:.0%}): "
            f"Train AUC = {np.mean(fold_train_aucs):.4f} | "
            f"CV Val AUC = {np.mean(fold_val_aucs):.4f}"
        )

    train_scores = np.array(train_scores_list)
    val_scores = np.array(val_scores_list)
    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_mean, "o-", color="#4C72B0", linewidth=2, label="Training ROC-AUC")
    ax.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        color="#4C72B0",
        alpha=0.15,
    )
    ax.plot(
        train_sizes,
        val_mean,
        "o-",
        color="#DD8452",
        linewidth=2,
        label="5-Fold StratifiedGroupKFold Validation ROC-AUC",
    )
    ax.fill_between(
        train_sizes,
        val_mean - val_std,
        val_mean + val_std,
        color="#DD8452",
        alpha=0.15,
    )

    ax.set_title("Random Forest Learning Curve (Grouped 5-Fold CV)")
    ax.set_xlabel("Training Set Size (Number of Reservations)")
    ax.set_ylabel("ROC-AUC Score")
    ax.grid(alpha=0.35, linestyle="--")
    ax.legend(loc="lower right")
    plt.tight_layout()

    # Save learning curve figure into output/figures/
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "random_forest_learning_curve.png", dpi=300, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig)


def run_data_testing(
    prepared: dict[str, Any] | None = None,
    models: dict[str, Any] | None = None,
    cv_results: dict[str, dict[str, Any]] | None = None,
    show_plots: bool = True,
    save_artifacts: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load prepared data and trained models (if needed) and evaluate on X_test."""
    if prepared is None:
        prepared = joblib.load(PREPARED_DATA_PATH)
    if models is None:
        models = joblib.load(TRAINED_MODELS_PATH)
    # Load saved 5-fold CV summary if Step 4 is run standalone after Step 3
    if cv_results is None and CV_RESULTS_PATH.exists():
        cv_results = joblib.load(CV_RESULTS_PATH)

    # Print 5-fold CV validation metrics before hold-out test metrics for easy comparison
    if cv_results is not None:
        print_cv_summary(cv_results)

    X_test = prepared["X_test"]
    y_test = prepared["y_test"]

    test_results = test_models(models, X_test, y_test)
    plot_precision_recall_threshold(
        y_test,
        test_results["Random Forest"]["probas"],
        show_plots=show_plots,
    )

    # Plot Random Forest learning curve using unscaled X_train (scaled per fold) and group IDs
    # to diagnose bias/variance and verify whether more training data improves generalization.
    X_lc = prepared.get("X_train_unscaled", prepared["X_train"])
    plot_learning_curve(
        models["Random Forest"],
        X_lc,
        prepared["y_train"],
        groups_train=prepared.get("groups_train"),
        scale_per_fold="X_train_unscaled" in prepared,
        show_plots=show_plots,
    )

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(test_results, TEST_RESULTS_PATH)
        print(f"Saved test results to {TEST_RESULTS_PATH}")

    return test_results


if __name__ == "__main__":
    run_data_testing()
