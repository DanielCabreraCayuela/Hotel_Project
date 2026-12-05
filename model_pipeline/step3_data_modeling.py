#Original modelling logic written by Naoufal: the 3models (random forest, logistic regression,
#decision tree), class weights and the grid search setup. Restructuring into functions, docstrings,
#5-fold grouped cross-validation (StratifiedGroupKFold) and pipelines added by Daniel (AI-assisted).
"""Step 3: Data Modeling.

Runs 5-fold StratifiedGroupKFold cross-validation (keeping duplicate/group
bookings bundled together and preserving class balance), trains final candidate
classification models (Random Forest, Decision Tree, and Logistic Regression)
on the full training set, and optionally supports LazyPredict benchmarking and
GridSearchCV hyperparameter tuning.
"""

from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier #added by Naoufal (AI-assisted): k-NN as extra model
# StratifiedGroupKFold keeps duplicate/group bookings together in the same fold;
# make_pipeline + MinMaxScaler ensures scaling is fit strictly inside each CV fold.
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from step2_data_preparation import (
    ARTIFACTS_DIR,
    PREPARED_DATA_PATH,
    compute_feature_groups,
)

TRAINED_MODELS_PATH = ARTIFACTS_DIR / "trained_models.joblib"
# Store 5-fold CV summary metrics separately so Step 4 can display CV alongside test metrics
CV_RESULTS_PATH = ARTIFACTS_DIR / "cv_results.joblib"
CV_SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision", #added by Naoufal (AI-assisted): PR-AUC as extra metric
}


def run_lazy_predict_benchmark(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    sample_size: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Benchmark multiple classifiers on a subsample using LazyClassifier (optional)."""
    # https://pypi.org/project/lazypredict/
    from lazypredict.Supervised import LazyClassifier

    #AI generated (Claude): subsample to avoid RAM crash in LazyPredict
    X_small = X_train.sample(n=sample_size, random_state=random_state)
    y_small = y_train.loc[X_small.index]

    classifier = LazyClassifier()
    models, _ = classifier.fit(X_small, X_test, y_small, y_test)
    print(models)
    return models


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups: pd.Series | None = None,
) -> GridSearchCV:
    """Run 5-fold StratifiedGroupKFold GridSearchCV for RandomForestClassifier (optional)."""
    # https://www.geeksforgeeks.org/machine-learning/hyperparameter-tuning-using-gridsearchcv-and-kerasclassifier/
    base_rf = RandomForestClassifier(class_weight="balanced", random_state=87, n_jobs=-1)
    params = {
        "n_estimators": [500, 1000],
        "max_depth": [10, 20],
    }
    # If no group IDs are provided, derive them from identical feature rows so duplicate
    # reservations are never split across GridSearchCV training and validation folds.
    if groups is None:
        groups = compute_feature_groups(X_train)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=87)
    gs = GridSearchCV(estimator=base_rf, param_grid=params, cv=cv, n_jobs=-1)
    gs.fit(X_train, y_train, groups=groups)
    print(f"Best params are: {gs.best_params_}")
    print(f"Accuracy is: {gs.best_score_}")
    return gs


def _build_estimators(random_state: int = 87) -> dict[str, Any]:
    """Instantiate candidate classifiers with shared hyperparameters."""
    # Shared factory so 5-fold CV and final full-training fits use identical hyperparameters.
    # Tuned hyperparameters (from prior GridSearchCV: max_depth=15, n_estimators=1500)
    return {
        "Random Forest": RandomForestClassifier(
            max_depth=15,
            n_estimators=1500,
            n_jobs=1,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=random_state,
        ),
        "k-NN": KNeighborsClassifier(n_neighbors=15), #added by Naoufal (AI-assisted): k-NN, classifies a booking by its 15 most similar bookings

    }


def print_cv_summary(
    cv_results: dict[str, dict[str, Any]],
    title: str = "5-Fold StratifiedGroupKFold Cross-Validation (Training Set)",
) -> None:
    """Print cross-validation mean ± std metrics for each model."""
    # Shared printer reused by Step 3 (after CV) and Step 4 (alongside hold-out test metrics)
    print(f"\n=== {title} ===")
    for name, summary in cv_results.items():
        print(
            f"{name:20s} | "
            f"Acc: {summary['accuracy']['mean']:.4f}±{summary['accuracy']['std']:.4f} | "
            f"Prec: {summary['precision']['mean']:.4f}±{summary['precision']['std']:.4f} | "
            f"Rec: {summary['recall']['mean']:.4f}±{summary['recall']['std']:.4f} | "
            f"F1: {summary['f1']['mean']:.4f}±{summary['f1']['std']:.4f} | "
            f"AUC: {summary['roc_auc']['mean']:.4f}±{summary['roc_auc']['std']:.4f} | "
            f"PR-AUC: {summary['pr_auc']['mean']:.4f}±{summary['pr_auc']['std']:.4f}" #added by Naoufal (AI-assisted): PR-AUC column
        )


def cross_validate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series | None = None,
    n_splits: int = 5,
    random_state: int = 87,
    scale_per_fold: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run 5-fold StratifiedGroupKFold CV keeping duplicate feature groups together."""
    if groups_train is None:
        groups_train = compute_feature_groups(X_train)

    # StratifiedGroupKFold keeps duplicate/group bookings together in one fold while preserving class balance
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_results: dict[str, dict[str, Any]] = {}

    for name, estimator in _build_estimators(random_state=random_state).items():
        # Wrap unscaled data in a Pipeline with MinMaxScaler so each fold fits the scaler
        # on its 4 training folds only (prevents validation-fold leakage into Logistic Regression).
        model = (
            make_pipeline(MinMaxScaler().set_output(transform="pandas"), estimator)
            if scale_per_fold
            else estimator
        )
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            groups=groups_train,
            scoring=CV_SCORING,
            n_jobs=1,
        )
        cv_results[name] = {
            metric: {
                "mean": float(scores[f"test_{metric}"].mean()),
                "std": float(scores[f"test_{metric}"].std()),
                "folds": scores[f"test_{metric}"],
            }
            for metric in CV_SCORING
        }

    print_cv_summary(
        cv_results,
        title=f"{n_splits}-Fold StratifiedGroupKFold Cross-Validation (Training Set)",
    )
    return cv_results


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 87,
) -> dict[str, Any]:
    """Fit Random Forest, Logistic Regression, and Decision Tree on the training set."""
    models = _build_estimators(random_state=random_state)
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def run_data_modeling(
    prepared: dict[str, Any] | None = None,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run 5-fold StratifiedGroupKFold CV and fit final models on X_train."""
    if prepared is None:
        prepared = joblib.load(PREPARED_DATA_PATH)

    # Run 5-fold CV on unscaled X_train when available so scaling happens inside each fold
    X_cv = prepared.get("X_train_unscaled", prepared["X_train"])
    scale_per_fold = "X_train_unscaled" in prepared
    cv_results = cross_validate_models(
        X_cv,
        prepared["y_train"],
        groups_train=prepared.get("groups_train"),
        scale_per_fold=scale_per_fold,
    )

    # Fit standalone estimators (not Pipelines) on scaled X_train so Step 5 can inspect
    # .feature_importances_ and .coef_ directly without breaking downstream attribute access.
    models = train_models(prepared["X_train"], prepared["y_train"])
    print("\n=== Trained Final Models (Full Training Set) ===")
    for name in models:
        print(f"- {name}")

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(cv_results, CV_RESULTS_PATH)
        print(f"Saved 5-fold CV results to {CV_RESULTS_PATH}")
        joblib.dump(models, TRAINED_MODELS_PATH)
        print(f"Saved trained models to {TRAINED_MODELS_PATH}")

    return models


if __name__ == "__main__":
    run_data_modeling()
