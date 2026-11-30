"""Model definitions and 5-fold stratified GridSearchCV training."""

from __future__ import annotations

import random
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import CV_FOLDS, RANDOM_STATE
from src.preprocess import make_model_pipeline


@dataclass
class TrainedModelResult:
    """Container holding a fitted GridSearchCV pipeline and CV metadata."""

    name: str
    pipeline: Pipeline
    best_params: dict[str, Any]
    cv_f1_mean: float
    cv_f1_std: float
    cv_recall_mean: float
    cv_recall_std: float
    cv_roc_auc_mean: float
    training_time_sec: float


def set_global_seeds(seed: int = RANDOM_STATE) -> None:
    """Fix Python and NumPy RNG seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)


def get_model_specs(
    seed: int = RANDOM_STATE,
) -> list[tuple[str, BaseEstimator, dict[str, list[Any]]]]:
    """Return the five candidate classifiers and their GridSearchCV parameter grids."""
    return [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=2000, random_state=seed),
            {
                "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        (
            "K-Nearest Neighbors",
            KNeighborsClassifier(),
            {
                "classifier__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                "classifier__weights": ["uniform", "distance"],
                "classifier__p": [1, 2],
            },
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(random_state=seed),
            {
                "classifier__max_depth": [2, 3, 4, 5, 6, None],
                "classifier__min_samples_split": [2, 5, 10, 15],
                "classifier__min_samples_leaf": [1, 3, 5, 8],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=seed, n_jobs=1),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5, 7, None],
                "classifier__min_samples_leaf": [1, 3, 5],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        (
            "SVM (RBF)",
            SVC(kernel="rbf", probability=True, random_state=seed),
            {
                "classifier__C": [0.1, 0.5, 1.0, 5.0, 10.0],
                "classifier__gamma": ["scale", "auto", 0.05, 0.1, 0.5],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
    ]


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
    seed: int = RANDOM_STATE,
) -> list[TrainedModelResult]:
    """Tune and fit all five pipelines using 5-fold stratified cross-validation."""
    set_global_seeds(seed)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scoring = {
        "f1": "f1",
        "recall": "recall",
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
    }

    results: list[TrainedModelResult] = []
    for name, estimator, param_grid in get_model_specs(seed=seed):
        print(f"Tuning {name} (5-fold CV)...", flush=True)
        pipeline = make_model_pipeline(estimator)
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=scoring,
            refit="f1",
            cv=cv,
            n_jobs=1,
            return_train_score=False,
        )
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.svm")
            grid.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        best_idx = int(grid.best_index_)
        cv_results = grid.cv_results_
        results.append(
            TrainedModelResult(
                name=name,
                pipeline=grid.best_estimator_,
                best_params={
                    k.replace("classifier__", ""): v for k, v in grid.best_params_.items()
                },
                cv_f1_mean=float(cv_results["mean_test_f1"][best_idx]),
                cv_f1_std=float(cv_results["std_test_f1"][best_idx]),
                cv_recall_mean=float(cv_results["mean_test_recall"][best_idx]),
                cv_recall_std=float(cv_results["std_test_recall"][best_idx]),
                cv_roc_auc_mean=float(cv_results["mean_test_roc_auc"][best_idx]),
                training_time_sec=float(elapsed),
            )
        )
    return results
