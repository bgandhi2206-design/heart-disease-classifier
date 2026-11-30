"""Stratified train/test splitting and leakage-free scikit-learn preprocessing."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    CP_CATEGORIES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    SELECTED_FEATURES,
    TARGET_COL,
    TEST_SIZE,
)


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified 80/20 split before any preprocessing is fit."""
    X = df[SELECTED_FEATURES].copy()
    y = df[TARGET_COL].copy()
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer scaling numeric inputs and one-hot encoding cp."""
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(
        categories=[CP_CATEGORIES],
        sparse_output=False,
        handle_unknown="ignore",
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_model_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Wrap an estimator with the unfitted preprocessing ColumnTransformer."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )
