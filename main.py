"""End-to-end training pipeline for Heart Disease Risk Classification."""

from __future__ import annotations

import sys
from pathlib import Path

_BASE_DIR: Path = Path(__file__).resolve().parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

from src.config import COMPARISON_CSV_PATH, RANDOM_STATE  # noqa: E402
from src.data import clean_data, generate_eda_plots, load_raw_data  # noqa: E402
from src.evaluate import evaluate_models, save_artifacts, select_best_model  # noqa: E402
from src.preprocess import split_data  # noqa: E402
from src.train import set_global_seeds, train_all_models  # noqa: E402


def run_pipeline() -> None:
    """Execute data loading, cleaning, EDA plotting, CV tuning, evaluation, and saving."""
    set_global_seeds(RANDOM_STATE)

    raw_df, data_source = load_raw_data()
    print(f"Loaded dataset from {data_source}: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns.")

    cleaned_df, cleaning_audit = clean_data(raw_df)
    print(
        f"Cleaned dataset: {cleaning_audit['final_rows']} rows retained "
        f"(dropped {cleaning_audit['rows_dropped_invalid_or_missing']} invalid/missing, "
        f"{cleaning_audit['full_duplicates_removed']} full duplicates)."
    )
    print(f"Target distribution: {cleaning_audit['class_distribution']}")

    eda_paths = generate_eda_plots(cleaned_df)
    print(f"Saved {len(eda_paths)} EDA figures to outputs/figures/.")

    X_train, X_test, y_train, y_test = split_data(cleaned_df)
    print(
        f"Stratified 80/20 split -> train: {len(X_train)} rows "
        f"({y_train.mean():.1%} positive), test: {len(X_test)} rows ({y_test.mean():.1%} positive)."
    )

    trained_results = train_all_models(X_train, y_train)
    comparison_df, artifacts = evaluate_models(trained_results, X_test, y_test)
    best_name, rationale = select_best_model(comparison_df)

    save_artifacts(
        comparison_df=comparison_df,
        artifacts=artifacts,
        best_name=best_name,
        rationale=rationale,
        cleaned_df=cleaned_df,
        cleaning_audit=cleaning_audit,
        data_source=data_source,
        train_size=len(X_train),
        test_size=len(X_test),
    )

    display_cols = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "cv_mean_std",
        "training_time_sec",
    ]
    print("\nModel Comparison (sorted by screening priority: Recall, then F1, then ROC-AUC):")
    print(comparison_df[display_cols].to_string(index=False))
    print(f"\nSelected Best Model: {best_name}")
    print(f"Rationale: {rationale}")
    print(f"Saved comparison table to {COMPARISON_CSV_PATH}")


if __name__ == "__main__":
    run_pipeline()
