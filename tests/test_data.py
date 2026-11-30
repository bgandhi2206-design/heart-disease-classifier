"""Tests for data loading, cleaning, impossible value filtering, and binarization."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import RAW_CSV_PATH, SELECTED_FEATURES, TARGET_COL
from src.data import clean_data, load_raw_data


def test_load_raw_data_falls_back_to_csv(tmp_path: Path) -> None:
    """Verify CSV fallback works when remote ucimlrepo fetch fails."""
    sample_csv = tmp_path / "heart.csv"
    sample_df = pd.DataFrame(
        [
            {"age": 54, "chol": 240, "trestbps": 130, "cp": 3, "num": 0},
            {"age": 63, "chol": 285, "trestbps": 160, "cp": 4, "num": 2},
        ]
    )
    sample_df.to_csv(sample_csv, index=False)

    loaded_df, source = load_raw_data(csv_path=sample_csv, dataset_id=-999)
    assert len(loaded_df) == 2
    assert "fallback" in source.lower()


def test_load_raw_data_raises_when_missing_csv(tmp_path: Path) -> None:
    """Verify RuntimeError is raised when both remote fetch and local CSV fail."""
    missing_csv = tmp_path / "missing.csv"
    with pytest.raises(RuntimeError):
        load_raw_data(csv_path=missing_csv, dataset_id=-999)


def test_clean_data_binarization_dedup_and_impossible_values() -> None:
    """Verify target binarization (0 vs 1-4), dedup, and out-of-bound filtering."""
    raw = pd.DataFrame(
        [
            {"age": 50, "chol": 220, "trestbps": 120, "cp": 1, "num": 0},
            {"age": 50, "chol": 220, "trestbps": 120, "cp": 1, "num": 0},  # exact duplicate
            {"age": 60, "chol": 250, "trestbps": 140, "cp": 2, "num": 1},
            {"age": 62, "chol": 260, "trestbps": 145, "cp": 3, "num": 2},
            {"age": 64, "chol": 270, "trestbps": 150, "cp": 4, "num": 3},
            {"age": 66, "chol": 280, "trestbps": 155, "cp": 4, "num": 4},
            {"age": 55, "chol": 0, "trestbps": 130, "cp": 3, "num": 1},  # impossible chol=0
            {"age": 0, "chol": 240, "trestbps": 130, "cp": 3, "num": 0},  # impossible age=0
            {"age": 55, "chol": 240, "trestbps": -5, "cp": 3, "num": 0},  # invalid trestbps
            {"age": 55, "chol": 240, "trestbps": 130, "cp": 9, "num": 0},  # invalid cp
        ]
    )

    cleaned, audit = clean_data(raw)

    assert len(cleaned) == 5
    assert audit["full_duplicates_removed"] == 1
    assert audit["rows_dropped_invalid_or_missing"] == 4
    assert list(cleaned[TARGET_COL]) == [0, 1, 1, 1, 1]
    assert set(cleaned[TARGET_COL].unique()) == {0, 1}


def test_real_cleveland_dataset_cleaning() -> None:
    """Verify the bundled Cleveland CSV cleans to 303 valid rows with 4 selected features."""
    raw_df = pd.read_csv(RAW_CSV_PATH)
    cleaned_df, audit = clean_data(raw_df)

    assert len(cleaned_df) == 303
    assert audit["final_rows"] == 303
    for feature in SELECTED_FEATURES:
        assert feature in cleaned_df.columns
        assert cleaned_df[feature].isna().sum() == 0
    assert set(cleaned_df[TARGET_COL].unique()) == {0, 1}
