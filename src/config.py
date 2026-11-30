"""Shared project paths, feature definitions, random seeds, and editorial plot palette."""

from pathlib import Path

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
UCI_HEART_DATASET_ID: int = 45

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_CSV_PATH: Path = DATA_DIR / "heart.csv"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
COMPARISON_CSV_PATH: Path = OUTPUTS_DIR / "model_comparison.csv"
METADATA_JSON_PATH: Path = MODELS_DIR / "model_metadata.json"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.joblib"

NUMERIC_FEATURES: list[str] = ["age", "chol", "trestbps"]
CATEGORICAL_FEATURES: list[str] = ["cp"]
SELECTED_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
RAW_TARGET_COL: str = "num"
TARGET_COL: str = "target"

CLASS_LABELS: dict[int, str] = {
    0: "No Heart Disease",
    1: "Heart Disease",
}

CP_CATEGORIES: list[int] = [1, 2, 3, 4]
CP_LABELS: dict[int, str] = {
    1: "Typical angina",
    2: "Atypical angina",
    3: "Non-anginal pain",
    4: "No symptoms",
}

MODEL_FILE_MAP: dict[str, str] = {
    "Logistic Regression": "logistic_regression.joblib",
    "K-Nearest Neighbors": "knn.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "SVM (RBF)": "svm_rbf.joblib",
}

# Editorial "doctor's paper notes" palette shared between matplotlib plots and the web UI.
PALETTE: dict[str, str] = {
    "paper": "#F6F1E9",
    "paper_alt": "#EFE8DC",
    "ink": "#1F1D1A",
    "ink_muted": "#5C564E",
    "rule": "#D6CCBC",
    "teal": "#255957",
    "soft_red": "#A94438",
    "terracotta": "#B85D43",
    "ochre": "#9C7A3C",
    "slate": "#4E6370",
}

MODEL_COLORS: dict[str, str] = {
    "Logistic Regression": PALETTE["teal"],
    "K-Nearest Neighbors": PALETTE["slate"],
    "Decision Tree": PALETTE["ochre"],
    "Random Forest": PALETTE["terracotta"],
    "SVM (RBF)": PALETTE["soft_red"],
}
