"""Patient inference helper and CLI for Heart Disease Risk Classification."""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

_BASE_DIR: Path = Path(__file__).resolve().parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

from src.config import (  # noqa: E402
    BEST_MODEL_PATH,
    CLASS_LABELS,
    CP_CATEGORIES,
    CP_LABELS,
    METADATA_JSON_PATH,
    MODEL_FILE_MAP,
    MODELS_DIR,
    SELECTED_FEATURES,
)

_COUNT_WORDS = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}


def models_exist(models_dir: Path | None = None) -> bool:
    """Return True only when metadata, best_model, and all five model files exist."""
    target_dir = models_dir or MODELS_DIR
    meta_path = target_dir / "model_metadata.json" if models_dir else METADATA_JSON_PATH
    best_path = target_dir / "best_model.joblib" if models_dir else BEST_MODEL_PATH
    if not target_dir.exists() or not meta_path.exists() or not best_path.exists():
        return False
    return all((target_dir / filename).exists() for filename in MODEL_FILE_MAP.values())


@lru_cache(maxsize=1)
def load_model_bundle() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load saved metadata and all five trained scikit-learn pipelines."""
    if not METADATA_JSON_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {METADATA_JSON_PATH}. Run `python main.py` first."
        )
    metadata = json.loads(METADATA_JSON_PATH.read_text(encoding="utf-8"))
    pipelines: dict[str, Any] = {}
    for model_name, filename in MODEL_FILE_MAP.items():
        path = MODELS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Saved model missing at {path}. Run `python main.py` first.")
        pipelines[model_name] = joblib.load(path)
    return metadata, pipelines


def validate_patient_inputs(age: float, chol: float, trestbps: float, cp: int) -> list[str]:
    """Validate hard physiological bounds and return gentle advisory notes for unusual values."""
    if age <= 0 or age > 120:
        raise ValueError("Age must be between 1 and 120 years.")
    if chol <= 0 or chol > 1000:
        raise ValueError("Cholesterol must be between 1 and 1000 mg/dL.")
    if trestbps <= 0 or trestbps > 300:
        raise ValueError("Resting blood pressure must be between 1 and 300 mm Hg.")
    if int(cp) not in CP_CATEGORIES:
        raise ValueError("Chest pain type (cp) must be 1, 2, 3, or 4.")

    warnings: list[str] = []
    if age < 25 or age > 85:
        warnings.append("Age falls outside the 29-77 year range seen in the Cleveland cohort.")
    if trestbps >= 160:
        warnings.append(
            "That blood pressure looks unusually high, please double-check the cuff reading."
        )
    elif trestbps < 90:
        warnings.append(
            "That resting blood pressure looks unusually low, please double-check the entry."
        )
    if chol >= 320:
        warnings.append("That cholesterol value is markedly elevated; verify the unit is mg/dL.")
    elif chol < 120:
        warnings.append(
            "That cholesterol value is below the Cleveland cohort minimum (126 mg/dL); please verify."
        )
    return warnings


def _build_plain_english_explanation(
    age: float,
    chol: float,
    trestbps: float,
    cp: int,
    predicted_label: int,
    metadata: dict[str, Any],
) -> str:
    """Draft a calm, human-readable note explaining how these four entries compare to the cohort."""
    context = metadata.get("dataset", {}).get("feature_context", {})
    numeric_ctx = context.get("numeric", {})
    cp_ctx = context.get("cp_rates", {}).get(str(cp), {})

    notes: list[str] = []
    cp_rate = cp_ctx.get("heart_disease_rate")
    cp_name = CP_LABELS[int(cp)].lower()
    if cp == 4:
        notes.append(
            f"Reporting no chest pain symptoms (cp=4) is paradoxically the strongest risk marker in this "
            f"303-patient Cleveland cohort ({cp_rate:.0%} had angiographic disease, often reflecting silent ischemia)."
        )
    elif cp in (2, 3) and cp_rate is not None:
        notes.append(
            f"Chest discomfort described as {cp_name} carried a lower observed rate in this dataset "
            f"({cp_rate:.0%} positive), pulling the estimate toward lower risk."
        )
    elif cp == 1 and cp_rate is not None:
        notes.append(
            f"Typical angina occurred in only {cp_ctx.get('count', 23)} cohort patients, with {cp_rate:.0%} testing positive."
        )

    chol_mean = numeric_ctx.get("chol", {}).get("mean", 246.7)
    age_mean = numeric_ctx.get("age", {}).get("mean", 54.4)

    numeric_cues: list[str] = []
    if age >= age_mean + 4:
        numeric_cues.append(
            f"age ({int(round(age))}) is above the cohort average of {age_mean:.0f}"
        )
    elif age <= age_mean - 4:
        numeric_cues.append(
            f"age ({int(round(age))}) is younger than the cohort average of {age_mean:.0f}"
        )

    if trestbps >= 140:
        numeric_cues.append(
            f"resting blood pressure ({int(round(trestbps))} mm Hg) sits in an elevated range"
        )
    elif trestbps <= 120:
        numeric_cues.append(
            f"resting blood pressure ({int(round(trestbps))} mm Hg) sits in a calmer range"
        )

    if chol >= 260:
        numeric_cues.append(
            f"total cholesterol ({int(round(chol))} mg/dL) is higher than the cohort average ({chol_mean:.0f})"
        )
    elif chol <= 210:
        numeric_cues.append(
            f"total cholesterol ({int(round(chol))} mg/dL) is below the cohort average ({chol_mean:.0f})"
        )

    if numeric_cues:
        notes.append("Clinically, " + "; ".join(numeric_cues) + ".")
    else:
        direction = "elevated" if predicted_label == 1 else "moderate"
        notes.append(
            f"Age ({int(round(age))}), cholesterol ({int(round(chol))} mg/dL), and resting blood pressure "
            f"({int(round(trestbps))} mm Hg) sit close to the middle of the cohort, leaving the chest-pain profile to carry more weight toward a {direction} estimate."
        )

    return " ".join(notes)


def predict_patient(age: float, chol: float, trestbps: float, cp: int) -> dict[str, Any]:
    """Predict heart disease risk for one patient using all five saved models."""
    cp_int = int(cp)
    warnings = validate_patient_inputs(float(age), float(chol), float(trestbps), cp_int)
    metadata, pipelines = load_model_bundle()

    row_df = pd.DataFrame(
        [{"age": float(age), "chol": float(chol), "trestbps": float(trestbps), "cp": cp_int}],
        columns=SELECTED_FEATURES,
    )

    best_name = metadata["best_model"]["name"]
    ordered_names = [row["model"] for row in metadata.get("models", [])] or list(pipelines.keys())

    model_votes: list[dict[str, Any]] = []
    best_prob = 0.5
    best_label = 0

    for name in ordered_names:
        pipe = pipelines[name]
        prob = float(pipe.predict_proba(row_df)[0, 1])
        label = int(pipe.predict(row_df)[0])
        is_best = name == best_name
        if is_best:
            best_prob = prob
            best_label = label
        model_votes.append(
            {
                "model": name,
                "predicted_label": label,
                "predicted_class": CLASS_LABELS[label],
                "probability": round(prob, 4),
                "is_best": is_best,
            }
        )

    agree_count = sum(1 for vote in model_votes if vote["predicted_label"] == best_label)
    total_models = len(model_votes)
    positive_votes = sum(1 for vote in model_votes if vote["predicted_label"] == 1)

    count_word = _COUNT_WORDS.get(agree_count, str(agree_count))
    if best_label == 1:
        headline = f"Based on these four details, the models lean toward an elevated risk. {count_word} of {_COUNT_WORDS.get(total_models, total_models).lower()} agree."
    else:
        headline = f"Based on these four details, the models lean toward lower risk. {count_word} of {_COUNT_WORDS.get(total_models, total_models).lower()} agree."

    explanation = _build_plain_english_explanation(
        float(age), float(chol), float(trestbps), cp_int, best_label, metadata
    )

    return {
        "input": {
            "age": float(age),
            "chol": float(chol),
            "trestbps": float(trestbps),
            "cp": cp_int,
            "cp_label": CP_LABELS[cp_int],
        },
        "predicted_label": best_label,
        "predicted_class": CLASS_LABELS[best_label],
        "probability": round(best_prob, 4),
        "best_model": best_name,
        "agreement": {
            "agree_count": agree_count,
            "total_models": total_models,
            "positive_votes": positive_votes,
            "negative_votes": total_models - positive_votes,
        },
        "model_votes": model_votes,
        "summary": headline,
        "explanation": explanation,
        "warnings": warnings,
        "disclaimer": (
            "This estimate is an educational illustration based on four features from 303 historical "
            "patient records. It is not a medical diagnosis—please speak with a doctor about any symptoms or lab values."
        ),
    }


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for single-patient risk prediction."""
    parser = argparse.ArgumentParser(
        description="Predict Heart Disease risk from age, cholesterol, resting BP, and chest pain type."
    )
    parser.add_argument("--age", type=float, required=True, help="Patient age in years.")
    parser.add_argument(
        "--chol", type=float, required=True, help="Total serum cholesterol in mg/dL."
    )
    parser.add_argument(
        "--trestbps", type=float, required=True, help="Resting systolic blood pressure in mm Hg."
    )
    parser.add_argument(
        "--cp",
        type=int,
        required=True,
        choices=CP_CATEGORIES,
        help="Chest pain type: 1=Typical angina, 2=Atypical angina, 3=Non-anginal pain, 4=No symptoms.",
    )
    parser.add_argument("--json", action="store_true", help="Print output as formatted JSON.")
    return parser.parse_args()


def main() -> None:
    """Run CLI patient risk inference and print a readable report or JSON."""
    args = _parse_args()
    result = predict_patient(age=args.age, chol=args.chol, trestbps=args.trestbps, cp=args.cp)
    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(
        f"Predicted class : {result['predicted_class']} ({result['probability']:.1%} probability via {result['best_model']})"
    )
    print(f"Summary         : {result['summary']}")
    print(f"Notes           : {result['explanation']}")
    if result["warnings"]:
        for warn in result["warnings"]:
            print(f"Check input     : {warn}")
    print("\nModel votes:")
    for vote in result["model_votes"]:
        tag = " [selected]" if vote["is_best"] else ""
        print(
            f"  - {vote['model']:<20} {vote['predicted_class']:<17} ({vote['probability']:.1%}){tag}"
        )
    print(f"\nNote: {result['disclaimer']}")


if __name__ == "__main__":
    main()
