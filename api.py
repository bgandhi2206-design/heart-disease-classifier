"""FastAPI application serving the Heart Disease Risk Classification UI and API."""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

BASE_DIR: Path = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from main import run_pipeline  # noqa: E402
from predict import load_model_bundle, models_exist, predict_patient  # noqa: E402

WEB_DIR: Path = BASE_DIR / "web"
MODELS_DIR: Path = BASE_DIR / "models"
DATA_DIR: Path = BASE_DIR / "data"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
METADATA_JSON_PATH: Path = MODELS_DIR / "model_metadata.json"

_FIELD_MESSAGES: dict[str, str] = {
    "age": "Age must be between 1 and 120 years.",
    "chol": "Cholesterol must be between 1 and 1000 mg/dL.",
    "trestbps": "Resting blood pressure must be between 1 and 300 mm Hg.",
    "cp": "Chest pain type (cp) must be 1 (Typical angina), 2 (Atypical angina), 3 (Non-anginal pain), or 4 (No symptoms).",
}


def ensure_artifacts_ready() -> None:
    """Verify trained models and chart figures exist, running training once if missing."""
    missing_models = not models_exist(MODELS_DIR)
    missing_figures = not FIGURES_DIR.exists() or not any(FIGURES_DIR.glob("*.png"))
    if missing_models or missing_figures:
        if missing_models:
            print(
                f"[startup] Model files not found or incomplete in {MODELS_DIR}. "
                "Running the training pipeline once before starting..."
            )
        else:
            print(
                f"[startup] Evaluation figures missing in {FIGURES_DIR}. "
                "Running the training pipeline to regenerate artifacts..."
            )
        run_pipeline()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load trained models once on server startup (auto-training if needed)."""
    application.state.models_loaded = False
    ensure_artifacts_ready()
    load_model_bundle.cache_clear()
    load_model_bundle()
    application.state.models_loaded = True
    print(f"[startup] Loaded all five classifiers from {MODELS_DIR}.")
    yield
    load_model_bundle.cache_clear()
    application.state.models_loaded = False


app = FastAPI(
    title="Heart Disease Risk Classification",
    description="Educational cardiac screening comparison across five scikit-learn classifiers trained on the UCI Cleveland dataset.",
    version="1.0.0",
    lifespan=lifespan,
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


class PatientInput(BaseModel):
    """Validated patient intake payload."""

    age: float = Field(..., gt=0, le=120, description="Age in years (1-120)")
    chol: float = Field(..., gt=0, le=1000, description="Total serum cholesterol in mg/dL (1-1000)")
    trestbps: float = Field(
        ...,
        gt=0,
        le=300,
        description="Resting systolic blood pressure in mm Hg (1-300)",
    )
    cp: int = Field(..., ge=1, le=4, description="Chest pain type code (1-4)")

    @field_validator("age", "chol", "trestbps", "cp", mode="before")
    @classmethod
    def reject_booleans(cls, value: Any, info: Any) -> Any:
        """Prevent Python booleans from being coerced into numeric measurements."""
        if isinstance(value, bool):
            raise ValueError(_FIELD_MESSAGES.get(info.field_name, "Invalid numeric value."))
        return value


@app.exception_handler(RequestValidationError)
async def friendly_validation_error_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return human-readable JSON messages for invalid patient inputs."""
    friendly_errors: list[dict[str, str]] = []
    seen_messages: list[str] = []

    for err in exc.errors():
        loc = err.get("loc", ())
        field = str(loc[-1]) if loc else "input"
        err_type = str(err.get("type", ""))
        if err_type == "json_invalid":
            message = "Request body must be valid JSON."
        elif err_type == "missing":
            message = f"Missing required field '{field}'."
        elif field in _FIELD_MESSAGES:
            message = _FIELD_MESSAGES[field]
        else:
            message = str(err.get("msg", "Invalid input value."))

        friendly_errors.append({"field": field, "message": message})
        if message not in seen_messages:
            seen_messages.append(message)

    return JSONResponse(
        status_code=422,
        content={
            "detail": " ".join(seen_messages) if seen_messages else "Please verify your input values.",
            "errors": friendly_errors,
        },
    )


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the hand-crafted single-page editorial web application."""
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> FileResponse:
    """Serve the minimal SVG icon cleanly when browsers request /favicon.ico."""
    icon_path = WEB_DIR / "assets" / "heart-note.svg"
    if not icon_path.exists():
        raise HTTPException(status_code=404, detail="Favicon not found.")
    return FileResponse(icon_path, media_type="image/svg+xml")


@app.get("/health")
def health_check(request: Request) -> dict[str, Any]:
    """Readiness probe reporting server health and loaded model availability."""
    models_loaded = bool(getattr(request.app.state, "models_loaded", False))
    if not models_loaded and models_exist(MODELS_DIR):
        try:
            load_model_bundle()
            request.app.state.models_loaded = True
            models_loaded = True
        except Exception:
            models_loaded = False
    return {"status": "ok", "models_loaded": models_loaded}


@app.get("/models")
def get_models() -> dict[str, Any]:
    """Return model comparison metrics, best-model rationale, and figure paths."""
    if not METADATA_JSON_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Trained model metadata not found. Run `python main.py` or restart the server to auto-train.",
        )
    metadata = json.loads(METADATA_JSON_PATH.read_text(encoding="utf-8"))
    metadata["figures"] = {
        "roc_curves": "/figures/roc_curves.png",
        "confusion_matrices": "/figures/confusion_matrices.png",
        "metric_comparison": "/figures/metric_comparison.png",
        "eda_class_balance": "/figures/eda_class_balance.png",
        "eda_distributions": "/figures/eda_distributions_by_class.png",
        "eda_correlation": "/figures/eda_correlation_heatmap.png",
        "eda_cp_vs_target": "/figures/eda_cp_vs_target.png",
    }
    return metadata


@app.post("/predict")
def predict_endpoint(payload: PatientInput) -> dict[str, Any]:
    """Run prediction across all five saved classifiers and return consensus notes."""
    try:
        load_model_bundle()
        return predict_patient(
            age=payload.age,
            chol=payload.chol,
            trestbps=payload.trestbps,
            cp=payload.cp,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
