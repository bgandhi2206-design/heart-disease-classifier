"""FastAPI application serving the Heart Disease Risk Classification API and static UI."""

from __future__ import annotations

import json
import os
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

from predict import load_model_bundle, models_exist, predict_patient  # noqa: E402

PUBLIC_DIR: Path = BASE_DIR / "public"
MODELS_DIR: Path = BASE_DIR / "models"
METRICS_JSON_PATH: Path = MODELS_DIR / "metrics.json"

_FIELD_MESSAGES: dict[str, str] = {
    "age": "Age must be between 1 and 120 years.",
    "chol": "Cholesterol must be between 1 and 1000 mg/dL.",
    "trestbps": "Resting blood pressure must be between 1 and 300 mm Hg.",
    "cp": "Chest pain type (cp) must be 1 (Typical angina), 2 (Atypical angina), 3 (Non-anginal pain), or 4 (No symptoms).",
}


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Preload trained scikit-learn pipelines once on startup from models/."""
    application.state.models_loaded = False
    if not models_exist(MODELS_DIR):
        raise RuntimeError(
            f"Pre-trained models missing in {MODELS_DIR}. "
            "Run `python main.py` locally and commit models/ before deploying."
        )
    load_model_bundle.cache_clear()
    load_model_bundle()
    application.state.models_loaded = True
    yield
    load_model_bundle.cache_clear()
    application.state.models_loaded = False


app = FastAPI(
    title="Heart Disease Risk Classification",
    description="Educational cardiac screening comparison across five scikit-learn classifiers trained on the UCI Cleveland dataset.",
    version="1.0.0",
    lifespan=lifespan,
)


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
            "detail": " ".join(seen_messages)
            if seen_messages
            else "Please verify your input values.",
            "errors": friendly_errors,
        },
    )


@app.get("/api/health")
@app.get("/health", include_in_schema=False)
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


@app.get("/api/models")
@app.get("/models", include_in_schema=False)
def get_models() -> dict[str, Any]:
    """Return precomputed model comparison metrics and static figure URLs from models/metrics.json."""
    if not METRICS_JSON_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Precomputed metrics file models/metrics.json was not found.",
        )
    return json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))


@app.post("/api/predict")
@app.post("/predict", include_in_schema=False)
def predict_endpoint(payload: PatientInput) -> dict[str, Any]:
    """Run inference across all five pre-trained classifiers and return consensus notes."""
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


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> FileResponse:
    """Serve the minimal SVG icon cleanly when requested locally."""
    icon_path = PUBLIC_DIR / "assets" / "heart-note.svg"
    if not icon_path.exists():
        raise HTTPException(status_code=404, detail="Favicon not found.")
    return FileResponse(icon_path, media_type="image/svg+xml")


# Locally (`uvicorn api:app`), serve public/ at root so static assets work identically to Vercel CDN.
if PUBLIC_DIR.exists() and not os.environ.get("VERCEL"):
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
