"""FastAPI inference service for a trusted, locally trained model artifact."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.inference import load_artifact, predict

LOGGER = logging.getLogger("mental_health.api")
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.joblib"


class JsonLogFormatter(logging.Formatter):
    """Emit structured events without request bodies or feature values."""

    def format(self, record: logging.LogRecord) -> str:
        event = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "model"):
            event["model"] = record.model
        return json.dumps(event, ensure_ascii=False)


if not LOGGER.handlers:
    log_handler = logging.StreamHandler()
    log_handler.setFormatter(JsonLogFormatter())
    LOGGER.addHandler(log_handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Any]


class PredictionResponse(BaseModel):
    prediction: str
    model: str
    probabilities: dict[str, float] | None


def create_app(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    allow_test_only_artifact: bool = False,
) -> FastAPI:
    artifact_path = Path(model_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.artifact = load_artifact(
            artifact_path, allow_test_only=allow_test_only_artifact
        )
        LOGGER.info("Trusted model artifact loaded", extra={"model": application.state.artifact["model_name"]})
        yield
        application.state.artifact = None

    application = FastAPI(
        title="Student Survey Research Model API",
        description=(
            "Serves a locally trained research model. Predictions are not clinical diagnoses "
            "or recommendations for individual care."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        # Avoid returning request input values in validation responses.
        issues = [
            {"location": error.get("loc", []), "message": error.get("msg", "Invalid value."), "type": error.get("type", "value_error")}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "invalid_request", "message": "Request validation failed.", "issues": issues}},
        )

    @application.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        if isinstance(exc.detail, dict):
            code = exc.detail.get("code", "request_error")
            message = exc.detail.get("message", "The request could not be processed.")
        else:
            code = "not_found" if exc.status_code == 404 else "request_error"
            message = str(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": code, "message": message}},
            headers=exc.headers,
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception):
        LOGGER.error("Unhandled API error")
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "The prediction service failed."}},
        )

    @application.get("/health")
    async def health() -> dict[str, str]:
        ready = getattr(application.state, "artifact", None) is not None
        return {"status": "ready" if ready else "not_ready"}

    @application.post("/predict", response_model=PredictionResponse)
    async def prediction(payload: PredictionRequest) -> dict[str, Any]:
        try:
            result = predict(application.state.artifact, payload.features)
        except ValueError as error:
            LOGGER.info("Prediction request rejected by feature schema")
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_features", "message": str(error)},
            ) from error
        LOGGER.info("Prediction completed", extra={"model": result["model"]})
        return result

    return application


app = create_app(
    os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH),
    allow_test_only_artifact=os.environ.get("ALLOW_TEST_ONLY_ARTIFACT", "").lower() == "true",
)

