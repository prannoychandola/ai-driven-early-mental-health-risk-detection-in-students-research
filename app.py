"""FastAPI inference service for a trusted, locally trained model artifact."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
import json
import os
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import perf_counter
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Scope, Receive, Send

from src.inference import load_artifact, predict
from src.releases import active_artifact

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
        for field in ("model", "method", "route", "status_code", "latency_ms"):
            if hasattr(record, field):
                event[field] = getattr(record, field)
        return json.dumps(event, ensure_ascii=False)


if not LOGGER.handlers:
    log_handler = logging.StreamHandler()
    log_handler.setFormatter(JsonLogFormatter())
    LOGGER.addHandler(log_handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


class PredictionBodyLimit:
    """Limit actual ASGI body bytes, including chunked requests without a length header."""

    def __init__(self, app: ASGIApp, limit: int = 16 * 1024):
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope.get("method") != "POST" or scope.get("path") != "/predict":
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.limit:
                response = JSONResponse(status_code=413, content={"error": {
                    "code": "payload_too_large", "message": "Prediction body exceeds 16 KB."
                }})
                await response(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        pending = True

        async def replay():
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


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
    max_concurrent_predictions: int = 4,
    release_dir: str | Path | None = None,
) -> FastAPI:
    if max_concurrent_predictions < 1:
        raise ValueError("max_concurrent_predictions must be positive.")
    prediction_slots = BoundedSemaphore(max_concurrent_predictions)
    artifact_path = Path(model_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        release_version, resolved_path = active_artifact(Path(release_dir)) if release_dir else (None, artifact_path)
        application.state.release_version = release_version
        application.state.artifact = load_artifact(
            resolved_path, allow_test_only=allow_test_only_artifact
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

    application.add_middleware(PredictionBodyLimit)
    metrics_lock = Lock()
    metrics = {
        "api_requests_total": 0,
        "api_request_errors_total": 0,
        "api_request_duration_seconds_count": 0,
        "api_request_duration_seconds_sum": 0.0,
        "prediction_requests_total": 0,
        "prediction_errors_total": 0,
        "prediction_duration_seconds_count": 0,
        "prediction_duration_seconds_sum": 0.0,
    }

    @application.middleware("http")
    async def observe_request(request: Request, call_next):
        started = perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            return response
        finally:
            duration = max(0.0, perf_counter() - started)
            safe_paths = {"/health", "/predict", "/metrics", "/docs", "/openapi.json"}
            route = request.url.path if request.url.path in safe_paths else "unmatched"
            is_prediction = request.method == "POST" and route == "/predict"
            with metrics_lock:
                metrics["api_requests_total"] += 1
                metrics["api_request_errors_total"] += int(status_code >= 400)
                metrics["api_request_duration_seconds_count"] += 1
                metrics["api_request_duration_seconds_sum"] += duration
                if is_prediction:
                    metrics["prediction_requests_total"] += 1
                    metrics["prediction_errors_total"] += int(status_code >= 400)
                    metrics["prediction_duration_seconds_count"] += 1
                    metrics["prediction_duration_seconds_sum"] += duration
            LOGGER.info(
                "HTTP request completed",
                extra={
                    "method": request.method,
                    "route": route,
                    "status_code": status_code,
                    "latency_ms": round(duration * 1000, 3),
                },
            )

    @application.get("/metrics", include_in_schema=False)
    async def metrics_endpoint() -> PlainTextResponse:
        with metrics_lock:
            snapshot = metrics.copy()
        metric_help = {
            "api_requests_total": "HTTP requests handled by this process.",
            "api_request_errors_total": "HTTP requests completed with a 4xx or 5xx status.",
            "prediction_requests_total": "Prediction endpoint requests handled by this process.",
            "prediction_errors_total": "Prediction endpoint requests completed with a 4xx or 5xx status.",
        }
        lines = []
        for name, description in metric_help.items():
            lines.extend((f"# HELP {name} {description}", f"# TYPE {name} counter", f"{name} {snapshot[name]}"))
        for prefix in ("api_request", "prediction"):
            lines.extend(
                (
                    f"# TYPE {prefix}_duration_seconds summary",
                    f"{prefix}_duration_seconds_count {snapshot[f'{prefix}_duration_seconds_count']}",
                    f"{prefix}_duration_seconds_sum {snapshot[f'{prefix}_duration_seconds_sum']:.9f}",
                )
            )
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        # Avoid returning request input values in validation responses.
        issues = [
            {"location": [part if part in ("body", "features") or isinstance(part, int) else "field"
                          for part in error.get("loc", [])],
             "message": "Invalid value or unexpected field.", "type": error.get("type", "value_error")}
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
        result = {"status": "ready" if ready else "not_ready"}
        if ready and getattr(application.state, "release_version", None):
            result["release_version"] = application.state.release_version
        return result

    @application.post("/predict", response_model=PredictionResponse)
    def prediction(payload: PredictionRequest) -> dict[str, Any]:
        # A synchronous route runs blocking sklearn work outside the event loop.
        if not prediction_slots.acquire(blocking=False):
            raise HTTPException(status_code=503, detail={
                "code": "busy", "message": "Prediction service is busy. Retry shortly."
            }, headers={"Retry-After": "1"})
        try:
            result = predict(application.state.artifact, payload.features)
        except ValueError as error:
            LOGGER.info("Prediction request rejected by feature schema")
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_features", "message": str(error)},
            ) from error
        finally:
            prediction_slots.release()
        LOGGER.info("Prediction completed", extra={"model": result["model"]})
        return result

    return application


app = create_app(
    os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH),
    allow_test_only_artifact=os.environ.get("ALLOW_TEST_ONLY_ARTIFACT", "").lower() == "true",
    release_dir=os.environ.get("MODEL_RELEASE_DIR"),
)
