"""SENTINEL FastAPI Application Entrypoint."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import analytics, explanations, health, models, predictions
from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.database.models import DatasetMetadataRecord, ModelMetadataRecord
from app.database.session import configure_database, get_session_factory, init_db
from app.ml.model_registry import ModelRegistry

logger = get_logger(__name__)


def _sync_metadata_to_db(registry: ModelRegistry) -> None:
    """Persist active model and dataset metadata snapshots idempotently on startup."""
    settings = get_settings()
    session_factory = get_session_factory()
    db = session_factory()
    try:
        for mode, meta in registry.get_all_metadata().items():
            version = meta.get("model_version")
            if not version:
                continue
            existing = (
                db.query(ModelMetadataRecord)
                .filter(ModelMetadataRecord.model_version == version)
                .first()
            )
            if existing is None:
                db.add(
                    ModelMetadataRecord(
                        model_version=version,
                        mode=mode,
                        model_type=meta.get("selected_model", "unknown"),
                        trained_at=meta.get("trained_at"),
                        is_synthetic_demo=bool(meta.get("is_synthetic_demo", False)),
                        dataset_fingerprint=meta.get("dataset_fingerprint"),
                        metrics_json=meta.get("test_evaluation", {}),
                    )
                )

        summary_path = settings.reports_path / "dataset_summary.json"
        if summary_path.exists():
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
            fp = summary_data.get("dataset_fingerprint")
            if fp:
                existing_ds = (
                    db.query(DatasetMetadataRecord)
                    .filter(DatasetMetadataRecord.dataset_fingerprint == fp)
                    .first()
                )
                if existing_ds is None:
                    db.add(
                        DatasetMetadataRecord(
                            dataset_fingerprint=fp,
                            source_files_json=summary_data.get("source_files", []),
                            is_synthetic_demo=bool(summary_data.get("is_synthetic_demo", False)),
                            total_rows=int(summary_data.get("total_rows_after_cleaning", 0)),
                            feature_count=len(summary_data.get("feature_columns", [])),
                            class_distribution_json=summary_data.get(
                                "canonical_class_distribution", {}
                            ),
                        )
                    )
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.warning("Failed to sync metadata to DB", extra={"extra_data": {"error": str(exc)}})
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize logging, database schema, and load trained ML models once at startup."""
    settings = get_settings()
    setup_logging(settings.log_level)

    configure_database(settings.database_url)
    init_db()

    registry = ModelRegistry(settings.model_path)
    registry.load_all()
    app.state.model_registry = registry
    _sync_metadata_to_db(registry)

    logger.info(
        "SENTINEL backend started",
        extra={
            "extra_data": {
                "version": settings.app_version,
                "available_modes": registry.available_modes(),
            }
        },
    )
    yield
    logger.info("SENTINEL backend shutting down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    app = FastAPI(
        title="SENTINEL — Explainable Network Intrusion Detection API",
        description=(
            "Defensive cybersecurity analytics platform for classifying network flows, "
            "explaining predictions with SHAP, and tracking threat telemetry. "
            "Intended for research and portfolio demonstration — not hardened for "
            "sensitive production traffic."
        ),
        version=settings.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(
            "HTTP request",
            extra={
                "extra_data": {
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                }
            },
        )
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled server exception",
            extra={"extra_data": {"path": request.url.path, "error": str(exc)}},
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred while processing the request."},
        )

    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(predictions.router)
    app.include_router(analytics.router)
    app.include_router(explanations.router)

    return app


app = create_app()
