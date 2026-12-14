"""Health check endpoint."""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends

from app.api.dependencies import get_model_registry
from app.core.config import Settings, get_settings
from app.database.session import check_db_health
from app.ml.model_registry import ModelRegistry
from app.schemas.api import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    registry: ModelRegistry = Depends(get_model_registry),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Report API, database, and ML model availability status."""
    db_ok = check_db_health()
    model_ok = registry.is_available()
    modes = registry.available_modes()
    is_demo = any(
        bool(meta.get("is_synthetic_demo", False)) for meta in registry.get_all_metadata().values()
    )
    overall = "healthy" if (db_ok and model_ok) else "degraded"
    return HealthResponse(
        status=overall,
        api_version=settings.app_version,
        app_name=settings.app_name,
        database_healthy=db_ok,
        model_available=model_ok,
        available_modes=modes,
        is_synthetic_demo=is_demo,
        timestamp=datetime.now(UTC),
    )
