"""Shared FastAPI dependencies for accessing the loaded ModelRegistry and services."""

from fastapi import Request

from app.ml.model_registry import ModelRegistry
from app.services.analytics_service import AnalyticsService
from app.services.explanation_service import ExplanationService
from app.services.prediction_service import PredictionService


def get_model_registry(request: Request) -> ModelRegistry:
    """Return app-scoped ModelRegistry loaded at startup."""
    return request.app.state.model_registry


def get_prediction_service(request: Request) -> PredictionService:
    return PredictionService(get_model_registry(request))


def get_analytics_service(request: Request) -> AnalyticsService:
    return AnalyticsService(get_model_registry(request))


def get_explanation_service(request: Request) -> ExplanationService:
    return ExplanationService(get_model_registry(request))
