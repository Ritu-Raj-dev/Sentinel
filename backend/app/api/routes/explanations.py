"""Global explainability endpoint."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.dependencies import get_explanation_service
from app.ml.model_registry import ModelNotAvailableError
from app.schemas.api import GlobalExplanationResponse
from app.services.explanation_service import ExplanationService

router = APIRouter(prefix="/api/v1/explanations", tags=["Explainability"])


@router.get("/global", response_model=GlobalExplanationResponse)
def get_global_explanations(
    mode: Literal["binary", "multiclass"] = Query("binary"),
    service: ExplanationService = Depends(get_explanation_service),
) -> GlobalExplanationResponse:
    """Return cached global SHAP (or fallback) feature importance for the selected model."""
    try:
        data = service.get_global_explanation(mode=mode)
        return GlobalExplanationResponse(**data)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
