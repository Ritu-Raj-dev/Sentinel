"""Typed Pydantic schemas for API requests, responses, analytics, and explanations."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    api_version: str
    app_name: str
    database_healthy: bool
    model_available: bool
    available_modes: list[str]
    is_synthetic_demo: bool
    timestamp: datetime


class SinglePredictionRequest(BaseModel):
    features: dict[str, float | int] = Field(
        ...,
        description="Network flow feature mapping matching the active model's feature schema.",
    )
    mode: Literal["binary", "multiclass"] = Field(
        default="binary",
        description="Classification mode: binary (BENIGN vs ATTACK) or multiclass.",
    )
    include_explanation: bool = Field(
        default=False,
        description="Whether to compute SHAP (or fallback) feature attributions.",
    )
    flow_timestamp: datetime | None = Field(
        default=None,
        description="Optional flow observation timestamp.",
    )


class FeatureContribution(BaseModel):
    feature: str
    feature_value: float
    contribution: float
    abs_contribution: float
    direction: str


class ExplanationPayload(BaseModel):
    method: str
    is_shap: bool
    explainer_type: str
    predicted_label: str
    contributions: list[FeatureContribution]
    summary: str
    disclaimer: str
    fallback_reason: str | None = None


class SinglePredictionResponse(BaseModel):
    id: str
    created_at: datetime
    predicted_label: str
    is_attack: bool
    confidence: float
    attack_probability: float
    risk_level: str
    class_probabilities: dict[str, float]
    model_version: str
    model_type: str
    mode: str
    is_synthetic_demo: bool
    explanation: ExplanationPayload | None = None


class BatchRecordResult(BaseModel):
    row_index: int
    predicted_label: str
    is_attack: bool
    confidence: float
    attack_probability: float
    risk_level: str


class BatchPredictionResponse(BaseModel):
    job_id: str
    status: str
    filename: str
    prediction_mode: str
    total_records: int
    benign_count: int
    malicious_count: int
    attack_distribution: dict[str, int]
    ignored_columns: list[str] = Field(default_factory=list)
    model_version: str | None = None
    model_type: str | None = None
    is_synthetic_demo: bool = False
    download_url: str
    preview_records: list[BatchRecordResult] = Field(default_factory=list)
    error_message: str | None = None


class PredictionHistoryItem(BaseModel):
    id: str
    created_at: datetime
    flow_timestamp: datetime | None = None
    predicted_label: str
    is_attack: bool
    confidence: float
    attack_probability: float
    risk_level: str
    model_version: str
    model_type: str
    prediction_mode: str
    is_synthetic_demo: bool
    source: str
    batch_job_id: str | None = None


class PaginatedPredictionsResponse(BaseModel):
    items: list[PredictionHistoryItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class PredictionDetailResponse(PredictionHistoryItem):
    class_probabilities: dict[str, float]
    features: dict[str, Any]
    explanation: ExplanationPayload | None = None


class AnalyticsOverviewResponse(BaseModel):
    total_analyzed: int
    benign_count: int
    malicious_count: int
    detection_rate: float
    avg_confidence: float
    threat_distribution: dict[str, int]
    risk_distribution: dict[str, int]
    recent_detections: list[PredictionHistoryItem]
    model_available: bool
    active_model_version: str | None
    data_source_mode: str


class TrendPoint(BaseModel):
    bucket: str
    total: int
    benign: int
    malicious: int


class AnalyticsTrendsResponse(BaseModel):
    available: bool
    reason: str | None = None
    granularity: str | None = None
    points: list[TrendPoint] = Field(default_factory=list)


class CategoryBreakdownItem(BaseModel):
    category: str
    count: int
    percentage: float
    avg_confidence: float


class AnalyticsDistributionResponse(BaseModel):
    total_records: int
    malicious_records: int
    categories: list[CategoryBreakdownItem]


class GlobalExplanationResponse(BaseModel):
    mode: str
    model_version: str
    model_type: str
    is_synthetic_demo: bool
    method: str
    is_shap: bool
    explainer_type: str
    sample_size: int
    top_features: list[dict[str, Any]]
    summary_figure_url: str | None = None
    disclaimer: str


class ModelsSummaryResponse(BaseModel):
    default_mode: str
    available_modes: list[str]
    is_synthetic_demo: bool
    models: dict[str, Any]
    dataset_summary: dict[str, Any] | None = None
