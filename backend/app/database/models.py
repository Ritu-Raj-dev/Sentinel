"""SQLAlchemy ORM models for predictions, models, datasets, and batch jobs."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class BatchAnalysisJob(Base):
    """Tracks uploaded CSV batch prediction jobs and aggregate results."""

    __tablename__ = "batch_analysis_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, index=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    filename: Mapped[str] = mapped_column(String(255))
    prediction_mode: Mapped[str] = mapped_column(String(24), default="binary")
    total_records: Mapped[int] = mapped_column(Integer, default=0)
    benign_count: Mapped[int] = mapped_column(Integer, default=0)
    malicious_count: Mapped[int] = mapped_column(Integer, default=0)
    attack_distribution_json: Mapped[dict[str, int]] = mapped_column(JSON, default=dict)
    model_version: Mapped[str | None] = mapped_column(String(120), nullable=True)
    is_synthetic_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    predictions: Mapped[list[PredictionRecord]] = relationship(
        back_populates="batch_job",
        cascade="all, delete-orphan",
    )


class PredictionRecord(Base):
    """Persisted individual flow prediction with sanitized features and optional explanation."""

    __tablename__ = "prediction_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, index=True
    )
    flow_timestamp: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    predicted_label: Mapped[str] = mapped_column(String(64), index=True)
    is_attack: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    confidence: Mapped[float] = mapped_column(Float)
    attack_probability: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(24), index=True)
    model_version: Mapped[str] = mapped_column(String(120), index=True)
    model_type: Mapped[str] = mapped_column(String(64))
    prediction_mode: Mapped[str] = mapped_column(String(24), index=True)
    is_synthetic_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    source: Mapped[str] = mapped_column(String(24), default="single", index=True)
    batch_job_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("batch_analysis_jobs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    row_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    class_probabilities_json: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    features_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    explanation_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    batch_job: Mapped[BatchAnalysisJob | None] = relationship(back_populates="predictions")

    __table_args__ = (
        Index("ix_pred_mode_label_created", "prediction_mode", "predicted_label", "created_at"),
        Index("ix_pred_attack_created", "is_attack", "created_at"),
    )


class ModelMetadataRecord(Base):
    """Persisted metadata snapshot of trained ML models registered in the system."""

    __tablename__ = "model_metadata_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version: Mapped[str] = mapped_column(String(120), unique=True, index=True)
    mode: Mapped[str] = mapped_column(String(24), index=True)
    model_type: Mapped[str] = mapped_column(String(64))
    trained_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_synthetic_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    dataset_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class DatasetMetadataRecord(Base):
    """Persisted dataset ingestion and validation summary metadata."""

    __tablename__ = "dataset_metadata_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_fingerprint: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    source_files_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    is_synthetic_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    total_rows: Mapped[int] = mapped_column(Integer, default=0)
    feature_count: Mapped[int] = mapped_column(Integer, default=0)
    class_distribution_json: Mapped[dict[str, int]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
