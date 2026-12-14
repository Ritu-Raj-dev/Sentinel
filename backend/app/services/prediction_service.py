"""Service layer for single-record and batch network flow predictions."""

from __future__ import annotations

import csv
import io
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.database.models import BatchAnalysisJob, PredictionRecord
from app.ml.model_registry import ModelRegistry
from app.ml.predict import (
    FeatureValidationError,
    predict_batch,
    predict_single,
    validate_single_features,
)

logger = get_logger(__name__)


class PredictionService:
    """Orchestrates ML inference and SQLAlchemy persistence for single and batch flows."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def run_single_prediction(
        self,
        db: Session,
        features: dict[str, Any],
        mode: str = "binary",
        include_explanation: bool = False,
        flow_timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Validate features, predict, optionally compute SHAP explanation, and persist to DB."""
        bundle = self.registry.get_bundle(mode)
        df_validated = validate_single_features(
            raw_features=features,
            expected_features=bundle["feature_columns"],
            allow_missing_with_defaults=False,
            feature_schema=bundle.get("feature_schema"),
        )
        sanitized_features = df_validated.iloc[0].to_dict()

        result = predict_single(
            bundle=bundle,
            raw_features=features,
            include_explanation=include_explanation,
        )

        record = PredictionRecord(
            flow_timestamp=flow_timestamp,
            predicted_label=result["predicted_label"],
            is_attack=result["is_attack"],
            confidence=result["confidence"],
            attack_probability=result["attack_probability"],
            risk_level=result["risk_level"],
            model_version=result["model_version"],
            model_type=result["model_type"],
            prediction_mode=mode,
            is_synthetic_demo=result["is_synthetic_demo"],
            source="single",
            class_probabilities_json=result["class_probabilities"],
            features_json={k: round(float(v), 6) for k, v in sanitized_features.items()},
            explanation_json=result.get("explanation"),
        )
        db.add(record)
        db.commit()
        db.refresh(record)

        return {
            "id": record.id,
            "created_at": record.created_at,
            **result,
        }

    def execute_batch_prediction(
        self,
        db: Session,
        df_raw: pd.DataFrame,
        filename: str,
        mode: str = "binary",
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """Run vectorized batch inference and persist job + prediction records."""
        bundle = self.registry.get_bundle(mode)

        if job_id is None:
            job = BatchAnalysisJob(
                filename=filename,
                prediction_mode=mode,
                status="processing",
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            job_id = job.id
        else:
            job = db.get(BatchAnalysisJob, job_id)
            if job is None:
                raise ValueError(f"Batch job '{job_id}' not found.")
            job.status = "processing"
            db.commit()

        try:
            batch_result = predict_batch(bundle=bundle, df_raw=df_raw)
            records = batch_result["records"]

            # Extract optional normalized timestamp column if present for trend charts
            ts_col = next(
                (
                    c
                    for c in df_raw.columns
                    if c.strip().lower() in {"timestamp", "flow_timestamp", "time"}
                ),
                None,
            )
            parsed_ts = (
                pd.to_datetime(df_raw[ts_col], errors="coerce", utc=True)
                if ts_col is not None
                else None
            )

            expected_cols: list[str] = bundle["feature_columns"]
            norm_map = {
                c.strip().lower().replace(" ", "_").replace("/", "_").replace("-", "_"): c
                for c in df_raw.columns
            }

            orm_records: list[PredictionRecord] = []
            for item in records:
                idx = item["row_index"]
                flow_ts = None
                if parsed_ts is not None:
                    ts_val = parsed_ts.iloc[idx]
                    if pd.notna(ts_val):
                        flow_ts = ts_val.to_pydatetime()

                # Store compact feature snapshot (first 12 features) to keep rows concise
                compact_features: dict[str, float] = {}
                for feat in expected_cols[:12]:
                    orig_col = feat if feat in df_raw.columns else norm_map.get(feat)
                    if orig_col and orig_col in df_raw.columns:
                        try:
                            val = float(df_raw[orig_col].iloc[idx])
                            if pd.notna(val):
                                compact_features[feat] = round(val, 4)
                        except (TypeError, ValueError):
                            pass

                orm_records.append(
                    PredictionRecord(
                        flow_timestamp=flow_ts,
                        predicted_label=item["predicted_label"],
                        is_attack=item["is_attack"],
                        confidence=item["confidence"],
                        attack_probability=item["attack_probability"],
                        risk_level=item["risk_level"],
                        model_version=batch_result["model_version"],
                        model_type=batch_result["model_type"],
                        prediction_mode=mode,
                        is_synthetic_demo=batch_result["is_synthetic_demo"],
                        source="batch",
                        batch_job_id=job.id,
                        row_index=idx,
                        class_probabilities_json={},
                        features_json=compact_features,
                    )
                )

            db.bulk_save_objects(orm_records)
            job.status = "completed"
            job.completed_at = datetime.now(UTC)
            job.total_records = batch_result["total_records"]
            job.benign_count = batch_result["benign_count"]
            job.malicious_count = batch_result["malicious_count"]
            job.attack_distribution_json = batch_result["attack_distribution"]
            job.model_version = batch_result["model_version"]
            job.is_synthetic_demo = batch_result["is_synthetic_demo"]
            db.commit()

            return {
                "job_id": job.id,
                "status": job.status,
                "filename": job.filename,
                "prediction_mode": mode,
                "total_records": job.total_records,
                "benign_count": job.benign_count,
                "malicious_count": job.malicious_count,
                "attack_distribution": job.attack_distribution_json,
                "ignored_columns": batch_result["ignored_columns"],
                "model_version": batch_result["model_version"],
                "model_type": batch_result["model_type"],
                "is_synthetic_demo": batch_result["is_synthetic_demo"],
                "download_url": f"/api/v1/predict/batch/{job.id}/download",
                "preview_records": records[:50],
                "error_message": None,
            }
        except FeatureValidationError as exc:
            job.status = "failed"
            job.completed_at = datetime.now(UTC)
            job.error_message = str(exc)
            db.commit()
            raise
        except Exception as exc:
            job.status = "failed"
            job.completed_at = datetime.now(UTC)
            job.error_message = "Batch processing failed due to an internal processing error."
            db.commit()
            logger.error(
                "Batch prediction failed",
                extra={"extra_data": {"job_id": job.id, "error": str(exc)}},
            )
            raise

    def get_batch_job(self, db: Session, job_id: str) -> dict[str, Any] | None:
        """Retrieve batch job summary and preview records."""
        job = db.get(BatchAnalysisJob, job_id)
        if job is None:
            return None

        preview_rows = (
            db.query(PredictionRecord)
            .filter(PredictionRecord.batch_job_id == job.id)
            .order_by(PredictionRecord.row_index.asc())
            .limit(50)
            .all()
        )
        preview = [
            {
                "row_index": r.row_index if r.row_index is not None else i,
                "predicted_label": r.predicted_label,
                "is_attack": r.is_attack,
                "confidence": r.confidence,
                "attack_probability": r.attack_probability,
                "risk_level": r.risk_level,
            }
            for i, r in enumerate(preview_rows)
        ]
        return {
            "job_id": job.id,
            "status": job.status,
            "filename": job.filename,
            "prediction_mode": job.prediction_mode,
            "total_records": job.total_records,
            "benign_count": job.benign_count,
            "malicious_count": job.malicious_count,
            "attack_distribution": job.attack_distribution_json or {},
            "ignored_columns": [],
            "model_version": job.model_version,
            "model_type": None,
            "is_synthetic_demo": job.is_synthetic_demo,
            "download_url": f"/api/v1/predict/batch/{job.id}/download",
            "preview_records": preview,
            "error_message": job.error_message,
        }

    def export_batch_csv(self, db: Session, job_id: str) -> tuple[str, str] | None:
        """Render downloadable CSV content for a completed batch job."""
        job = db.get(BatchAnalysisJob, job_id)
        if job is None:
            return None

        rows = (
            db.query(PredictionRecord)
            .filter(PredictionRecord.batch_job_id == job.id)
            .order_by(PredictionRecord.row_index.asc())
            .all()
        )

        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "row_index",
                "predicted_label",
                "is_attack",
                "confidence",
                "attack_probability",
                "risk_level",
                "prediction_mode",
                "model_version",
                "is_synthetic_demo",
            ]
        )
        for idx, rec in enumerate(rows):
            writer.writerow(
                [
                    rec.row_index if rec.row_index is not None else idx,
                    rec.predicted_label,
                    rec.is_attack,
                    rec.confidence,
                    rec.attack_probability,
                    rec.risk_level,
                    rec.prediction_mode,
                    rec.model_version,
                    rec.is_synthetic_demo,
                ]
            )

        safe_stem = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in job.filename.rsplit(".", 1)[0]
        )
        return buffer.getvalue(), f"{safe_stem}_predictions.csv"
