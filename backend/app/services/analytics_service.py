"""Database-backed threat analytics, trend aggregation, and prediction history queries."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database.models import PredictionRecord
from app.ml.model_registry import ModelRegistry


class AnalyticsService:
    """Computes SOC overview, distribution, trends, and history from SQLite/Postgres."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    @staticmethod
    def _serialize_history_item(rec: PredictionRecord) -> dict[str, Any]:
        return {
            "id": rec.id,
            "created_at": rec.created_at,
            "flow_timestamp": rec.flow_timestamp,
            "predicted_label": rec.predicted_label,
            "is_attack": rec.is_attack,
            "confidence": round(float(rec.confidence), 4),
            "attack_probability": round(float(rec.attack_probability), 4),
            "risk_level": rec.risk_level,
            "model_version": rec.model_version,
            "model_type": rec.model_type,
            "prediction_mode": rec.prediction_mode,
            "is_synthetic_demo": rec.is_synthetic_demo,
            "source": rec.source,
            "batch_job_id": rec.batch_job_id,
        }

    def get_overview(self, db: Session, mode: str | None = None) -> dict[str, Any]:
        """Compute aggregate counts, detection rate, distributions, and recent threats."""
        query = db.query(PredictionRecord)
        if mode:
            query = query.filter(PredictionRecord.prediction_mode == mode)

        total = query.count()
        malicious = query.filter(PredictionRecord.is_attack.is_(True)).count()
        benign = total - malicious
        detection_rate = round((malicious / total) * 100.0, 2) if total > 0 else 0.0

        avg_conf_val = query.with_entities(func.avg(PredictionRecord.confidence)).scalar()
        avg_confidence = round(float(avg_conf_val), 4) if avg_conf_val is not None else 0.0

        label_rows = (
            query.with_entities(PredictionRecord.predicted_label, func.count(PredictionRecord.id))
            .group_by(PredictionRecord.predicted_label)
            .all()
        )
        threat_distribution = {str(lbl): int(cnt) for lbl, cnt in label_rows}

        risk_rows = (
            query.with_entities(PredictionRecord.risk_level, func.count(PredictionRecord.id))
            .group_by(PredictionRecord.risk_level)
            .all()
        )
        risk_distribution = {str(risk): int(cnt) for risk, cnt in risk_rows}

        recent_rows = query.order_by(PredictionRecord.created_at.desc()).limit(10).all()

        active_version = None
        is_demo = False
        if self.registry.is_available("binary"):
            meta = self.registry.get_metadata("binary")
            active_version = meta.get("model_version")
            is_demo = bool(meta.get("is_synthetic_demo", False))
        elif self.registry.is_available():
            first_mode = self.registry.available_modes()[0]
            meta = self.registry.get_metadata(first_mode)
            active_version = meta.get("model_version")
            is_demo = bool(meta.get("is_synthetic_demo", False))

        if not self.registry.is_available():
            source_mode = "unavailable"
        elif is_demo:
            source_mode = "synthetic_demo"
        else:
            source_mode = "trained_cic_ids2017"

        return {
            "total_analyzed": total,
            "benign_count": benign,
            "malicious_count": malicious,
            "detection_rate": detection_rate,
            "avg_confidence": avg_confidence,
            "threat_distribution": threat_distribution,
            "risk_distribution": risk_distribution,
            "recent_detections": [self._serialize_history_item(r) for r in recent_rows],
            "model_available": self.registry.is_available(),
            "active_model_version": active_version,
            "data_source_mode": source_mode,
        }

    def get_trends(self, db: Session) -> dict[str, Any]:
        """
        Return time-series trends using flow_timestamp when available, or created_at
        across multiple buckets. Clearly indicates unavailability if insufficient time data exists.
        """
        flow_ts_rows = (
            db.query(PredictionRecord.flow_timestamp, PredictionRecord.is_attack)
            .filter(PredictionRecord.flow_timestamp.is_not(None))
            .order_by(PredictionRecord.flow_timestamp.asc())
            .all()
        )

        if len(flow_ts_rows) >= 2:
            buckets: dict[str, dict[str, int]] = {}
            for ts, is_attack in flow_ts_rows:
                bucket_key = ts.strftime("%Y-%m-%d %H:00")
                if bucket_key not in buckets:
                    buckets[bucket_key] = {"total": 0, "benign": 0, "malicious": 0}
                buckets[bucket_key]["total"] += 1
                if is_attack:
                    buckets[bucket_key]["malicious"] += 1
                else:
                    buckets[bucket_key]["benign"] += 1

            return {
                "available": True,
                "reason": None,
                "granularity": "hourly_flow_timestamp",
                "points": [
                    {"bucket": k, **v} for k, v in sorted(buckets.items(), key=lambda item: item[0])
                ],
            }

        created_rows = (
            db.query(PredictionRecord.created_at, PredictionRecord.is_attack)
            .order_by(PredictionRecord.created_at.asc())
            .all()
        )
        if not created_rows:
            return {
                "available": False,
                "reason": (
                    "No analyzed flow records are stored yet. "
                    "Submit single or batch flows to populate trends."
                ),
                "granularity": None,
                "points": [],
            }

        # Group by minute of analysis timestamp if flow timestamps are absent
        buckets = {}
        for ts, is_attack in created_rows:
            bucket_key = ts.strftime("%Y-%m-%d %H:%M")
            if bucket_key not in buckets:
                buckets[bucket_key] = {"total": 0, "benign": 0, "malicious": 0}
            buckets[bucket_key]["total"] += 1
            if is_attack:
                buckets[bucket_key]["malicious"] += 1
            else:
                buckets[bucket_key]["benign"] += 1

        return {
            "available": True,
            "reason": (
                "Using analysis ingestion timestamps "
                "(flow timestamps were not supplied in inputs)."
            ),
            "granularity": "minute_ingestion_timestamp",
            "points": [
                {"bucket": k, **v} for k, v in sorted(buckets.items(), key=lambda item: item[0])
            ],
        }

    def get_distribution(
        self,
        db: Session,
        category: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> dict[str, Any]:
        """Compute category breakdown and average confidence with optional filters."""
        query = db.query(PredictionRecord)
        if category:
            query = query.filter(PredictionRecord.predicted_label == category)
        if start_date:
            query = query.filter(PredictionRecord.created_at >= start_date)
        if end_date:
            query = query.filter(PredictionRecord.created_at <= end_date)

        total_records = query.count()
        malicious_records = query.filter(PredictionRecord.is_attack.is_(True)).count()

        grouped = (
            query.with_entities(
                PredictionRecord.predicted_label,
                func.count(PredictionRecord.id),
                func.avg(PredictionRecord.confidence),
            )
            .group_by(PredictionRecord.predicted_label)
            .order_by(func.count(PredictionRecord.id).desc())
            .all()
        )

        categories = [
            {
                "category": str(lbl),
                "count": int(cnt),
                "percentage": round((int(cnt) / total_records) * 100.0, 2)
                if total_records > 0
                else 0.0,
                "avg_confidence": round(float(avg_c or 0.0), 4),
            }
            for lbl, cnt, avg_c in grouped
        ]

        return {
            "total_records": total_records,
            "malicious_records": malicious_records,
            "categories": categories,
        }

    def get_paginated_predictions(
        self,
        db: Session,
        page: int = 1,
        page_size: int = 20,
        search: str | None = None,
        label: str | None = None,
        risk_level: str | None = None,
        is_attack: bool | None = None,
        mode: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> dict[str, Any]:
        """Return paginated and filtered prediction history."""
        query = db.query(PredictionRecord)

        if label:
            query = query.filter(PredictionRecord.predicted_label == label)
        if risk_level:
            query = query.filter(PredictionRecord.risk_level == risk_level)
        if is_attack is not None:
            query = query.filter(PredictionRecord.is_attack.is_(is_attack))
        if mode:
            query = query.filter(PredictionRecord.prediction_mode == mode)
        if start_date:
            query = query.filter(PredictionRecord.created_at >= start_date)
        if end_date:
            query = query.filter(PredictionRecord.created_at <= end_date)
        if search:
            like_pattern = f"%{search.strip()}%"
            query = query.filter(
                PredictionRecord.predicted_label.ilike(like_pattern)
                | PredictionRecord.id.ilike(like_pattern)
                | PredictionRecord.model_version.ilike(like_pattern)
            )

        total = query.count()
        total_pages = max(1, (total + page_size - 1) // page_size)
        offset = (page - 1) * page_size

        rows = (
            query.order_by(PredictionRecord.created_at.desc()).offset(offset).limit(page_size).all()
        )

        return {
            "items": [self._serialize_history_item(r) for r in rows],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    def get_prediction_detail(self, db: Session, prediction_id: str) -> dict[str, Any] | None:
        """Retrieve a single prediction record with features and stored/computed explanation."""
        rec = db.get(PredictionRecord, prediction_id)
        if rec is None:
            return None

        payload = self._serialize_history_item(rec)
        payload["class_probabilities"] = rec.class_probabilities_json or {}
        payload["features"] = rec.features_json or {}
        payload["explanation"] = rec.explanation_json
        return payload
