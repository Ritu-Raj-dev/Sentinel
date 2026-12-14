"""Service for global and on-demand individual prediction explanations."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.database.models import PredictionRecord
from app.ml.explain import explain_single_record
from app.ml.model_registry import ModelNotAvailableError, ModelRegistry


class ExplanationService:
    """Serves cached global SHAP explanations and on-demand per-record SHAP explanations."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def get_global_explanation(self, mode: str = "binary") -> dict[str, Any]:
        """Return precomputed global SHAP explanation metadata for the selected model."""
        meta = self.registry.get_metadata(mode)
        global_exp = meta.get("global_explanation")
        if not global_exp:
            raise ModelNotAvailableError(
                f"Global explanation metadata is not available for mode '{mode}'."
            )
        fig_name = global_exp.get("summary_figure")
        return {
            "mode": mode,
            "model_version": meta["model_version"],
            "model_type": meta["selected_model"],
            "is_synthetic_demo": bool(meta.get("is_synthetic_demo", False)),
            "method": global_exp["method"],
            "is_shap": bool(global_exp.get("is_shap", False)),
            "explainer_type": global_exp.get("explainer_type", "Unknown"),
            "sample_size": int(global_exp.get("sample_size", 0)),
            "top_features": global_exp.get("top_features", []),
            "summary_figure_url": f"/api/v1/reports/figures/{fig_name}" if fig_name else None,
            "disclaimer": global_exp.get("disclaimer", ""),
        }

    def explain_existing_prediction(
        self,
        db: Session,
        prediction_id: str,
    ) -> dict[str, Any] | None:
        """Return cached explanation for a stored prediction or compute on-demand and cache it."""
        rec = db.get(PredictionRecord, prediction_id)
        if rec is None:
            return None

        if rec.explanation_json:
            return rec.explanation_json

        bundle = self.registry.get_bundle(rec.prediction_mode)
        expected_features: list[str] = bundle["feature_columns"]
        schema_defaults = {
            item["name"]: float(item.get("default_value", 0.0))
            for item in bundle.get("feature_schema", [])
        }
        stored_features = rec.features_json or {}
        row = {
            feat: float(stored_features.get(feat, schema_defaults.get(feat, 0.0)))
            for feat in expected_features
        }
        df_record = pd.DataFrame([row], columns=expected_features)
        class_names: list[str] = bundle["class_names"]
        pred_idx = (
            class_names.index(rec.predicted_label) if rec.predicted_label in class_names else 0
        )

        explanation = explain_single_record(
            pipeline=bundle["pipeline"],
            model_type=bundle["model_type"],
            record_df=df_record,
            feature_names=expected_features,
            predicted_class_idx=pred_idx,
            predicted_label=rec.predicted_label,
            feature_schema=bundle.get("feature_schema"),
        )
        rec.explanation_json = explanation
        db.commit()
        return explanation
