"""Explainable AI module using SHAP with transparent model-specific fallbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.core.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

CAUSAL_DISCLAIMER = (
    "Feature importance and SHAP attributions reflect how the trained model relies on "
    "input features for predictions; they indicate statistical model behavior, not causal proof."
)


def _normalize_shap_values(
    shap_values: Any,
    target_class_idx: int,
    n_samples: int,
    n_features: int,
) -> np.ndarray:
    """Normalize SHAP output across binary/multiclass into (n_samples, n_features)."""
    if isinstance(shap_values, list):
        idx = min(target_class_idx, len(shap_values) - 1)
        arr = np.asarray(shap_values[idx], dtype=float)
        return arr.reshape(n_samples, n_features)

    arr = np.asarray(shap_values, dtype=float)
    if arr.ndim == 3:
        idx = min(target_class_idx, arr.shape[2] - 1)
        return arr[:, :, idx]
    if arr.ndim == 2:
        return arr
    return arr.reshape(n_samples, n_features)


def _extract_model_importance_fallback(
    classifier: Any,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Extract deterministic model-specific feature importances when SHAP is unavailable."""
    if hasattr(classifier, "feature_importances_"):
        raw = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_, dtype=float)
        raw = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        raw = np.ones(len(feature_names), dtype=float) / max(1, len(feature_names))

    total = float(raw.sum()) or 1.0
    normed = raw / total
    items = [
        {"feature": name, "importance": round(float(val), 6)}
        for name, val in zip(feature_names, normed, strict=False)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def generate_global_explanation(
    pipeline: Pipeline,
    model_type: str,
    X_sample: pd.DataFrame,
    feature_names: list[str],
    class_names: list[str],
    figures_dir: Path,
    prefix: str,
) -> dict[str, Any]:
    """
    Compute global SHAP feature importances and save a summary bar plot.
    Falls back transparently to model-specific importances if SHAP fails.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_sample[feature_names])
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    X_arr = np.asarray(X_transformed, dtype=float)

    pos_idx = 1 if "ATTACK" not in class_names else class_names.index("ATTACK")

    try:
        import shap

        if model_type in {"random_forest", "xgboost"}:
            explainer = shap.TreeExplainer(classifier)
            raw_shap = explainer.shap_values(X_arr)
        else:
            explainer = shap.LinearExplainer(classifier, X_arr)
            raw_shap = explainer.shap_values(X_arr)

        if isinstance(raw_shap, list):
            # Average absolute SHAP across classes for multiclass, or target class for binary
            stacked = np.mean([np.abs(np.asarray(s, dtype=float)) for s in raw_shap], axis=0)
            mean_abs = np.mean(stacked, axis=0)
            signed_mat = _normalize_shap_values(raw_shap, pos_idx, len(X_arr), len(feature_names))
        else:
            arr = np.asarray(raw_shap, dtype=float)
            if arr.ndim == 3:
                mean_abs = np.mean(np.abs(arr), axis=(0, 2))
                signed_mat = arr[:, :, min(pos_idx, arr.shape[2] - 1)]
            else:
                mean_abs = np.mean(np.abs(arr), axis=0)
                signed_mat = arr

        total = float(np.sum(mean_abs)) or 1.0
        global_features = [
            {
                "feature": name,
                "mean_abs_shap": round(float(val), 6),
                "normalized_importance": round(float(val / total), 6),
                "mean_signed_shap": round(float(np.mean(signed_mat[:, i])), 6),
            }
            for i, (name, val) in enumerate(zip(feature_names, mean_abs, strict=False))
        ]
        global_features.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

        # Save SHAP summary bar chart
        plt.style.use("dark_background")
        top_items = list(reversed(global_features[:15]))
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(
            [item["feature"] for item in top_items],
            [item["mean_abs_shap"] for item in top_items],
            color="#22d3ee",
        )
        ax.set_title(
            f"Global SHAP Feature Importance — {model_type} ({prefix})",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Mean |SHAP value|")
        ax.grid(axis="x", alpha=0.2)
        plt.tight_layout()
        fig_path = figures_dir / f"{prefix}_shap_summary.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)

        return {
            "method": "shap",
            "explainer_type": type(explainer).__name__,
            "is_shap": True,
            "sample_size": int(len(X_arr)),
            "top_features": global_features,
            "summary_figure": fig_path.name,
            "disclaimer": CAUSAL_DISCLAIMER,
        }
    except Exception as exc:
        logger.warning(
            "SHAP global explanation failed; using model feature importance fallback",
            extra={"extra_data": {"error": str(exc), "model_type": model_type}},
        )
        fallback = _extract_model_importance_fallback(classifier, feature_names)
        return {
            "method": "model_feature_importance_fallback",
            "explainer_type": "ModelIntrinsicFallback",
            "is_shap": False,
            "fallback_reason": str(exc),
            "sample_size": int(len(X_arr)),
            "top_features": [
                {
                    "feature": item["feature"],
                    "mean_abs_shap": item["importance"],
                    "normalized_importance": item["importance"],
                    "mean_signed_shap": 0.0,
                }
                for item in fallback
            ],
            "summary_figure": None,
            "disclaimer": CAUSAL_DISCLAIMER,
        }


def explain_single_record(
    pipeline: Pipeline,
    model_type: str,
    record_df: pd.DataFrame,
    feature_names: list[str],
    predicted_class_idx: int,
    predicted_label: str,
    feature_schema: list[dict[str, Any]] | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """
    Explain a single network flow prediction using SHAP (TreeExplainer / LinearExplainer)
    with a clearly-labeled fallback when SHAP is unavailable.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(record_df[feature_names])
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    X_arr = np.asarray(X_transformed, dtype=float)
    raw_values = record_df[feature_names].iloc[0].to_dict()

    try:
        import shap

        if model_type in {"random_forest", "xgboost"}:
            explainer = shap.TreeExplainer(classifier)
            raw_shap = explainer.shap_values(X_arr)
        else:
            # Build a deterministic zero-baseline background in transformed RobustScaler space
            background = np.zeros((1, X_arr.shape[1]), dtype=float)
            explainer = shap.LinearExplainer(classifier, background)
            raw_shap = explainer.shap_values(X_arr)

        shap_mat = _normalize_shap_values(raw_shap, predicted_class_idx, 1, len(feature_names))
        row_shap = shap_mat[0]

        contributions = []
        for idx, feat in enumerate(feature_names):
            val = float(row_shap[idx])
            contributions.append(
                {
                    "feature": feat,
                    "feature_value": round(float(raw_values[feat]), 4),
                    "contribution": round(val, 6),
                    "abs_contribution": round(abs(val), 6),
                    "direction": "increases_predicted_class"
                    if val >= 0
                    else "decreases_predicted_class",
                }
            )
        contributions.sort(key=lambda x: x["abs_contribution"], reverse=True)
        top_items = contributions[:top_k]

        top_summary = ", ".join(
            f"{item['feature']} ({'+' if item['contribution'] >= 0 else ''}"
            f"{item['contribution']:.3f})"
            for item in top_items[:3]
        )
        human_summary = f"Prediction '{predicted_label}' was primarily driven by {top_summary}."

        return {
            "method": "shap",
            "is_shap": True,
            "explainer_type": type(explainer).__name__,
            "predicted_label": predicted_label,
            "contributions": top_items,
            "summary": human_summary,
            "disclaimer": CAUSAL_DISCLAIMER,
        }
    except Exception as exc:
        logger.warning(
            "SHAP local explanation failed; using model fallback",
            extra={"extra_data": {"error": str(exc), "model_type": model_type}},
        )
        fallback = _extract_model_importance_fallback(classifier, feature_names)
        schema_medians = {
            item["name"]: float(item.get("default_value", 0.0)) for item in (feature_schema or [])
        }
        contributions = []
        for item in fallback[:top_k]:
            feat = item["feature"]
            fval = float(raw_values[feat])
            med = schema_medians.get(feat, 0.0)
            sign = 1.0 if fval >= med else -1.0
            signed_imp = sign * float(item["importance"])
            contributions.append(
                {
                    "feature": feat,
                    "feature_value": round(fval, 4),
                    "contribution": round(signed_imp, 6),
                    "abs_contribution": round(abs(signed_imp), 6),
                    "direction": "above_baseline_importance"
                    if sign >= 0
                    else "below_baseline_importance",
                }
            )
        return {
            "method": "model_feature_importance_fallback",
            "is_shap": False,
            "explainer_type": "ModelIntrinsicFallback",
            "fallback_reason": str(exc),
            "predicted_label": predicted_label,
            "contributions": contributions,
            "summary": (
                f"SHAP was unavailable ({exc}). Showing model-level importance weights "
                f"for '{predicted_label}'."
            ),
            "disclaimer": CAUSAL_DISCLAIMER,
        }
