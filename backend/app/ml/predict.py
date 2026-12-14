"""Single-record and batch inference with strict feature schema validation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.ml.constants import EXCLUDED_IDENTIFIER_COLUMNS, normalize_column_name
from app.ml.explain import explain_single_record


class FeatureValidationError(ValueError):
    """Raised when input features fail schema, numeric, or completeness checks."""


def _compute_risk_level(predicted_label: str, attack_probability: float) -> str:
    """Assign an operational risk level based on predicted label and attack probability."""
    if predicted_label == "BENIGN":
        if attack_probability >= 0.35:
            return "LOW"
        return "NONE"
    if attack_probability >= 0.90:
        return "CRITICAL"
    if attack_probability >= 0.75:
        return "HIGH"
    if attack_probability >= 0.55:
        return "MEDIUM"
    return "LOW"


def validate_single_features(
    raw_features: dict[str, Any],
    expected_features: list[str],
    allow_missing_with_defaults: bool = False,
    feature_schema: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """
    Validate a single input feature mapping against the trained model's feature schema.
    Rejects unexpected features, missing required features, and non-finite numeric values.
    """
    if not isinstance(raw_features, dict) or not raw_features:
        raise FeatureValidationError("Input 'features' must be a non-empty JSON object.")

    normalized_input: dict[str, Any] = {}
    for k, v in raw_features.items():
        norm_k = normalize_column_name(k)
        normalized_input[norm_k] = v

    expected_set = set(expected_features)
    unexpected = sorted(set(normalized_input.keys()) - expected_set)
    if unexpected:
        raise FeatureValidationError(
            f"Unexpected feature(s) not in model schema: {unexpected[:10]}"
        )

    defaults = {
        item["name"]: float(item.get("default_value", 0.0)) for item in (feature_schema or [])
    }

    missing = [col for col in expected_features if col not in normalized_input]
    if missing:
        if allow_missing_with_defaults and defaults:
            for col in missing:
                normalized_input[col] = defaults.get(col, 0.0)
        else:
            raise FeatureValidationError(
                f"Missing required feature(s): {missing[:10]}"
                + (f" (and {len(missing) - 10} more)" if len(missing) > 10 else "")
            )

    cleaned_row: dict[str, float] = {}
    for col in expected_features:
        raw_val = normalized_input[col]
        if isinstance(raw_val, bool):
            raise FeatureValidationError(f"Feature '{col}' must be numeric, received boolean.")
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise FeatureValidationError(
                f"Feature '{col}' must be a valid finite number, received {raw_val!r}."
            ) from exc
        if not math.isfinite(num_val):
            raise FeatureValidationError(
                f"Feature '{col}' must be finite (no NaN/Inf), received {raw_val!r}."
            )
        cleaned_row[col] = num_val

    return pd.DataFrame([cleaned_row], columns=expected_features)


def predict_single(
    bundle: dict[str, Any],
    raw_features: dict[str, Any],
    include_explanation: bool = False,
) -> dict[str, Any]:
    """Run inference on a single validated network flow record."""
    expected_features: list[str] = bundle["feature_columns"]
    class_names: list[str] = bundle["class_names"]
    pipeline = bundle["pipeline"]

    df_record = validate_single_features(
        raw_features=raw_features,
        expected_features=expected_features,
        allow_missing_with_defaults=False,
        feature_schema=bundle.get("feature_schema"),
    )

    pred_idx = int(pipeline.predict(df_record)[0])
    predicted_label = class_names[pred_idx]

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(df_record)[0]
        class_probabilities = {
            cls_name: round(float(prob), 6)
            for cls_name, prob in zip(class_names, probs, strict=False)
        }
        confidence = round(float(probs[pred_idx]), 6)
    else:
        class_probabilities = {
            cls_name: (1.0 if i == pred_idx else 0.0) for i, cls_name in enumerate(class_names)
        }
        confidence = 1.0

    benign_prob = class_probabilities.get("BENIGN", 0.0)
    attack_prob = (
        round(max(0.0, 1.0 - benign_prob), 6) if "BENIGN" in class_probabilities else confidence
    )
    is_attack = predicted_label != "BENIGN"

    result: dict[str, Any] = {
        "predicted_label": predicted_label,
        "is_attack": is_attack,
        "confidence": confidence,
        "attack_probability": attack_prob,
        "risk_level": _compute_risk_level(predicted_label, attack_prob),
        "class_probabilities": class_probabilities,
        "model_version": bundle["model_version"],
        "model_type": bundle["model_type"],
        "mode": bundle["mode"],
        "is_synthetic_demo": bool(bundle.get("is_synthetic_demo", False)),
    }

    if include_explanation:
        result["explanation"] = explain_single_record(
            pipeline=pipeline,
            model_type=bundle["model_type"],
            record_df=df_record,
            feature_names=expected_features,
            predicted_class_idx=pred_idx,
            predicted_label=predicted_label,
            feature_schema=bundle.get("feature_schema"),
        )

    return result


def validate_and_prepare_batch_df(
    df_raw: pd.DataFrame,
    expected_features: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """
    Normalize CSV headers, handle duplicate columns, verify required features exist,
    coerce numeric values, and convert infinities to NaN for pipeline imputation.
    """
    if df_raw.empty:
        raise FeatureValidationError("Uploaded CSV contains 0 data rows.")

    df = df_raw.copy()
    df.columns = [normalize_column_name(c) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")].copy()

    expected_set = set(expected_features)
    missing = [col for col in expected_features if col not in df.columns]
    if missing:
        raise FeatureValidationError(
            f"Uploaded CSV is missing required model feature column(s): {missing[:10]}"
            + (f" (and {len(missing) - 10} more)" if len(missing) > 10 else "")
        )

    # Identify unexpected non-metadata columns for transparent reporting
    ignored_known = EXCLUDED_IDENTIFIER_COLUMNS | {"canonical_label", "binary_label"}
    unexpected = [col for col in df.columns if col not in expected_set and col not in ignored_known]

    work = df[expected_features].copy()
    for col in expected_features:
        if not pd.api.types.is_numeric_dtype(work[col]):
            work[col] = pd.to_numeric(work[col], errors="coerce")
        work[col] = work[col].replace([np.inf, -np.inf], np.nan)

    # Reject if every row is completely unparseable
    if work.isna().all(axis=1).all():
        raise FeatureValidationError("Uploaded CSV contains no valid numeric feature values.")

    return work, unexpected


def predict_batch(
    bundle: dict[str, Any],
    df_raw: pd.DataFrame,
) -> dict[str, Any]:
    """Run vectorized batch inference on an uploaded DataFrame."""
    expected_features: list[str] = bundle["feature_columns"]
    class_names: list[str] = bundle["class_names"]
    pipeline = bundle["pipeline"]

    df_features, unexpected_ignored = validate_and_prepare_batch_df(df_raw, expected_features)

    pred_indices = pipeline.predict(df_features)
    if hasattr(pipeline, "predict_proba"):
        probs_matrix = pipeline.predict_proba(df_features)
    else:
        probs_matrix = np.zeros((len(df_features), len(class_names)))
        for row_i, p_idx in enumerate(pred_indices):
            probs_matrix[row_i, int(p_idx)] = 1.0

    benign_idx = class_names.index("BENIGN") if "BENIGN" in class_names else None
    records: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {}

    for row_idx in range(len(df_features)):
        p_idx = int(pred_indices[row_idx])
        label = class_names[p_idx]
        conf = round(float(probs_matrix[row_idx, p_idx]), 6)
        if benign_idx is not None:
            attack_prob = round(max(0.0, 1.0 - float(probs_matrix[row_idx, benign_idx])), 6)
        else:
            attack_prob = conf
        is_attack = label != "BENIGN"
        risk = _compute_risk_level(label, attack_prob)

        class_counts[label] = class_counts.get(label, 0) + 1
        records.append(
            {
                "row_index": row_idx,
                "predicted_label": label,
                "is_attack": is_attack,
                "confidence": conf,
                "attack_probability": attack_prob,
                "risk_level": risk,
            }
        )

    benign_count = class_counts.get("BENIGN", 0)
    malicious_count = len(records) - benign_count

    return {
        "total_records": len(records),
        "benign_count": benign_count,
        "malicious_count": malicious_count,
        "attack_distribution": class_counts,
        "ignored_columns": unexpected_ignored,
        "model_version": bundle["model_version"],
        "model_type": bundle["model_type"],
        "mode": bundle["mode"],
        "is_synthetic_demo": bool(bundle.get("is_synthetic_demo", False)),
        "records": records,
    }
