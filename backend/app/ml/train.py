"""Reproducible ML training, comparison, selection, and artifact persistence."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from app.core.logging import get_logger
from app.ml.data_loader import DatasetSummary, discover_dataset_files, load_and_validate_dataset
from app.ml.evaluate import (
    compute_classification_metrics,
    compute_selection_score,
    save_evaluation_plots,
    save_metrics_report,
    save_model_comparison_chart,
)
from app.ml.explain import generate_global_explanation
from app.ml.preprocessing import (
    build_feature_schema,
    build_preprocessor,
    prepare_leakage_safe_splits,
)

logger = get_logger(__name__)


def _build_candidate_pipelines(
    num_classes: int,
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Build Logistic Regression, Random Forest, and XGBoost candidate pipelines."""
    lr_clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )
    rf_clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    xgb_objective = "binary:logistic" if num_classes == 2 else "multi:softprob"
    xgb_eval_metric = "logloss" if num_classes == 2 else "mlogloss"
    xgb_clf = XGBClassifier(
        n_estimators=120,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.85,
        objective=xgb_objective,
        eval_metric=xgb_eval_metric,
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
    )

    return {
        "logistic_regression": Pipeline(
            [("preprocessor", build_preprocessor(scale_features=True)), ("classifier", lr_clf)]
        ),
        "random_forest": Pipeline(
            [("preprocessor", build_preprocessor(scale_features=False)), ("classifier", rf_clf)]
        ),
        "xgboost": Pipeline(
            [("preprocessor", build_preprocessor(scale_features=False)), ("classifier", xgb_clf)]
        ),
    }


def _train_single_mode(
    df: Any,
    summary: DatasetSummary,
    mode: str,
    model_dir: Path,
    reports_dir: Path,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, compare, select, evaluate, explain, and persist models for one classification mode."""
    target_col = "binary_label" if mode == "binary" else "canonical_label"
    split, label_encoder = prepare_leakage_safe_splits(
        df=df,
        feature_columns=summary.feature_columns,
        target_column=target_col,
        timestamp_column=summary.timestamp_column,
        random_state=random_state,
    )
    class_names = [str(c) for c in label_encoder.classes_]
    num_classes = len(class_names)
    if num_classes < 2:
        raise ValueError(f"Mode '{mode}' requires at least 2 classes, found {class_names}.")

    feature_schema = build_feature_schema(split.X_train, summary.feature_columns)
    pipelines = _build_candidate_pipelines(num_classes=num_classes, random_state=random_state)

    val_results: dict[str, dict[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []

    for model_key, pipeline in pipelines.items():
        logger.info(
            "Training candidate model", extra={"extra_data": {"mode": mode, "model": model_key}}
        )
        pipeline.fit(split.X_train, split.y_train)
        y_val_pred = pipeline.predict(split.X_val)
        y_val_prob = (
            pipeline.predict_proba(split.X_val) if hasattr(pipeline, "predict_proba") else None
        )
        val_metrics = compute_classification_metrics(
            split.y_val, y_val_pred, y_val_prob, class_names
        )
        score = compute_selection_score(val_metrics)
        val_metrics["selection_score"] = score
        val_results[model_key] = val_metrics

        comparison_rows.append(
            {
                "model_name": model_key,
                "accuracy": val_metrics["accuracy"],
                "precision": val_metrics["precision"],
                "recall": val_metrics["recall"],
                "f1_score": val_metrics["f1_score"],
                "macro_f1": val_metrics["macro_f1"],
                "weighted_f1": val_metrics["weighted_f1"],
                "roc_auc": val_metrics["roc_auc"],
                "pr_auc": val_metrics["pr_auc"],
                "false_positive_rate": val_metrics["false_positive_rate"],
                "false_negative_rate": val_metrics["false_negative_rate"],
                "selection_score": score,
            }
        )

    # Select final model strictly using the validation selection criterion (not raw accuracy)
    best_model_key = max(val_results.keys(), key=lambda k: val_results[k]["selection_score"])
    selected_pipeline = pipelines[best_model_key]

    # Final unbiased evaluation on held-out test set (touched only once after selection)
    y_test_pred = selected_pipeline.predict(split.X_test)
    y_test_prob = (
        selected_pipeline.predict_proba(split.X_test)
        if hasattr(selected_pipeline, "predict_proba")
        else None
    )
    test_metrics = compute_classification_metrics(
        split.y_test, y_test_pred, y_test_prob, class_names
    )
    test_metrics["selection_score"] = compute_selection_score(test_metrics)

    figures_dir = reports_dir / "figures"
    metrics_dir = reports_dir / "model_metrics"
    saved_plots = save_evaluation_plots(
        model_name=f"{best_model_key} ({mode})",
        y_true=split.y_test,
        y_prob=y_test_prob,
        metrics=test_metrics,
        figures_dir=figures_dir,
        prefix=f"{mode}_{best_model_key}",
    )
    comparison_chart = save_model_comparison_chart(
        comparison_rows=comparison_rows,
        output_dir=figures_dir,
        filename=f"{mode}_model_comparison.png",
    )

    # Generate global SHAP explanation (or documented fallback) on a bounded test sample
    global_explanation = generate_global_explanation(
        pipeline=selected_pipeline,
        model_type=best_model_key,
        X_sample=split.X_test.head(250),
        feature_names=summary.feature_columns,
        class_names=class_names,
        figures_dir=figures_dir,
        prefix=mode,
    )

    trained_at = datetime.now(UTC).isoformat()
    model_version = f"{mode}-{best_model_key}-{trained_at[:10].replace('-', '')}"

    artifact_payload = {
        "pipeline": selected_pipeline,
        "label_encoder": label_encoder,
        "feature_columns": summary.feature_columns,
        "feature_schema": feature_schema,
        "class_names": class_names,
        "model_type": best_model_key,
        "model_version": model_version,
        "mode": mode,
        "trained_at": trained_at,
        "is_synthetic_demo": summary.is_synthetic_demo,
        "dataset_fingerprint": summary.dataset_fingerprint,
        "random_state": random_state,
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = model_dir / f"sentinel_{mode}_model.joblib"
    joblib.dump(artifact_payload, bundle_path, compress=3)

    # Verify loaded model reproduces identical predictions to the in-memory model
    reloaded = joblib.load(bundle_path)
    verify_sample = split.X_test.head(25)
    in_mem_preds = selected_pipeline.predict(verify_sample)
    reloaded_preds = reloaded["pipeline"].predict(verify_sample)
    if not np.array_equal(in_mem_preds, reloaded_preds):
        raise RuntimeError("Loaded model predictions diverged from in-memory model.")

    metadata_record = {
        "model_version": model_version,
        "selected_model": best_model_key,
        "mode": mode,
        "trained_at": trained_at,
        "random_state": random_state,
        "is_synthetic_demo": summary.is_synthetic_demo,
        "dataset_fingerprint": summary.dataset_fingerprint,
        "dataset_sources": summary.source_files,
        "dataset_rows_cleaned": summary.total_rows_after_cleaning,
        "deduplicated_rows_removed": split.deduplicated_rows_removed,
        "split_strategy": split.strategy_description,
        "split_sizes": {
            "train": int(len(split.X_train)),
            "validation": int(len(split.X_val)),
            "test": int(len(split.X_test)),
        },
        "class_names": class_names,
        "feature_count": len(summary.feature_columns),
        "feature_schema": feature_schema,
        "selection_criterion": (
            "0.50 * Macro-F1 + 0.30 * Recall + 0.20 * (1 - False Positive Rate) on validation split"
        ),
        "validation_comparison": comparison_rows,
        "test_evaluation": test_metrics,
        "global_explanation": global_explanation,
        "figures": {**saved_plots, "comparison": comparison_chart},
        "artifact_file": bundle_path.name,
        "persistence_verified": True,
    }

    metadata_path = model_dir / f"sentinel_{mode}_metadata.json"
    metadata_path.write_text(json.dumps(metadata_record, indent=2), encoding="utf-8")

    save_metrics_report(
        metadata_record,
        metrics_dir=metrics_dir,
        filename=f"{mode}_evaluation_report.json",
    )
    pd.DataFrame(comparison_rows).to_csv(
        metrics_dir / f"{mode}_model_comparison.csv", index=False
    )

    logger.info(
        "Completed training mode",
        extra={
            "extra_data": {
                "mode": mode,
                "selected_model": best_model_key,
                "test_macro_f1": test_metrics["macro_f1"],
                "test_recall": test_metrics["recall"],
                "is_synthetic_demo": summary.is_synthetic_demo,
            }
        },
    )
    return metadata_record


def run_training_pipeline(
    data_dir: Path,
    model_dir: Path,
    reports_dir: Path,
    modes: tuple[str, ...] = ("binary", "multiclass"),
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full ingestion, training, comparison, evaluation, and persistence across modes."""
    csv_paths, is_synthetic_demo = discover_dataset_files(data_dir)
    df, summary = load_and_validate_dataset(csv_paths, is_synthetic_demo=is_synthetic_demo)

    results: dict[str, Any] = {
        "dataset_summary": summary.to_dict(),
        "modes": {},
    }
    for mode in modes:
        results["modes"][mode] = _train_single_mode(
            df=df,
            summary=summary,
            mode=mode,
            model_dir=model_dir,
            reports_dir=reports_dir,
            random_state=random_state,
        )

    # Save top-level registry index for quick lookup
    index_path = model_dir / "registry_index.json"
    index_payload = {
        "default_mode": "binary" if "binary" in results["modes"] else modes[0],
        "is_synthetic_demo": is_synthetic_demo,
        "available_modes": list(results["modes"].keys()),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    return results
