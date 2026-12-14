"""Unit and integration tests for the SENTINEL ML pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app.ml.constants import normalize_attack_label, normalize_column_name
from app.ml.data_loader import DatasetValidationError, load_and_validate_dataset
from app.ml.evaluate import compute_classification_metrics
from app.ml.explain import explain_single_record
from app.ml.preprocessing import prepare_leakage_safe_splits


def test_column_and_label_normalization() -> None:
    assert normalize_column_name(" Destination Port ") == "destination_port"
    assert normalize_column_name("Flow Bytes/s") == "flow_bytes_s"

    assert normalize_attack_label("BENIGN") == "BENIGN"
    assert normalize_attack_label("DoS Hulk") == "DoS"
    assert normalize_attack_label("DDoS") == "DDoS"
    assert normalize_attack_label("PortScan") == "PortScan"
    assert normalize_attack_label("SSH-Patator") == "Brute Force"
    assert normalize_attack_label("Bot") == "Botnet"
    assert normalize_attack_label("Web Attack \ufffd XSS") == "Web Attack"


def test_dataset_loader_handles_duplicates_missing_and_infinities(tmp_path: Path) -> None:
    csv_path = tmp_path / "messy_cicids.csv"
    df = pd.DataFrame(
        {
            " Destination Port ": [80, 443, 80, 22, 8080, 80],
            "Flow Duration": [1000, np.inf, 2500, np.nan, 4000, 1000],
            "Fwd Header Length": [20, 40, 20, 30, 40, 20],
            "Fwd Header Length.1": [20, 40, 20, 30, 40, 20],
            " Label ": ["BENIGN", "DoS Hulk", "BENIGN", "SSH-Patator", "PortScan", "BENIGN"],
        }
    )
    # Force an exact duplicate column header to test duplicate column stripping
    csv_text = df.to_csv(index=False).replace("Fwd Header Length.1", " Fwd Header Length ")
    csv_path.write_text(csv_text, encoding="utf-8")

    cleaned, summary = load_and_validate_dataset([csv_path], is_synthetic_demo=True)
    assert "fwd_header_length" in summary.duplicate_columns_removed
    assert "flow_duration" in summary.infinite_values_per_column
    assert np.isfinite(cleaned["flow_duration"].dropna()).all()
    assert summary.total_rows_after_cleaning == 6
    assert summary.duplicate_rows_count >= 1


def test_dataset_loader_rejects_missing_target_column(tmp_path: Path) -> None:
    csv_path = tmp_path / "no_label.csv"
    pd.DataFrame({"destination_port": [80, 443], "flow_duration": [100, 200]}).to_csv(
        csv_path, index=False
    )
    with pytest.raises(DatasetValidationError):
        load_and_validate_dataset([csv_path])


def test_leakage_safe_splits_deduplicate_records() -> None:
    df = pd.DataFrame(
        {
            "f1": [1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "f2": [0.5, 0.5, 0.6, 0.7, 0.8, 0.9, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6],
            "binary_label": ["BENIGN"] * 6 + ["ATTACK"] * 6,
        }
    )
    split, _ = prepare_leakage_safe_splits(
        df=df,
        feature_columns=["f1", "f2"],
        target_column="binary_label",
        test_size=0.25,
        val_size=0.25,
        random_state=42,
    )
    assert split.deduplicated_rows_removed == 1
    assert len(split.X_train) + len(split.X_val) + len(split.X_test) == 11


def test_saved_model_parity_and_shap_explanation(trained_workspace: dict[str, Path]) -> None:
    model_dir = trained_workspace["model_dir"]
    bundle = joblib.load(model_dir / "sentinel_binary_model.joblib")
    pipeline = bundle["pipeline"]
    features = bundle["feature_columns"]
    class_names = bundle["class_names"]

    df_sample = pd.read_csv(trained_workspace["data_dir"] / "sample" / "fixture_flows.csv")
    df_sample.columns = [normalize_column_name(c) for c in df_sample.columns]
    X_sample = df_sample[features].head(5)

    preds = pipeline.predict(X_sample)
    assert len(preds) == 5

    # Verify SHAP or fallback explanation executes cleanly on a single record
    explanation = explain_single_record(
        pipeline=pipeline,
        model_type=bundle["model_type"],
        record_df=X_sample.iloc[[0]],
        feature_names=features,
        predicted_class_idx=int(preds[0]),
        predicted_label=class_names[int(preds[0])],
        feature_schema=bundle["feature_schema"],
    )
    assert len(explanation["contributions"]) > 0
    assert "disclaimer" in explanation


def test_evaluation_metrics_computation() -> None:
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0])
    y_prob = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9], [0.6, 0.4]])

    metrics = compute_classification_metrics(y_true, y_pred, y_prob, ["BENIGN", "ATTACK"])
    assert metrics["accuracy"] == 0.6
    assert 0.0 <= metrics["false_positive_rate"] <= 1.0
    assert 0.0 <= metrics["false_negative_rate"] <= 1.0
    assert metrics["roc_auc"] is not None
    assert metrics["pr_auc"] is not None
    assert len(metrics["confusion_matrix"]) == 2
