"""Comprehensive model evaluation metrics, curves, and comparison reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    class_names: list[str],
) -> dict[str, Any]:
    """
    Compute comprehensive intrusion detection metrics including macro/weighted F1,
    per-class precision/recall, false positive rate (FPR), false negative rate (FNR),
    and ROC-AUC where mathematically appropriate.
    """
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    if len(class_names) == 2:
        # Treat ATTACK class (index 0 or 1 depending on label encoding) as positive class
        pos_idx = 1 if "ATTACK" not in class_names else class_names.index("ATTACK")
        precision = float(precision_score(y_true, y_pred, pos_label=pos_idx, zero_division=0))
        recall = float(recall_score(y_true, y_pred, pos_label=pos_idx, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, pos_label=pos_idx, zero_division=0))
    else:
        precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        f1 = macro_f1

    # Compute per-class FPR and FNR from confusion matrix
    per_class: dict[str, dict[str, float | int]] = {}
    total = int(cm.sum())
    fpr_values: list[float] = []
    fnr_values: list[float] = []

    for idx, cls_name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        tn = int(total - tp - fn - fp)

        cls_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        cls_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        cls_f1 = (
            2 * cls_precision * cls_recall / (cls_precision + cls_recall)
            if (cls_precision + cls_recall) > 0
            else 0.0
        )
        cls_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        cls_fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        fpr_values.append(cls_fpr)
        fnr_values.append(cls_fnr)

        per_class[cls_name] = {
            "support": int(tp + fn),
            "precision": round(cls_precision, 4),
            "recall": round(cls_recall, 4),
            "f1_score": round(cls_f1, 4),
            "false_positive_rate": round(cls_fpr, 4),
            "false_negative_rate": round(cls_fnr, 4),
        }

    if len(class_names) == 2:
        pos_name = "ATTACK" if "ATTACK" in per_class else class_names[1]
        overall_fpr = float(per_class[pos_name]["false_positive_rate"])
        overall_fnr = float(per_class[pos_name]["false_negative_rate"])
    else:
        overall_fpr = float(np.mean(fpr_values)) if fpr_values else 0.0
        overall_fnr = float(np.mean(fnr_values)) if fnr_values else 0.0

    roc_auc: float | None = None
    pr_auc: float | None = None
    if y_prob is not None and len(np.unique(y_true)) >= 2:
        try:
            if len(class_names) == 2:
                pos_idx = 1 if "ATTACK" not in class_names else class_names.index("ATTACK")
                y_true_bin = (y_true == pos_idx).astype(int)
                roc_auc = float(roc_auc_score(y_true_bin, y_prob[:, pos_idx]))
                pr_auc = float(average_precision_score(y_true_bin, y_prob[:, pos_idx]))
            else:
                roc_auc = float(
                    roc_auc_score(
                        y_true,
                        y_prob,
                        multi_class="ovr",
                        average="macro",
                        labels=labels,
                    )
                )
                y_bin_mat = label_binarize(y_true, classes=labels)
                pr_auc = float(average_precision_score(y_bin_mat, y_prob, average="macro"))
        except ValueError:
            roc_auc = None
            pr_auc = None

    report_text = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, zero_division=0
    )

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "false_positive_rate": round(overall_fpr, 4),
        "false_negative_rate": round(overall_fnr, 4),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "per_class": per_class,
        "classification_report_text": report_text,
    }


def compute_selection_score(metrics: dict[str, Any]) -> float:
    """
    Documented model selection criterion for imbalanced intrusion detection:
    Composite score prioritizing Macro-F1 (50%), Recall/Detection coverage (30%),
    and low False Positive Rate (20% penalty avoidance).
    """
    macro_f1 = float(metrics.get("macro_f1", 0.0))
    recall = float(metrics.get("recall", 0.0))
    fpr = float(metrics.get("false_positive_rate", 1.0))
    return round(0.50 * macro_f1 + 0.30 * recall + 0.20 * max(0.0, 1.0 - fpr), 4)


def save_evaluation_plots(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray | None,
    metrics: dict[str, Any],
    figures_dir: Path,
    prefix: str,
) -> dict[str, str]:
    """Generate confusion matrix, ROC curve, and Precision-Recall curve PNG artifacts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    saved: dict[str, str] = {}

    class_names: list[str] = metrics["class_names"]
    cm = np.array(metrics["confusion_matrix"])

    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, shrink=0.8)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=f"{model_name} — Confusion Matrix",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#94a3b8",
            )
    plt.tight_layout()
    cm_path = figures_dir / f"{prefix}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    saved["confusion_matrix"] = cm_path.name

    # ROC & Precision-Recall Curves
    if y_prob is not None and len(np.unique(y_true)) >= 2:
        roc_data: list[dict[str, Any]] = []
        pr_data: list[dict[str, Any]] = []

        fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
        fig_pr, ax_pr = plt.subplots(figsize=(7, 5))

        if len(class_names) == 2:
            pos_idx = 1 if "ATTACK" not in class_names else class_names.index("ATTACK")
            y_bin = (y_true == pos_idx).astype(int)
            fpr_arr, tpr_arr, _ = roc_curve(y_bin, y_prob[:, pos_idx])
            roc_auc_val = auc(fpr_arr, tpr_arr)
            ax_roc.plot(
                fpr_arr, tpr_arr, color="#22d3ee", lw=2, label=f"ROC AUC = {roc_auc_val:.4f}"
            )

            prec_arr, rec_arr, _ = precision_recall_curve(y_bin, y_prob[:, pos_idx])
            pr_auc_val = auc(rec_arr, prec_arr)
            ax_pr.plot(rec_arr, prec_arr, color="#10b981", lw=2, label=f"PR AUC = {pr_auc_val:.4f}")

            step = max(1, len(fpr_arr) // 40)
            roc_data = [
                {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
                for f, t in zip(fpr_arr[::step], tpr_arr[::step], strict=False)
            ]
            step_pr = max(1, len(rec_arr) // 40)
            pr_data = [
                {"recall": round(float(r), 4), "precision": round(float(p), 4)}
                for r, p in zip(rec_arr[::step_pr], prec_arr[::step_pr], strict=False)
            ]
        else:
            y_bin_mat = label_binarize(y_true, classes=list(range(len(class_names))))
            for idx, cls_name in enumerate(class_names):
                if y_bin_mat[:, idx].sum() == 0:
                    continue
                fpr_arr, tpr_arr, _ = roc_curve(y_bin_mat[:, idx], y_prob[:, idx])
                roc_auc_val = auc(fpr_arr, tpr_arr)
                ax_roc.plot(fpr_arr, tpr_arr, lw=1.6, label=f"{cls_name} (AUC={roc_auc_val:.3f})")

                prec_arr, rec_arr, _ = precision_recall_curve(y_bin_mat[:, idx], y_prob[:, idx])
                pr_auc_val = auc(rec_arr, prec_arr)
                ax_pr.plot(rec_arr, prec_arr, lw=1.6, label=f"{cls_name} (AUC={pr_auc_val:.3f})")

        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#64748b", lw=1)
        ax_roc.set_title(f"{model_name} — ROC Curve", fontsize=12, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right", fontsize=8)
        ax_roc.grid(alpha=0.2)
        plt.tight_layout()
        roc_path = figures_dir / f"{prefix}_roc_curve.png"
        fig_roc.savefig(roc_path, dpi=150)
        plt.close(fig_roc)
        saved["roc_curve"] = roc_path.name

        ax_pr.set_title(f"{model_name} — Precision-Recall Curve", fontsize=12, fontweight="bold")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.legend(loc="lower left", fontsize=8)
        ax_pr.grid(alpha=0.2)
        plt.tight_layout()
        pr_path = figures_dir / f"{prefix}_pr_curve.png"
        fig_pr.savefig(pr_path, dpi=150)
        plt.close(fig_pr)
        saved["pr_curve"] = pr_path.name

        metrics["roc_curve_points"] = roc_data
        metrics["pr_curve_points"] = pr_data

    return saved


def save_model_comparison_chart(
    comparison_rows: list[dict[str, Any]],
    output_dir: Path,
    filename: str = "model_comparison.png",
) -> str:
    """Plot side-by-side comparison of candidate models across key metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")

    df_comp = pd.DataFrame(comparison_rows)
    metric_cols = ["macro_f1", "precision", "recall", "accuracy", "selection_score"]
    available_cols = [c for c in metric_cols if c in df_comp.columns]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df_comp))
    width = 0.15
    palette = ["#22d3ee", "#10b981", "#f59e0b", "#6366f1", "#ec4899"]

    for i, col in enumerate(available_cols):
        ax.bar(
            x + (i - len(available_cols) / 2) * width + width / 2,
            df_comp[col].astype(float),
            width,
            label=col.replace("_", " ").title(),
            color=palette[i % len(palette)],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(df_comp["model_name"], fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(
        "Model Comparison — Imbalance-Aware Intrusion Detection Metrics",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()

    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path.name


def save_metrics_report(report: dict[str, Any], metrics_dir: Path, filename: str) -> Path:
    """Persist structured evaluation metrics JSON to reports/model_metrics/."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / filename
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
