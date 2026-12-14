"""Exploratory Data Analysis (EDA) report and visualization generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.core.logging import get_logger  # noqa: E402
from app.ml.data_loader import DatasetSummary  # noqa: E402

logger = get_logger(__name__)


def run_eda(
    df: pd.DataFrame,
    summary: DatasetSummary,
    reports_dir: Path,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Generate EDA statistics and matplotlib/seaborn figures saved under reports/figures/.
    Returns a structured EDA report dictionary.
    """
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    features = summary.feature_columns
    df_features = df[features].copy()

    plt.style.use("dark_background")
    palette_accent = "#06b6d4"

    # 1. Class distribution & imbalance figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    canonical_counts = pd.Series(summary.canonical_class_distribution).sort_values(ascending=True)
    axes[0].barh(canonical_counts.index, canonical_counts.values, color="#22d3ee")
    axes[0].set_title("Multiclass Traffic Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Flow Count")
    axes[0].grid(axis="x", alpha=0.2)

    binary_counts = pd.Series(summary.binary_class_distribution)
    colors = ["#10b981" if idx == "BENIGN" else "#ef4444" for idx in binary_counts.index]
    axes[1].bar(binary_counts.index, binary_counts.values, color=colors)
    axes[1].set_title("Binary Class Balance (BENIGN vs ATTACK)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Flow Count")
    axes[1].grid(axis="y", alpha=0.2)

    plt.tight_layout()
    class_fig_path = figures_dir / "class_distribution.png"
    fig.savefig(class_fig_path, dpi=150)
    plt.close(fig)

    # 2. Missing and infinite values report figure
    missing_series = pd.Series(summary.missing_values_per_column, dtype=float)
    if missing_series.empty:
        missing_series = pd.Series({col: 0.0 for col in features[:10]})
    fig, ax = plt.subplots(figsize=(10, 4))
    top_missing = missing_series.sort_values(ascending=False).head(15)
    ax.barh(top_missing.index, top_missing.values, color="#f59e0b")
    ax.set_title("Missing Values per Feature (Top 15)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Missing Value Count")
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    missing_fig_path = figures_dir / "missing_values.png"
    fig.savefig(missing_fig_path, dpi=150)
    plt.close(fig)

    # 3. Correlation matrix heatmap (top 15 variance features)
    variances = df_features.var(numeric_only=True).fillna(0).sort_values(ascending=False)
    top_corr_cols = variances.head(15).index.tolist()
    corr_matrix = df_features[top_corr_cols].corr().fillna(0)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr_matrix,
        ax=ax,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(
        "Feature Correlation Matrix (Top 15 Variance Features)", fontsize=12, fontweight="bold"
    )
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    corr_fig_path = figures_dir / "correlation_matrix.png"
    fig.savefig(corr_fig_path, dpi=150)
    plt.close(fig)

    # 4. Numerical feature distributions (top 6 features by variance)
    top_dist_cols = variances.head(6).index.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for idx, col in enumerate(top_dist_cols):
        ax = axes[idx // 3][idx % 3]
        vals = df_features[col].dropna()
        # Clip extreme 99th percentile tails for readable visualization
        if len(vals) > 0:
            upper = np.percentile(vals, 99)
            lower = np.percentile(vals, 1)
            clipped = vals.clip(lower, upper)
            ax.hist(clipped, bins=30, color=palette_accent, alpha=0.85, edgecolor="#0f172a")
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.2)
    for idx in range(len(top_dist_cols), 6):
        axes[idx // 3][idx % 3].axis("off")
    fig.suptitle(
        "Key Numerical Flow Feature Distributions (1st–99th Percentile)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    dist_fig_path = figures_dir / "feature_distributions.png"
    fig.savefig(dist_fig_path, dpi=150)
    plt.close(fig)

    # 5. Preliminary Random Forest feature importance (sampled for speed)
    sample_df = df.sample(n=min(15000, len(df)), random_state=random_state)
    imputer = SimpleImputer(strategy="median")
    X_sample = imputer.fit_transform(sample_df[features])
    y_sample = (sample_df["binary_label"] == "ATTACK").astype(int).to_numpy()
    rf = RandomForestClassifier(
        n_estimators=60,
        max_depth=10,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_sample, y_sample)
    importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    top_imp = importances.head(15).sort_values(ascending=True)
    ax.barh(top_imp.index, top_imp.values, color="#10b981")
    ax.set_title(
        "Preliminary Random Forest Feature Importance (Top 15)", fontsize=12, fontweight="bold"
    )
    ax.set_xlabel("Gini Importance")
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    imp_fig_path = figures_dir / "eda_feature_importance.png"
    fig.savefig(imp_fig_path, dpi=150)
    plt.close(fig)

    numeric_stats = df_features.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(4)
    eda_report: dict[str, Any] = {
        "dimensions": {"rows": int(len(df)), "feature_count": int(len(features))},
        "is_synthetic_demo": summary.is_synthetic_demo,
        "feature_dtypes": {col: str(df_features[col].dtype) for col in features},
        "missing_values": summary.missing_values_per_column,
        "infinite_values": summary.infinite_values_per_column,
        "canonical_class_distribution": summary.canonical_class_distribution,
        "binary_class_distribution": summary.binary_class_distribution,
        "imbalance_ratio": summary.imbalance_ratio,
        "top_preliminary_features": [
            {"feature": str(k), "importance": round(float(v), 6)}
            for k, v in importances.head(15).items()
        ],
        "summary_statistics": numeric_stats.head(25).to_dict(orient="index"),
        "generated_figures": [
            str(class_fig_path.name),
            str(missing_fig_path.name),
            str(corr_fig_path.name),
            str(dist_fig_path.name),
            str(imp_fig_path.name),
        ],
    }

    eda_json_path = reports_dir / "eda_summary.json"
    eda_json_path.write_text(json.dumps(eda_report, indent=2), encoding="utf-8")
    logger.info("EDA completed", extra={"extra_data": {"figures_dir": str(figures_dir)}})
    return eda_report
