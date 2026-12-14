"""Leakage-free preprocessing pipeline, feature schema construction, and splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler

from app.ml.constants import FEATURE_DESCRIPTION_MAP


@dataclass
class SplitResult:
    """Train/validation/test split container with metadata on split strategy."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    strategy_description: str
    deduplicated_rows_removed: int


def build_feature_schema(
    df_train: pd.DataFrame, feature_columns: list[str]
) -> list[dict[str, Any]]:
    """
    Build per-feature metadata strictly from training data (medians, ranges, descriptions)
    so inference defaults and UI validation never leak test distribution statistics.
    """
    schema: list[dict[str, Any]] = []
    for col in feature_columns:
        series = pd.to_numeric(df_train[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid = series.dropna()
        median_val = float(valid.median()) if len(valid) > 0 else 0.0
        min_val = float(valid.min()) if len(valid) > 0 else 0.0
        max_val = float(valid.max()) if len(valid) > 0 else 1.0
        meta = FEATURE_DESCRIPTION_MAP.get(col, {})
        schema.append(
            {
                "name": col,
                "label": meta.get("label", col.replace("_", " ").title()),
                "description": meta.get(
                    "description",
                    f"Network flow feature '{col}' extracted from CIC-IDS2017 schema.",
                ),
                "unit": meta.get("unit", "numeric"),
                "dtype": "float64",
                "default_value": round(median_val, 4),
                "train_min": round(min_val, 4),
                "train_max": round(max_val, 4),
            }
        )
    return schema


def build_preprocessor(scale_features: bool = True) -> Pipeline:
    """
    Construct a sklearn preprocessing Pipeline.
    Uses median imputation (fit only on train) and RobustScaler for heavy-tailed flow metrics.
    """
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_features:
        steps.append(("scaler", RobustScaler()))
    return Pipeline(steps=steps)


def prepare_leakage_safe_splits(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    timestamp_column: str | None = None,
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> tuple[SplitResult, LabelEncoder]:
    """
    Deduplicate exact feature+label records to avoid train/test leakage, then split
    into train, validation, and held-out test sets.

    Splitting strategy priority:
    1. If a parseable timestamp column exists with meaningful time spread (>= 10 unique timestamps),
       use chronological (time-aware) splitting so future traffic is evaluated against past traffic.
    2. Otherwise, group by rounded feature fingerprint to prevent near-duplicate flows
       from straddling train/test boundaries, or fall back to stratified split.
    """
    work_df = df.copy()
    before_dedup = len(work_df)
    # Deduplicate on feature columns so identical flow vectors never straddle train/val/test splits
    work_df = work_df.drop_duplicates(subset=feature_columns, keep="first").reset_index(
        drop=True
    )
    dedup_removed = before_dedup - len(work_df)

    # Drop classes with fewer than 3 samples so stratified splitting remains mathematically valid
    class_counts = work_df[target_column].value_counts()
    rare_classes = class_counts[class_counts < 3].index.tolist()
    if rare_classes:
        work_df = work_df[~work_df[target_column].isin(rare_classes)].reset_index(drop=True)

    label_encoder = LabelEncoder()
    y_all = label_encoder.fit_transform(work_df[target_column].astype(str))
    X_all = work_df[feature_columns].copy()

    # Attempt time-aware split if timestamp column has valid temporal ordering and class coverage
    if timestamp_column and timestamp_column in work_df.columns:
        parsed_ts = pd.to_datetime(work_df[timestamp_column], errors="coerce")
        if parsed_ts.notna().mean() > 0.9 and parsed_ts.nunique() >= 10:
            order = np.argsort(parsed_ts.to_numpy())
            X_ordered = X_all.iloc[order].reset_index(drop=True)
            y_ordered = y_all[order]

            n = len(X_ordered)
            test_start = int(n * (1.0 - test_size))
            val_start = int(test_start * (1.0 - val_size))

            y_train = y_ordered[:val_start]
            y_val = y_ordered[val_start:test_start]
            y_test = y_ordered[test_start:]

            n_classes = len(label_encoder.classes_)
            if (
                len(np.unique(y_train)) == n_classes
                and len(np.unique(y_val)) == n_classes
                and len(np.unique(y_test)) == n_classes
            ):
                return (
                    SplitResult(
                        X_train=X_ordered.iloc[:val_start].reset_index(drop=True),
                        X_val=X_ordered.iloc[val_start:test_start].reset_index(drop=True),
                        X_test=X_ordered.iloc[test_start:].reset_index(drop=True),
                        y_train=y_train,
                        y_val=y_val,
                        y_test=y_test,
                        strategy_description=(
                            "Chronological (time-aware) split after exact deduplication."
                        ),
                        deduplicated_rows_removed=dedup_removed,
                    ),
                    label_encoder,
                )

    # Attempt near-duplicate group-aware split if source_port or rounded features form groups
    rounded_groups = pd.util.hash_pandas_object(X_all.fillna(0).round(2), index=False).to_numpy()
    unique_groups = len(np.unique(rounded_groups))

    # Stratified split guarantees class representation; if near-duplicate groups < rows * 0.95,
    # check if GroupShuffleSplit preserves all classes.
    if unique_groups >= 20 and unique_groups < int(len(X_all) * 0.95):
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_val_idx, test_idx = next(gss_test.split(X_all, y_all, groups=rounded_groups))
        gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
        train_rel_idx, val_rel_idx = next(
            gss_val.split(
                X_all.iloc[train_val_idx],
                y_all[train_val_idx],
                groups=rounded_groups[train_val_idx],
            )
        )
        train_idx = train_val_idx[train_rel_idx]
        val_idx = train_val_idx[val_rel_idx]
        n_classes = len(label_encoder.classes_)
        if (
            len(np.unique(y_all[train_idx])) == n_classes
            and len(np.unique(y_all[val_idx])) == n_classes
            and len(np.unique(y_all[test_idx])) == n_classes
        ):
            return (
                SplitResult(
                    X_train=X_all.iloc[train_idx].reset_index(drop=True),
                    X_val=X_all.iloc[val_idx].reset_index(drop=True),
                    X_test=X_all.iloc[test_idx].reset_index(drop=True),
                    y_train=y_all[train_idx],
                    y_val=y_all[val_idx],
                    y_test=y_all[test_idx],
                    strategy_description=(
                        "Group-aware split on rounded feature fingerprints after deduplication "
                        "to keep near-duplicate flows in the same partition."
                    ),
                    deduplicated_rows_removed=dedup_removed,
                ),
                label_encoder,
            )

    # Fallback: Stratified train / val / test split with documented limitation
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(sss_test.split(X_all, y_all))

    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_rel_idx, val_rel_idx = next(
        sss_val.split(X_all.iloc[train_val_idx], y_all[train_val_idx])
    )
    train_idx = train_val_idx[train_rel_idx]
    val_idx = train_val_idx[val_rel_idx]

    return (
        SplitResult(
            X_train=X_all.iloc[train_idx].reset_index(drop=True),
            X_val=X_all.iloc[val_idx].reset_index(drop=True),
            X_test=X_all.iloc[test_idx].reset_index(drop=True),
            y_train=y_all[train_idx],
            y_val=y_all[val_idx],
            y_test=y_all[test_idx],
            strategy_description=(
                "Stratified train/validation/test split after exact deduplication. "
                "Limitation: without multi-day timestamps, temporal drift is not modeled."
            ),
            deduplicated_rows_removed=dedup_removed,
        ),
        label_encoder,
    )
