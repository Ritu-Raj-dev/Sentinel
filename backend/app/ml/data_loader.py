"""Dataset ingestion, column normalization, validation, and metadata reporting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.logging import get_logger
from app.ml.constants import (
    EXCLUDED_IDENTIFIER_COLUMNS,
    TARGET_COLUMN_CANDIDATES,
    TIMESTAMP_COLUMN_CANDIDATES,
    normalize_attack_label,
    normalize_column_name,
)

logger = get_logger(__name__)


class DatasetValidationError(ValueError):
    """Raised when dataset loading or validation fails."""


@dataclass
class DatasetSummary:
    """Structured summary of an ingested dataset for reporting and reproducibility."""

    source_files: list[str]
    is_synthetic_demo: bool
    total_rows_raw: int
    total_rows_after_cleaning: int
    dropped_rows_count: int
    dropped_rows_ratio: float
    duplicate_rows_count: int
    total_columns_raw: int
    duplicate_columns_removed: list[str]
    feature_columns: list[str]
    excluded_columns: list[str]
    target_column: str
    timestamp_column: str | None
    missing_values_per_column: dict[str, int]
    infinite_values_per_column: dict[str, int]
    non_numeric_coerced_columns: dict[str, int]
    raw_label_distribution: dict[str, int]
    canonical_class_distribution: dict[str, int]
    binary_class_distribution: dict[str, int]
    imbalance_ratio: float
    dataset_fingerprint: str
    warnings: list[str] = field(default_factory=list)
    preprocessing_log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint from dataframe shape and sample hash."""
    hasher = hashlib.sha256()
    hasher.update(f"shape={df.shape}|cols={list(df.columns)}".encode())
    row_hashes = pd.util.hash_pandas_object(df.head(500), index=False).values.tobytes()
    hasher.update(row_hashes)
    return hasher.hexdigest()[:16]


def discover_dataset_files(data_dir: Path) -> tuple[list[Path], bool]:
    """Locate CSV files in data/raw first; fall back to data/sample demonstration CSV."""
    raw_dir = data_dir / "raw"
    sample_dir = data_dir / "sample"

    raw_csvs = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    if raw_csvs:
        return raw_csvs, False

    sample_csvs = sorted(sample_dir.glob("*.csv")) if sample_dir.exists() else []
    if sample_csvs:
        return sample_csvs, True

    raise DatasetValidationError(
        f"No CSV dataset files found in '{raw_dir}' or '{sample_dir}'. "
        "Place CIC-IDS2017 CSV files in data/raw/ or run scripts/generate_demo_data.py."
    )


def _read_csv_robust(path: Path) -> pd.DataFrame:
    """Read CSV with fallback encodings common in CIC-IDS2017 exports."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise DatasetValidationError(
        f"Unable to decode CSV file '{path.name}' with supported encodings."
    )


def _identify_target_column(columns: list[str]) -> str:
    """Identify the target label column automatically from normalized column names."""
    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
    raise DatasetValidationError(
        "Target label column could not be identified. "
        f"Expected one of {TARGET_COLUMN_CANDIDATES}, found columns: {columns[:15]}..."
    )


def _identify_timestamp_column(columns: list[str]) -> str | None:
    """Identify an optional timestamp column if present."""
    for candidate in TIMESTAMP_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
    return None


def load_and_validate_dataset(
    csv_paths: list[Path],
    is_synthetic_demo: bool = False,
    max_drop_ratio: float = 0.25,
) -> tuple[pd.DataFrame, DatasetSummary]:
    """
    Ingest one or more CSV files, normalize schemas, handle missing/infinite values safely,
    validate integrity, and return cleaned DataFrame + DatasetSummary.
    """
    if not csv_paths:
        raise DatasetValidationError("No CSV paths provided for ingestion.")

    preprocessing_log: list[str] = []
    warnings: list[str] = []
    frames: list[pd.DataFrame] = []
    duplicate_cols_removed: list[str] = []

    for path in csv_paths:
        if not path.exists():
            raise DatasetValidationError(f"Dataset file not found: {path}")
        df_part = _read_csv_robust(path)
        raw_cols = list(df_part.columns)
        normalized_cols = [normalize_column_name(c) for c in raw_cols]
        df_part.columns = normalized_cols

        # Detect and remove duplicate columns (e.g., CIC-IDS2017 has duplicate 'Fwd Header Length')
        duplicated_mask = df_part.columns.duplicated(keep="first")
        if duplicated_mask.any():
            dups = list(df_part.columns[duplicated_mask])
            duplicate_cols_removed.extend(dups)
            df_part = df_part.loc[:, ~duplicated_mask].copy()
            preprocessing_log.append(
                f"{path.name}: removed {len(dups)} duplicate column(s): {sorted(set(dups))}"
            )

        frames.append(df_part)
        preprocessing_log.append(
            f"{path.name}: loaded {len(df_part)} rows x {len(df_part.columns)} normalized columns"
        )

    # Concatenate multiple CSV files using common intersecting columns if schemas differ slightly
    if len(frames) > 1:
        common_cols = list(frames[0].columns)
        for f in frames[1:]:
            common_cols = [c for c in common_cols if c in f.columns]
        if not common_cols:
            raise DatasetValidationError("Multiple CSV files share no common normalized columns.")
        df = pd.concat([f[common_cols] for f in frames], ignore_index=True)
        preprocessing_log.append(
            f"Concatenated {len(frames)} files on {len(common_cols)} common cols "
            f"-> {len(df)} rows"
        )
    else:
        df = frames[0].copy()

    total_rows_raw = len(df)
    total_columns_raw = len(df.columns)
    if total_rows_raw == 0:
        raise DatasetValidationError("Dataset contains 0 rows.")

    target_col = _identify_target_column(list(df.columns))
    timestamp_col = _identify_timestamp_column(list(df.columns))

    # Drop rows with missing target labels (cannot train or evaluate without ground truth)
    missing_target = df[target_col].isna() | (df[target_col].astype(str).str.strip() == "")
    if missing_target.any():
        dropped_targets = int(missing_target.sum())
        df = df.loc[~missing_target].copy()
        preprocessing_log.append(f"Dropped {dropped_targets} rows with missing target label.")

    raw_label_series = df[target_col].astype(str).str.strip()
    raw_label_distribution = {str(k): int(v) for k, v in raw_label_series.value_counts().items()}

    canonical_labels = raw_label_series.map(normalize_attack_label)
    df["canonical_label"] = canonical_labels
    df["binary_label"] = np.where(canonical_labels == "BENIGN", "BENIGN", "ATTACK")

    # Separate feature columns from identifiers / labels / timestamps
    excluded_cols = [
        c
        for c in df.columns
        if c in EXCLUDED_IDENTIFIER_COLUMNS or c in {target_col, "canonical_label", "binary_label"}
    ]
    candidate_features = [c for c in df.columns if c not in excluded_cols]

    if not candidate_features:
        raise DatasetValidationError(
            "No candidate feature columns remain after excluding identifiers."
        )

    non_numeric_coerced: dict[str, int] = {}
    missing_per_col: dict[str, int] = {}
    inf_per_col: dict[str, int] = {}
    valid_features: list[str] = []

    for col in candidate_features:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            before_na = int(series.isna().sum())
            coerced = pd.to_numeric(series, errors="coerce")
            after_na = int(coerced.isna().sum())
            newly_coerced = max(0, after_na - before_na)
            if newly_coerced > 0:
                non_numeric_coerced[col] = newly_coerced
            # Exclude columns where > 90% of values fail numeric coercion
            if len(df) > 0 and (after_na / len(df)) > 0.90:
                excluded_cols.append(col)
                preprocessing_log.append(
                    f"Excluded non-numeric column '{col}' ({after_na}/{len(df)} non-numeric)."
                )
                continue
            df[col] = coerced
        valid_features.append(col)

    if not valid_features:
        raise DatasetValidationError("No valid numeric feature columns available for modeling.")

    # Inspect missing and infinite values across valid features without silently discarding data
    for col in valid_features:
        vals = df[col].to_numpy(dtype=np.float64, copy=False)
        inf_count = int(np.isinf(vals).sum())
        na_count = int(np.isnan(vals).sum())
        if inf_count > 0:
            inf_per_col[col] = inf_count
            # Replace infinities with NaN so the training-fitted imputer handles them safely
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        if na_count > 0:
            missing_per_col[col] = na_count

    if inf_per_col:
        preprocessing_log.append(
            f"Converted infinite values to NaN for safe imputation in "
            f"{len(inf_per_col)} column(s)."
        )

    # Check rows where ALL features are NaN
    all_nan_mask = df[valid_features].isna().all(axis=1)
    if all_nan_mask.any():
        count_all_nan = int(all_nan_mask.sum())
        df = df.loc[~all_nan_mask].copy()
        preprocessing_log.append(f"Dropped {count_all_nan} rows where all features were NaN.")

    total_rows_after = len(df)
    dropped_count = total_rows_raw - total_rows_after
    dropped_ratio = dropped_count / total_rows_raw if total_rows_raw > 0 else 0.0

    if dropped_ratio > max_drop_ratio:
        raise DatasetValidationError(
            f"Cleaning would discard {dropped_ratio:.1%} of rows "
            f"({dropped_count}/{total_rows_raw}), "
            f"exceeding safety threshold {max_drop_ratio:.1%}."
        )

    duplicate_rows_count = int(df.duplicated(subset=valid_features).sum())
    if duplicate_rows_count > 0:
        dup_pct = duplicate_rows_count / total_rows_after
        warnings.append(
            f"Detected {duplicate_rows_count} duplicate feature records ({dup_pct:.1%}). "
            "Training pipeline will deduplicate before splitting to prevent train/test leakage."
        )

    canonical_dist = {str(k): int(v) for k, v in df["canonical_label"].value_counts().items()}
    binary_dist = {str(k): int(v) for k, v in df["binary_label"].value_counts().items()}

    counts = list(canonical_dist.values())
    imbalance_ratio = float(max(counts) / max(1, min(counts))) if counts else 1.0
    if imbalance_ratio > 5.0:
        warnings.append(
            f"Significant class imbalance detected (ratio = {imbalance_ratio:.1f}:1). "
            "Macro-F1, recall, and FPR should be prioritized over accuracy."
        )

    if is_synthetic_demo:
        warnings.append(
            "SYNTHETIC DEMONSTRATION DATA: Generated solely for testing the API and UI. "
            "Do NOT report its metrics as real CIC-IDS2017 research performance."
        )

    fingerprint = compute_dataframe_fingerprint(df[valid_features + ["canonical_label"]])

    summary = DatasetSummary(
        source_files=[p.name for p in csv_paths],
        is_synthetic_demo=is_synthetic_demo,
        total_rows_raw=total_rows_raw,
        total_rows_after_cleaning=total_rows_after,
        dropped_rows_count=dropped_count,
        dropped_rows_ratio=round(dropped_ratio, 6),
        duplicate_rows_count=duplicate_rows_count,
        total_columns_raw=total_columns_raw,
        duplicate_columns_removed=sorted(set(duplicate_cols_removed)),
        feature_columns=valid_features,
        excluded_columns=sorted(set(excluded_cols)),
        target_column=target_col,
        timestamp_column=timestamp_col,
        missing_values_per_column=missing_per_col,
        infinite_values_per_column=inf_per_col,
        non_numeric_coerced_columns=non_numeric_coerced,
        raw_label_distribution=raw_label_distribution,
        canonical_class_distribution=canonical_dist,
        binary_class_distribution=binary_dist,
        imbalance_ratio=round(imbalance_ratio, 2),
        dataset_fingerprint=fingerprint,
        warnings=warnings,
        preprocessing_log=preprocessing_log,
    )
    logger.info(
        "Dataset validated",
        extra={
            "extra_data": {
                "rows": total_rows_after,
                "features": len(valid_features),
                "is_synthetic_demo": is_synthetic_demo,
                "fingerprint": fingerprint,
            }
        },
    )
    return df, summary


def save_dataset_summary(summary: DatasetSummary, output_path: Path) -> Path:
    """Persist DatasetSummary to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
    return output_path
