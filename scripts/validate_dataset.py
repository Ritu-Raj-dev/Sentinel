"""Validate CIC-IDS2017 (or synthetic demo) dataset CSVs and save a validation report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.ml.data_loader import (
    discover_dataset_files,
    load_and_validate_dataset,
    save_dataset_summary,
)


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)

    csv_paths, is_demo = discover_dataset_files(settings.data_path)
    _, summary = load_and_validate_dataset(csv_paths, is_synthetic_demo=is_demo)
    report_path = save_dataset_summary(summary, settings.reports_path / "dataset_summary.json")
    print(json.dumps(summary.to_dict(), indent=2))
    print(f"\nSaved dataset summary to: {report_path}")


if __name__ == "__main__":
    main()
