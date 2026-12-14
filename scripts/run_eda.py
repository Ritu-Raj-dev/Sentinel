"""Run Exploratory Data Analysis (EDA) on the discovered dataset and save plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.ml.data_loader import discover_dataset_files, load_and_validate_dataset
from app.ml.eda import run_eda


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)

    csv_paths, is_demo = discover_dataset_files(settings.data_path)
    df, summary = load_and_validate_dataset(csv_paths, is_synthetic_demo=is_demo)
    report = run_eda(df=df, summary=summary, reports_dir=settings.reports_path)
    print(json.dumps({"dimensions": report["dimensions"], "figures": report["generated_figures"]}, indent=2))


if __name__ == "__main__":
    main()
