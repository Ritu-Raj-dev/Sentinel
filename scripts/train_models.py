"""Train, compare, evaluate, explain, and persist SENTINEL intrusion detection models."""

from __future__ import annotations

import argparse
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
from app.ml.eda import run_eda
from app.ml.train import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SENTINEL ML models.")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible random seed")
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA plot generation before training",
    )
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level)

    csv_paths, is_demo = discover_dataset_files(settings.data_path)
    df, summary = load_and_validate_dataset(csv_paths, is_synthetic_demo=is_demo)
    save_dataset_summary(summary, settings.reports_path / "dataset_summary.json")

    if not args.skip_eda:
        run_eda(df=df, summary=summary, reports_dir=settings.reports_path, random_state=args.seed)

    results = run_training_pipeline(
        data_dir=settings.data_path,
        model_dir=settings.model_path,
        reports_dir=settings.reports_path,
        modes=("binary", "multiclass"),
        random_state=args.seed,
    )

    compact_summary = {
        "is_synthetic_demo": summary.is_synthetic_demo,
        "modes": {
            mode: {
                "selected_model": info["selected_model"],
                "model_version": info["model_version"],
                "test_evaluation": {
                    k: info["test_evaluation"][k]
                    for k in ("accuracy", "precision", "recall", "macro_f1", "roc_auc", "false_positive_rate", "false_negative_rate")
                },
                "explainability_method": info["global_explanation"]["method"],
            }
            for mode, info in results["modes"].items()
        },
    }
    print(json.dumps(compact_summary, indent=2))


if __name__ == "__main__":
    main()
