"""Safe model artifact loading and in-memory registry for FastAPI inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from app.core.logging import get_logger

logger = get_logger(__name__)


class ModelNotAvailableError(RuntimeError):
    """Raised when no trained model artifact is available for the requested mode."""


class ModelRegistry:
    """Manages loaded model bundles and metadata without reloading per request."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._bundles: dict[str, dict[str, Any]] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        self._load_errors: dict[str, str] = {}

    def load_all(self) -> None:
        """Load available binary and multiclass model artifacts from trusted model_dir."""
        self._bundles.clear()
        self._metadata.clear()
        self._load_errors.clear()

        if not self.model_dir.exists():
            logger.warning(
                "Model directory does not exist",
                extra={"extra_data": {"model_dir": str(self.model_dir)}},
            )
            return

        for mode in ("binary", "multiclass"):
            bundle_path = self.model_dir / f"sentinel_{mode}_model.joblib"
            meta_path = self.model_dir / f"sentinel_{mode}_metadata.json"

            if not bundle_path.exists():
                continue

            # Ensure artifact stays strictly inside configured model_dir
            if bundle_path.resolve().parent != self.model_dir.resolve():
                self._load_errors[mode] = "Refused to load model outside trusted model directory."
                continue

            try:
                bundle = joblib.load(bundle_path)
                required_keys = {
                    "pipeline",
                    "feature_columns",
                    "class_names",
                    "model_version",
                    "model_type",
                }
                if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
                    raise ValueError(f"Invalid model bundle structure in {bundle_path.name}")
                self._bundles[mode] = bundle

                if meta_path.exists():
                    self._metadata[mode] = json.loads(meta_path.read_text(encoding="utf-8"))
                else:
                    self._metadata[mode] = {
                        "model_version": bundle["model_version"],
                        "selected_model": bundle["model_type"],
                        "mode": mode,
                        "trained_at": bundle.get("trained_at"),
                        "is_synthetic_demo": bundle.get("is_synthetic_demo", False),
                        "class_names": bundle["class_names"],
                        "feature_schema": bundle.get("feature_schema", []),
                    }
                logger.info(
                    "Loaded model bundle",
                    extra={
                        "extra_data": {
                            "mode": mode,
                            "model_version": bundle["model_version"],
                            "is_synthetic_demo": bundle.get("is_synthetic_demo", False),
                        }
                    },
                )
            except Exception as exc:
                self._load_errors[mode] = str(exc)
                logger.error(
                    "Failed to load model bundle",
                    extra={"extra_data": {"mode": mode, "error": str(exc)}},
                )

    def is_available(self, mode: str | None = None) -> bool:
        """Return whether at least one model (or the requested mode) is loaded."""
        if mode is not None:
            return mode in self._bundles
        return len(self._bundles) > 0

    def available_modes(self) -> list[str]:
        """Return list of loaded prediction modes."""
        return list(self._bundles.keys())

    def get_bundle(self, mode: str) -> dict[str, Any]:
        """Return loaded model bundle for mode or raise ModelNotAvailableError."""
        if mode not in self._bundles:
            raise ModelNotAvailableError(
                f"No trained model is currently loaded for mode '{mode}'. "
                "Run the training pipeline or generate the demonstration model."
            )
        return self._bundles[mode]

    def get_metadata(self, mode: str) -> dict[str, Any]:
        """Return metadata dict for mode or raise ModelNotAvailableError."""
        if mode not in self._metadata:
            raise ModelNotAvailableError(f"No metadata available for mode '{mode}'.")
        return self._metadata[mode]

    def get_all_metadata(self) -> dict[str, dict[str, Any]]:
        """Return metadata for all loaded modes."""
        return dict(self._metadata)

    @property
    def load_errors(self) -> dict[str, str]:
        return dict(self._load_errors)
