"""Model metadata and report figure endpoints."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from app.api.dependencies import get_model_registry
from app.core.config import Settings, get_settings
from app.ml.model_registry import ModelRegistry
from app.schemas.api import ModelsSummaryResponse

router = APIRouter(prefix="/api/v1", tags=["Models"])

SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9_.-]+\.png$")


@router.get("/models", response_model=ModelsSummaryResponse)
def get_models(
    registry: ModelRegistry = Depends(get_model_registry),
    settings: Settings = Depends(get_settings),
) -> ModelsSummaryResponse:
    """Return loaded model metadata, evaluation metrics, feature schema, and dataset summary."""
    all_meta = registry.get_all_metadata()
    modes = registry.available_modes()
    default_mode = settings.default_prediction_mode
    if default_mode not in modes and modes:
        default_mode = modes[0]

    is_demo = any(bool(m.get("is_synthetic_demo", False)) for m in all_meta.values())

    dataset_summary = None
    summary_path = settings.reports_path / "dataset_summary.json"
    if summary_path.exists():
        try:
            dataset_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            dataset_summary = None

    return ModelsSummaryResponse(
        default_mode=default_mode,
        available_modes=modes,
        is_synthetic_demo=is_demo,
        models=all_meta,
        dataset_summary=dataset_summary,
    )


@router.get("/reports/figures/{filename}")
def get_report_figure(
    filename: str,
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    """Serve generated PNG evaluation/EDA figures with strict path traversal protection."""
    if not SAFE_FILENAME_RE.match(filename):
        raise HTTPException(status_code=400, detail="Invalid figure filename.")

    figures_dir = (settings.reports_path / "figures").resolve()
    target = (figures_dir / filename).resolve()
    if target.parent != figures_dir or not target.exists():
        raise HTTPException(status_code=404, detail="Requested figure was not found.")

    return FileResponse(path=Path(target), media_type="image/png")
