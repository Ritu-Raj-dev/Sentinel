"""Single, batch, and historical prediction endpoints."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_analytics_service,
    get_explanation_service,
    get_prediction_service,
)
from app.core.config import Settings, get_settings
from app.database.models import BatchAnalysisJob
from app.database.session import get_db, get_session_factory
from app.ml.model_registry import ModelNotAvailableError
from app.ml.predict import FeatureValidationError
from app.schemas.api import (
    BatchPredictionResponse,
    ExplanationPayload,
    PaginatedPredictionsResponse,
    PredictionDetailResponse,
    SinglePredictionRequest,
    SinglePredictionResponse,
)
from app.services.analytics_service import AnalyticsService
from app.services.explanation_service import ExplanationService
from app.services.prediction_service import PredictionService

router = APIRouter(prefix="/api/v1", tags=["Predictions"])


def _parse_uploaded_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Safely parse uploaded CSV bytes with encoding fallback."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            text_stream = io.StringIO(raw_bytes.decode(encoding))
            return pd.read_csv(text_stream, low_memory=False)
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            raise FeatureValidationError(f"Malformed CSV content: {exc}") from exc
    raise FeatureValidationError("Uploaded file could not be decoded as valid CSV text.")


def _background_batch_runner(
    df_raw: pd.DataFrame,
    filename: str,
    mode: str,
    job_id: str,
    service: PredictionService,
) -> None:
    """Execute large batch inference in a background worker with an isolated DB session."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        service.execute_batch_prediction(
            db=db,
            df_raw=df_raw,
            filename=filename,
            mode=mode,
            job_id=job_id,
        )
    except Exception:
        # Errors are recorded onto BatchAnalysisJob by execute_batch_prediction
        pass
    finally:
        db.close()


@router.post("/predict", response_model=SinglePredictionResponse)
def predict_single_flow(
    payload: SinglePredictionRequest,
    db: Session = Depends(get_db),
    service: PredictionService = Depends(get_prediction_service),
) -> SinglePredictionResponse:
    """Predict whether a single network flow record is benign or an attack."""
    try:
        result = service.run_single_prediction(
            db=db,
            features=payload.features,
            mode=payload.mode,
            include_explanation=payload.include_explanation,
            flow_timestamp=payload.flow_timestamp,
        )
        return SinglePredictionResponse(**result)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except FeatureValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch_flows(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    mode: Literal["binary", "multiclass"] = Form("binary"),
    db: Session = Depends(get_db),
    service: PredictionService = Depends(get_prediction_service),
    settings: Settings = Depends(get_settings),
) -> BatchPredictionResponse:
    """Upload a CSV of network flows for safe vectorized batch intrusion detection."""
    filename = Path((file.filename or "upload.csv").strip()).name or "upload.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400, detail="Only .csv files are accepted for batch analysis."
        )

    if not service.registry.is_available(mode):
        raise HTTPException(
            status_code=503,
            detail=f"No trained model is currently loaded for mode '{mode}'.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"CSV file exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    try:
        df_raw = await run_in_threadpool(_parse_uploaded_csv, raw_bytes)
    except FeatureValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if len(df_raw) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains 0 data rows.")
    if len(df_raw) > settings.max_batch_rows:
        raise HTTPException(
            status_code=400,
            detail=(
                f"CSV row count ({len(df_raw)}) exceeds maximum allowed "
                f"limit ({settings.max_batch_rows})."
            ),
        )

    # For large CSV uploads (> 3000 rows), process asynchronously so the API stays responsive
    if len(df_raw) > 3000:
        job = BatchAnalysisJob(
            filename=filename,
            prediction_mode=mode,
            status="pending",
            total_records=len(df_raw),
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        background_tasks.add_task(
            _background_batch_runner,
            df_raw,
            filename,
            mode,
            job.id,
            service,
        )
        return BatchPredictionResponse(
            job_id=job.id,
            status="processing",
            filename=filename,
            prediction_mode=mode,
            total_records=len(df_raw),
            benign_count=0,
            malicious_count=0,
            attack_distribution={},
            download_url=f"/api/v1/predict/batch/{job.id}/download",
            preview_records=[],
        )

    try:
        result = await run_in_threadpool(
            service.execute_batch_prediction,
            db,
            df_raw,
            filename,
            mode,
        )
        return BatchPredictionResponse(**result)
    except FeatureValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/predict/batch/{job_id}", response_model=BatchPredictionResponse)
def get_batch_job_status(
    job_id: str,
    db: Session = Depends(get_db),
    service: PredictionService = Depends(get_prediction_service),
) -> BatchPredictionResponse:
    """Check status and summary of a batch prediction job."""
    job_data = service.get_batch_job(db, job_id)
    if job_data is None:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    return BatchPredictionResponse(**job_data)


@router.get("/predict/batch/{job_id}/download")
def download_batch_results(
    job_id: str,
    db: Session = Depends(get_db),
    service: PredictionService = Depends(get_prediction_service),
) -> Response:
    """Download batch prediction results as a CSV file."""
    exported = service.export_batch_csv(db, job_id)
    if exported is None:
        raise HTTPException(status_code=404, detail="Batch job results not found.")
    csv_text, out_name = exported
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )


@router.get("/predictions", response_model=PaginatedPredictionsResponse)
def list_predictions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    search: str | None = Query(None, max_length=120),
    label: str | None = Query(None, max_length=64),
    risk_level: str | None = Query(None, max_length=24),
    is_attack: bool | None = Query(None),
    mode: Literal["binary", "multiclass"] | None = Query(None),
    start_date: datetime | None = Query(None),
    end_date: datetime | None = Query(None),
    db: Session = Depends(get_db),
    analytics: AnalyticsService = Depends(get_analytics_service),
) -> PaginatedPredictionsResponse:
    """Return paginated and filterable prediction history."""
    result = analytics.get_paginated_predictions(
        db=db,
        page=page,
        page_size=page_size,
        search=search,
        label=label,
        risk_level=risk_level,
        is_attack=is_attack,
        mode=mode,
        start_date=start_date,
        end_date=end_date,
    )
    return PaginatedPredictionsResponse(**result)


@router.get("/predictions/{prediction_id}", response_model=PredictionDetailResponse)
def get_prediction_detail(
    prediction_id: str,
    db: Session = Depends(get_db),
    analytics: AnalyticsService = Depends(get_analytics_service),
) -> PredictionDetailResponse:
    """Get full details and stored explanation (if available) for a prediction ID."""
    detail = analytics.get_prediction_detail(db, prediction_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    return PredictionDetailResponse(**detail)


@router.post("/predictions/{prediction_id}/explain", response_model=ExplanationPayload)
def explain_prediction_record(
    prediction_id: str,
    db: Session = Depends(get_db),
    explainer: ExplanationService = Depends(get_explanation_service),
) -> ExplanationPayload:
    """Compute (or return cached) SHAP feature attributions for an existing prediction record."""
    try:
        explanation = explainer.explain_existing_prediction(db, prediction_id)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if explanation is None:
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    return ExplanationPayload(**explanation)
