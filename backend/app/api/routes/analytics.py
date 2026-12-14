"""Threat analytics overview, trends, and category distribution endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.dependencies import get_analytics_service
from app.database.session import get_db
from app.schemas.api import (
    AnalyticsDistributionResponse,
    AnalyticsOverviewResponse,
    AnalyticsTrendsResponse,
)
from app.services.analytics_service import AnalyticsService

router = APIRouter(prefix="/api/v1/analytics", tags=["Analytics"])


@router.get("/overview", response_model=AnalyticsOverviewResponse)
def get_analytics_overview(
    mode: Literal["binary", "multiclass"] | None = Query(None),
    db: Session = Depends(get_db),
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnalyticsOverviewResponse:
    """Return total analyzed flows, benign/malicious counts, detection rate, and recent alerts."""
    return AnalyticsOverviewResponse(**service.get_overview(db, mode=mode))


@router.get("/trends", response_model=AnalyticsTrendsResponse)
def get_analytics_trends(
    db: Session = Depends(get_db),
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnalyticsTrendsResponse:
    """Return time-series flow trends when timestamps exist, or clear unavailability notice."""
    return AnalyticsTrendsResponse(**service.get_trends(db))


@router.get("/distribution", response_model=AnalyticsDistributionResponse)
def get_analytics_distribution(
    category: str | None = Query(None, max_length=64),
    start_date: datetime | None = Query(None),
    end_date: datetime | None = Query(None),
    db: Session = Depends(get_db),
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnalyticsDistributionResponse:
    """Return attack category distribution and average confidence breakdown."""
    return AnalyticsDistributionResponse(
        **service.get_distribution(db, category=category, start_date=start_date, end_date=end_date)
    )
