"""Read live-source status and queue bounded background refreshes."""
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter(prefix="/api/v1/live-data", tags=["Continuous source monitoring"])


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class IssuerStatus(StrictModel):
    cik: str
    company_name: str | None
    state: Literal["success", "partial", "failed", "disabled"]
    fetched_at: str | None
    cached: bool
    filings_seen: int = Field(ge=0)
    filings_imported: int = Field(ge=0)
    filings_unchanged: int = Field(ge=0)
    errors: list[str]
    warnings: list[str]


class SourceStatus(StrictModel):
    state: Literal["disabled", "waiting", "running", "success", "partial", "failed"]
    interval_seconds: int = Field(ge=1)
    last_attempt_at: str | None
    last_success_at: str | None
    next_check_at: str | None
    counters: dict[str, int]
    errors: list[str]
    warnings: list[str]
    issuers: list[IssuerStatus]


class MonitorStatus(StrictModel):
    enabled: bool
    leader_active: bool
    started_at: str | None
    updated_at: str | None
    running: bool
    pending_sources: list[Literal["rss", "sec"]]
    rss: SourceStatus
    sec: SourceStatus
    warnings: list[str]


class QueuedRefresh(StrictModel):
    status: Literal["queued"]
    sources: list[Literal["rss", "sec"]]
    queued_at: str


def _monitor(request):
    monitor = getattr(request.app.state, "live_data_monitor", None)
    if monitor is None:
        raise HTTPException(503, detail="Live monitor has not started")
    return monitor


@router.get("/status", response_model=MonitorStatus)
def get_status(request: Request):
    return _monitor(request).status()


@router.post("/refresh", response_model=QueuedRefresh, status_code=202)
async def refresh(request: Request, source: Literal["rss", "sec", "all"] = "all"):
    async for chunk in request.stream():
        if chunk:
            raise HTTPException(422, detail="Live refresh accepts no request body")
    return _monitor(request).request_refresh(source)
