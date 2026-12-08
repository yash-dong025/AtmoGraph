from typing import Literal

from fastapi import APIRouter, Query, Request, HTTPException, Path
from app.models.news_models import AnalyzeNewsRequest, RecentNewsAnalysis
from app.repositories import news_repository
from app.services.news_live_service import analyze_recent_news
from app.services.news_service import analyze_news, analyze_stored_news, nlp_request

router = APIRouter(prefix="/api/v1/news", tags=["News integration"])


@router.get("")
def list_news(
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
    source_type: Literal["rss", "manual", "mock", "all"] = "rss",
    order: Literal["ingested", "published_desc"] = "published_desc",
):
    params = {"limit": limit, "offset": offset, "order": order}
    if source_type != "all":
        params["source_type"] = source_type
    return nlp_request("GET", "/api/news", params=params)


@router.post("/ingest")
def ingest_rss():
    return nlp_request("POST", "/api/news/ingest/rss")


@router.post("/analyze-recent", response_model=RecentNewsAnalysis)
async def post_recent_analysis(request: Request, limit: int = Query(10, ge=1, le=10)):
    if await request.body():
        raise HTTPException(422, detail="Recent analysis accepts only canonical stored RSS articles; no request body is allowed")
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(analyze_recent_news, limit)


@router.post("/analyze")
def post_analysis(payload: AnalyzeNewsRequest):
    return analyze_news(payload.model_dump(mode="json"))


@router.post("/analyze/{article_id}")
async def post_stored_analysis(request: Request, article_id: str = Path(min_length=1, max_length=128)):
    if await request.body():
        raise HTTPException(422, detail="Stored article analysis accepts no content or provenance overrides")
    # The existing service and driver are synchronous. Run this database/NLP
    # operation in the worker pool rather than blocking the event loop.
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(analyze_stored_news, article_id)


@router.get("/signals")
def get_signals(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    source_type: Literal["rss", "manual", "mock", "all"] = "rss",
):
    return news_repository.list_signals(limit, source_type=None if source_type == "all" else source_type, offset=offset)


@router.get("/health")
def nlp_health():
    return nlp_request("GET", "/api/nlp/health")
