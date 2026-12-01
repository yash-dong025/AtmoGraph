from fastapi import APIRouter, Query
from app.models.news_models import AnalyzeNewsRequest
from app.repositories import news_repository
from app.services.news_service import analyze_news, nlp_request

router = APIRouter(prefix="/api/v1/news", tags=["News integration"])


@router.get("")
def list_news(limit: int = Query(20, ge=1, le=200)):
    return nlp_request("GET", "/api/news", params={"limit": limit})


@router.post("/ingest")
def ingest_rss():
    return nlp_request("POST", "/api/news/ingest/rss")


@router.post("/analyze")
def post_analysis(payload: AnalyzeNewsRequest):
    return analyze_news(payload.model_dump(mode="json"))


@router.get("/signals")
def get_signals(limit: int = Query(50, ge=1, le=200)):
    return news_repository.list_signals(limit)


@router.get("/health")
def nlp_health():
    return nlp_request("GET", "/api/nlp/health")
