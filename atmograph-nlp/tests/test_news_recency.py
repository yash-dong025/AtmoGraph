"""RSS recency contracts using actual temporary storage, without publisher HTTP."""
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.ingestion.ingestion_service import IngestionService, get_ingestion_service
from app.main import app
from app.schemas.article import Article
from app.storage.json_storage import JsonArticleStorage


@pytest.fixture
def recency(tmp_path):
    storage = JsonArticleStorage(tmp_path / "articles.json")
    settings = Settings(environment="testing", rss_feeds="", articles_store_path=storage.path)
    service = IngestionService(storage=storage, settings=settings)
    entries = [
        ("rss-old", "rss", "2026-12-01T12:00:00Z", "2026-12-07T12:00:00Z"),
        ("manual-new", "manual", "2026-12-09T12:00:00Z", "2026-12-07T12:00:00Z"),
        ("rss-undated", "rss", None, "2026-12-10T12:00:00Z"),
        ("rss-z", "rss", "2026-12-07T14:00:00+02:00", "2026-12-07T12:00:00Z"),
        ("rss-a", "rss", "2026-12-07T12:00:00Z", "2026-12-07T12:00:00Z"),
        ("mock-new", "mock", "2026-12-10T12:00:00Z", "2026-12-07T12:00:00Z"),
    ]
    articles = [Article(article_id=identifier, title=f"Synthetic ordering fixture {identifier}",
        source="Synthetic test publisher", source_type=origin,
        url=f"https://example.org/{identifier}", published_at=published,
        ingested_at=ingested) for identifier, origin, published, ingested in entries]
    storage.add_articles(articles)
    app.dependency_overrides[get_ingestion_service] = lambda: service
    try:
        yield service, storage
    finally:
        app.dependency_overrides.pop(get_ingestion_service, None)


def test_rss_filter_and_publication_order_precede_pagination(recency):
    service, _ = recency
    page, total = service.list_articles(limit=2, offset=0, source_type="rss", order="published_desc")
    assert total == 4
    assert [article.article_id for article in page] == ["rss-a", "rss-z"]
    next_page, total = service.list_articles(limit=2, offset=2, source_type="rss", order="published_desc")
    assert total == 4
    assert [article.article_id for article in next_page] == ["rss-old", "rss-undated"]


def test_recency_read_preserves_storage_order_dates_and_provenance(recency):
    service, storage = recency
    before = storage.path.read_bytes()
    ordered, _ = service.list_articles(limit=20, offset=0, source_type="rss", order="published_desc")
    assert ordered[0].published_at == datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
    assert ordered[-1].published_at is None
    assert all(article.source_type == "rss" for article in ordered)
    assert storage.path.read_bytes() == before
    legacy, total = service.list_articles(limit=2, offset=0)
    assert total == 6
    assert [article.article_id for article in legacy] == ["rss-old", "manual-new"]


def test_http_recency_order_and_filtered_total(recency):
    with TestClient(app) as client:
        response = client.get("/api/news", params={"source_type": "rss", "order": "published_desc", "limit": 1, "offset": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 4
    assert body["items"][0]["article_id"] == "rss-z"


@pytest.mark.parametrize("query", [{"order": "random"}, {"source_type": "fake"}])
def test_invalid_news_query_is_rejected(recency, query):
    with TestClient(app) as client:
        assert client.get("/api/news", params=query).status_code == 422
