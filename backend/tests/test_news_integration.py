"""Boundary tests with an explicit mocked NLP transport and mocked persistence."""
import pytest
import hashlib
from fastapi.testclient import TestClient
from app.main import app
from app.services import news_service
from scripts.match_nlp_entities import match_entity


def annotation(name="Apple"):
    title = f"{name} supplier fire"
    description = "Synthetic test only"
    article_id = "fixture-article"
    source_type = "mock"
    return {
        "article": {"article_id": article_id, "title": title, "description": description,
            "source": "Synthetic fixture", "source_type": source_type, "url": "",
            "published_at": None, "author": None, "ingested_at": "2026-12-04T00:00:00Z",
            "content_hash": hashlib.sha256(f"{title.casefold()}\n{description.casefold()}".encode()).hexdigest()},
        "annotation": {"article_id": article_id, "title": title, "source_type": source_type,
            "entities": [{"article_id": article_id, "text": name, "normalized_name": name,
                "entity_type": "COMPANY", "source_field": "title", "start_char": 0,
                "end_char": len(name), "extraction_method": "rule", "raw_label": "SYNTHETIC"}],
            "model_name": "synthetic-test", "entity_count": 1, "extracted_at": "2026-12-04T00:00:01Z"},
    }


def test_exact_alias_mapping_does_not_invent_ids():
    nodes = [{"id": "sampoq:ticker:AAPL", "name": "Apple", "aliases": ["Apple Inc."]}]
    assert match_entity({"normalized_name": "Apple Inc."}, nodes)["matched_entity_id"] == "sampoq:ticker:AAPL"
    assert match_entity({"normalized_name": "Applee"}, nodes)["matched_entity_id"] is None


def test_news_analysis_calls_existing_nlp_and_saves_without_risk(monkeypatch):
    calls, writes = [], []

    def nlp(method, path, **kwargs):
        calls.append((method, path, kwargs))
        return annotation()

    monkeypatch.setattr(news_service, "nlp_request", nlp)
    monkeypatch.setattr(news_service.graph_repository, "list_entities", lambda *args: [{"entity": {"id": "sampoq:ticker:AAPL", "name": "Apple"}}])
    monkeypatch.setattr(news_service.news_repository, "store_analysis", lambda *args: writes.append(args) or {"analysis_revision": "fixture-revision"})
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze", json={"title": "Apple supplier fire", "description": "Synthetic test only", "source_type": "mock"})
    assert response.status_code == 200
    result = response.json()
    assert calls[0][:2] == ("POST", "/api/nlp/analyze")
    assert result["matched_entity_ids"] == ["sampoq:ticker:AAPL"]
    assert result["signals"][0]["verification_status"] == "unverified"
    assert result["signals"][0]["kind"] == "FIRE"
    assert "risk_score" not in result["signals"][0]
    assert "predicted_delay_days" not in result["signals"][0]
    assert len(writes) == 1


@pytest.mark.parametrize("bad", [{}, {"article": {}, "annotation": {}}, {"article": {"article_id": "a", "title": "t"}, "annotation": {"entities": ["bad"]}}])
def test_malformed_nlp_data_is_not_stored(monkeypatch, bad):
    monkeypatch.setattr(news_service, "nlp_request", lambda *args, **kwargs: bad)
    monkeypatch.setattr(news_service.news_repository, "store_analysis", lambda *args: pytest.fail("Malformed NLP data must not be stored"))
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze", json={"title": "Test"})
    assert response.status_code == 502


def test_unmatched_company_does_not_receive_graph_identity(monkeypatch):
    monkeypatch.setattr(news_service, "nlp_request", lambda *args, **kwargs: annotation("Unknown Firm"))
    monkeypatch.setattr(news_service.graph_repository, "list_entities", lambda *args: [])
    monkeypatch.setattr(news_service.news_repository, "store_analysis", lambda *args: {"analysis_revision": "fixture-revision"})
    result = news_service.analyze_news({"title": "Unknown Firm supplier fire", "description": "Synthetic test only", "source_type": "mock"})
    assert result["matched_entity_ids"] == []
    assert result["matches"][0]["status"] == "unmatched"
    assert result["signals"][0]["entity_ids"] == []


def test_no_keyword_does_not_create_disruption():
    result = news_service.detect_signals({"article_id": "a", "title": "Apple launches a product"}, ["sampoq:ticker:AAPL"])
    assert result == []


def test_nlp_unavailable_returns_503(monkeypatch):
    import httpx

    def fail(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx.Client, "request", fail)
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as error:
        news_service.nlp_request("POST", "/api/nlp/analyze", json={"title": "Test"})
    assert error.value.status_code == 503


def test_database_failure_is_clear_api_error(monkeypatch):
    from neo4j.exceptions import ServiceUnavailable

    def fail(*args, **kwargs):
        raise ServiceUnavailable("offline")

    monkeypatch.setattr(news_service.news_repository, "list_signals", fail)
    with TestClient(app) as client:
        response = client.get("/api/v1/news/signals")
    assert response.status_code == 503
    assert "Graph database unavailable" in response.json()["detail"]
