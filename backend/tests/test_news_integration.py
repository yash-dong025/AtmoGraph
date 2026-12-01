"""Boundary tests with an explicit mocked NLP transport and mocked persistence."""
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.services import news_service
from scripts.match_nlp_entities import match_entity


def annotation(name="Apple"):
    return {
        "article": {"article_id": "fixture-article", "title": "Apple supplier fire", "description": "Synthetic test only"},
        "annotation": {"entities": [{"normalized_name": name, "entity_type": "COMPANY"}], "model_name": "test"},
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
    monkeypatch.setattr(news_service.news_repository, "store_analysis", lambda *args: writes.append(args))
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze", json={"title": "Apple supplier fire", "source_type": "mock"})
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
    monkeypatch.setattr(news_service.news_repository, "store_analysis", lambda *args: None)
    result = news_service.analyze_news({"title": "Test"})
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

    def fail(*args):
        raise ServiceUnavailable("offline")

    monkeypatch.setattr(news_service.news_repository, "list_signals", fail)
    with TestClient(app) as client:
        response = client.get("/api/v1/news/signals")
    assert response.status_code == 503
    assert "Graph database unavailable" in response.json()["detail"]
