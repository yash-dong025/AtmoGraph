"""Independent boundary tests for provenance, response integrity and retry states."""
from __future__ import annotations

from copy import deepcopy
import hashlib

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from neo4j.exceptions import ServiceUnavailable

from app.main import app
from app.services import news_service


def upstream(*, origin="manual", article_id="canonical-article"):
    title, description = "Apple supplier fire", "Synthetic consistency test only"
    return {
        "article": {"article_id": article_id, "title": title, "description": description,
            "source": "Canonical server fixture", "source_type": origin,
            "url": "https://example.org/canonical", "published_at": None, "author": None,
            "ingested_at": "2026-12-04T00:00:00Z",
            "content_hash": hashlib.sha256(f"{title.casefold()}\n{description.casefold()}".encode()).hexdigest()},
        "annotation": {"article_id": article_id, "title": title, "source_type": origin,
            "model_name": "synthetic-test", "extracted_at": "2026-12-04T00:00:01Z", "entity_count": 1,
            "entities": [{"article_id": article_id, "text": "Apple", "normalized_name": "Apple",
                "entity_type": "COMPANY", "source_field": "title", "start_char": 0, "end_char": 5,
                "extraction_method": "rule", "raw_label": "SYNTHETIC"}]},
    }


@pytest.fixture
def boundary(monkeypatch):
    calls, writes = [], []
    response = upstream()

    def transport(method, path, **kwargs):
        calls.append((method, path, kwargs))
        return deepcopy(response)

    monkeypatch.setattr(news_service, "nlp_request", transport)
    monkeypatch.setattr(news_service.graph_repository, "list_entities", lambda *args: [{"entity": {"id": "sampoq:ticker:AAPL", "name": "Apple"}}])
    def save(*args):
        writes.append(args)
        return {"analysis_revision": "synthetic-revision"}
    monkeypatch.setattr(news_service.news_repository, "store_analysis", save)
    return response, calls, writes


def test_manual_request_returns_canonical_identity_and_committed_status(boundary):
    response, calls, writes = boundary
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Apple supplier fire", "description": "Synthetic consistency test only"})
    assert result.status_code == 200, result.text
    payload = result.json()
    assert payload["article"]["article_id"] == response["article"]["article_id"]
    assert payload["article_id"] == response["article"]["article_id"]
    assert payload["nlp_status"] == "stored" and payload["graph_status"] == "committed"
    assert payload["analysis_revision"]
    assert calls[0][:2] == ("POST", "/api/nlp/analyze")
    assert len(writes) == 1


def test_raw_rss_source_is_rejected_without_upstream_or_graph_calls(boundary):
    _, calls, writes = boundary
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Injected RSS", "source_type": "rss"})
    assert result.status_code == 422
    assert calls == writes == []


def test_manual_submission_cannot_receive_rss_provenance_from_upstream(boundary):
    response, _, writes = boundary
    response["article"]["source_type"] = response["annotation"]["source_type"] = "rss"
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Apple supplier fire", "description": "Synthetic consistency test only"})
    assert result.status_code == 502
    assert writes == []


def test_raw_analysis_cannot_store_valid_upstream_article_for_different_input(boundary):
    _, _, writes = boundary
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Entirely different company earthquake", "description": "Different submitted body"})
    assert result.status_code == 502, result.text
    assert writes == []


def test_raw_analysis_accepts_same_normalized_html_case_and_whitespace_content(boundary):
    response, _, writes = boundary
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={
            "title": "  <b>APPLE</b>   supplier fire  ",
            "description": "Synthetic   consistency test only",
        })
    assert result.status_code == 200, result.text
    assert result.json()["article"]["article_id"] == response["article"]["article_id"]
    assert len(writes) == 1


def test_stored_analysis_dispatches_id_only_and_preserves_server_rss(boundary):
    response, calls, writes = boundary
    response["article"]["source_type"] = response["annotation"]["source_type"] = "rss"
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze/canonical-article")
        override = client.post("/api/v1/news/analyze/canonical-article", json={"title": "Client changed title", "source_type": "rss"})
    assert result.status_code == 200, result.text
    assert result.json()["article"]["source"] == "Canonical server fixture"
    assert result.json()["article"]["source_type"] == "rss"
    assert calls[0][:2] == ("POST", "/api/nlp/analyze/canonical-article")
    assert not calls[0][2].get("json")
    assert override.status_code == 422
    assert len(calls) == len(writes) == 1


def test_stored_route_rejects_upstream_record_for_different_requested_id(boundary):
    _, _, writes = boundary
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze/different-requested-id")
    assert result.status_code == 502
    assert writes == []


@pytest.mark.parametrize("bad", [None, [], "not-an-object", {"article": [], "annotation": {"entities": []}},
    {"article": {}, "annotation": []}])
def test_bad_upstream_shapes_return_502_not_unhandled_exception(monkeypatch, boundary, bad):
    _, _, writes = boundary
    monkeypatch.setattr(news_service, "nlp_request", lambda *args, **kwargs: bad)
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Test"})
    assert result.status_code == 502, result.text
    assert writes == []


@pytest.mark.parametrize("mutation", ["annotation_id", "entity_id", "annotation_title", "annotation_origin",
    "count", "count_string", "offset", "surface_text", "content_hash", "missing_timestamp"])
def test_upstream_association_or_integrity_mismatch_never_reaches_graph(boundary, mutation):
    response, _, writes = boundary
    annotation = response["annotation"]
    if mutation == "annotation_id": annotation["article_id"] = "wrong"
    elif mutation == "entity_id": annotation["entities"][0]["article_id"] = "wrong"
    elif mutation == "annotation_title": annotation["title"] = "Wrong title"
    elif mutation == "annotation_origin": annotation["source_type"] = "mock"
    elif mutation == "count": annotation["entity_count"] = 2
    elif mutation == "count_string": annotation["entity_count"] = "1"
    elif mutation == "offset": annotation["entities"][0]["end_char"] = 999
    elif mutation == "surface_text": annotation["entities"][0]["text"] = "NotApple"
    elif mutation == "content_hash": response["article"]["content_hash"] = "0" * 64
    else: annotation.pop("extracted_at")
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Apple supplier fire", "description": "Synthetic consistency test only"})
    assert result.status_code == 502, result.text
    assert writes == []


@pytest.mark.parametrize("field", ["text", "normalized_name"])
def test_whitespace_only_upstream_entity_text_is_rejected(boundary, field):
    response, _, writes = boundary
    response["annotation"]["entities"][0][field] = "   "
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Apple supplier fire", "description": "Synthetic consistency test only"})
    assert result.status_code == 502, result.text
    assert writes == []


@pytest.mark.parametrize("field", ["ingested_at", "published_at", "extracted_at"])
@pytest.mark.parametrize("value", [1700000000, True, "1700000000"])
def test_upstream_timestamps_require_explicit_iso_datetime_not_epoch(boundary, field, value):
    response, _, writes = boundary
    section = "annotation" if field == "extracted_at" else "article"
    response[section][field] = value
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Apple supplier fire", "description": "Synthetic consistency test only"})
    assert result.status_code == 502, result.text
    assert writes == []


@pytest.mark.parametrize("unsafe_id", ["one/two", "..", ".", "one\\two", "has space", "%2F"])
def test_upstream_unsafe_article_id_never_reaches_graph(boundary, unsafe_id):
    response, _, writes = boundary
    response["article"]["article_id"] = response["annotation"]["article_id"] = unsafe_id
    response["annotation"]["entities"][0]["article_id"] = unsafe_id
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Apple supplier fire", "description": "Synthetic consistency test only"})
    assert result.status_code == 502
    assert writes == []


@pytest.mark.parametrize("unsafe_id", ["one/two", "..", ".", "one\\two", "has space", "%2F"])
def test_unsafe_stored_identifier_is_rejected_before_upstream_call(boundary, unsafe_id):
    _, calls, writes = boundary
    with pytest.raises(HTTPException) as result:
        news_service.analyze_stored_news(unsafe_id)
    assert result.value.status_code == 422
    assert calls == writes == []


def test_graph_failure_reports_persisted_nlp_and_retry_endpoint(monkeypatch, boundary):
    def unavailable(*args):
        raise ServiceUnavailable("Synthetic database failure")
    monkeypatch.setattr(news_service.news_repository, "store_analysis", unavailable)
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Apple supplier fire", "description": "Synthetic consistency test only"})
    assert result.status_code == 503
    detail = result.json()["detail"]
    assert detail["article_id"] == "canonical-article"
    assert detail["nlp_status"] == "stored" and detail["graph_status"] == "not_committed"
    assert detail["retry_endpoint"] == "/api/v1/news/analyze/canonical-article"


def test_graph_matching_outage_also_preserves_known_nlp_retry_status(monkeypatch, boundary):
    _, _, writes = boundary
    def unavailable(*args):
        raise ServiceUnavailable("Synthetic graph read failure")
    monkeypatch.setattr(news_service.graph_repository, "list_entities", unavailable)
    with TestClient(app) as client:
        result = client.post("/api/v1/news/analyze", json={"title": "Apple supplier fire", "description": "Synthetic consistency test only"})
    assert result.status_code == 503
    detail = result.json()["detail"]
    assert detail["article_id"] == "canonical-article"
    assert detail["nlp_status"] == "stored" and detail["graph_status"] == "not_committed"
    assert writes == []


@pytest.mark.parametrize("status", [404, 409, 422])
def test_upstream_client_error_status_is_preserved(monkeypatch, status):
    def upstream_error(self, method, url, **kwargs):
        return httpx.Response(status, json={"detail": "Synthetic upstream conflict"}, request=httpx.Request(method, f"http://testserver{url}"))
    monkeypatch.setattr(httpx.Client, "request", upstream_error)
    with pytest.raises(HTTPException) as result:
        news_service.nlp_request("POST", "/api/nlp/analyze/canonical-article")
    assert result.value.status_code == status


def test_timeout_does_not_claim_article_was_not_stored(monkeypatch):
    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("Synthetic response lost after possible write")
    monkeypatch.setattr(httpx.Client, "request", timeout)
    with pytest.raises(HTTPException) as result:
        news_service.nlp_request("POST", "/api/nlp/analyze", json={"title": "Synthetic test"})
    assert result.value.status_code == 503
    assert isinstance(result.value.detail, dict)
    assert result.value.detail["nlp_status"] == "unknown"
    assert result.value.detail["graph_status"] == "not_committed"
