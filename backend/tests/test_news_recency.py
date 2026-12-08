"""Independent RSS filtering and bounded-analysis boundary tests (mocked upstream)."""
from copy import deepcopy
import hashlib
import threading
from types import SimpleNamespace
from uuid import uuid4

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.api.routes import news as news_routes
from app.services import news_service
from app.services import news_live_service


def rss_article(identifier, *, origin="rss", title=None):
    title = title or f"Synthetic RSS analysis fixture {identifier}"
    description = "Synthetic transport fixture, not a publisher article."
    return {"article_id": identifier, "title": title, "description": description,
        "source": "Synthetic test feed", "source_type": origin,
        "url": f"https://example.org/{identifier}", "author": None,
        "published_at": "2026-12-07T12:00:00Z", "ingested_at": "2026-12-07T12:01:00Z",
        "content_hash": hashlib.sha256(f"{title.casefold()}\n{description.casefold()}".encode()).hexdigest()}


@pytest.fixture
def batch(monkeypatch):
    prefix = "recency-" + uuid4().hex
    state = {"items": [rss_article(prefix + "-a"), rss_article(prefix + "-b")], "calls": [], "analyses": []}

    def transport(method, path, **kwargs):
        state["calls"].append((method, path, kwargs))
        assert (method, path) == ("GET", "/api/news")
        return {"items": deepcopy(state["items"]), "total": len(state["items"]), "limit": 10, "offset": 0}

    def analyze(identifier, **kwargs):
        state["analyses"].append(identifier)
        assert 0 < kwargs["timeout_seconds"] <= 8
        return {"signals": []}

    monkeypatch.setattr(news_service, "nlp_request", transport)
    monkeypatch.setattr(news_live_service, "nlp_request", transport)
    monkeypatch.setattr(news_routes, "nlp_request", transport)
    monkeypatch.setattr(news_live_service, "analyze_stored_news", analyze)
    monkeypatch.setattr(news_live_service, "_recent_analyzer", news_live_service.RecentRSSAnalyzer())
    return state


def test_default_news_reads_rss_newest_before_pagination(batch):
    with TestClient(app) as client:
        result = client.get("/api/v1/news", params={"limit": 2, "offset": 3})
    assert result.status_code == 200
    params = batch["calls"][0][2]["params"]
    assert params == {"limit": 2, "offset": 3, "source_type": "rss", "order": "published_desc"}


def test_explicit_all_origins_omits_nlp_source_filter(batch):
    with TestClient(app) as client:
        assert client.get("/api/v1/news", params={"source_type": "all"}).status_code == 200
    assert batch["calls"][0][2]["params"].get("source_type") is None


@pytest.mark.parametrize("query", [{"source_type": "unknown"}, {"order": "random"}, {"offset": -1}])
def test_invalid_news_filter_is_rejected_before_upstream(batch, query):
    with TestClient(app) as client:
        assert client.get("/api/v1/news", params=query).status_code == 422
    assert batch["calls"] == []


def test_signals_default_to_rss_and_keep_explicit_manual_access(monkeypatch):
    calls = []
    monkeypatch.setattr(news_routes.news_repository, "list_signals", lambda *args, **kwargs: calls.append((args, kwargs)) or [])
    with TestClient(app) as client:
        assert client.get("/api/v1/news/signals").status_code == 200
        assert client.get("/api/v1/news/signals", params={"source_type": "manual"}).status_code == 200
        assert client.get("/api/v1/news/signals", params={"source_type": "garbage"}).status_code == 422
    assert len(calls) == 2
    assert "rss" in (*calls[0][0], *calls[0][1].values())
    assert "manual" in (*calls[1][0], *calls[1][1].values())


def test_recent_rss_uses_canonical_ids_and_returns_no_invented_signals(batch):
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
    assert response.status_code == 200, response.text
    body = response.json()
    assert batch["analyses"] == [item["article_id"] for item in batch["items"]]
    assert body["status"] == "success"
    assert body["analysis"] == {"requested": 2, "analyzed": 2, "failed": 0, "deferred": 0, "signals_detected": 0}
    assert body["cached"] is False and body["finished_at"]
    assert body["errors"] == []
    assert batch["calls"][0][2]["params"]["source_type"] == "rss"
    assert batch["calls"][0][2]["params"]["order"] == "published_desc"


def test_same_successful_candidate_batch_reuses_cache_without_duplicate_analysis(batch):
    with TestClient(app) as client:
        first = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
        second = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
    assert first.status_code == second.status_code == 200
    assert second.json()["cached"] is True
    assert second.json()["finished_at"] == first.json()["finished_at"]
    assert len(batch["analyses"]) == 2


@pytest.mark.parametrize("mutation", ["origin", "hash", "identifier", "missing_fields"])
def test_all_candidates_validate_before_any_graph_analysis(batch, mutation):
    candidate = batch["items"][1]
    if mutation == "origin": candidate["source_type"] = "manual"
    elif mutation == "hash": candidate["content_hash"] = "0" * 64
    elif mutation == "identifier": candidate["article_id"] = "unsafe/id"
    else: del candidate["ingested_at"]
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
    assert response.status_code == 502, response.text
    assert batch["analyses"] == []


def test_per_article_failure_is_reported_without_aborting_remaining_healthy_articles(batch, monkeypatch):
    def analyze(identifier, **kwargs):
        batch["analyses"].append(identifier)
        if identifier == batch["items"][0]["article_id"]:
            raise HTTPException(404, detail="Canonical article disappeared")
        return {"signals": [{"kind": "FIRE"}]}
    monkeypatch.setattr(news_live_service, "analyze_stored_news", analyze)
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "partial"
    assert body["analysis"] == {"requested": 2, "analyzed": 1, "failed": 1, "deferred": 0, "signals_detected": 1}
    assert body["errors"][0]["article_id"] == batch["items"][0]["article_id"]
    assert body["errors"][0]["status_code"] == 404
    assert len(batch["analyses"]) == 2


def test_unavailable_upstream_stops_batch_and_defers_remaining_ids(batch, monkeypatch):
    def analyze(identifier, **kwargs):
        batch["analyses"].append(identifier)
        raise HTTPException(503, detail="Synthetic extractor unavailable")
    monkeypatch.setattr(news_live_service, "analyze_stored_news", analyze)
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["analysis"] == {"requested": 2, "analyzed": 0, "failed": 1, "deferred": 1, "signals_detected": 0}
    assert len(batch["analyses"]) == 1
    assert body["cached"] is False


@pytest.mark.parametrize("query", [{"limit": 0}, {"limit": 11}])
def test_recent_batch_limit_is_bounded_before_upstream(batch, query):
    with TestClient(app) as client:
        assert client.post("/api/v1/news/analyze-recent", params=query).status_code == 422
    assert batch["calls"] == batch["analyses"] == []


def test_recent_batch_rejects_client_content_or_rss_overrides(batch):
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze-recent", json={"title": "Not an RSS article", "source_type": "rss"})
    assert response.status_code == 422
    assert batch["calls"] == batch["analyses"] == []


def test_overlapping_batch_is_rejected_without_duplicate_processing(batch, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    results = []
    def analyze(identifier, **kwargs):
        batch["analyses"].append(identifier)
        entered.set()
        assert release.wait(5), "Test must release the first batch"
        return {"signals": []}
    monkeypatch.setattr(news_live_service, "analyze_stored_news", analyze)
    def first():
        with TestClient(app) as client:
            results.append(client.post("/api/v1/news/analyze-recent", params={"limit": 2}))
    thread = threading.Thread(target=first)
    thread.start()
    try:
        assert entered.wait(2)
        with TestClient(app) as client:
            second = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
        assert second.status_code == 409
        assert len(batch["analyses"]) == 1
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert len(results) == 1 and results[0].status_code == 200


def test_expired_success_cache_reanalyzes_current_candidates(batch, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(news_live_service, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    with TestClient(app) as client:
        assert client.post("/api/v1/news/analyze-recent", params={"limit": 2}).json()["cached"] is False
        clock[0] = 299
        assert client.post("/api/v1/news/analyze-recent", params={"limit": 2}).json()["cached"] is True
        clock[0] = 301
        response = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
    assert response.status_code == 200
    assert response.json()["cached"] is False
    assert len(batch["analyses"]) == 4


def test_batch_time_budget_defers_remaining_articles_without_fake_completion(batch, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(news_live_service, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    def analyze(identifier, **kwargs):
        assert 0 < kwargs["timeout_seconds"] <= 8
        batch["analyses"].append(identifier)
        clock[0] = 46
        return {"signals": []}
    monkeypatch.setattr(news_live_service, "analyze_stored_news", analyze)
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
    body = response.json()
    assert body["status"] == "partial"
    assert body["analysis"] == {"requested": 2, "analyzed": 1, "failed": 0, "deferred": 1, "signals_detected": 0}
    assert len(batch["analyses"]) == 1 and body["warnings"]


def test_failed_batch_is_not_success_cached(batch, monkeypatch):
    def analyze(identifier, **kwargs):
        batch["analyses"].append(identifier)
        raise HTTPException(503, detail="Synthetic unavailable extractor")
    monkeypatch.setattr(news_live_service, "analyze_stored_news", analyze)
    with TestClient(app) as client:
        first = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
        second = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
    assert first.json()["status"] == second.json()["status"] == "failed"
    assert second.json()["cached"] is False
    assert len(batch["analyses"]) == 2


def test_empty_rss_page_reports_zero_work_without_creating_signals(batch):
    batch["items"] = []
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze-recent")
    assert response.status_code == 200
    assert response.json()["analysis"] == {"requested": 0, "analyzed": 0, "failed": 0, "deferred": 0, "signals_detected": 0}
    assert batch["analyses"] == []


def test_duplicate_or_oversized_candidate_page_is_rejected_before_analysis(batch):
    batch["items"] = [deepcopy(batch["items"][0]), deepcopy(batch["items"][0])]
    with TestClient(app) as client:
        duplicate = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
        oversized = client.post("/api/v1/news/analyze-recent", params={"limit": 1})
    assert duplicate.status_code == oversized.status_code == 502
    assert batch["analyses"] == []


@pytest.mark.parametrize("field", ["source", "url", "published_at", "author", "ingested_at"])
def test_cache_key_includes_canonical_provenance_metadata(batch, field):
    with TestClient(app) as client:
        assert client.post("/api/v1/news/analyze-recent", params={"limit": 2}).json()["cached"] is False
        batch["items"][0][field] = {
            "source": "Another valid publisher", "url": "https://example.org/another-source",
            "published_at": "2026-12-06T12:00:00Z", "author": "Another author",
            "ingested_at": "2026-12-07T12:02:00Z",
        }[field]
        response = client.post("/api/v1/news/analyze-recent", params={"limit": 2})
    assert response.json()["cached"] is False
    assert len(batch["analyses"]) == 4


@pytest.mark.parametrize("field", [None, "source_type", "content", "source", "url", "published_at", "author", "ingested_at"])
def test_recent_pipeline_binds_stored_post_response_to_exact_rss_candidate_before_graph(batch, monkeypatch, field):
    batch["items"] = batch["items"][:1]
    candidate = deepcopy(batch["items"][0])
    returned = deepcopy(candidate)
    if field == "content":
        returned["description"] = "Different canonical-looking content"
        returned["content_hash"] = hashlib.sha256(f"{returned['title'].casefold()}\n{returned['description'].casefold()}".encode()).hexdigest()
    elif field is not None:
        returned[field] = {
            "source_type": "manual", "source": "Another publisher", "url": "https://example.org/different-source",
            "published_at": "2026-12-06T12:00:00Z", "author": "Different author",
            "ingested_at": "2026-12-07T12:02:00Z",
        }[field]
    annotation = {"article_id": returned["article_id"], "title": returned["title"], "source_type": returned["source_type"],
        "model_name": "synthetic-test", "extracted_at": "2026-12-07T12:03:00Z", "entity_count": 0, "entities": []}
    post_calls, graph_reads, graph_writes = [], [], []
    def post_response(method, path, **kwargs):
        post_calls.append((method, path, kwargs))
        return {"article": returned, "annotation": annotation}
    monkeypatch.setattr(news_service, "nlp_request", post_response)
    monkeypatch.setattr(news_live_service, "analyze_stored_news", news_service.analyze_stored_news)
    monkeypatch.setattr(news_service.graph_repository, "list_entities", lambda *args: graph_reads.append(args) or [])
    monkeypatch.setattr(news_service.news_repository, "store_analysis", lambda *args: graph_writes.append(args) or {"analysis_revision": "synthetic"})
    with TestClient(app) as client:
        response = client.post("/api/v1/news/analyze-recent", params={"limit": 1})
    assert response.status_code == 200
    body = response.json()
    if field is None:
        assert body["status"] == "success" and body["analysis"]["analyzed"] == 1
        assert len(graph_reads) == len(graph_writes) == 1
        return
    assert body["status"] == "failed"
    assert body["analysis"]["analyzed"] == 0 and body["analysis"]["failed"] == 1
    assert body["errors"][0]["status_code"] == 502
    assert len(post_calls) == 1
    assert graph_reads == graph_writes == []
