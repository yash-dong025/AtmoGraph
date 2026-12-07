"""Canonical identity regressions with real temporary JSON stores."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import os
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.nlp.service import NlpService, get_nlp_service
from app.schemas.article import Article
from app.schemas.nlp import EntityAnnotation
from app.storage.annotation_storage import JsonEntityAnnotationStorage
from app.storage.json_storage import JsonArticleStorage


class SyntheticExtractor:
    model_name = "synthetic-identity-test"

    def extract(self, article):
        if "Apple" not in article.title:
            return []
        start = article.title.index("Apple")
        return [EntityAnnotation(article_id=article.article_id, text="Apple", normalized_name="Apple",
            entity_type="COMPANY", source_field="title", start_char=start, end_char=start + 5,
            extraction_method="rule", raw_label="SYNTHETIC")]


def service_at(directory: Path):
    return NlpService(JsonArticleStorage(directory / "articles.json"),
                      JsonEntityAnnotationStorage(directory / "annotations.json"), extractor=SyntheticExtractor())


def article(**changes):
    return Article.model_validate({"title": "Apple supplier fire", "description": "Synthetic identity fixture only",
        "source": "Original fixture source", "source_type": "manual", "url": "https://example.org/original", **changes})


@pytest.fixture
def api(tmp_path):
    service = service_at(tmp_path)
    app.dependency_overrides[get_nlp_service] = lambda: service
    try:
        with TestClient(app) as client:
            yield client, service
    finally:
        app.dependency_overrides.clear()


def test_repeated_same_origin_content_uses_persisted_article_and_provenance(api):
    client, service = api
    original = article()
    service._article_storage.add_articles([original])
    incoming = article(article_id="different-client-id", source="Changed client source", url="https://example.org/another")
    response = client.post("/api/nlp/analyze", json=incoming.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["article"]["article_id"] == original.article_id
    assert result["article"]["source"] == original.source
    assert result["article"]["url"] == original.url
    assert result["annotation"]["article_id"] == original.article_id
    assert {a.article_id for a in service._article_storage.load()} == {original.article_id}
    assert {a.article_id for a in service._annotation_storage.load()} == {original.article_id}


@pytest.mark.parametrize("changes", [
    {"title": "Apple changed content"},
    {"article_id": "explicit-id", "title": "Apple changed content", "url": "https://example.org/new"},
    {"source_type": "mock"},
])
def test_identity_conflicts_return_409_without_orphan_annotation(api, changes):
    client, service = api
    original = article(article_id="explicit-id")
    service._article_storage.add_articles([original])
    incoming = article(**changes)
    response = client.post("/api/nlp/analyze", json=incoming.model_dump(mode="json"))
    assert response.status_code == 409, response.text
    assert [a.model_dump() for a in service._article_storage.load()] == [original.model_dump()]
    assert service._annotation_storage.load() == []


def test_multiple_identity_keys_cannot_join_different_stored_articles(api):
    client, service = api
    first = article(article_id="article-one")
    second = article(article_id="article-two", title="Apple unrelated update", url="https://example.org/two")
    service._article_storage.add_articles([first, second])
    incoming = article(article_id=first.article_id, url=second.url)
    response = client.post("/api/nlp/analyze", json=incoming.model_dump(mode="json"))
    assert response.status_code == 409
    assert service._annotation_storage.load() == []
    assert len(service._article_storage.load()) == 2


def test_ambiguous_duplicate_ids_already_in_store_are_rejected(api):
    import json
    client, service = api
    first = article(article_id="duplicate-id")
    second = article(article_id="duplicate-id", title="Apple different content", url="https://example.org/two")
    service._article_storage.path.write_text(json.dumps([first.model_dump(mode="json"), second.model_dump(mode="json")]))
    response = client.post("/api/nlp/analyze/duplicate-id")
    assert response.status_code == 409, response.text
    assert service._annotation_storage.load() == []


def test_raw_rss_origin_is_rejected_before_persistence(api):
    client, service = api
    response = client.post("/api/nlp/analyze", json=article(source_type="rss").model_dump(mode="json"))
    assert response.status_code == 422
    assert service._article_storage.load() == []
    assert service._annotation_storage.load() == []


def test_manual_content_cannot_launder_existing_rss_origin(api):
    client, service = api
    canonical = article(source_type="rss")
    service._article_storage.add_articles([canonical])
    response = client.post("/api/nlp/analyze", json=article(source_type="manual").model_dump(mode="json"))
    assert response.status_code == 409
    assert service._annotation_storage.load() == []
    assert service._article_storage.load()[0].source_type == "rss"


@pytest.mark.parametrize("unsafe_id", ["one/two", "..", ".", "one\\two"])
def test_submitted_identifier_must_be_addressable_by_stored_route(api, unsafe_id):
    client, service = api
    response = client.post("/api/nlp/analyze", json=article(article_id=unsafe_id).model_dump(mode="json"))
    assert response.status_code == 422, response.text
    assert service._article_storage.load() == []
    assert service._annotation_storage.load() == []


def test_safe_explicit_identifier_remains_reachable_for_retry(api):
    client, _ = api
    incoming = article(article_id="safe:article_1-2")
    result = client.post("/api/nlp/analyze", json=incoming.model_dump(mode="json"))
    assert result.status_code == 200, result.text
    stored = client.post("/api/nlp/analyze/safe%3Aarticle_1-2")
    assert stored.status_code == 200, stored.text
    assert stored.json()["article"]["article_id"] == incoming.article_id


def test_stored_rss_analysis_uses_server_record_and_rejects_body_overrides(api):
    client, service = api
    canonical = article(source_type="rss", article_id="rss-canonical")
    service._article_storage.add_articles([canonical])
    response = client.post("/api/nlp/analyze/rss-canonical")
    assert response.status_code == 200, response.text
    assert response.json()["article"] == canonical.model_dump(mode="json")
    assert response.json()["annotation"]["source_type"] == "rss"
    assert response.json()["annotation"]["article_id"] == canonical.article_id
    overridden = client.post("/api/nlp/analyze/rss-canonical", json={"title": "Changed title"})
    assert overridden.status_code == 422
    assert client.post("/api/nlp/analyze/not-present").status_code == 404


def test_extraction_failure_can_retry_without_duplicate_article(tmp_path):
    service = service_at(tmp_path)
    incoming = article()

    class FailedExtractor:
        model_name = "synthetic-failure"
        def extract(self, article):
            raise RuntimeError("Synthetic extraction failure")

    service._extractor = FailedExtractor()
    with pytest.raises(RuntimeError, match="Synthetic extraction failure"):
        service.analyze_submitted_article(incoming)
    assert {a.article_id for a in service._article_storage.load()} == {incoming.article_id}
    assert service._annotation_storage.load() == []
    service._extractor = SyntheticExtractor()
    result = service.analyze_submitted_article(incoming)
    assert result["annotation"]["article_id"] == incoming.article_id
    assert len(service._article_storage.load()) == 1


def test_concurrent_services_share_canonical_record_across_store_instances(tmp_path):
    services = [service_at(tmp_path), service_at(tmp_path)]
    barrier = threading.Barrier(2)

    def submit(index):
        barrier.wait(timeout=10)
        return services[index].analyze_submitted_article(article(article_id=f"client-{index}"))

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(submit, range(2)))
    ids = {result["article"]["article_id"] for result in results}
    assert len(ids) == 1
    assert {a.article_id for a in services[0]._article_storage.load()} == ids
    assert {a.article_id for a in services[0]._annotation_storage.load()} == ids


@pytest.mark.parametrize("distinct_content", [False, True])
def test_article_store_serializes_multiple_processes(tmp_path, distinct_content):
    script = """
import sys,time
from pathlib import Path
from app.schemas.article import Article
from app.storage.json_storage import JsonArticleStorage
store,gate,index,distinct=sys.argv[1:]
deadline=time.monotonic()+15
while not Path(gate).exists():
 if time.monotonic()>deadline: raise RuntimeError('Test gate timed out')
 time.sleep(.005)
title='Apple synthetic process '+(index if distinct=='1' else 'shared')
item=Article(title=title,source='Synthetic subprocess fixture',source_type='mock',article_id='client-'+index)
print(JsonArticleStorage(store).resolve_or_add(item).article_id)
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    store_path, gate = tmp_path / "articles.json", tmp_path / "start"
    processes = [subprocess.Popen([sys.executable, "-c", script, str(store_path), str(gate), str(index), str(int(distinct_content))],
        env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for index in range(4)]
    gate.write_text("start")
    outputs = []
    try:
        for process in processes:
            stdout, stderr = process.communicate(timeout=30)
            assert process.returncode == 0, stderr
            outputs.append(stdout.strip())
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
    expected = 4 if distinct_content else 1
    stored = JsonArticleStorage(store_path).load()
    assert len(stored) == expected
    assert len(set(outputs)) == expected
    assert {item.article_id for item in stored} == set(outputs)


def test_concurrent_distinct_analyses_do_not_lose_annotation_records(tmp_path):
    barrier = threading.Barrier(6)
    def analyze(index):
        service = service_at(tmp_path)
        barrier.wait(timeout=10)
        return service.analyze_submitted_article(article(title=f"Apple synthetic unique {index}", url=""))
    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(analyze, range(6)))
    ids = {result["article"]["article_id"] for result in results}
    assert len(ids) == 6
    service = service_at(tmp_path)
    assert {a.article_id for a in service._article_storage.load()} == ids
    assert {a.article_id for a in service._annotation_storage.load()} == ids
