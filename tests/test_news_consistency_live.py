"""Opt-in real Neo4j transaction tests; UUID-owned synthetic records only.

RUN_NEWS_CONSISTENCY_LIVE=1 requires scripts/run_local.py's isolated local
database. These tests do not access a production database or run ML inference.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import threading
import uuid

import pytest
from neo4j import GraphDatabase

from app.database.neo4j_connection import Neo4jConnection
from app.repositories import news_repository

pytestmark = pytest.mark.skipif(os.getenv("RUN_NEWS_CONSISTENCY_LIVE") != "1", reason="Requires explicitly enabled isolated local Neo4j transaction verification")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def live_repository(monkeypatch):
    prefix = f"qa-news-{uuid.uuid4().hex}"
    config = json.loads((ROOT / ".runtime/local-config.json").read_text())
    driver = GraphDatabase.driver("bolt://127.0.0.1:17687", auth=("neo4j", config["neo4j_password"]))
    driver.verify_connectivity()
    connection = Neo4jConnection()
    connection.driver = driver
    monkeypatch.setattr(news_repository, "db", connection)
    entity_ids = [f"{prefix}-entity-{index}" for index in range(2)]

    def query(cypher, **params):
        rows, _, _ = driver.execute_query(cypher, parameters_=params, database_="neo4j")
        return [row.data() for row in rows]

    query("UNWIND $ids AS id CREATE (:Entity {id:id,name:'Synthetic QA entity',kind:'COMPANY',source_dataset:'synthetic'})", ids=entity_ids)
    title, description = "Synthetic transaction fixture", "UUID-scoped test input, not real news"
    article = {"article_id": prefix, "title": title, "description": description,
        "source": "Synthetic transaction verification", "source_type": "mock", "url": "",
        "published_at": None, "ingested_at": "2026-12-04T00:00:00Z",
        "content_hash": hashlib.sha256(f"{title.casefold()}\n{description.casefold()}".encode()).hexdigest()}
    annotation = {"article_id": prefix, "title": title, "source_type": "mock", "model_name": "synthetic-test",
        "extracted_at": "2026-12-04T00:00:01Z", "entity_count": 0, "entities": []}

    def signal(kind="FIRE", entity=0):
        return {"id": f"{prefix}:{kind}", "kind": kind, "evidence": f"Synthetic {kind} evidence only",
            "verification_status": "unverified", "detection_method": "keyword_rule_v1", "entity_ids": [entity_ids[entity]]}

    def snapshot():
        articles = query("MATCH (a:NewsArticle {id:$id}) RETURN properties(a) AS article", id=prefix)
        signals = query("""
            MATCH (s:NewsSignal)-[:FROM_ARTICLE]->(:NewsArticle {id:$id})
            OPTIONAL MATCH (s)-[:MENTIONS]->(e:Entity)
            RETURN properties(s) AS signal, collect(e.id) AS entities ORDER BY signal.id
        """, id=prefix)
        for row in signals:
            row["entities"].sort()
        return {"articles": articles, "signals": signals}

    try:
        yield {"connection": connection, "query": query, "article": article, "annotation": annotation,
               "signal": signal, "snapshot": snapshot, "entity_ids": entity_ids}
    finally:
        # Cleanup is limited to this invocation's generated IDs and derived IDs.
        query("MATCH (s:NewsSignal) WHERE s.id STARTS WITH $prefix DETACH DELETE s", prefix=prefix + ":")
        query("MATCH (a:NewsArticle {id:$id}) DETACH DELETE a", id=prefix)
        query("MATCH (e:Entity) WHERE e.id IN $ids DETACH DELETE e", ids=entity_ids)
        driver.close()


def test_live_replacement_removes_stale_mentions_and_zero_signal_snapshot(live_repository):
    f = live_repository
    news_repository.store_analysis(f["article"], f["annotation"], [], [f["signal"]()])
    news_repository.store_analysis(f["article"], f["annotation"], [], [f["signal"](entity=1)])
    updated = f["snapshot"]()
    assert len(updated["signals"]) == 1
    assert updated["signals"][0]["entities"] == [f["entity_ids"][1]]
    no_mentions = f["signal"]()
    no_mentions["entity_ids"] = []
    news_repository.store_analysis(f["article"], f["annotation"], [], [no_mentions])
    unlinked = f["snapshot"]()
    assert len(unlinked["signals"]) == 1 and unlinked["signals"][0]["entities"] == []
    result = news_repository.store_analysis(f["article"], f["annotation"], [], [])
    empty = f["snapshot"]()
    assert len(empty["articles"]) == 1 and empty["signals"] == []
    assert empty["articles"][0]["article"]["analysis_revision"] == result["analysis_revision"]


def test_live_signal_set_reconciliation_and_idempotent_revision(live_repository):
    f = live_repository
    news_repository.store_analysis(f["article"], f["annotation"], [], [f["signal"]("FIRE"), f["signal"]("FLOOD")])
    result = news_repository.store_analysis(f["article"], f["annotation"], [], [f["signal"]("FIRE")])
    later_annotation = {**f["annotation"], "extracted_at": "2026-12-04T01:00:00Z"}
    repeated = news_repository.store_analysis(f["article"], later_annotation, [], [f["signal"]("FIRE")])
    state = f["snapshot"]()
    assert [row["signal"]["kind"] for row in state["signals"]] == ["FIRE"]
    assert repeated["analysis_revision"] == result["analysis_revision"]


def test_live_injected_failure_rolls_back_completed_replacement(live_repository, monkeypatch):
    f = live_repository
    news_repository.store_analysis(f["article"], f["annotation"], [], [f["signal"]("FIRE")])
    before = f["snapshot"]()
    original = f["connection"].write_transaction

    def inject_failure(callback):
        def callback_then_abort(tx):
            callback(tx)
            raise RuntimeError("Synthetic abort before transaction commit")
        return original(callback_then_abort)

    monkeypatch.setattr(f["connection"], "write_transaction", inject_failure)
    with pytest.raises(RuntimeError, match="Synthetic abort"):
        news_repository.store_analysis(f["article"], f["annotation"], [], [f["signal"]("FLOOD", 1)])
    assert f["snapshot"]() == before


def test_live_missing_entity_rolls_back_new_article_and_existing_snapshot(live_repository):
    f = live_repository
    invalid = f["signal"]()
    invalid["entity_ids"] = [f["article"]["article_id"] + "-never-created"]
    with pytest.raises(news_repository.MissingGraphEntity):
        news_repository.store_analysis(f["article"], f["annotation"], [], [invalid])
    assert f["snapshot"]() == {"articles": [], "signals": []}
    news_repository.store_analysis(f["article"], f["annotation"], [], [f["signal"]()])
    before = f["snapshot"]()
    with pytest.raises(news_repository.MissingGraphEntity):
        news_repository.store_analysis(f["article"], f["annotation"], [], [invalid])
    assert f["snapshot"]() == before


@pytest.mark.parametrize("mutation", ["content", "origin"])
def test_live_canonical_conflict_keeps_previous_snapshot(live_repository, mutation):
    f = live_repository
    news_repository.store_analysis(f["article"], f["annotation"], [], [f["signal"]()])
    before = f["snapshot"]()
    changed = deepcopy(f["article"])
    if mutation == "origin":
        changed["source_type"] = "manual"
    else:
        changed["title"] = "Different canonical content"
        changed["content_hash"] = hashlib.sha256(f"{changed['title'].casefold()}\n{changed['description'].casefold()}".encode()).hexdigest()
    with pytest.raises(news_repository.NewsIdentityConflict):
        news_repository.store_analysis(changed, f["annotation"], [], [])
    assert f["snapshot"]() == before


def test_live_legacy_article_backfill_preserves_identity(live_repository):
    f = live_repository
    original = f["article"]
    f["query"]("""
        CREATE (a:NewsArticle {id:$id,title:$title,description:$description,
            source:$source,source_type:$origin,url:$url})
    """, id=original["article_id"], title=original["title"], description=original["description"],
        source=original["source"], origin=original["source_type"], url=original["url"])
    news_repository.store_analysis(original, f["annotation"], [], [])
    stored = f["snapshot"]()["articles"][0]["article"]
    assert stored["content_hash"] == original["content_hash"]
    assert stored["title"] == original["title"] and stored["source_type"] == original["source_type"]
    assert stored["analysis_status"] == "committed"


def test_live_concurrent_snapshots_never_mix_signal_sets(live_repository):
    f = live_repository
    barrier = threading.Barrier(2)
    def write(index):
        kind = ["FIRE", "FLOOD"][index]
        annotation = {**f["annotation"], "model_name": f"synthetic-variant-{index}"}
        barrier.wait(timeout=10)
        result = news_repository.store_analysis(f["article"], annotation, [], [f["signal"](kind, index)])
        return result["analysis_revision"], index
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = dict(executor.map(write, range(2)))
    state = f["snapshot"]()
    assert len(state["articles"]) == len(state["signals"]) == 1
    stored_article = state["articles"][0]["article"]
    revision = stored_article["analysis_revision"]
    winner = results[revision]
    signal = state["signals"][0]
    assert signal["signal"]["analysis_revision"] == revision
    assert signal["signal"]["kind"] == ["FIRE", "FLOOD"][winner]
    assert signal["entities"] == [f["entity_ids"][winner]]
    assert json.loads(stored_article["annotation_json"])["model_name"] == f"synthetic-variant-{winner}"
