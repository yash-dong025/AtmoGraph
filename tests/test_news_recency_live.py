"""Opt-in RSS filtering/order against real isolated Neo4j; own UUID records only."""
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
from neo4j import GraphDatabase

from app.database.neo4j_connection import Neo4jConnection
from app.repositories import news_repository

pytestmark = pytest.mark.skipif(os.getenv("RUN_NEWS_CONSISTENCY_LIVE") != "1", reason="Requires the explicitly enabled isolated local Neo4j database")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def recency_graph(monkeypatch):
    prefix = "qa-rss-order-" + uuid4().hex
    config = json.loads((ROOT / ".runtime/local-config.json").read_text())
    driver = GraphDatabase.driver("bolt://127.0.0.1:17687", auth=("neo4j", config["neo4j_password"]))
    driver.verify_connectivity()
    connection = Neo4jConnection()
    connection.driver = driver
    monkeypatch.setattr(news_repository, "db", connection)
    records = [
        {"id": prefix + "-z-old", "origin": "rss", "published": "2098-01-01T00:00:00Z", "ingested": "2098-01-01T00:01:00Z"},
        {"id": prefix + "-a-new", "origin": "rss", "published": "2099-01-01T00:00:00Z", "ingested": "2099-01-01T00:01:00Z"},
        {"id": prefix + "-b-tie", "origin": "rss", "published": "2099-01-01T02:00:00+02:00", "ingested": "2099-01-01T00:01:00Z"},
        {"id": prefix + "-zz-manual", "origin": "manual", "published": "2100-01-01T00:00:00Z", "ingested": "2100-01-01T00:01:00Z"},
        {"id": prefix + "-zz-mock", "origin": "mock", "published": "2101-01-01T00:00:00Z", "ingested": "2101-01-01T00:01:00Z"},
    ]
    def query(cypher, **params):
        rows, _, _ = driver.execute_query(cypher, parameters_=params, database_="neo4j")
        return [row.data() for row in rows]
    try:
        query("""UNWIND $records AS row
            CREATE (a:NewsArticle {id:row.id,title:'Synthetic UUID ordering fixture',source:'Synthetic QA only',
                source_type:row.origin,published_at:row.published,ingested_at:row.ingested,url:''})
            CREATE (s:NewsSignal {id:row.id+':FIRE',kind:'FIRE',evidence:'Synthetic ordering fixture only',
                verification_status:'unverified',detection_method:'synthetic_test'})
            CREATE (s)-[:FROM_ARTICLE]->(a)""", records=records)
        yield prefix, records
    finally:
        # These records are local test fixtures, not publisher RSS data. Cleanup
        # uses exact generated IDs and never touches another record.
        query("MATCH (s:NewsSignal) WHERE s.id IN $ids DETACH DELETE s", ids=[r["id"] + ":FIRE" for r in records])
        query("MATCH (a:NewsArticle) WHERE a.id IN $ids DETACH DELETE a", ids=[r["id"] for r in records])
        driver.close()


def test_live_rss_filter_precedes_limit_and_uses_publication_order(recency_graph):
    prefix, _ = recency_graph
    first = news_repository.list_signals(2, source_type="rss")
    assert [row["article_id"] for row in first] == [prefix + "-a-new", prefix + "-b-tie"]
    assert all(row["source_type"] == "rss" for row in first)
    next_page = news_repository.list_signals(1, source_type="rss", offset=2)
    assert next_page[0]["article_id"] == prefix + "-z-old"


def test_live_manual_and_mock_records_remain_available_by_explicit_filter(recency_graph):
    prefix, _ = recency_graph
    assert news_repository.list_signals(1, source_type="manual")[0]["article_id"] == prefix + "-zz-manual"
    assert news_repository.list_signals(1, source_type="mock")[0]["article_id"] == prefix + "-zz-mock"
    origins = news_repository.list_signals(2, source_type=None)
    assert [row["source_type"] for row in origins] == ["mock", "manual"]
