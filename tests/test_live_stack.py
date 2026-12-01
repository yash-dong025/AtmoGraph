"""Opt-in tests against running HTTP services, real Neo4j, spaCy and GraphSAGE.

Input for the first test is explicitly synthetic. No module is mocked. The
second test processes a real RSS article separately from that synthetic input.
"""
import json
import math
import os
from pathlib import Path

import httpx
import pytest
from neo4j import GraphDatabase

pytestmark = pytest.mark.skipif(os.getenv("RUN_LIVE_STACK") != "1", reason="Start scripts/run_local.py and set RUN_LIVE_STACK=1")
ROOT = Path(__file__).resolve().parents[1]
BASE = os.getenv("LIVE_BACKEND_URL", "http://127.0.0.1:8010")


def query(cypher, **params):
    config = json.loads((ROOT / ".runtime/local-config.json").read_text())
    with GraphDatabase.driver("bolt://127.0.0.1:17687", auth=("neo4j", config["neo4j_password"])) as driver:
        records, _, _ = driver.execute_query(cypher, parameters_=params, database_="neo4j")
        return [record.data() for record in records]


def test_live_synthetic_scenario_through_real_modules():
    with httpx.Client(base_url=BASE, timeout=90) as client:
        assert client.get("/health").json()["database"] == "connected"
        assert client.get("/api/v1/news/health").json()["model_available"] is True
        graph = client.get("/api/v1/graph").json()
        assert len(graph["nodes"]) >= 2 and graph["edges"]
        apple = next(n for n in graph["nodes"] if n["id"] == "sampoq:ticker:AAPL")
        assert apple.get("risk_score") is None
        request = {"title": "Synthetic verification scenario: Apple supplier fire", "description": "This is synthetic test input, not a real event. Apple faces a factory fire in this test scenario.", "source": "AtmoGraph synthetic integration verification", "source_type": "mock"}
        response = client.post("/api/v1/news/analyze", json=request)
        assert response.status_code == 200, response.text
        result = response.json()
        assert "sampoq:ticker:AAPL" in result["matched_entity_ids"]
        assert result["annotation"]["model_name"] == "en_core_web_sm"
        assert result["annotation"]["entity_count"] > 0
        fire = next(s for s in result["signals"] if s["kind"] == "FIRE")
        assert fire["verification_status"] == "unverified"
        stored = query("""
            MATCH (s:NewsSignal {id:$id})-[:FROM_ARTICLE]->(a:NewsArticle)
            MATCH (s)-[:MENTIONS]->(e:Entity {id:'sampoq:ticker:AAPL'})
            RETURN s.verification_status AS status, a.source_type AS origin,
                   s.risk_score AS risk, e.risk_score AS entity_risk,
                   a.annotation_json AS annotation
        """, id=fire["id"])
        assert len(stored) == 1
        assert stored[0]["status"] == "unverified" and stored[0]["origin"] == "mock"
        assert stored[0]["risk"] is None and stored[0]["entity_risk"] is None
        assert json.loads(stored[0]["annotation"])["entities"]
        # Submitting again must not duplicate the signal or relationship.
        assert client.post("/api/v1/news/analyze", json=request).status_code == 200
        assert query("MATCH (s:NewsSignal {id:$id}) RETURN count(s) AS count", id=fire["id"])[0]["count"] == 1
        downstream = client.get("/api/v1/graph/downstream/sampoq:ticker:AAPL").json()["downstream"]
        assert downstream
        assert all(d["path"][0] == "sampoq:ticker:AAPL" and d["path"][-1] == d["entity_id"] for d in downstream)
        edge = graph["edges"][0]
        pair = {"source_id": edge["source"], "target_id": edge["target"]}
        prediction = client.post("/api/v1/link-predictions", json=pair)
        assert prediction.status_code == 200, prediction.text
        prediction = prediction.json()
        assert prediction["source_id"] == pair["source_id"]
        assert prediction["target_id"] == pair["target_id"]
        assert prediction["task"] == "link_prediction" and prediction["probability_calibrated"] is False
        assert math.isfinite(prediction["link_score"]) and 0 <= prediction["link_score"] <= 1
        assert not {"risk_score", "predicted_delay_days"} & prediction.keys()
        assert client.post("/api/v1/link-predictions", json={**pair, "source_id": "unknown:missing"}).status_code == 404
        assert client.post("/api/v1/link-predictions", json={"source_id": pair["source_id"], "target_id": pair["source_id"]}).status_code == 422
        assert client.get("/api/v1/news/signals").status_code == 200


def test_live_rss_article_through_real_nlp_and_neo4j():
    with httpx.Client(base_url=BASE, timeout=90) as client:
        articles = client.get("/api/v1/news", params={"limit": 200}).json()["items"]
        rss = [a for a in articles if a["source_type"] == "rss"]
        if not rss:
            ingestion = client.post("/api/v1/news/ingest")
            assert ingestion.status_code == 200, ingestion.text
            rss = [a for a in client.get("/api/v1/news", params={"limit": 200}).json()["items"] if a["source_type"] == "rss"]
        assert rss, "No public RSS article is available; inspect configured feeds and network"
        # Prefer an article with a company present in the local graph view.
        names = [n["name"].casefold() for n in client.get("/api/v1/graph").json()["nodes"]]
        article = next((a for a in rss if any(name in (a["title"] + ' ' + a["description"]).casefold() for name in names if len(name) > 3)), rss[0])
        payload = {key: article.get(key) for key in ["title", "description", "source", "source_type", "url", "published_at"]}
        response = client.post("/api/v1/news/analyze", json=payload)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["article"]["source_type"] == "rss"
        assert result["article"]["url"].startswith("http")
        persisted = query("MATCH (a:NewsArticle {id:$id}) RETURN a.source_type AS origin, a.annotation_json AS annotation, a.url AS url", id=result["article"]["article_id"])
        assert persisted[0]["origin"] == "rss"
        assert persisted[0]["url"] == article["url"]
        assert json.loads(persisted[0]["annotation"])["model_name"] == "en_core_web_sm"
