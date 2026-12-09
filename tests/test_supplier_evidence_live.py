"""Opt-in real Neo4j checks using UUID-scoped synthetic SEC evidence only.

No SEC or publisher network is used. These tests prove transaction behavior,
not real supplier claims or human verification.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import threading
import uuid

from neo4j import GraphDatabase
import pytest

from app.database.neo4j_connection import Neo4jConnection


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.getenv("RUN_NEWS_CONSISTENCY_LIVE") != "1", reason="Requires explicitly enabled isolated local Neo4j verification")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@pytest.fixture
def live_evidence(monkeypatch):
    repository = importlib.import_module("app.repositories.supplier_evidence_repository")
    prefix = "qa-sec-" + uuid.uuid4().hex
    config = json.loads((ROOT / ".runtime/local-config.json").read_text())
    driver = GraphDatabase.driver("bolt://127.0.0.1:17687", auth=("neo4j", config["neo4j_password"]))
    driver.verify_connectivity()
    connection = Neo4jConnection()
    connection.driver = driver
    monkeypatch.setattr(repository, "db", connection)

    def query(cypher, **params):
        rows, _, _ = driver.execute_query(cypher, parameters_=params, database_="neo4j")
        return [row.data() for row in rows]

    entities = [prefix + "-supplier", prefix + "-customer"]
    query("UNWIND $ids AS id CREATE (:Entity {id:id,name:id,kind:'COMPANY',source_dataset:'synthetic_qa'})", ids=entities)
    text = prefix + " Supplier supplies " + prefix + " Customer."
    now = datetime.now(timezone.utc).isoformat()
    content_hash = digest("body:" + text)
    filing_id = "secfiling_" + digest(f"0000320193:0000320193-26-000001:qa-synthetic.htm:{content_hash}")
    passage_id = "secpass_" + digest(json.dumps([filing_id, 0, len(text), text], sort_keys=True, separators=(",", ":"), allow_nan=False))
    filing = {
        "filing_id": filing_id, "cik": "0000320193", "company_name": "Synthetic SEC QA Company",
        "accession": "0000320193-26-000001", "form": "10-K", "filing_date": "2026-01-02",
        "report_date": "2026-01-01", "primary_document": "qa-synthetic.htm",
        "acceptance_datetime": None,
        "source_url": "https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/qa-synthetic.htm",
        "filing_metadata_fetched_at": now, "content_sha256": content_hash,
        "text_sha256": digest(text), "text": text, "text_truncated": False,
        "retrieved_at": now, "cached": False, "warnings": [],
        "passages": [{"id": passage_id, "start_char": 0, "end_char": len(text), "text": text}],
    }

    def observation(status="reported_ongoing", scope="Synthetic transaction evidence only"):
        record = {
            "filing_id": filing_id, "passage_id": passage_id,
            "supplier_name": prefix + " Supplier", "customer_name": prefix + " Customer",
            "relationship_status": status, "scope": scope, "valid_from": None, "valid_to": None,
            "filer_context_role": None,
            "evidence": text, "source_url": filing["source_url"], "source_published_on": filing["filing_date"],
            "retrieved_at": now, "content_sha256": filing["content_sha256"], "created_at": now,
        }
        record["observation_id"] = "secobs_" + digest(json.dumps(record, sort_keys=True))
        return record

    def review(expected_version=0, decision="approved", **changes):
        result = {"expected_version": expected_version, "decision": decision,
                  "reviewer": "Synthetic independent QA agent", "reviewer_kind": "agent",
                  "reason": "Synthetic transaction test; no real supplier verification claimed.",
                  "supplier_entity_id": entities[0] if decision == "approved" else None,
                  "customer_entity_id": entities[1] if decision == "approved" else None,
                  "identity_notes": "Synthetic UUID identities created by this test only." if decision == "approved" else None}
        return {**result, **changes}

    try:
        yield {"repository": repository, "connection": connection, "query": query, "entities": entities,
               "filing": filing, "observation": observation, "review": review}
    finally:
        # Payload_json is canonical storage; use provenance links for scoped cleanup.
        query("MATCH (o:SupplierRelationshipObservation)-[:SUPPORTED_BY]->(:SECPassage)-[:FROM_SEC_FILING]->(:SECFiling {id:$id}) OPTIONAL MATCH (o)-[:HAS_REVIEW]->(r:SupplierRelationshipReview) DETACH DELETE r", id=filing_id)
        query("MATCH (o:SupplierRelationshipObservation)-[:SUPPORTED_BY]->(:SECPassage)-[:FROM_SEC_FILING]->(:SECFiling {id:$id}) DETACH DELETE o", id=filing_id)
        query("MATCH (p:SECPassage)-[:FROM_SEC_FILING]->(:SECFiling {id:$id}) DETACH DELETE p", id=filing_id)
        query("MATCH (f:SECFiling {id:$id}) DETACH DELETE f", id=filing_id)
        query("MATCH (e:Entity) WHERE e.id IN $ids DETACH DELETE e", ids=entities)
        driver.close()


def store_claim(f):
    f["repository"].store_filing(f["filing"])
    row = f["observation"]()
    f["repository"].store_observation(row)
    return row


def own_relationships(f):
    return [row for row in f["repository"].reviewed_relationships(limit=500) if row["filing_id"] == f["filing"]["filing_id"]]


def make_passage(filing, start, end):
    text = filing["text"][start:end]
    key = json.dumps([filing["filing_id"], start, end, text], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"id": "secpass_" + digest(key), "start_char": start, "end_char": end, "text": text}


def test_live_search_passages_append_idempotently_without_changing_canonical_filing(live_evidence):
    f = live_evidence
    repository, filing = f["repository"], f["filing"]
    repository.store_filing(filing)
    before = repository.get_filing(filing["filing_id"])
    passage = make_passage(filing, 0, len(filing["text"]) - 1)
    assert repository.add_passages(filing["filing_id"], [passage]) == [passage]
    repository.add_passages(filing["filing_id"], [passage])
    assert repository.get_passage(filing["filing_id"], passage["id"]) == passage
    assert repository.get_passage("secfiling_" + "0" * 64, passage["id"]) is None
    assert repository.get_filing(filing["filing_id"]) == before
    assert repository.store_filing(deepcopy(filing)) == before
    count = f["query"]("MATCH (p:SECPassage)-[:FROM_SEC_FILING]->(:SECFiling {id:$id}) RETURN count(p) AS count", id=filing["filing_id"])[0]["count"]
    assert count == 2


def test_live_search_passage_quota_is_atomic_and_duplicates_do_not_consume_capacity(live_evidence):
    f = live_evidence
    repository, filing = f["repository"], f["filing"]
    repository.store_filing(filing)
    candidates = [make_passage(filing, start, end)
                  for start in range(len(filing["text"]))
                  for end in range(start + 1, len(filing["text"]) + 1)
                  if not (start == 0 and end == len(filing["text"]))][:1000]
    assert len(candidates) == 1000
    # Seed valid canonical spans directly to exercise quota boundary without
    # fifty unrelated round trips through the add_passages entry point.
    f["query"]("MATCH (f:SECFiling {id:$id}) UNWIND $passages AS passage CREATE (p:SECPassage {id:passage.id,payload_json:passage.payload}) CREATE (p)-[:FROM_SEC_FILING]->(f)",
               id=filing["filing_id"], passages=[{"id": p["id"], "payload": json.dumps(p, sort_keys=True, separators=(",", ":"))} for p in candidates[:999]])
    assert repository.add_passages(filing["filing_id"], [candidates[0]]) == [candidates[0]]
    with pytest.raises(repository.EvidenceConflict, match="quota"):
        repository.add_passages(filing["filing_id"], [candidates[999]])
    count = f["query"]("MATCH (p:SECPassage)-[:FROM_SEC_FILING]->(:SECFiling {id:$id}) RETURN count(p) AS count", id=filing["filing_id"])[0]["count"]
    assert count == 1000
    assert repository.get_passage(filing["filing_id"], candidates[999]["id"]) is None


def test_live_filing_and_observation_are_idempotent_canonical_snapshots(live_evidence):
    f = live_evidence
    row = store_claim(f)
    f["repository"].store_filing(deepcopy(f["filing"]))
    f["repository"].store_observation(deepcopy(row))
    counts = f["query"]("MATCH (f:SECFiling {id:$id}) OPTIONAL MATCH (p:SECPassage)-[:FROM_SEC_FILING]->(f) OPTIONAL MATCH (o:SupplierRelationshipObservation)-[:SUPPORTED_BY]->(p) RETURN count(DISTINCT f) AS filings,count(DISTINCT p) AS passages,count(DISTINCT o) AS observations", id=f["filing"]["filing_id"])[0]
    assert counts == {"filings": 1, "passages": 1, "observations": 1}
    result = f["repository"].get_observation(row["observation_id"])
    assert result["review_status"] == "pending" and result["version"] == 0 and result["reviews"] == []
    assert own_relationships(f) == []


def test_live_observation_listing_paginates_stable_order_and_complete_review_history(live_evidence):
    """Exercise the actual aggregate Cypher, including its ordering scope."""
    f = live_evidence
    repository = f["repository"]
    repository.store_filing(f["filing"])
    claims = []
    for number in range(3):
        claim = f["observation"](scope=f"Synthetic pagination claim {number}")
        claim["created_at"] = "2098-01-01T00:00:00+00:00" if number < 2 else "2097-01-01T00:00:00+00:00"
        repository.store_observation(claim)
        claims.append(claim)
    repository.append_review(claims[0]["observation_id"], f["review"]())
    repository.append_review(claims[0]["observation_id"], f["review"](1, "revoked"))
    repository.append_review(claims[2]["observation_id"], f["review"]())
    expected = sorted(claims[:2], key=lambda row: row["observation_id"]) + [claims[2]]

    page = repository.list_observations(limit=3, offset=0)
    assert [row["observation_id"] for row in page] == [row["observation_id"] for row in expected]
    assert repository.list_observations(limit=1, offset=1) == [page[1]]
    assert repository.list_observations(limit=1, offset=2) == [page[2]]
    assert repository.list_observations(limit=3, offset=0) == page
    by_id = {row["observation_id"]: row for row in page}
    revoked = by_id[claims[0]["observation_id"]]
    assert revoked["version"] == 2 and revoked["review_status"] == "revoked"
    assert [entry["version"] for entry in revoked["reviews"]] == [1, 2]
    assert [entry["decision"] for entry in revoked["reviews"]] == ["approved", "revoked"]
    pending = by_id[claims[1]["observation_id"]]
    assert pending["version"] == 0 and pending["review_status"] == "pending" and pending["reviews"] == []
    approved = by_id[claims[2]["observation_id"]]
    assert approved["version"] == 1 and approved["review_status"] == "approved"
    assert len(approved["reviews"]) == 1


def test_live_known_filing_pairs_returns_only_requested_identity_metadata(live_evidence):
    f = live_evidence
    repository, filing = f["repository"], f["filing"]
    repository.store_filing(filing)
    known = repository.known_filing_pairs([filing["cik"]], [filing["accession"], "0000320193-26-999999"])
    assert known == {(filing["cik"], filing["accession"])}
    assert repository.known_filing_pairs([], [filing["accession"]]) == set()
    assert repository.known_filing_pairs([filing["cik"]], []) == set()
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in known)
    with pytest.raises(ValueError):
        repository.known_filing_pairs([str(number) for number in range(6)], [filing["accession"]])
    with pytest.raises(ValueError):
        repository.known_filing_pairs([filing["cik"]], [str(number) for number in range(16)])


def canonical_qa_entity(entity_id, name=None):
    return {'id': entity_id, 'name': name or entity_id, 'kind': 'COMPANY', 'source_dataset': 'sampoq',
            'cik': '0001045810', 'aliases': [name or entity_id, 'Original canonical alias'], 'country': None, 'city': None,
            'ml_available': True, 'evidence_only': True}


def test_live_evidence_entity_import_preserves_existing_research_properties(live_evidence):
    f = live_evidence
    entity_id = f['entities'][0]
    f['query']("MATCH (e:Entity {id:$id}) SET e.source_dataset='sampoq', e.cik='0001045810', e.aliases=['Original canonical alias'], e.custom_note='keep existing properties'", id=entity_id)
    before = f['query']('MATCH (e:Entity {id:$id}) RETURN properties(e) AS entity', id=entity_id)[0]['entity']
    imported = f['repository'].import_evidence_entity(canonical_qa_entity(entity_id))
    after = f['query']('MATCH (e:Entity {id:$id}) RETURN properties(e) AS entity', id=entity_id)[0]['entity']
    assert imported['created'] is False
    assert before == after
    assert 'evidence_only' not in after


def test_live_new_evidence_entity_is_idempotent_and_excluded_before_research_limit(live_evidence, monkeypatch):
    from app.repositories import graph_repository
    f = live_evidence
    monkeypatch.setattr(graph_repository, 'db', f['connection'])
    entity_id = '0' + f['entities'][0] + '-canonical'
    before = graph_repository.graph_export(limit=1)
    try:
        first = f['repository'].import_evidence_entity(canonical_qa_entity(entity_id))
        second = f['repository'].import_evidence_entity(canonical_qa_entity(entity_id))
        assert first['created'] is True and second['created'] is False
        stored = f['query']('MATCH (e:Entity {id:$id}) RETURN properties(e) AS entity', id=entity_id)[0]['entity']
        assert stored['evidence_only'] is True and stored['ml_available'] is True
        assert stored.get('country') is None and stored.get('city') is None
        assert 'risk_score' not in stored and 'predicted_delay_days' not in stored
        assert graph_repository.graph_export(limit=1) == before
        assert entity_id not in {row['id'] for row in graph_repository.graph_export(limit=500)['nodes']}
    finally:
        f['query']('MATCH (e:Entity {id:$id}) DETACH DELETE e', id=entity_id)


def test_live_canonical_entity_conflict_never_overwrites_existing_identity(live_evidence):
    f = live_evidence
    entity_id = f['entities'][0]
    f['query']("MATCH (e:Entity {id:$id}) SET e.source_dataset='sampoq', e.cik='0000002488'", id=entity_id)
    before = f['query']('MATCH (e:Entity {id:$id}) RETURN properties(e) AS entity', id=entity_id)[0]['entity']
    with pytest.raises(f['repository'].EvidenceConflict):
        f['repository'].import_evidence_entity(canonical_qa_entity(entity_id))
    after = f['query']('MATCH (e:Entity {id:$id}) RETURN properties(e) AS entity', id=entity_id)[0]['entity']
    assert after == before


def test_live_tampered_observation_provenance_rejected_without_write(live_evidence):
    f = live_evidence
    f["repository"].store_filing(f["filing"])
    row = f["observation"]()
    row["evidence"] = "Injected evidence not present in canonical SEC passage"
    with pytest.raises(f["repository"].EvidenceConflict):
        f["repository"].store_observation(row)
    assert f["repository"].get_observation(row["observation_id"]) is None


def test_live_immutable_filing_rejects_changed_text_and_source_identity(live_evidence):
    f = live_evidence
    f["repository"].store_filing(f["filing"])
    altered = deepcopy(f["filing"])
    altered["text"] += " Changed later."
    altered["text_sha256"] = digest(altered["text"])
    with pytest.raises(f["repository"].EvidenceConflict):
        f["repository"].store_filing(altered)
    assert f["repository"].get_filing(f["filing"]["filing_id"])["text"] == f["filing"]["text"]


def test_live_approval_preserves_unknown_validity_and_revoke_retains_history(live_evidence):
    f = live_evidence
    row = store_claim(f)
    entities_before = f["query"]("MATCH (e:Entity) WHERE e.id IN $ids RETURN e.id AS id,properties(e) AS properties ORDER BY id", ids=f["entities"])
    approved = f["repository"].append_review(row["observation_id"], f["review"]())
    assert f["query"]("MATCH (e:Entity) WHERE e.id IN $ids RETURN e.id AS id,properties(e) AS properties ORDER BY id", ids=f["entities"]) == entities_before
    assert approved["version"] == 1 and approved["review_status"] == "approved"
    relations = own_relationships(f)
    assert len(relations) == 1
    assert relations[0]["validity_status"] == "current_contract_validity_unknown"
    assert relations[0]["relationship_basis"] == "reviewed_sec_disclosure"
    assert relations[0]["review"]["reviewer_kind"] == "agent"
    assert "risk_score" not in relations[0]
    revoked = f["repository"].append_review(row["observation_id"], f["review"](1, "revoked"))
    assert revoked["version"] == 2 and revoked["review_status"] == "revoked"
    assert [entry["decision"] for entry in revoked["reviews"]] == ["approved", "revoked"]
    assert own_relationships(f) == []


def test_live_passage_cannot_be_rebound_to_a_different_filing(live_evidence):
    f = live_evidence
    f["repository"].store_filing(f["filing"])
    row = f["observation"]()
    row["filing_id"] = "secfiling_" + "0" * 64
    with pytest.raises(f["repository"].EvidenceNotFound):
        f["repository"].store_observation(row)
    assert f["repository"].get_observation(row["observation_id"]) is None


def test_live_forged_passage_is_rejected_before_initial_filing_write(live_evidence):
    f = live_evidence
    forged = deepcopy(f["filing"])
    forged["passages"][0]["text"] = "Fabricated supplier agreement absent from filing"
    with pytest.raises(f["repository"].EvidenceConflict):
        f["repository"].store_filing(forged)
    assert f["repository"].get_filing(forged["filing_id"]) is None


@pytest.mark.parametrize("status", ["announced_planned", "terminated", "unknown"])
def test_live_approved_nonongoing_relationship_excluded_from_ongoing_graph(live_evidence, status):
    f = live_evidence
    f["repository"].store_filing(f["filing"])
    row = f["observation"](status)
    f["repository"].store_observation(row)
    f["repository"].append_review(row["observation_id"], f["review"]())
    assert own_relationships(f) == []


@pytest.mark.parametrize("valid_from,valid_to", [("2099-01-01", None), (None, "2020-01-01")])
def test_live_approved_outside_stated_interval_excluded_from_graph(live_evidence, valid_from, valid_to):
    f = live_evidence
    f["repository"].store_filing(f["filing"])
    row = {**f["observation"](), "valid_from": valid_from, "valid_to": valid_to}
    f["repository"].store_observation(row)
    f["repository"].append_review(row["observation_id"], f["review"]())
    assert own_relationships(f) == []


def test_live_deleted_mapped_entity_hides_edge_without_deleting_audit(live_evidence):
    f = live_evidence
    row = store_claim(f)
    f["repository"].append_review(row["observation_id"], f["review"]())
    assert len(own_relationships(f)) == 1
    f["query"]("MATCH (e:Entity {id:$id}) DETACH DELETE e", id=f["entities"][0])
    assert own_relationships(f) == []
    current = f["repository"].get_observation(row["observation_id"])
    assert current["version"] == 1 and len(current["reviews"]) == 1


def test_live_missing_entity_or_self_mapping_cannot_approve(live_evidence):
    f = live_evidence
    row = store_claim(f)
    with pytest.raises(f["repository"].MissingEvidenceEntity):
        f["repository"].append_review(row["observation_id"], f["review"](customer_entity_id="missing-" + uuid.uuid4().hex))
    with pytest.raises(f["repository"].EvidenceConflict):
        f["repository"].append_review(row["observation_id"], f["review"](customer_entity_id=f["entities"][0]))
    assert f["repository"].get_observation(row["observation_id"])["version"] == 0


def test_live_concurrent_reviews_use_compare_and_swap_and_keep_single_winner(live_evidence):
    f = live_evidence
    row = store_claim(f)
    barrier = threading.Barrier(2)

    def review():
        barrier.wait(timeout=10)
        try:
            return ("success", f["repository"].append_review(row["observation_id"], f["review"]())["version"])
        except f["repository"].EvidenceConflict:
            return ("conflict", None)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: review(), range(2)))
    assert sorted(status for status, _ in outcomes) == ["conflict", "success"]
    current = f["repository"].get_observation(row["observation_id"])
    assert current["version"] == 1 and len(current["reviews"]) == 1


def test_live_review_transaction_rollback_restores_previous_snapshot(live_evidence, monkeypatch):
    f = live_evidence
    row = store_claim(f)
    before = f["repository"].get_observation(row["observation_id"])
    original = f["connection"].write_transaction

    def abort_after_callback(callback):
        def rollback(tx):
            callback(tx)
            raise RuntimeError("Synthetic SEC transaction rollback")
        return original(rollback)

    monkeypatch.setattr(f["connection"], "write_transaction", abort_after_callback)
    with pytest.raises(RuntimeError, match="Synthetic SEC transaction rollback"):
        f["repository"].append_review(row["observation_id"], f["review"]())
    assert f["repository"].get_observation(row["observation_id"]) == before
    assert own_relationships(f) == []
