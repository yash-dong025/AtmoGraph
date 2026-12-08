"""Independent API/service checks with explicit mocked SEC and persistence boundaries."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib

from fastapi.testclient import TestClient
import pytest


BASE = "/api/v1/supplier-evidence"


def canonical_filing():
    text = "Parts Company supplies Buyer Company under a component agreement.\n\nThis is a synthetic SEC boundary fixture."
    content_hash = hashlib.sha256(b"synthetic original body").hexdigest()
    filing_id = "secfiling_" + hashlib.sha256(f"0000320193:0000320193-26-000001:qa-20260101.htm:{content_hash}".encode("ascii")).hexdigest()
    return {
        "filing_id": filing_id,
        "cik": "0000320193", "company_name": "Synthetic QA Issuer",
        "accession": "0000320193-26-000001", "form": "10-K", "filing_date": "2026-01-02",
        "report_date": "2026-01-01", "primary_document": "qa-20260101.htm",
        "acceptance_datetime": None,
        "source_url": "https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/qa-20260101.htm",
        "filing_metadata_fetched_at": "2026-12-08T12:00:00+00:00",
        "content_sha256": content_hash,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text,
        "text_truncated": False, "retrieved_at": "2026-12-08T12:00:01+00:00", "cached": False, "warnings": [],
    }


@pytest.fixture
def boundary(monkeypatch):
    service = importlib.import_module("app.services.supplier_evidence_service")
    repository = importlib.import_module("app.repositories.supplier_evidence_repository")
    sec = importlib.import_module("app.services.sec_client")
    app = importlib.import_module("app.main").app
    filings, observations, calls, extra_passages = {}, {}, [], {}

    def store_filing(record):
        calls.append(("store_filing", deepcopy(record)))
        filings[record["filing_id"]] = deepcopy(record)
        return deepcopy(record)

    def store_observation(record):
        calls.append(("store_observation", deepcopy(record)))
        stored = {**deepcopy(record), "version": 0, "review_status": "pending", "reviews": []}
        observations[record["observation_id"]] = stored
        return deepcopy(stored)

    def get_passage(filing_id, passage_id):
        stored = filings.get(filing_id)
        if stored is None:
            return None
        return deepcopy(next((p for p in [*stored["passages"], *extra_passages.get(filing_id, [])] if p["id"] == passage_id), None))

    def add_passages(filing_id, passages):
        existing = extra_passages.setdefault(filing_id, [])
        ids = {p["id"] for p in existing}
        existing.extend(deepcopy(p) for p in passages if p["id"] not in ids)
        return deepcopy(passages)

    monkeypatch.setattr(sec, "get_filing", lambda *args, **kwargs: canonical_filing())
    monkeypatch.setattr(repository, "store_filing", store_filing)
    monkeypatch.setattr(repository, "get_filing", lambda key: deepcopy(filings.get(key)))
    monkeypatch.setattr(repository, "get_passage", get_passage)
    monkeypatch.setattr(repository, "add_passages", add_passages)
    monkeypatch.setattr(repository, "store_observation", store_observation)
    monkeypatch.setattr(repository, "get_observation", lambda key: deepcopy(observations.get(key)))
    with TestClient(app) as client:
        yield {"client": client, "service": service, "repository": repository, "sec": sec,
               "filings": filings, "observations": observations, "calls": calls}


def import_document(boundary):
    result = boundary["client"].post(BASE + "/sec/filings/import", json={"cik": "320193", "accession": "0000320193-26-000001"})
    assert result.status_code in {200, 201}, result.text
    return result.json()


def observation_payload(filing):
    return {"filing_id": filing["filing_id"], "passage_id": filing["passages"][0]["id"],
            "supplier_name": "Parts Company", "customer_name": "Buyer Company",
            "relationship_status": "reported_ongoing", "scope": "Synthetic component supply disclosure",
            "valid_from": None, "valid_to": None}


def test_sec_import_preserves_source_and_exact_canonical_passage_spans(boundary):
    result = import_document(boundary)
    raw = canonical_filing()
    assert result["source_url"] == raw["source_url"]
    assert result["content_sha256"] == raw["content_sha256"]
    assert result["retrieved_at"] == raw["retrieved_at"]
    assert "text" not in result
    for passage in result["passages"]:
        assert raw["text"][passage["start_char"]:passage["end_char"]] == passage["text"]
    assert [name for name, _ in boundary["calls"]] == ["store_filing"]


def test_observation_is_pending_source_bound_and_not_risk_prediction(boundary):
    filing = import_document(boundary)
    result = boundary["client"].post(BASE + "/observations", json=observation_payload(filing))
    assert result.status_code in {200, 201}, result.text
    row = result.json()
    passage = filing["passages"][0]
    assert row["evidence"] == passage["text"]
    assert row["source_url"] == filing["source_url"]
    assert row["content_sha256"] == filing["content_sha256"]
    assert row["review_status"] == "pending" and row["version"] == 0
    assert row["reviews"] == []
    for field in ["risk_score", "risk_probability", "predicted_delay_days", "link_score"]:
        assert field not in row
    assert row["valid_from"] is None and row["valid_to"] is None


@pytest.mark.parametrize("field,value", [
    ("supplier_name", "Nonexistent Supplier"), ("customer_name", "Absent Buyer"),
    ("passage_id", "secpass_" + "0" * 64),
])
def test_observation_requires_exact_names_in_selected_canonical_passage(boundary, field, value):
    filing = import_document(boundary)
    payload = observation_payload(filing)
    payload[field] = value
    response = boundary["client"].post(BASE + "/observations", json=payload)
    assert response.status_code in {400, 404, 422}
    assert not boundary["observations"]


@pytest.mark.parametrize("field,value", [
    ("evidence", "Injected fabricated passage"), ("source_url", "https://evil.com"),
    ("content_sha256", "f" * 64), ("review_status", "approved"), ("risk_score", 99),
])
def test_caller_cannot_override_canonical_evidence_or_auto_approve(boundary, field, value):
    filing = import_document(boundary)
    payload = {**observation_payload(filing), field: value}
    response = boundary["client"].post(BASE + "/observations", json=payload)
    assert response.status_code == 422
    assert not boundary["observations"]


def test_missing_filing_returns_404_and_does_not_write(boundary):
    payload = observation_payload({"filing_id": "secfiling_" + "0" * 64, "passages": [{"id": "secpass_" + "0" * 64}]})
    result = boundary["client"].post(BASE + "/observations", json=payload)
    assert result.status_code == 404
    assert boundary["calls"] == []


@pytest.mark.parametrize("payload", [
    {"cik": "320193", "accession": "0000320193-26-000001", "url": "https://evil.com"},
    {"cik": "320193/../../x", "accession": "0000320193-26-000001"},
    {"cik": "320193", "accession": "../../passwd"},
])
def test_import_rejects_untrusted_urls_and_malformed_identity_before_sec(boundary, monkeypatch, payload):
    monkeypatch.setattr(boundary["sec"], "get_filing", lambda *args, **kwargs: pytest.fail("Invalid import must not contact SEC"))
    assert boundary["client"].post(BASE + "/sec/filings/import", json=payload).status_code == 422
    assert boundary["calls"] == []


@pytest.mark.parametrize("change", [
    {"expected_version": -1}, {"expected_version": True}, {"decision": "approved", "supplier_entity_id": None},
    {"decision": "approved", "customer_entity_id": "same", "supplier_entity_id": "same"},
    {"decision": "approved", "identity_notes": "short"}, {"decision": "arbitrary"}, {"risk_score": 90},
])
def test_review_validation_rejects_invalid_cas_or_identity_payload(boundary, monkeypatch, change):
    payload = {"expected_version": 0, "decision": "approved", "reviewer": "Synthetic QA reviewer", "reviewer_kind": "agent",
               "reason": "Evidence and legal identities checked for unit test.",
               "supplier_entity_id": "supplier", "customer_entity_id": "customer",
               "identity_notes": "Synthetic exact legal identity notes for both parties.", **change}
    monkeypatch.setattr(boundary["repository"], "append_review", lambda *args, **kwargs: pytest.fail("Invalid review must not write"))
    response = boundary["client"].post(BASE + "/observations/secobs_" + "0" * 64 + "/reviews", json=payload)
    assert response.status_code == 422


def test_valid_review_payload_reaches_repository_with_asserted_attribution(boundary, monkeypatch):
    filing = import_document(boundary)
    observation = boundary["client"].post(BASE + "/observations", json=observation_payload(filing)).json()
    calls = []
    payload = {"expected_version": 0, "decision": "approved", "reviewer": "Synthetic QA agent", "reviewer_kind": "agent",
               "reason": "Synthetic legal entity mapping reviewed for unit test.", "supplier_entity_id": "supplier",
               "customer_entity_id": "customer", "identity_notes": "Synthetic identity mapping notes for supplier and customer."}

    def append_review(key, body):
        calls.append((key, body))
        review = {**body, "version": 1, "observation_id": key, "review_id": key + ":review:1", "reviewed_at": "2026-12-08T12:00:02+00:00"}
        return {**observation, "version": 1, "review_status": "approved", "reviews": [review]}

    monkeypatch.setattr(boundary["repository"], "append_review", append_review)
    response = boundary["client"].post(BASE + "/observations/" + observation["observation_id"] + "/reviews", json=payload)
    assert response.status_code == 200, response.text
    assert calls == [(observation["observation_id"], payload)]
    assert response.json()["reviews"][0]["reviewer_kind"] == "agent"


@pytest.mark.parametrize("exception_name,status", [("EvidenceConflict", 409), ("EvidenceNotFound", 404), ("MissingEvidenceEntity", 404)])
def test_review_repository_conflicts_and_missing_entities_have_clear_http_status(boundary, monkeypatch, exception_name, status):
    payload = {"expected_version": 0, "decision": "approved", "reviewer": "Synthetic QA agent", "reviewer_kind": "agent",
               "reason": "Synthetic mapping review for HTTP error handling.", "supplier_entity_id": "supplier",
               "customer_entity_id": "customer", "identity_notes": "Synthetic explicit legal identity mapping notes for both companies."}
    def fail(*args, **kwargs):
        raise getattr(boundary["repository"], exception_name)("Synthetic evidence boundary failure")
    monkeypatch.setattr(boundary["repository"], "append_review", fail)
    response = boundary["client"].post(BASE + "/observations/secobs_" + "0" * 64 + "/reviews", json=payload)
    assert response.status_code == status
    assert response.json()["detail"] == "Synthetic evidence boundary failure"


def test_canonical_filer_context_can_supply_customer_role_without_inserting_name(boundary):
    filing = import_document(boundary)
    payload = {**observation_payload(filing), "customer_name": canonical_filing()["company_name"]}
    response = boundary["client"].post(BASE + "/observations", json=payload)
    assert response.status_code in {200, 201}, response.text
    result = response.json()
    assert result["filer_context_role"] == "customer"
    assert result["customer_name"] not in result["evidence"]
    assert result["evidence"] == filing["passages"][0]["text"]


def test_substring_issuer_name_cannot_be_used_as_filer_context(boundary):
    filing = import_document(boundary)
    payload = {**observation_payload(filing), "customer_name": "Synthetic QA"}
    response = boundary["client"].post(BASE + "/observations", json=payload)
    assert response.status_code == 422
    assert boundary["observations"] == {}


@pytest.mark.parametrize("field,value", [
    ("cik", "0000000999"), ("accession", "0000320193-26-000002"),
    ("source_url", "https://evil.com/substituted.htm"),
    ("filing_id", "secfiling_" + "f" * 64),
])
def test_sec_result_substitution_is_rejected_before_persistence(boundary, monkeypatch, field, value):
    wrong = {**canonical_filing(), field: value}
    monkeypatch.setattr(boundary["sec"], "get_filing", lambda *args, **kwargs: wrong)
    response = boundary["client"].post(BASE + "/sec/filings/import", json={"cik": "320193", "accession": "0000320193-26-000001"})
    assert response.status_code == 502
    assert boundary["calls"] == []


def test_missing_sec_contact_returns_503_without_persistence(boundary, monkeypatch):
    def fail(*args, **kwargs):
        raise boundary["sec"].SECConfigurationError("private configuration detail")
    monkeypatch.setattr(boundary["sec"], "get_filing", fail)
    response = boundary["client"].post(BASE + "/sec/filings/import", json={"cik": "320193", "accession": "0000320193-26-000001"})
    assert response.status_code == 503
    assert "private configuration detail" not in response.text
    assert boundary["calls"] == []


def test_search_finds_late_canonical_passage_and_allows_source_bound_observation(boundary, monkeypatch):
    raw = canonical_filing()
    raw["text"] = "\n".join([f"Supplier checkpoint {i:02d} provides ordinary disclosures." for i in range(55)]) + "\nLate Supplier supplies Buyer Company under a disclosed agreement."
    raw["text_sha256"] = hashlib.sha256(raw["text"].encode()).hexdigest()
    monkeypatch.setattr(boundary["sec"], "get_filing", lambda *args, **kwargs: deepcopy(raw))
    filing = import_document(boundary)
    assert len(filing["passages"]) == 50
    assert all("Late Supplier" not in p["text"] for p in filing["passages"])
    before = deepcopy(boundary["filings"][filing["filing_id"]])
    url = BASE + "/filings/" + filing["filing_id"] + "/passages/search"
    found = boundary["client"].post(url, json={"term": "Late Supplier", "limit": 2})
    assert found.status_code == 200, found.text
    passage = found.json()["items"][0]
    assert "Late Supplier" in passage["text"]
    assert raw["text"][passage["start_char"]:passage["end_char"]] == passage["text"]
    assert boundary["filings"][filing["filing_id"]] == before
    payload = {**observation_payload(filing), "passage_id": passage["id"], "supplier_name": "Late Supplier"}
    response = boundary["client"].post(BASE + "/observations", json=payload)
    assert response.status_code in {200, 201}, response.text
    assert response.json()["evidence"] == passage["text"]


@pytest.mark.parametrize("term", [".*", "(a+)+$", "not-present; MATCH (n) DELETE n"])
def test_passage_search_treats_user_term_as_literal(boundary, term):
    filing = import_document(boundary)
    response = boundary["client"].post(BASE + "/filings/" + filing["filing_id"] + "/passages/search", json={"term": term, "limit": 2})
    assert response.status_code == 200
    assert response.json()["items"] == []


@pytest.mark.parametrize("payload", [{"term": "x"}, {"term": "x" * 101}, {"term": "supplier", "limit": 21}, {"term": "supplier", "limit": True}, {"term": "supplier", "text": "injected source"}])
def test_passage_search_bounds_and_unknown_fields_are_rejected(boundary, payload):
    filing = import_document(boundary)
    assert boundary["client"].post(BASE + "/filings/" + filing["filing_id"] + "/passages/search", json=payload).status_code == 422


def test_openapi_exposes_typed_evidence_schema_without_risk_prediction(boundary):
    schema = boundary["client"].get("/openapi.json").json()
    responses = schema["paths"][BASE + "/observations"]["post"]["responses"]
    assert responses["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/ObservationResponse")
    observation = schema["components"]["schemas"]["ObservationResponse"]
    assert observation["additionalProperties"] is False
    assert {"evidence", "version", "review_status", "reviews", "filer_context_role"} <= set(observation["required"])
    assert not {"risk_probability", "risk_score", "predicted_delay_days"} & set(observation["properties"])
    assert "reviewer_kind" in schema["components"]["schemas"]["ReviewCreate"]["required"]


def test_pending_and_reviewed_graph_endpoints_are_separate_from_research_graph(boundary, monkeypatch):
    monkeypatch.setattr(boundary["repository"], "reviewed_relationships", lambda *args, **kwargs: [])
    relations = boundary["client"].get(BASE + "/relationships")
    assert relations.status_code == 200
    assert relations.json()["items"] == []
    graph = boundary["client"].get(BASE + "/graph")
    assert graph.status_code == 200
    result = graph.json()
    assert result["view"] == "reviewed_sec_disclosures" and result["edges"] == []
    assert result["warnings"]
    assert "risk_score" not in result
