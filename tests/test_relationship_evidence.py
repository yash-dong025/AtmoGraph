"""Independent checks for offline relationship evidence; no live ingestion is claimed."""
from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
AS_OF = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)


@pytest.fixture
def evidence():
    spec = importlib.util.spec_from_file_location("qa_relationship_evidence", ROOT / "scripts/prepare_relationship_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fact():
    return {
        "supplier_name": "Parts Company",
        "customer_name": "Buyer Company",
        "direction": "SUPPLIES_TO",
        "publisher": "Buyer Company",
        "source_kind": "issuer_announcement",
        "source_url": "https://www.example.com/company/supplier-announcement",
        "source_published_on": "2025-04-01",
        "retrieved_at": "2026-12-08T11:00:00Z",
        "summary": "Supplier and customer announced a component supply agreement.",
        "source_locator": "Announcement paragraph 2",
        "reuse_status": "not_established",
        "relationship_status": "reported_ongoing",
        "scope": "Component supply agreement; quantities undisclosed.",
        "period_start": None,
        "period_end": None,
        "valid_from": None,
        "valid_to": None,
        "review_status": "pending",
    }


def write_bundle(path, facts):
    path.write_text(json.dumps({"schema_version": 1, "observations": facts}), encoding="utf-8")
    return path


def write_nodes(path, rows):
    fields = ["company_id", "company_name", "name_variants", "source_dataset", "name_is_anonymised"]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({"source_dataset": "sampoq", "name_is_anonymised": "", **row})
    return path


def preview(evidence, fact, index):
    return evidence.build_preview([evidence.validate_observation(fact, AS_OF)], index, AS_OF)


def test_real_seed_has_four_source_backed_unreviewed_observations(evidence):
    rows = evidence.load_observations(ROOT / "backend/data/relationship_observations.json", AS_OF)
    assert len(rows) == 4
    assert len({row["observation_id"] for row in rows}) == 4
    for row in rows:
        assert row["source_url"].startswith("https://")
        assert row["publisher"] and row["source_locator"] and row["scope"]
        assert row["review_status"] == "pending"
        assert row["source_published_on"] <= AS_OF.date().isoformat()
        assert row["valid_from"] is None and row["valid_to"] is None
        assert "risk_score" not in row and "link_score" not in row


def test_exact_aliases_resolve_unique_ids_without_fuzzy_matching(evidence, fact, tmp_path):
    nodes = write_nodes(tmp_path / "nodes.csv", [
        {"company_id": "sampoq:supplier", "company_name": "Parts Holdings", "name_variants": "Parts Company | Parts Incorporated"},
        {"company_id": "sampoq:buyer", "company_name": "Buyer Company"},
    ])
    index = evidence.load_node_index(nodes)
    fact["supplier_name"] = "  PARTS   company "
    result = preview(evidence, fact, index)
    item = result["items"][0]
    assert item["source_id"] == "sampoq:supplier"
    assert item["target_id"] == "sampoq:buyer"
    assert item["matching_status"] == "matched"
    fact["supplier_name"] = "Parts Compan"
    unknown = preview(evidence, fact, index)["items"][0]
    assert unknown["source_id"] is None
    assert unknown["matching_status"] == "needs_review"


def test_ambiguous_alias_keeps_candidates_without_inventing_identity(evidence, fact, tmp_path):
    nodes = write_nodes(tmp_path / "nodes.csv", [
        {"company_id": "sampoq:one", "company_name": "First Supplier", "name_variants": "Parts Company"},
        {"company_id": "sampoq:two", "company_name": "Second Supplier", "name_variants": "Parts Company"},
        {"company_id": "sampoq:buyer", "company_name": "Buyer Company"},
    ])
    item = preview(evidence, fact, evidence.load_node_index(nodes))["items"][0]
    assert set(item["supplier_candidates"]) == {"sampoq:one", "sampoq:two"}
    assert item["source_id"] is None
    assert item["target_id"] == "sampoq:buyer"
    assert item["matching_status"] == "needs_review"


@pytest.mark.parametrize("source,anonymous", [("anonnet", ""), ("ic_splc", ""), ("sampoq", "true"), ("sampoq", "1")])
def test_uneligible_or_anonymous_nodes_never_match(evidence, fact, tmp_path, source, anonymous):
    nodes = write_nodes(tmp_path / "nodes.csv", [
        {"company_id": "excluded", "company_name": "Parts Company", "source_dataset": source, "name_is_anonymised": anonymous},
        {"company_id": "sampoq:buyer", "company_name": "Buyer Company"},
    ])
    item = preview(evidence, fact, evidence.load_node_index(nodes))["items"][0]
    assert item["source_id"] is None
    assert item["supplier_candidates"] == []


def test_self_match_requires_review(evidence, fact):
    item = preview(evidence, fact, {"parts company": {"same"}, "buyer company": {"same"}})["items"][0]
    assert item["matching_status"] == "needs_review"
    assert item["reasons"]


@pytest.mark.parametrize("status", ["reported_ongoing", "announced_planned", "terminated", "unknown"])
def test_status_and_unknown_effective_dates_are_preserved(evidence, fact, status):
    fact["relationship_status"] = status
    item = preview(evidence, fact, {})["items"][0]
    assert item["relationship_status"] == status
    assert item["valid_from"] is None and item["valid_to"] is None
    assert item["review_status"] == "pending"


def test_timestamp_is_utc_and_publication_remains_date_precision(evidence, fact):
    fact["retrieved_at"] = "2026-12-08T16:30:00+05:30"
    row = evidence.validate_observation(fact, AS_OF)
    assert datetime.fromisoformat(row["retrieved_at"].replace("Z", "+00:00")) == datetime(2026, 12, 8, 11, tzinfo=timezone.utc)
    assert row["source_published_on"] == "2025-04-01"


@pytest.mark.parametrize("field,value", [
    ("source_published_on", "2025-02-30"),
    ("source_published_on", "2025-04-01T00:00:00Z"),
    ("source_published_on", "2026-12-09"),
    ("retrieved_at", "2026-12-08T12:00:01Z"),
    ("retrieved_at", "2026-12-08T11:00:00"),
    ("retrieved_at", "2026-12-08T11:00:00+00:60"),
    ("retrieved_at", "2026-12-08T11:00:00-01:60"),
    ("retrieved_at", "2024-01-01T00:00:00Z"),
    ("direction", "CUSTOMER_OF"),
    ("relationship_status", "verified_live"),
    ("review_status", "approved"),
    ("reuse_status", "public_means_free"),
    ("supplier_name", ""),
    ("summary", float("nan")),
    ("publisher", "Issuer\x00Injected"),
])
def test_invalid_observation_fields_fail_closed(evidence, fact, field, value):
    fact[field] = value
    with pytest.raises(ValueError):
        evidence.validate_observation(fact, AS_OF)


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "http://www.example.com/evidence", "javascript:alert(1)",
    "https://localhost/evidence", "https://127.0.0.1/evidence", "https://[::1]/evidence",
    "https://foo.localdomain/evidence", "https://foo.home.arpa/evidence",
    "https://192.168.1.1/evidence", "https://user:secret@example.com/evidence",
    "https://example.com\\@127.0.0.1/evidence", "https://example.com/\x00evidence",
])
def test_invalid_or_private_evidence_urls_rejected(evidence, fact, url):
    fact["source_url"] = url
    with pytest.raises(ValueError):
        evidence.validate_observation(fact, AS_OF)


@pytest.mark.parametrize("start,end", [("2025-05-01", "2025-04-01"), ("2025-02-30", "2025-04-01")])
def test_reporting_period_order_and_calendar_dates_checked(evidence, fact, start, end):
    fact.update(period_start=start, period_end=end)
    with pytest.raises(ValueError):
        evidence.validate_observation(fact, AS_OF)


def test_unknown_record_fields_rejected(evidence, fact):
    fact["risk_probability"] = 0.95
    with pytest.raises(ValueError):
        evidence.validate_observation(fact, AS_OF)


def test_refresh_deduplicates_without_changing_observation_identity(evidence, fact):
    first = evidence.validate_observation(fact, AS_OF)
    refreshed = copy.deepcopy(fact)
    refreshed["retrieved_at"] = "2026-12-08T11:30:00Z"
    second = evidence.validate_observation(refreshed, AS_OF)
    assert first["observation_id"] == second["observation_id"]
    result = evidence.build_preview([first, second], {}, AS_OF)
    assert len(result["items"]) == 1
    assert result["counts"]["duplicates"] == 1
    assert result["items"][0]["matching_status"] == "needs_review"
    assert result["items"][0]["supplier_candidates"] == []


def test_preview_explicitly_disclaims_live_graph_and_ml_changes(evidence, fact):
    result = preview(evidence, fact, {})
    for field in ["reviewed", "live_feed", "graph_written", "ml_context_updated"]:
        assert result[field] is False
    assert "risk_score" not in result and "risk_probability" not in result


@pytest.mark.parametrize("payload", [
    {"schema_version": 1, "observations": [], "extra": "unrecognized"},
    {"schema_version": True, "observations": []},
    {"schema_version": 2, "observations": []},
    {"schema_version": 1, "observations": "not a list"},
])
def test_bundle_shape_is_strict(evidence, tmp_path, payload):
    path = tmp_path / "facts.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        evidence.load_observations(path, AS_OF)


def test_excessive_record_count_rejected(evidence, fact, tmp_path):
    path = write_bundle(tmp_path / "facts.json", [fact] * 1001)
    with pytest.raises(ValueError):
        evidence.load_observations(path, AS_OF)


def test_input_larger_than_two_mib_rejected_before_json_parse(evidence, tmp_path):
    path = tmp_path / "oversized.json"
    path.write_bytes(b" " * (2 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="exceeds"):
        evidence.load_observations(path, AS_OF)


@pytest.mark.parametrize("content", [
    b'{"schema_version":1,"schema_version":1,"observations":[]}',
    b'{"schema_version":1,"observations":NaN}',
    b'{"schema_version":1,"observations":Infinity}',
    b'{"schema_version":1,"observations":[]\xff}',
    b"[" * 1500 + b"]" * 1500,
])
def test_malformed_duplicate_nonfinite_or_nested_json_rejected(evidence, tmp_path, content):
    path = tmp_path / "invalid.json"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        evidence.load_observations(path, AS_OF)


@pytest.mark.parametrize("field,value", [
    ("summary", "x" * 501),
    ("source_url", "https://example.com/" + "x" * 2049),
    ("source_url", "https://example.com/%00injected"),
    ("source_url", "https://example.com:8080/evidence"),
    ("source_url", "https://example.com/evidence\nInjected: true"),
])
def test_field_bounds_and_encoded_injection_rejected(evidence, fact, field, value):
    fact[field] = value
    with pytest.raises(ValueError):
        evidence.validate_observation(fact, AS_OF)


def test_preview_revalidates_records_and_recomputes_untrusted_identity(evidence, fact):
    row = evidence.validate_observation(fact, AS_OF)
    valid_id = row["observation_id"]
    row["observation_id"] = "forged-id"
    result = evidence.build_preview([row], {}, AS_OF)
    assert result["items"][0]["observation_id"] == valid_id
    row["risk_score"] = 99
    with pytest.raises(ValueError):
        evidence.build_preview([row], {}, AS_OF)


def test_planned_effective_date_can_be_future_without_becoming_ongoing(evidence, fact):
    fact.update(relationship_status="announced_planned", valid_from="2027-01-01")
    item = preview(evidence, fact, {})["items"][0]
    assert item["valid_from"] == "2027-01-01"
    assert item["relationship_status"] == "announced_planned"
    assert item["review_status"] == "pending"


def test_naive_assessment_timestamp_is_rejected(evidence, fact):
    with pytest.raises(ValueError, match="timezone"):
        evidence.validate_observation(fact, AS_OF.replace(tzinfo=None))


def test_conflicting_names_for_one_node_id_rejected(evidence, tmp_path):
    path = write_nodes(tmp_path / "nodes.csv", [
        {"company_id": "sampoq:same", "company_name": "First Company"},
        {"company_id": "sampoq:same", "company_name": "Different Company"},
    ])
    with pytest.raises(ValueError, match="conflicting"):
        evidence.load_node_index(path)


@pytest.mark.parametrize("field,value", [
    ("name_is_anonymised", "maybe"),
    ("company_id", "sampoq:bad id"),
    ("company_name", "Name\x00Injection"),
])
def test_invalid_graph_identity_metadata_rejected(evidence, tmp_path, field, value):
    path = write_nodes(tmp_path / "nodes.csv", [{"company_id": "sampoq:company", "company_name": "Company", field: value}])
    with pytest.raises(ValueError):
        evidence.load_node_index(path)


def test_cli_errors_exit_two_without_traceback_or_output_file(tmp_path):
    path = tmp_path / "malformed.json"
    path.write_text("{broken-json", encoding="utf-8")
    before = set(tmp_path.iterdir())
    run = subprocess.run([sys.executable, str(ROOT / "scripts/prepare_relationship_evidence.py"), "--input", str(path)], cwd=tmp_path, text=True, capture_output=True, check=False)
    assert run.returncode == 2
    assert run.stdout == ""
    assert run.stderr and "Traceback" not in run.stderr
    assert set(tmp_path.iterdir()) == before


def test_cli_success_has_no_network_or_file_writes(evidence, fact, tmp_path, monkeypatch, capsys):
    facts = write_bundle(tmp_path / "facts.json", [fact])
    nodes = write_nodes(tmp_path / "nodes.csv", [{"company_id": "sampoq:buyer", "company_name": "Buyer Company"}])
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    def forbidden(*args, **kwargs):
        pytest.fail("Offline preview must not open network connections")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    assert evidence.main(["--input", str(facts), "--nodes", str(nodes), "--as-of", AS_OF.isoformat()]) == 0
    output = capsys.readouterr()
    assert output.err == ""
    result = json.loads(output.out)
    assert result["graph_written"] is False
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_cli_as_of_before_source_publication_rejects(evidence, fact, tmp_path, capsys):
    path = write_bundle(tmp_path / "facts.json", [fact])
    assert evidence.main(["--input", str(path), "--as-of", "2024-12-08T12:00:00Z"]) == 2
    output = capsys.readouterr()
    assert output.out == "" and "Traceback" not in output.err
