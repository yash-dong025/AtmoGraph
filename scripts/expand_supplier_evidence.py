#!/usr/bin/env python3
"""Preview or explicitly apply a hash-pinned, previously reviewed SEC manifest.

Preview performs GET requests only. Applying may import missing source files,
then preflights every claim before adopting entities or recording reviews.
Separate HTTP writes are not one transaction; failures report completed writes.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

import httpx

ROOT = Path(__file__).resolve().parents[1]
MAX_MANIFEST_BYTES = 128 * 1024
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MANIFEST_FIELDS = {"schema_version", "prepared_at", "review_basis", "sources", "entities", "cases"}
SOURCE_FIELDS = {"key", "cik", "accession", "primary_document", "filing_id", "content_sha256", "text_sha256", "filing_date", "report_date", "acceptance_datetime", "company_name"}
ENTITY_FIELDS = {"entity_id", "expected_cik", "canonical_name"}
CASE_FIELDS = {"case_id", "source_key", "passage_id", "start_char", "end_char", "passage_sha256", "search_term", "anchors", "supplier_entity_id", "customer_entity_id", "supplier_name", "customer_name", "relationship_status", "scope", "valid_from", "valid_to", "identity_notes", "review_reason"}


class ExpansionError(ValueError):
    def __init__(self, message, *, report=None):
        super().__init__(message)
        self.report = report


def _object(value, fields, label):
    if not isinstance(value, dict) or set(value) != fields:
        raise ExpansionError(f"{label} fields do not match the pinned manifest schema")


def _text(value, label, maximum=200, minimum=1):
    if (not isinstance(value, str) or not minimum <= len(value.strip()) <= maximum
            or any(unicodedata.category(char).startswith("C") for char in value)):
        raise ExpansionError(f"Invalid {label}")
    return value.strip()


def _matches(value, pattern, label):
    value = _text(value, label, 200)
    if not re.fullmatch(pattern, value, re.ASCII):
        raise ExpansionError(f"Invalid {label}")
    return value


def _cik(value):
    value = _matches(value, r"[0-9]{1,10}", "CIK")
    if int(value) == 0:
        raise ExpansionError("CIK must not be zero")
    return value.zfill(10)


def _date(value, label, nullable=False):
    if nullable and value is None:
        return None
    value = _matches(value, r"[0-9]{4}-[0-9]{2}-[0-9]{2}", label)
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        raise ExpansionError(f"Invalid {label}") from None


def _timestamp(value, label, nullable=False):
    if nullable and value is None:
        return None
    value = _text(value, label, 40)
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})", value):
        raise ExpansionError(f"Invalid {label}")
    if value[-1] != "Z" and (int(value[-5:-3]) > 23 or int(value[-2:]) > 59):
        raise ExpansionError(f"Invalid {label}")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError):
        raise ExpansionError(f"Invalid {label}") from None


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ExpansionError("Duplicate JSON keys are not allowed")
        result[key] = value
    return result


def _reject_constant(value):
    raise ExpansionError("Non-finite JSON numbers are not allowed")


def _json(content):
    try:
        if isinstance(content, bytes):
            content = content.decode("utf-8")
        return json.loads(content, object_pairs_hook=_json_pairs, parse_constant=_reject_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        if isinstance(exc, ExpansionError):
            raise
        raise ExpansionError("Invalid bounded UTF-8 JSON") from None


def validate_manifest(raw):
    _object(raw, MANIFEST_FIELDS, "Manifest")
    if type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
        raise ExpansionError("Manifest schema_version must be 1")
    result = {"schema_version": 1, "prepared_at": _timestamp(raw["prepared_at"], "prepared_at"),
              "review_basis": _text(raw["review_basis"], "review_basis", 2000, 20)}
    for name, maximum in (("sources", 5), ("entities", 40), ("cases", 20)):
        if not isinstance(raw[name], list) or not 1 <= len(raw[name]) <= maximum:
            raise ExpansionError(f"Manifest {name} must contain 1 to {maximum} records")
    sources = []
    for raw_source in raw["sources"]:
        _object(raw_source, SOURCE_FIELDS, "Source")
        source = {"key": _matches(raw_source["key"], r"[A-Za-z0-9_-]{1,80}", "source key"),
                  "cik": _cik(raw_source["cik"]),
                  "accession": _matches(raw_source["accession"], r"[0-9]{10}-[0-9]{2}-[0-9]{6}", "accession"),
                  "primary_document": _matches(raw_source["primary_document"], r"[A-Za-z0-9][A-Za-z0-9_.-]*\.(?:html|htm)", "primary document"),
                  "company_name": _text(raw_source["company_name"], "company name", 500)}
        if ".." in source["primary_document"]:
            raise ExpansionError("Primary document must be one canonical filename")
        for field in ("content_sha256", "text_sha256"):
            source[field] = _matches(raw_source[field], r"[0-9a-f]{64}", field)
        source["filing_id"] = _matches(raw_source["filing_id"], r"secfiling_[0-9a-f]{64}", "filing ID")
        expected = "secfiling_" + hashlib.sha256(f"{source['cik']}:{source['accession']}:{source['primary_document']}:{source['content_sha256']}".encode("ascii")).hexdigest()
        if source["filing_id"] != expected:
            raise ExpansionError("Pinned filing ID does not match its canonical source fingerprint")
        source["filing_date"] = _date(raw_source["filing_date"], "filing date")
        source["report_date"] = _date(raw_source["report_date"], "report date", True)
        source["acceptance_datetime"] = _timestamp(raw_source["acceptance_datetime"], "acceptance timestamp", True)
        sources.append(source)
    entities = []
    for raw_entity in raw["entities"]:
        _object(raw_entity, ENTITY_FIELDS, "Entity")
        entities.append({"entity_id": _matches(raw_entity["entity_id"], r"sampoq:[A-Za-z0-9_.:-]{1,190}", "entity ID"),
                         "expected_cik": None if raw_entity["expected_cik"] is None else _cik(raw_entity["expected_cik"]),
                         "canonical_name": _text(raw_entity["canonical_name"], "canonical name", 500)})
    source_keys = {source["key"] for source in sources}
    entity_ids = {entity["entity_id"] for entity in entities}
    if len(source_keys) != len(sources) or len(entity_ids) != len(entities):
        raise ExpansionError("Duplicate source keys or entity IDs are not allowed")
    if len({source["filing_id"] for source in sources}) != len(sources):
        raise ExpansionError("Duplicate pinned filing versions are not allowed")
    cases = []
    for raw_case in raw["cases"]:
        _object(raw_case, CASE_FIELDS, "Case")
        case = {field: _text(raw_case[field], field, maximum, minimum) for field, maximum, minimum in (
            ("case_id", 80, 1), ("source_key", 80, 1), ("supplier_entity_id", 200, 1), ("customer_entity_id", 200, 1),
            ("supplier_name", 200, 1), ("customer_name", 200, 1), ("scope", 2000, 10),
            ("identity_notes", 2000, 20), ("review_reason", 2000, 10), ("search_term", 100, 2))}
        _matches(case["case_id"], r"[A-Za-z0-9_-]{1,80}", "case ID")
        if case["source_key"] not in source_keys or not {case["supplier_entity_id"], case["customer_entity_id"]}.issubset(entity_ids):
            raise ExpansionError("Case references an unknown source or entity")
        if case["supplier_entity_id"] == case["customer_entity_id"] or _normal(case["supplier_name"]) == _normal(case["customer_name"]):
            raise ExpansionError("A relationship must connect two different parties")
        case["relationship_status"] = _text(raw_case["relationship_status"], "relationship status", 50)
        if case["relationship_status"] not in {"reported_ongoing", "announced_planned"}:
            raise ExpansionError("Expansion accepts only explicitly reviewed ongoing or planned claims")
        case["passage_id"] = _matches(raw_case["passage_id"], r"secpass_[0-9a-f]{64}", "passage ID")
        case["passage_sha256"] = _matches(raw_case["passage_sha256"], r"[0-9a-f]{64}", "passage fingerprint")
        start, end = raw_case["start_char"], raw_case["end_char"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end or end - start > 1500:
            raise ExpansionError("Pinned passage offsets must identify at most 1500 characters")
        case.update(start_char=start, end_char=end)
        anchors = raw_case["anchors"]
        if not isinstance(anchors, list) or not 1 <= len(anchors) <= 8:
            raise ExpansionError("Cases require 1 to 8 short source anchors")
        case["anchors"] = [_text(anchor, "source anchor", 80, 2) for anchor in anchors]
        if any(len(anchor.split()) > 12 for anchor in case["anchors"]):
            raise ExpansionError("Source anchors must remain short")
        for field in ("valid_from", "valid_to"):
            case[field] = _date(raw_case[field], field, True)
        if case["valid_from"] and case["valid_to"] and case["valid_from"] > case["valid_to"]:
            raise ExpansionError("Relationship validity dates are reversed")
        cases.append(case)
    if len({case["case_id"] for case in cases}) != len(cases) or len({(case["source_key"], case["supplier_entity_id"], case["customer_entity_id"]) for case in cases}) != len(cases):
        raise ExpansionError("Duplicate cases or directed source relationships are not allowed")
    if {case["source_key"] for case in cases} != source_keys or {case[field] for case in cases for field in ("supplier_entity_id", "customer_entity_id")} != entity_ids:
        raise ExpansionError("Unused sources or entities are not allowed")
    return {**result, "sources": sources, "entities": entities, "cases": cases}


def load_manifest(path):
    with Path(path).open("rb") as stream:
        content = stream.read(MAX_MANIFEST_BYTES + 1)
    if len(content) > MAX_MANIFEST_BYTES:
        raise ExpansionError("Expansion manifest exceeds its size bound")
    return validate_manifest(_json(content))


def _normal(value):
    return " ".join(value.casefold().split())


def _base_url(value):
    try:
        url = httpx.URL(value)
    except (httpx.InvalidURL, TypeError, ValueError):
        raise ExpansionError("Invalid local backend URL") from None
    if (url.scheme != "http" or url.host not in {"127.0.0.1", "localhost"} or url.port != 8010
            or url.username or url.password or url.path not in {"", "/"} or url.query or url.fragment):
        raise ExpansionError("Expansion requires the local HTTP backend on localhost or 127.0.0.1 port 8010")
    return url


def _request(client, method, path, *, payload=None, missing=False):
    try:
        with client.stream(method, path, json=payload, follow_redirects=False, timeout=60) as response:
            if missing and response.status_code == 404:
                return None
            if response.status_code not in {200, 201}:
                raise ExpansionError(f"Backend rejected {method} {path} (HTTP {response.status_code}); no substitute evidence was used")
            data, size = [], 0
            for chunk in response.iter_bytes(chunk_size=65536):
                size += len(chunk)
                if size > MAX_RESPONSE_BYTES:
                    raise ExpansionError("Backend evidence response exceeds its size bound")
                data.append(chunk)
            return _json(b"".join(data))
    except httpx.HTTPError:
        raise ExpansionError("Local backend request failed; completed writes may remain and must be reviewed") from None


def _write(client, path, payload, report, action, target):
    attempt = {"action": action, "target": target, "outcome": "unknown"}
    report["write_attempts"].append(attempt)
    result = _request(client, "POST", path, payload=payload)
    attempt["outcome"] = "response_received"
    return result, attempt


def _canonical_entities(manifest, nodes_path, mapping_path):
    requested = {entity["entity_id"]: entity for entity in manifest["entities"]}
    found = {}
    for path in (Path(nodes_path), Path(mapping_path)):
        if path.stat().st_size > 64 * 1024 * 1024:
            raise ExpansionError("Canonical dataset identity input exceeds its size bound")
    with Path(nodes_path).open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        for number, row in enumerate(rows):
            if number >= 200000:
                raise ExpansionError("Canonical node input exceeds its row bound")
            node_id = row.get("company_id")
            if node_id not in requested:
                continue
            if node_id in found or row.get("source_dataset") != "sampoq" or (row.get("name_is_anonymised") or "").strip().lower() not in {"", "false", "0"}:
                raise ExpansionError("Canonical entity must be one unique named SAMPOQ node")
            expected = requested[node_id]
            cik = _cik(row["cik"]) if row.get("cik") else None
            if row.get("company_name") != expected["canonical_name"] or cik != expected["expected_cik"]:
                raise ExpansionError("Pinned entity name or CIK differs from the canonical dataset")
            found[node_id] = {**expected, "aliases": [row["company_name"], *filter(None, (row.get("name_variants") or "").split(" | "))]}
    mapped = set()
    with Path(mapping_path).open(encoding="utf-8", newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream)):
            if number >= 200000:
                raise ExpansionError("Canonical training mapping exceeds its row bound")
            if row.get("node_id") in requested:
                if row["node_id"] in mapped or not (row.get("node_index") or "").isdigit():
                    raise ExpansionError("Canonical training identity mapping is invalid or ambiguous")
                mapped.add(row["node_id"])
    if set(found) != set(requested) or mapped != set(requested):
        raise ExpansionError("Every pinned entity must exist in the canonical named graph and training identity index")
    return found


def _check_entity(remote, canonical):
    if not isinstance(remote, dict) or remote.get("id") != canonical["entity_id"]:
        raise ExpansionError("Backend entity identity differs from its pinned canonical ID")
    if not isinstance(remote.get("name"), str) or _normal(remote["name"]) not in {_normal(alias) for alias in canonical["aliases"]}:
        raise ExpansionError("Backend entity name disagrees with its canonical identity")
    aliases = remote.get("aliases")
    if (remote.get("kind") != "COMPANY" or remote.get("source_dataset") != "sampoq"
            or not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases)
            or set(aliases) != set(canonical["aliases"])):
        raise ExpansionError("Backend entity kind, source or aliases disagree with its canonical identity")
    if remote.get("cik") and _cik(remote["cik"]) != canonical["expected_cik"]:
        raise ExpansionError("Backend entity CIK disagrees with its pinned canonical identity")


def _source_url(source):
    return f"https://www.sec.gov/Archives/edgar/data/{int(source['cik'])}/{source['accession'].replace('-', '')}/{source['primary_document']}"


def _check_source(source, filing):
    if not isinstance(filing, dict):
        raise ExpansionError("Backend did not return a canonical source filing")
    fields = ("cik", "accession", "primary_document", "filing_id", "content_sha256", "text_sha256", "filing_date", "report_date", "company_name")
    if any(filing.get(field) != source[field] for field in fields) or filing.get("source_url") != _source_url(source):
        raise ExpansionError("Source filing differs from its reviewed fingerprint or metadata; stop and review the new source")
    if _timestamp(filing.get("acceptance_datetime"), "source acceptance", True) != source["acceptance_datetime"] or filing.get("text_truncated") is not False:
        raise ExpansionError("Source acceptance timestamp or extraction completeness changed")
    _timestamp(filing.get("retrieved_at"), "source retrieval")


def _check_passage(case, source, passage):
    if not isinstance(passage, dict):
        raise ExpansionError("Pinned source passage is missing")
    text = passage.get("text")
    if (passage.get("id") != case["passage_id"] or passage.get("start_char") != case["start_char"]
            or passage.get("end_char") != case["end_char"] or not isinstance(text, str)
            or len(text) != case["end_char"] - case["start_char"]
            or hashlib.sha256(text.encode()).hexdigest() != case["passage_sha256"]
            or "secpass_" + _hash([source["filing_id"], case["start_char"], case["end_char"], text]) != case["passage_id"]):
        raise ExpansionError("Pinned source passage offsets, identity or text fingerprint changed")
    if any(_normal(anchor) not in _normal(text) for anchor in case["anchors"]):
        raise ExpansionError("Pinned source passage no longer contains its reviewed anchors")
    context = []
    for role in ("supplier", "customer"):
        name = case[f"{role}_name"]
        if re.search(r"(?<!\w)" + re.escape(_normal(name)) + r"(?!\w)", _normal(text)):
            continue
        if _normal(name) == _normal(source["company_name"]):
            context.append(role)
        else:
            raise ExpansionError("Relationship party is absent from the pinned passage and filer context")
    if len(context) > 1:
        raise ExpansionError("A pinned passage must name a distinct relationship party")
    return context[0] if context else None


def _observation_payload(case, source):
    return {"filing_id": source["filing_id"], "passage_id": case["passage_id"],
            **{field: case[field] for field in ("supplier_name", "customer_name", "relationship_status", "scope", "valid_from", "valid_to")}}


def _existing_observations(client):
    items = []
    for offset in range(0, 1100, 100):
        page = _request(client, "GET", f"/api/v1/supplier-evidence/observations?limit=100&offset={offset}")
        if not isinstance(page, dict) or not isinstance(page.get("items"), list) or len(page["items"]) > 100:
            raise ExpansionError("Backend returned an invalid observation page")
        items.extend(page["items"])
        if len(items) > 1000:
            raise ExpansionError("Observation history exceeds the bounded safety review; use explicit manual review")
        if len(page["items"]) < 100:
            return items
    raise ExpansionError("Observation history exceeds the bounded safety review")


def _check_existing(observation, case, expected):
    if not isinstance(observation, dict) or observation.get("observation_id") != expected["observation_id"]:
        raise ExpansionError("Existing observation has an unexpected canonical identity")
    for field, value in expected.items():
        if observation.get(field) != value:
            raise ExpansionError("Existing observation scope, evidence or source identity changed")
    version, reviews, status = observation.get("version"), observation.get("reviews"), observation.get("review_status")
    if type(version) is not int or version < 0 or not isinstance(reviews, list):
        raise ExpansionError("Existing observation has an unknown review state")
    if status == "pending" and version == 0 and not reviews:
        return "pending"
    if status != "approved" or version < 1 or len(reviews) != version:
        raise ExpansionError("Existing observation was rejected, revoked or has an unknown review state; no approval was issued")
    if any(not isinstance(review, dict) or type(review.get("version")) is not int for review in reviews):
        raise ExpansionError("Existing review history contains invalid records")
    if {review.get("version") for review in reviews} != set(range(1, version + 1)):
        raise ExpansionError("Existing review history is incomplete or ambiguous")
    current = next(review for review in reviews if review["version"] == version)
    if current.get("decision") != "approved" or current.get("supplier_entity_id") != case["supplier_entity_id"] or current.get("customer_entity_id") != case["customer_entity_id"]:
        raise ExpansionError("Existing approved relationship maps to different canonical entities")
    return "already_approved"


def run_expansion(manifest, client, *, apply_reviewed=False, reviewer=None, reviewer_kind=None,
                  nodes_path=ROOT / "datasets/processed/graph/nodes.csv",
                  mapping_path=ROOT / "datasets/training/node_index_mapping.csv"):
    report = {"status": "preflighting", "mode": "apply_reviewed" if apply_reviewed else "preview",
              "preflight_complete": False, "actions": [], "write_attempts": [], "cases": [], "warnings": [
                  "This is a finite reviewed snapshot expansion, not automatic approval of future filings.",
                  "Separate HTTP writes are not one transaction; a failure can leave earlier source, entity or review writes.",
                  "No research relationships, ML weights, model context, risk probabilities or delay estimates are modified."]}
    try:
        manifest = validate_manifest(manifest)
        _base_url(client.base_url)
        if type(apply_reviewed) is not bool:
            raise ExpansionError("Apply mode must be explicit")
        if apply_reviewed:
            reviewer = _text(reviewer, "reviewer", 200, 2)
            if reviewer_kind not in {"agent", "human"}:
                raise ExpansionError("Explicit review requires reviewer_kind agent or human")
        canonical = _canonical_entities(manifest, nodes_path, mapping_path)
        sources = {source["key"]: source for source in manifest["sources"]}
        filings = {}
        for key, source in sources.items():
            import_attempt = None
            filing = _request(client, "GET", f"/api/v1/supplier-evidence/filings/{source['filing_id']}", missing=True)
            if filing is None:
                if not apply_reviewed:
                    raise ExpansionError("Pinned filing is not stored; preview does not import sources or create evidence")
                filing, import_attempt = _write(client, "/api/v1/supplier-evidence/sec/filings/import",
                                         {"cik": source["cik"], "accession": source["accession"]}, report,
                                         "source_import", source["filing_id"])
            _check_source(source, filing)
            if import_attempt is not None:
                import_attempt["outcome"] = "confirmed"
                report["actions"].append({"action": "source_imported", "filing_id": source["filing_id"]})
            filings[key] = filing
        entities_to_import = []
        for entity_id, entity in canonical.items():
            existing = _request(client, "GET", f"/api/v1/entities/{entity_id}", missing=True)
            if existing is None:
                entities_to_import.append(entity_id)
            else:
                _check_entity(existing, entity)
        history = _existing_observations(client)
        prepared = []
        for case in manifest["cases"]:
            source, filing = sources[case["source_key"]], filings[case["source_key"]]
            for role in ("supplier", "customer"):
                aliases = canonical[case[f"{role}_entity_id"]]["aliases"]
                if _normal(case[f"{role}_name"]) not in {_normal(alias) for alias in aliases}:
                    raise ExpansionError("Pinned source party name is not an exact canonical name or explicit dataset alias")
            passage = _request(client, "GET", f"/api/v1/supplier-evidence/filings/{source['filing_id']}/passages/{case['passage_id']}", missing=True)
            search_attempt = None
            if passage is None:
                if not apply_reviewed:
                    raise ExpansionError("Pinned passage is not stored; preview does not search or write source passages")
                search, search_attempt = _write(client, f"/api/v1/supplier-evidence/filings/{source['filing_id']}/passages/search",
                                                {"term": case["search_term"], "limit": 20}, report,
                                                "passage_search", case["passage_id"])
                if (not isinstance(search, dict) or search.get("filing_id") != source["filing_id"]
                        or search.get("term") != case["search_term"] or not isinstance(search.get("items"), list)
                        or len(search["items"]) > 20 or any(not isinstance(item, dict) for item in search["items"])):
                    raise ExpansionError("Canonical passage search returned an invalid source-bound result")
                matched = [item for item in search["items"] if item.get("id") == case["passage_id"]]
                if len(matched) != 1:
                    raise ExpansionError("Canonical passage search did not reproduce the exact reviewed passage; no claim or review was created")
                passage = matched[0]
            context = _check_passage(case, source, passage)
            if search_attempt is not None:
                search_attempt["outcome"] = "confirmed"
                report["actions"].append({"action": "passages_stored", "filing_id": source["filing_id"], "passage_id": case["passage_id"]})
            expected = {**_observation_payload(case, source), "evidence": passage["text"],
                        "source_url": _source_url(source), "source_published_on": source["filing_date"],
                        "retrieved_at": filing["retrieved_at"], "content_sha256": source["content_sha256"],
                        "acceptance_datetime": source["acceptance_datetime"], "filer_context_role": context}
            expected["observation_id"] = "secobs_" + _hash(expected)
            existing = None
            for observation in history:
                if not isinstance(observation, dict):
                    raise ExpansionError("Observation history contains an invalid record")
                reviews = observation.get("reviews")
                if not isinstance(reviews, list) or any(not isinstance(review, dict) for review in reviews):
                    raise ExpansionError("Observation history contains unknown review records")
                same_parties = (_normal(str(observation.get("supplier_name", ""))) == _normal(case["supplier_name"])
                                and _normal(str(observation.get("customer_name", ""))) == _normal(case["customer_name"]))
                alias_parties = all(_normal(str(observation.get(f"{role}_name", ""))) in {
                    _normal(alias) for alias in canonical[case[f"{role}_entity_id"]]["aliases"]}
                    for role in ("supplier", "customer"))
                mapped_parties = any(review.get("supplier_entity_id") == case["supplier_entity_id"]
                                     and review.get("customer_entity_id") == case["customer_entity_id"] for review in reviews)
                related = same_parties or alias_parties or mapped_parties
                if related and observation.get("review_status") in {"rejected", "revoked"}:
                    raise ExpansionError("A matching relationship was rejected or revoked; explicit manual resolution is required")
                if observation.get("observation_id") == expected["observation_id"]:
                    if existing is not None:
                        raise ExpansionError("Observation history contains duplicate identities")
                    existing = observation
                elif related and observation.get("filing_id") == source["filing_id"]:
                    raise ExpansionError("The same source relationship already has a different scope or passage; review it manually")
            state = _check_existing(existing, case, expected) if existing is not None else "new"
            prepared.append((case, source, expected, state))
            report["cases"].append({"case_id": case["case_id"], "source_id": case["supplier_entity_id"],
                                    "target_id": case["customer_entity_id"], "observation_id": expected["observation_id"],
                                    "action": state, "relationship_status": case["relationship_status"]})
        report["preflight_complete"] = True
        report["entities_to_import"] = entities_to_import
        if not apply_reviewed:
            report["status"] = "preview_complete"
            return report
        for entity_id in entities_to_import:
            entity = canonical[entity_id]
            payload = {"entity_id": entity_id}
            if entity["expected_cik"] is not None:
                payload["expected_cik"] = entity["expected_cik"]
            adopted, attempt = _write(client, "/api/v1/supplier-evidence/entities/import", payload, report, "entity_import", entity_id)
            if not isinstance(adopted, dict):
                raise ExpansionError("Backend returned an invalid entity adoption result")
            _check_entity(adopted.get("entity"), entity)
            if type(adopted.get("created")) is not bool:
                raise ExpansionError("Backend entity adoption did not report its actual creation outcome")
            attempt["outcome"] = "confirmed"
            report["actions"].append({"action": "entity_imported", "entity_id": entity_id, "created": adopted["created"]})
        for (case, source, expected, state), summary in zip(prepared, report["cases"]):
            observation = _request(client, "GET", f"/api/v1/supplier-evidence/observations/{expected['observation_id']}", missing=True)
            if observation is None:
                observation, attempt = _write(client, "/api/v1/supplier-evidence/observations", _observation_payload(case, source),
                                               report, "observation_create", expected["observation_id"])
                _check_existing(observation, case, expected)
                attempt["outcome"] = "confirmed"
                report["actions"].append({"action": "observation_stored", "observation_id": expected["observation_id"]})
            current = _check_existing(observation, case, expected)
            if current == "already_approved":
                summary["action"] = current
                continue
            reviewed, attempt = _write(client, f"/api/v1/supplier-evidence/observations/{expected['observation_id']}/reviews", {
                "expected_version": 0, "decision": "approved", "reviewer": reviewer, "reviewer_kind": reviewer_kind,
                "reason": case["review_reason"], "identity_notes": case["identity_notes"],
                "supplier_entity_id": case["supplier_entity_id"], "customer_entity_id": case["customer_entity_id"]},
                report, "review_approve", expected["observation_id"])
            if _check_existing(reviewed, case, expected) != "already_approved":
                raise ExpansionError("Backend did not preserve the requested explicit review")
            attempt["outcome"] = "confirmed"
            report["actions"].append({"action": "approved", "observation_id": expected["observation_id"], "reviewer_kind": reviewer_kind})
            summary["action"] = "approved"
        report["status"] = "applied"
        return report
    except (ExpansionError, OSError, csv.Error, KeyError, TypeError, ValueError) as exc:
        report["status"] = "failed"
        report["message"] = str(exc) if isinstance(exc, ExpansionError) else "Expansion input or backend response violated the canonical contract"
        report["partial_writes"] = bool(report["write_attempts"])
        report["confirmed_partial_writes"] = bool(report["actions"])
        report["possible_partial_writes"] = bool(report["write_attempts"])
        report["persistence_unknown"] = any(attempt["outcome"] != "confirmed" for attempt in report["write_attempts"])
        raise ExpansionError(report["message"], report=report) from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "backend/data/sec_relationship_expansion.json")
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--apply-reviewed", action="store_true")
    parser.add_argument("--reviewer")
    parser.add_argument("--reviewer-kind", choices=("agent", "human"))
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        base = _base_url(args.base_url)
        with httpx.Client(base_url=base, follow_redirects=False, trust_env=False) as client:
            result = run_expansion(manifest, client, apply_reviewed=args.apply_reviewed,
                                   reviewer=args.reviewer, reviewer_kind=args.reviewer_kind)
    except (ExpansionError, OSError) as exc:
        result = exc.report if isinstance(exc, ExpansionError) and exc.report is not None else {
            "status": "failed", "preflight_complete": False, "partial_writes": False,
            "message": str(exc) if isinstance(exc, ExpansionError) else "Expansion manifest could not be read", "actions": []}
        print(json.dumps(result, indent=2, allow_nan=False))
        print("SEC expansion failed; inspect the JSON report before retrying.", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
