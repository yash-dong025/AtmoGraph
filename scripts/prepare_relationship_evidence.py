#!/usr/bin/env python3
"""Validate and preview dated supplier evidence without network or database writes.

Exact dataset matches are review candidates, not verified legal identities. This
tool does not collect live sources, approve claims, or update model context.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import ipaddress
import json
import re
import sys
import unicodedata
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
MAX_INPUT_BYTES = 2 * 1024 * 1024
MAX_NODE_BYTES = 64 * 1024 * 1024
MAX_RECORDS = 1000
DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}\Z", re.ASCII)
TIME_PATTERN = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})\Z", re.ASCII
)
FIELDS = frozenset({
    "supplier_name", "customer_name", "direction", "publisher", "source_kind",
    "source_url", "source_published_on", "retrieved_at", "summary", "source_locator",
    "reuse_status", "relationship_status", "scope", "period_start", "period_end",
    "valid_from", "valid_to", "review_status",
})
ENUMS = {
    "direction": {"SUPPLIES_TO"},
    "source_kind": {"issuer_announcement", "regulatory_filing", "supplier_list"},
    "reuse_status": {"not_established", "permission_granted", "open_license"},
    "relationship_status": {"reported_ongoing", "announced_planned", "terminated", "unknown"},
    "review_status": {"pending"},
}


def _text(value: object, field: str, limit: int = 500) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{field} must be a nonblank string of at most {limit} characters")
    if any(unicodedata.category(char).startswith("C") for char in value):
        raise ValueError(f"{field} contains unsupported control characters")
    return value.strip()


def parse_timestamp(value: object, field: str = "as_of") -> datetime:
    value = _text(value, field, 40)
    if not TIME_PATTERN.fullmatch(value):
        raise ValueError(f"{field} must be an ISO timestamp with seconds and an explicit timezone")
    if value[-1] != "Z" and (int(value[-5:-3]) > 23 or int(value[-2:]) > 59):
        raise ValueError(f"{field} has an invalid timezone offset")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} is not a valid timestamp") from exc
    return parsed.astimezone(timezone.utc)


def _as_of(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("as_of must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _date(value: object, field: str) -> date:
    if not isinstance(value, str) or not DATE_PATTERN.fullmatch(value):
        raise ValueError(f"{field} must be a YYYY-MM-DD date")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} is not a valid date") from exc


def _public_url(value: object) -> str:
    value = _text(value, "source_url", 2048)
    if any(char.isspace() for char in value) or "\\" in value or re.search(r"%(?![A-Fa-f0-9]{2})", value):
        raise ValueError("source_url must be a public HTTPS URL")
    if any(unicodedata.category(char).startswith("C") for char in unquote(value)):
        raise ValueError("source_url contains encoded control characters")
    try:
        parts = urlsplit(value)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError as exc:
        raise ValueError("source_url is malformed") from exc
    if parts.scheme != "https" or parts.username is not None or parts.password is not None or port not in {None, 443}:
        raise ValueError("source_url must use HTTPS without credentials or custom ports")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ValueError("source_url must use a public domain, not an IP address")
    labels = host.split(".")
    if (len(labels) < 2 or len(host) > 253
            or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label, re.ASCII) for label in labels)
            or not re.fullmatch(r"[a-z]{2,63}", labels[-1], re.ASCII)
            or labels[-1] in {"localhost", "local", "localdomain", "internal", "lan", "home", "test", "example", "invalid", "onion"}
            or host.endswith((".localhost", ".home.arpa"))):
        raise ValueError("source_url must use a public domain")
    return value


def validate_observation(raw: object, as_of: datetime) -> dict:
    """Validate an unapproved source assertion; no verification is inferred."""
    as_of = _as_of(as_of)
    if not isinstance(raw, dict) or set(raw) != FIELDS:
        raise ValueError("observation fields must exactly match the relationship evidence schema")
    record = {}
    for field in FIELDS - {"period_start", "period_end", "valid_from", "valid_to"}:
        record[field] = _text(raw[field], field, 2048 if field == "source_url" else 500)
    for field, allowed in ENUMS.items():
        if record[field] not in allowed:
            raise ValueError(f"{field} must be one of {', '.join(sorted(allowed))}")
    record["source_url"] = _public_url(record["source_url"])
    published = _date(record["source_published_on"], "source_published_on")
    retrieved = parse_timestamp(record["retrieved_at"], "retrieved_at")
    if published > as_of.date() or retrieved > as_of:
        raise ValueError("source publication and retrieval must not be after as_of")
    if retrieved.date() < published:
        raise ValueError("retrieved_at must not precede the publication date")
    record["retrieved_at"] = retrieved.isoformat()
    for field in ("period_start", "period_end", "valid_from", "valid_to"):
        record[field] = None if raw[field] is None else _date(raw[field], field).isoformat()
    for first, last in (("period_start", "period_end"), ("valid_from", "valid_to")):
        if record[first] is not None and record[last] is not None and record[first] > record[last]:
            raise ValueError(f"{first} must not be after {last}")
    # Retrieval is bookkeeping, not claim identity. Rechecking the same assertion
    # must not create a second evidence claim or raise apparent corroboration.
    identity = {key: value for key, value in record.items() if key != "retrieved_at"}
    canonical = json.dumps(identity, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    record["observation_id"] = "relobs_" + hashlib.sha256(canonical.encode()).hexdigest()
    return record


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON objects must not contain duplicate keys")
        result[key] = value
    return result


def load_observations(path: Path | str, as_of: datetime) -> list[dict]:
    """Read a bounded JSON document and validate every item before returning."""
    with Path(path).open("rb") as stream:
        content = stream.read(MAX_INPUT_BYTES + 1)
    if len(content) > MAX_INPUT_BYTES:
        raise ValueError(f"evidence input exceeds {MAX_INPUT_BYTES} bytes")
    try:
        document = json.loads(content.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("evidence input must be valid UTF-8 JSON") from exc
    if not isinstance(document, dict) or set(document) != {"schema_version", "observations"}:
        raise ValueError("evidence document requires only schema_version and observations")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    records = document["observations"]
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_RECORDS:
        raise ValueError(f"observations must contain 1 to {MAX_RECORDS} records")
    return [validate_observation(record, as_of) for record in records]


def _normalize_name(value: str) -> str:
    return " ".join(value.casefold().split())


def load_node_index(path: Path | str) -> dict[str, set[str]]:
    """Index exact aliases from named SAMPOQ research nodes, not live Neo4j."""
    path = Path(path)
    if path.stat().st_size > MAX_NODE_BYTES:
        raise ValueError(f"node input exceeds {MAX_NODE_BYTES} bytes")
    index: dict[str, set[str]] = {}
    identities = {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"company_id", "company_name", "name_variants", "source_dataset", "name_is_anonymised"}
        if rows.fieldnames is None or not required.issubset(rows.fieldnames):
            raise ValueError("node CSV is missing required research columns")
        for number, row in enumerate(rows, start=1):
            if number > 200_000:
                raise ValueError("node CSV exceeds 200000 records")
            if row.get("source_dataset") != "sampoq":
                continue
            anonymous = (row.get("name_is_anonymised") or "").strip().lower()
            if anonymous in {"true", "1"}:
                continue
            if anonymous not in {"", "false", "0"}:
                raise ValueError("node CSV has an unknown anonymisation flag")
            node_id = _text(row.get("company_id"), "company_id", 200)
            if not re.fullmatch(r"[A-Za-z0-9_.:-]+", node_id, re.ASCII):
                raise ValueError("node CSV has an invalid company_id")
            name = _text(row.get("company_name"), "company_name", 500)
            normalized = _normalize_name(name)
            if node_id in identities and identities[node_id] != normalized:
                raise ValueError("node CSV has conflicting names for one company_id")
            identities[node_id] = normalized
            variants = row.get("name_variants") or ""
            for alias in [name, *variants.split(" | ")]:
                if not alias.strip():
                    continue
                alias = _text(alias, "node alias", 500)
                index.setdefault(_normalize_name(alias), set()).add(node_id)
    if not index:
        raise ValueError("node CSV has no named SAMPOQ nodes")
    return index


def build_preview(observations: list[dict], node_index: dict[str, set[str]], as_of: datetime) -> dict:
    """Create review candidates only. Input records are revalidated at this boundary."""
    as_of = _as_of(as_of)
    if not isinstance(observations, list) or not 1 <= len(observations) <= MAX_RECORDS:
        raise ValueError(f"observations must contain 1 to {MAX_RECORDS} records")
    validated = [validate_observation({k: v for k, v in row.items() if k != "observation_id"}, as_of)
                 if isinstance(row, dict) else validate_observation(row, as_of) for row in observations]
    unique = {}
    for record in validated:
        identity = record["observation_id"]
        if identity not in unique or record["retrieved_at"] > unique[identity]["retrieved_at"]:
            unique[identity] = record
    items = []
    for record in unique.values():
        supplier = sorted(node_index.get(_normalize_name(record["supplier_name"]), set()))
        customer = sorted(node_index.get(_normalize_name(record["customer_name"]), set()))
        reasons = []
        for role, candidates in (("supplier", supplier), ("customer", customer)):
            if not candidates:
                reasons.append(f"{role}_unknown")
            elif len(candidates) > 1:
                reasons.append(f"{role}_ambiguous")
        source_id = supplier[0] if len(supplier) == 1 else None
        target_id = customer[0] if len(customer) == 1 else None
        if source_id is not None and source_id == target_id:
            reasons.append("self_relationship_requires_review")
        items.append({**record, "supplier_candidates": supplier, "customer_candidates": customer,
                      "source_id": source_id, "target_id": target_id,
                      "matching_status": "needs_review" if reasons else "matched", "reasons": reasons})
    matched = sum(item["matching_status"] == "matched" for item in items)
    return {
        "task": "relationship_evidence_preview", "as_of": as_of.isoformat(),
        "live_feed": False, "graph_written": False, "ml_context_updated": False, "reviewed": False,
        "counts": {"input": len(observations), "unique": len(items), "matched": matched,
                   "needs_review": len(items) - matched, "duplicates": len(observations) - len(items)},
        "items": items,
        "warnings": [
            "This is an offline source-backed snapshot, not a live relationship feed.",
            "Exact dataset matches are candidates, not verified legal identities or approved supplier claims.",
            "Every observation remains pending review; publication does not establish current validity.",
            "The complete named SAMPOQ index is not the bounded Neo4j view; graph presence is not checked.",
            "No database, dataset or model context is updated. New entities are not automatically ML-eligible.",
            "No disruption-risk probability, risk score or delivery-delay prediction is produced.",
            "Public source access does not establish permission for crawling or broader redistribution.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "backend/data/relationship_observations.json")
    parser.add_argument("--nodes", type=Path, default=ROOT / "datasets/processed/graph/nodes.csv")
    parser.add_argument("--as-of", help="ISO timestamp with timezone; defaults to current UTC time")
    args = parser.parse_args(argv)
    try:
        as_of = parse_timestamp(args.as_of) if args.as_of else datetime.now(timezone.utc)
        observations = load_observations(args.input, as_of)
        preview = build_preview(observations, load_node_index(args.nodes), as_of)
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        print(f"Relationship evidence rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(preview, indent=2, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
