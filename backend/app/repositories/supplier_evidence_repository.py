"""Atomic SEC evidence storage, separate from research graph relationships.

External HTTP work must happen before these managed transactions. Retried
callbacks perform database-only work. Review versions serialize on their parent
observation; immutable review nodes preserve every decision and mapping.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import re
import uuid

from app.database.neo4j_connection import db


class EvidenceConflict(ValueError):
    pass


class EvidenceNotFound(ValueError):
    pass


class MissingEvidenceEntity(ValueError):
    pass


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _now():
    return datetime.now(timezone.utc).isoformat()


def import_evidence_entity(canonical: dict):
    """Adopt one canonical identity without mutating existing research entities."""
    token = uuid.uuid4().hex

    def normalized(value):
        return " ".join(value.casefold().split())

    def write(tx):
        row = tx.run("""
            MERGE (e:Entity {id:$id})
            ON CREATE SET e._identity_import_token=$token
            SET e.id=e.id
            RETURN properties(e) AS entity
        """, id=canonical["id"], token=token).single()
        entity = row["entity"]
        created = entity.get("_identity_import_token") == token
        if created:
            result = tx.run("""
                MATCH (e:Entity {id:$id})
                SET e=$entity
                RETURN properties(e) AS entity
            """, id=canonical["id"], entity=canonical).single()
            return {"entity": result["entity"], "created": True}
        aliases = {normalized(value) for value in canonical["aliases"]}
        old_name = entity.get("name")
        if (not isinstance(old_name, str) or normalized(old_name) not in aliases
                or entity.get("kind") != "COMPANY" or entity.get("source_dataset") != "sampoq"):
            raise EvidenceConflict("Existing graph entity conflicts with the canonical SAMPOQ identity")
        old_aliases = entity.get("aliases")
        if old_aliases is not None and (not isinstance(old_aliases, list) or any(
                not isinstance(value, str) or normalized(value) not in aliases for value in old_aliases)):
            raise EvidenceConflict("Existing graph aliases conflict with the canonical company identity")
        old_cik = entity.get("cik")
        if old_cik is not None and old_cik != "":
            if (not isinstance(old_cik, str) or not re.fullmatch(r"[0-9]{1,10}", old_cik)
                    or int(old_cik) == 0 or old_cik.zfill(10) != canonical.get("cik")):
                raise EvidenceConflict("Existing graph CIK conflicts with the canonical company identity")
        return {"entity": entity, "created": False}

    return db.write_transaction(write)


def _stable_filing(record):
    return {key: value for key, value in record.items()
            if key not in {"retrieved_at", "cached", "filing_metadata_fetched_at", "warnings"}}


def _validate_passages(filing: dict, passages: list):
    text = filing["text"]
    passage_ids = set()
    for passage in passages:
        start, end = passage.get("start_char"), passage.get("end_char")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text)
                or end - start > 1500 or passage.get("text") != text[start:end]):
            raise EvidenceConflict("SEC passage must exactly identify a bounded canonical text span")
        expected_id = "secpass_" + hashlib.sha256(_json([filing["filing_id"], start, end, passage["text"]]).encode()).hexdigest()
        if passage.get("id") != expected_id or expected_id in passage_ids:
            raise EvidenceConflict("SEC passage identity must match its canonical span and be unique")
        passage_ids.add(expected_id)


def store_filing(filing: dict):
    text = filing["text"]
    if len(text.encode()) > 1024 * 1024 or hashlib.sha256(text.encode()).hexdigest() != filing["text_sha256"]:
        raise EvidenceConflict("SEC filing text does not match its content fingerprint")
    if not isinstance(filing["passages"], list) or len(filing["passages"]) > 50:
        raise EvidenceConflict("SEC filing passage count exceeds the supported bound")
    _validate_passages(filing, filing["passages"])
    serialized = _json(filing)

    def write(tx):
        node = tx.run("""
            MERGE (f:SECFiling {id:$id})
            SET f._evidence_lock=coalesce(f._evidence_lock,0)+1
            RETURN f.payload_json AS payload
        """, id=filing["filing_id"]).single()
        if node["payload"] is not None:
            old = json.loads(node["payload"])
            if _stable_filing(old) != _stable_filing(filing):
                raise EvidenceConflict("Filing identity already exists with different canonical content")
            return old
        tx.run("""
            MATCH (f:SECFiling {id:$id})
            SET f.payload_json=$payload, f.cik=$cik, f.accession=$accession,
                f.content_sha256=$content_sha256, f.created_at=$created_at
            WITH f
            UNWIND $passages AS passage
            CREATE (p:SECPassage {id:passage.id, payload_json:passage.payload})
            CREATE (p)-[:FROM_SEC_FILING]->(f)
        """, id=filing["filing_id"], payload=serialized, cik=filing["cik"],
               accession=filing["accession"], content_sha256=filing["content_sha256"],
               created_at=_now(), passages=[{"id": p["id"], "payload": _json(p)} for p in filing["passages"]]).consume()
        return filing

    return db.write_transaction(write)


def get_filing(filing_id: str):
    rows = db.query("MATCH (f:SECFiling {id:$id}) RETURN f.payload_json AS payload", {"id": filing_id})
    return json.loads(rows[0]["payload"]) if rows else None


def get_passage(filing_id: str, passage_id: str):
    rows = db.query("""
        MATCH (p:SECPassage {id:$passage_id})-[:FROM_SEC_FILING]->(:SECFiling {id:$filing_id})
        RETURN p.payload_json AS payload
    """, {"filing_id": filing_id, "passage_id": passage_id})
    return json.loads(rows[0]["payload"]) if rows else None


def add_passages(filing_id: str, passages: list[dict]):
    """Add bounded search results without changing the immutable filing payload."""
    if not isinstance(passages, list) or len(passages) > 20:
        raise EvidenceConflict("Passage search can store at most 20 results")

    def write(tx):
        row = tx.run("""
            MATCH (f:SECFiling {id:$id})
            SET f._evidence_lock=coalesce(f._evidence_lock,0)+1
            RETURN f.payload_json AS payload
        """, id=filing_id).single()
        if row is None:
            raise EvidenceNotFound("SEC filing not found")
        filing = json.loads(row["payload"])
        _validate_passages(filing, passages)
        existing = tx.run("""
            MATCH (p:SECPassage)-[:FROM_SEC_FILING]->(:SECFiling {id:$id})
            RETURN collect(p.id) AS ids
        """, id=filing_id).single()["ids"]
        new_ids = {passage["id"] for passage in passages} - set(existing)
        if len(existing) + len(new_ids) > 1000:
            raise EvidenceConflict("Stored passage quota reached for this filing; existing evidence is preserved")
        if passages:
            tx.run("""
                MATCH (f:SECFiling {id:$id})
                UNWIND $passages AS passage
                MERGE (p:SECPassage {id:passage.id})
                ON CREATE SET p.payload_json=passage.payload
                MERGE (p)-[:FROM_SEC_FILING]->(f)
            """, id=filing_id, passages=[{"id": p["id"], "payload": _json(p)} for p in passages]).consume()
        return passages

    return db.write_transaction(write)


def list_filings(limit: int = 20, offset: int = 0):
    rows = db.query("""
        MATCH (f:SECFiling) RETURN f.payload_json AS payload
        ORDER BY f.created_at DESC, f.id SKIP $offset LIMIT $limit
    """, {"limit": limit, "offset": offset})
    return [json.loads(row["payload"]) for row in rows]


def known_filing_pairs(ciks: list[str], accessions: list[str]) -> set[tuple[str, str]]:
    """Check bounded discovery metadata without loading stored document text."""
    if not ciks or not accessions:
        return set()
    if len(ciks) > 5 or len(accessions) > 15:
        raise ValueError("Filing discovery lookup exceeds the monitor watchlist bound")
    rows = db.query("""
        MATCH (f:SECFiling)
        WHERE f.cik IN $ciks AND f.accession IN $accessions
        RETURN DISTINCT f.cik AS cik, f.accession AS accession
    """, {"ciks": ciks, "accessions": accessions})
    return {(row["cik"], row["accession"]) for row in rows}


def _observation(payload, version=0, status="pending", reviews=None):
    return {**json.loads(payload), "version": version, "review_status": status,
            "reviews": [json.loads(review) for review in (reviews or [])]}


def store_observation(observation: dict):
    """Preserve an immutable claim bound to a stored canonical passage."""
    serialized = _json(observation)

    def write(tx):
        passage_row = tx.run("""
            MATCH (p:SECPassage {id:$passage_id})-[:FROM_SEC_FILING]->(f:SECFiling {id:$filing_id})
            SET f._evidence_lock=coalesce(f._evidence_lock,0)+1
            RETURN p.payload_json AS passage, f.payload_json AS filing
        """, passage_id=observation["passage_id"], filing_id=observation["filing_id"]).single()
        if passage_row is None:
            raise EvidenceNotFound("Stored SEC filing or passage is unavailable")
        passage = json.loads(passage_row["passage"])
        filing = json.loads(passage_row["filing"])
        if (observation["evidence"] != passage["text"]
                or observation["source_url"] != filing["source_url"]
                or observation["content_sha256"] != filing["content_sha256"]
                or observation["source_published_on"] != filing["filing_date"]
                or observation["retrieved_at"] != filing["retrieved_at"]):
            raise EvidenceConflict("Observation provenance differs from its canonical filing or passage")
        row = tx.run("""
            MERGE (o:SupplierRelationshipObservation {id:$id})
            SET o._evidence_lock=coalesce(o._evidence_lock,0)+1
            RETURN o.payload_json AS payload, coalesce(o.version,0) AS version,
                   coalesce(o.review_status,'pending') AS status
        """, id=observation["observation_id"]).single()
        if row["payload"] is not None:
            old = json.loads(row["payload"])
            if {k: v for k, v in old.items() if k != "created_at"} != {
                    k: v for k, v in observation.items() if k != "created_at"}:
                raise EvidenceConflict("Observation identity already exists with different content")
            return _observation(row["payload"], row["version"], row["status"])
        tx.run("""
            MATCH (o:SupplierRelationshipObservation {id:$id}), (p:SECPassage {id:$passage_id})
            SET o.payload_json=$payload, o.version=0, o.review_status='pending', o.created_at=$created_at
            SET o.relationship_status=$relationship_status, o.valid_from=$valid_from, o.valid_to=$valid_to
            MERGE (o)-[:SUPPORTED_BY]->(p)
        """, id=observation["observation_id"], passage_id=observation["passage_id"],
               payload=serialized, created_at=observation["created_at"],
               relationship_status=observation["relationship_status"], valid_from=observation.get("valid_from"),
               valid_to=observation.get("valid_to")).consume()
        return _observation(serialized)

    stored = db.write_transaction(write)
    # Include history on idempotent re-submission of an already reviewed claim.
    return get_observation(stored["observation_id"])


def get_observation(observation_id: str):
    rows = db.query("""
        MATCH (o:SupplierRelationshipObservation {id:$id})
        OPTIONAL MATCH (o)-[:HAS_REVIEW]->(r:SupplierRelationshipReview)
        WITH o, r ORDER BY r.version
        RETURN o.payload_json AS payload, o.version AS version, o.review_status AS status,
               collect(r.payload_json) AS reviews
    """, {"id": observation_id})
    return _observation(**rows[0]) if rows else None


def list_observations(limit: int = 20, offset: int = 0):
    rows = db.query("""
        MATCH (o:SupplierRelationshipObservation)
        WITH o ORDER BY o.created_at DESC, o.id SKIP $offset LIMIT $limit
        OPTIONAL MATCH (o)-[:HAS_REVIEW]->(r:SupplierRelationshipReview)
        WITH o, r ORDER BY r.version
        WITH o, collect(r.payload_json) AS reviews ORDER BY o.created_at DESC, o.id
        RETURN o.payload_json AS payload, o.version AS version, o.review_status AS status,
               reviews
    """, {"limit": limit, "offset": offset})
    return [_observation(**row) for row in rows]


def append_review(observation_id: str, review: dict):
    def write(tx):
        row = tx.run("""
            MATCH (o:SupplierRelationshipObservation {id:$id})
            SET o._review_lock=coalesce(o._review_lock,0)+1
            RETURN o.version AS version
        """, id=observation_id).single()
        if row is None:
            raise EvidenceNotFound("Relationship observation not found")
        if row["version"] != review["expected_version"]:
            raise EvidenceConflict("Review version changed; reload observation before reviewing")
        ids = sorted(filter(None, [review.get("supplier_entity_id"), review.get("customer_entity_id")]))
        if review["decision"] == "approved":
            if len(ids) != 2 or len(set(ids)) != 2:
                raise EvidenceConflict("Approval requires two distinct entity IDs")
            found = tx.run("""
                UNWIND $ids AS id WITH id ORDER BY id
                MATCH (e:Entity {id:id})
                SET e.id=e.id
                RETURN collect(e.id) AS ids
            """, ids=ids).single()["ids"]
            if set(found) != set(ids):
                raise MissingEvidenceEntity("An approved supplier or customer entity no longer exists")
        version = row["version"] + 1
        record = {**review, "version": version, "observation_id": observation_id,
                  "review_id": f"{observation_id}:review:{version}", "reviewed_at": _now()}
        tx.run("""
            MATCH (o:SupplierRelationshipObservation {id:$id})
            CREATE (r:SupplierRelationshipReview {id:$review_id,version:$version,payload_json:$payload,
                decision:$decision, supplier_entity_id:$supplier, customer_entity_id:$customer})
            CREATE (o)-[:HAS_REVIEW]->(r)
            SET o.version=$version, o.review_status=$decision, o.current_review_id=$review_id
        """, id=observation_id, review_id=record["review_id"], version=version, payload=_json(record),
               decision=review["decision"], supplier=review.get("supplier_entity_id"),
               customer=review.get("customer_entity_id")).consume()
        return record

    db.write_transaction(write)
    return get_observation(observation_id)


def reviewed_relationships(limit: int = 50, offset: int = 0):
    """Current approved disclosures, not guaranteed currently operating contracts.

    MATCH requires both entities to remain present. Missing/deleted entities keep
    their audit history but never produce a ghost relationship in this view.
    """
    today = datetime.now(timezone.utc).date().isoformat()
    rows = db.query("""
        MATCH (o:SupplierRelationshipObservation)-[:HAS_REVIEW]->(r:SupplierRelationshipReview)
        WHERE r.id=o.current_review_id AND r.decision='approved'
          AND o.relationship_status='reported_ongoing'
          AND (o.valid_from IS NULL OR o.valid_from <= $today)
          AND (o.valid_to IS NULL OR o.valid_to >= $today)
        MATCH (a:Entity {id:r.supplier_entity_id}), (b:Entity {id:r.customer_entity_id})
        RETURN o.payload_json AS payload, r.payload_json AS review,
               a.id AS source_id, a.name AS source_name, a.kind AS source_kind, a.country AS source_country,
               b.id AS target_id, b.name AS target_name, b.kind AS target_kind, b.country AS target_country
        ORDER BY o.id SKIP $offset LIMIT $limit
    """, {"today": today, "offset": offset, "limit": limit})
    eligible = []
    for row in rows:
        claim = json.loads(row.pop("payload"))
        if (claim["relationship_status"] != "reported_ongoing"
                or (claim.get("valid_from") is not None and claim["valid_from"] > today)
                or (claim.get("valid_to") is not None and claim["valid_to"] < today)):
            continue
        review = json.loads(row.pop("review"))
        eligible.append({**claim, **row, "review": review,
                         "validity_status": "stated_interval" if claim.get("valid_from") and claim.get("valid_to") else "current_contract_validity_unknown",
                         "relationship_basis": "reviewed_sec_disclosure"})
    return eligible
