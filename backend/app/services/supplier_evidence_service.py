"""SEC source acquisition and explicit, attributed relationship review.

Text matching proves only that a party is mentioned. An approval is an explicit
local review decision, not an authenticated human assertion or model output.
"""
from __future__ import annotations

from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from fastapi import HTTPException
from app.models.supplier_evidence_models import (
    EvidenceEntityImportRequest, ObservationCreate, PassageSearch, ReviewCreate, SecImportRequest,
)
from app.repositories import supplier_evidence_repository as repo
from app.services import sec_client

MAX_TEXT_BYTES = 1024 * 1024
ROOT = Path(__file__).resolve().parents[3]
RESEARCH_NODES_PATH = ROOT / "datasets/processed/graph/nodes.csv"
TRAINING_MAPPING_PATH = ROOT / "datasets/training/node_index_mapping.csv"
MAX_IDENTITY_SOURCE_BYTES = 64 * 1024 * 1024
PASSAGE_PATTERN = re.compile(r"\b(?:suppl\w*|customer\w*|manufactur\w*|purchas\w*|vendor\w*|contract\w*|agreement\w*)\b", re.IGNORECASE)
WARNINGS = [
    "These are reviewed SEC disclosures, not a complete live supplier database or guaranteed current contracts.",
    "Review attribution is caller-asserted in this local application, not authenticated identity.",
    "No risk probability, delay estimate, ML context update or research relationship mutation is performed.",
]


def _now():
    return datetime.now(timezone.utc).isoformat()


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _upstream(call, *args):
    try:
        return call(*args)
    except sec_client.SECConfigurationError as exc:
        raise HTTPException(503, detail="SEC contact configuration is missing or invalid; no SEC request was made.") from exc
    except sec_client.SECInvalidInput as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    except sec_client.SECUpstreamError as exc:
        raise HTTPException(getattr(exc, "status_code", 503), detail={
            "message": "SEC source retrieval failed; no substitute filing or relationship was created.",
            "upstream_status": getattr(exc, "upstream_status", None),
            "retry_after_seconds": getattr(exc, "retry_after_seconds", None),
        }) from exc


def _repository(call, *args):
    try:
        return call(*args)
    except repo.EvidenceNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except repo.MissingEvidenceEntity as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except repo.EvidenceConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except (RuntimeError, OSError) as exc:
        raise HTTPException(503, detail="Supplier evidence database is unavailable; no substitute relationship was created.") from exc


def sec_status():
    try:
        sec_client.get_sec_client()
        configured = True
    except sec_client.SECConfigurationError:
        configured = False
    return {"configured": configured, "source": "SEC EDGAR", "automatic_approval": False,
            "message": "SEC access configured" if configured else "Set a real SEC_CONTACT_EMAIL in local configuration"}


def discover_filings(cik: str, limit: int = 3, forms: str | None = None):
    if forms is None:
        return _upstream(sec_client.discover, cik, limit)
    return _upstream(sec_client.discover, cik, limit, forms)


def _identity_text(value, maximum=500):
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(unicodedata.category(char).startswith("C") for char in value)):
        raise ValueError("Canonical identity source has an invalid text field")
    return value.strip()


def load_canonical_evidence_entity(entity_id: str, expected_cik: str | None = None, *,
                                   nodes_path=None, mapping_path=None):
    """Read one existing named identity without creating an ID or model context."""
    request = EvidenceEntityImportRequest(entity_id=entity_id, expected_cik=expected_cik)
    nodes_path = Path(nodes_path) if nodes_path is not None else RESEARCH_NODES_PATH
    mapping_path = Path(mapping_path) if mapping_path is not None else TRAINING_MAPPING_PATH
    try:
        for path in (nodes_path, mapping_path):
            if path.stat().st_size > MAX_IDENTITY_SOURCE_BYTES:
                raise ValueError("Canonical identity source exceeds the supported size")
        matches = []
        with nodes_path.open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream)
            required = {"company_id", "company_name", "name_variants", "source_dataset", "name_is_anonymised", "cik"}
            if rows.fieldnames is None or not required.issubset(rows.fieldnames):
                raise ValueError("Canonical company file has incomplete identity columns")
            for number, row in enumerate(rows, start=1):
                if number > 200_000:
                    raise ValueError("Canonical company file exceeds the supported row count")
                if row.get("company_id") == request.entity_id:
                    matches.append(row)
        if len(matches) > 1:
            raise ValueError("Canonical company ID is not unique")
        if not matches:
            raise HTTPException(404, detail="Entity ID is not an existing canonical named SAMPOQ company")
        row = matches[0]
        anonymous = row.get("name_is_anonymised")
        if (row.get("source_dataset") != "sampoq" or not isinstance(anonymous, str)
                or anonymous.strip().casefold() not in {"", "false", "0"}):
            raise HTTPException(422, detail="Only existing named, non-anonymized SAMPOQ identities can be adopted")
        name = _identity_text(row.get("company_name"), 200)
        variants = row.get("name_variants")
        if not isinstance(variants, str):
            raise ValueError("Canonical company aliases are malformed")
        aliases = sorted({name, *(_identity_text(value) for value in variants.split(" | ") if value.strip())})
        cik = row.get("cik")
        if cik:
            if not re.fullmatch(r"[0-9]{1,10}", cik) or int(cik) == 0:
                raise ValueError("Canonical company CIK is malformed")
            cik = cik.zfill(10)
        else:
            cik = None
        mapping_matches = 0
        with mapping_path.open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream)
            if rows.fieldnames is None or not {"node_id", "node_index"}.issubset(rows.fieldnames):
                raise ValueError("Training identity index has incomplete columns")
            for number, item in enumerate(rows, start=1):
                if number > 200_000:
                    raise ValueError("Training identity index exceeds the supported row count")
                if item.get("node_id") == request.entity_id:
                    if not re.fullmatch(r"[0-9]+", item.get("node_index") or ""):
                        raise ValueError("Training identity index is malformed")
                    mapping_matches += 1
        if mapping_matches > 1:
            raise ValueError("Training identity is not unique")
        if mapping_matches == 0:
            raise HTTPException(422, detail="Canonical entity does not belong to the preserved ML node index")
        country = row.get("country")
        country = _identity_text(country, 100) if country and country.strip() else None
    except (OSError, csv.Error, UnicodeError, ValueError) as exc:
        raise HTTPException(503, detail="Canonical identity artifacts are unavailable or invalid; no entity was created") from exc
    if request.expected_cik is not None and request.expected_cik != cik:
        raise HTTPException(409, detail="Expected CIK does not match the canonical company identity")
    return {"id": request.entity_id, "name": name, "kind": "COMPANY", "country": country, "city": None,
            "aliases": aliases, "source_dataset": "sampoq", "cik": cik,
            "ml_available": True, "evidence_only": True}


def import_evidence_entity(payload: dict):
    request = EvidenceEntityImportRequest.model_validate(payload)
    canonical = load_canonical_evidence_entity(request.entity_id, request.expected_cik)
    stored = _repository(repo.import_evidence_entity, canonical)
    fields = {"id", "name", "kind", "country", "city", "aliases", "source_dataset", "cik", "ml_available", "evidence_only"}
    return {"entity": {key: value for key, value in stored["entity"].items() if key in fields},
            "created": stored["created"], "identity_basis": "canonical_named_sampoq_and_training_index",
            "warnings": ["This adopts an existing research identity for evidence review, not a newly discovered company.",
                         "New evidence-only entities are excluded from the default research graph.",
                         "ML node-index membership is preserved; no features, embeddings, checkpoint, risk score or relationships are created."]}


def derive_passages(filing: dict):
    """Select actual contiguous character spans; no names or context are inserted."""
    text = filing["text"]
    passages = []
    seen = set()
    for found in PASSAGE_PATTERN.finditer(text):
        paragraph_start = text.rfind("\n", 0, found.start()) + 1
        paragraph_end = text.find("\n", found.end())
        if paragraph_end == -1:
            paragraph_end = len(text)
        # Keep a bounded neighborhood around the keyword in a long paragraph.
        start = max(paragraph_start, found.start() - 600)
        end = min(paragraph_end, start + 1500)
        if (start, end) in seen:
            continue
        if any(start >= p["start_char"] and end <= p["end_char"] for p in passages):
            continue
        seen.add((start, end))
        evidence = text[start:end]
        if not evidence.strip():
            continue
        passage_id = "secpass_" + _hash([filing["filing_id"], start, end, evidence])
        passages.append({"id": passage_id, "start_char": start, "end_char": end, "text": evidence})
        if len(passages) == 50:
            break
    return passages


def search_passages(filing_id: str, payload: dict):
    request = PassageSearch.model_validate(payload)
    filing = _repository(repo.get_filing, filing_id)
    if filing is None:
        raise HTTPException(404, detail="SEC filing not found")
    text = filing["text"]
    passages = []
    for match in re.finditer(re.escape(request.term), text, re.IGNORECASE):
        start = max(0, match.start() - 600)
        end = min(len(text), start + 1500)
        if any(start >= p["start_char"] and end <= p["end_char"] for p in passages):
            continue
        evidence = text[start:end]
        passage_id = "secpass_" + _hash([filing_id, start, end, evidence])
        passages.append({"id": passage_id, "start_char": start, "end_char": end, "text": evidence})
        if len(passages) == request.limit:
            break
    stored = _repository(repo.add_passages, filing_id, passages)
    return {"filing_id": filing_id, "term": request.term, "items": stored, "limit": request.limit,
            "warnings": ["Search results are literal source mentions, not verified supplier claims."]}


def _public_filing(filing):
    return {key: value for key, value in filing.items() if key not in {"text", "cached"}}


def import_filing(payload: dict):
    request = SecImportRequest.model_validate(payload)
    filing = _upstream(sec_client.get_filing, request.cik, request.accession)
    text = filing.get("text")
    document = filing.get("primary_document")
    content_hash = filing.get("content_sha256")
    if (filing.get("cik") != request.cik or filing.get("accession") != request.accession
            or not isinstance(document, str)
            or len(document) > 200
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.(?:htm|html)", document, re.IGNORECASE)
            or ".." in document or not isinstance(content_hash, str)
            or not re.fullmatch(r"[0-9a-f]{64}", content_hash)):
        raise HTTPException(502, detail="SEC filing identity does not match the requested canonical document")
    expected_url = f"https://www.sec.gov/Archives/edgar/data/{int(request.cik)}/{request.accession.replace('-', '')}/{document}"
    expected_id = "secfiling_" + hashlib.sha256(
        f"{request.cik}:{request.accession}:{document}:{content_hash}".encode("ascii")
    ).hexdigest()
    if filing.get("source_url") != expected_url or filing.get("filing_id") != expected_id:
        raise HTTPException(502, detail="SEC filing provenance violates the requested canonical document identity")
    if (not isinstance(text, str) or len(text.encode()) > MAX_TEXT_BYTES
            or hashlib.sha256(text.encode()).hexdigest() != filing.get("text_sha256")):
        raise HTTPException(502, detail="SEC filing extraction violates the canonical text contract")
    filing = {**filing, "passages": derive_passages(filing)}
    stored = _repository(repo.store_filing, filing)
    return {**_public_filing(stored), "fetch_cached": filing.get("cached", False),
            "fetch_retrieved_at": filing["retrieved_at"]}


def get_filing(filing_id):
    filing = _repository(repo.get_filing, filing_id)
    if filing is None:
        raise HTTPException(404, detail="SEC filing not found")
    return _public_filing(filing)


def get_passage(filing_id, passage_id):
    passage = _repository(repo.get_passage, filing_id, passage_id)
    if passage is None:
        raise HTTPException(404, detail="SEC passage not found for the specified filing")
    return passage


def list_filings(limit=20, offset=0):
    return {"items": [_public_filing(f) for f in _repository(repo.list_filings, limit, offset)],
            "limit": limit, "offset": offset}


def _normalized(value):
    return " ".join(value.casefold().split())


def _mentioned(name, text):
    return re.search(r"(?<!\w)" + re.escape(_normalized(name)) + r"(?!\w)", _normalized(text)) is not None


def create_observation(payload: dict):
    request = ObservationCreate.model_validate(payload)
    filing = _repository(repo.get_filing, request.filing_id)
    if filing is None:
        raise HTTPException(404, detail="SEC filing not found")
    passage = _repository(repo.get_passage, request.filing_id, request.passage_id)
    if passage is None:
        raise HTTPException(422, detail="Passage does not belong to this canonical SEC filing")
    if filing["text"][passage["start_char"]:passage["end_char"]] != passage["text"]:
        raise HTTPException(409, detail="Stored SEC passage no longer matches canonical filing text")
    context_roles = []
    for role, name in (("supplier", request.supplier_name), ("customer", request.customer_name)):
        if _mentioned(name, passage["text"]):
            continue
        if _normalized(name) == _normalized(filing["company_name"]):
            context_roles.append(role)
        else:
            raise HTTPException(422, detail="Each party must appear in the passage or exactly identify the filing company")
    if len(context_roles) > 1:
        raise HTTPException(422, detail="A passage must explicitly name at least one distinct relationship party")
    record = {**request.model_dump(mode="json"), "evidence": passage["text"],
              "source_url": filing["source_url"], "source_published_on": filing["filing_date"],
              "retrieved_at": filing["retrieved_at"], "content_sha256": filing["content_sha256"],
              "acceptance_datetime": filing.get("acceptance_datetime"),
              "filer_context_role": context_roles[0] if context_roles else None}
    record["observation_id"] = "secobs_" + _hash(record)
    record["created_at"] = _now()
    return _repository(repo.store_observation, record)


def get_observation(observation_id):
    observation = _repository(repo.get_observation, observation_id)
    if observation is None:
        raise HTTPException(404, detail="Relationship observation not found")
    return observation


def list_observations(limit=20, offset=0):
    return {"items": _repository(repo.list_observations, limit, offset), "limit": limit, "offset": offset}


def review_observation(observation_id: str, payload: dict):
    request = ReviewCreate.model_validate(payload)
    return _repository(repo.append_review, observation_id, request.model_dump(mode="json"))


def list_relationships(limit=50, offset=0):
    return {"items": _repository(repo.reviewed_relationships, limit, offset), "limit": limit, "offset": offset,
            "generated_at": _now(), "view": "reviewed_sec_disclosures", "warnings": WARNINGS}


def evidence_graph(limit=50, offset=0):
    relationships = _repository(repo.reviewed_relationships, limit, offset)
    nodes = {}
    for item in relationships:
        for role in ("source", "target"):
            node_id = item[f"{role}_id"]
            nodes[node_id] = {"id": node_id, "name": item[f"{role}_name"],
                              "kind": item.get(f"{role}_kind"), "country": item.get(f"{role}_country")}
    return {"nodes": sorted(nodes.values(), key=lambda n: n["id"]), "edges": relationships,
            "generated_at": _now(), "view": "reviewed_sec_disclosures", "warnings": WARNINGS}
