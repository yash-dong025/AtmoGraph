"""SEC source acquisition and explicit, attributed relationship review.

Text matching proves only that a party is mentioned. An approval is an explicit
local review decision, not an authenticated human assertion or model output.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import re

from fastapi import HTTPException
from app.models.supplier_evidence_models import ObservationCreate, PassageSearch, ReviewCreate, SecImportRequest
from app.repositories import supplier_evidence_repository as repo
from app.services import sec_client

MAX_TEXT_BYTES = 1024 * 1024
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


def discover_filings(cik: str, limit: int = 3):
    return _upstream(sec_client.discover, cik, limit)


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
