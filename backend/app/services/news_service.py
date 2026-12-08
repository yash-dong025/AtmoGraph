"""HTTP bridge to the existing NLP service and conservative graph matching."""
from __future__ import annotations

import re
from urllib.parse import quote
import httpx
from fastapi import HTTPException
from pydantic import ValidationError
from neo4j.exceptions import Neo4jError, DriverError
from app.config import get_settings
from app.models.news_models import AnalyzeNewsRequest, UpstreamAnalysis, submitted_content_hash, require_article_id
from app.repositories import graph_repository, news_repository
from scripts.match_nlp_entities import match_entity

SIGNAL_PATTERNS = {
    "FLOOD": r"\b(?:flood|flooding|floods)\b",
    "STRIKE": r"\b(?:strike|walkout|strikes)\b",
    "PORT_CLOSURE": r"\bport closure\b|\bport.{0,30}\bclosed\b",
    "FIRE": r"\b(?:fire|wildfire|blaze)\b",
    "EARTHQUAKE": r"\bearthquake\b",
    "TRANSPORT_DELAY": r"\b(?:shipping delay|shipment delay|supply disruption|supply chain disruption)\b",
}


def nlp_request(method: str, path: str, **kwargs):
    try:
        with httpx.Client(base_url=get_settings().NLP_BASE_URL, timeout=60) as client:
            response = client.request(method, path, **kwargs)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {404, 409, 422}:
            try:
                detail = exc.response.json().get("detail", "NLP request rejected")
            except (ValueError, AttributeError):
                detail = "NLP request rejected"
            raise HTTPException(exc.response.status_code, detail=detail) from exc
        raise HTTPException(503, detail={
            "message": "NLP service failed; its persistence outcome is unknown.",
            "nlp_status": "unknown", "graph_status": "not_committed",
        }) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(503, detail={
            "message": "NLP service unavailable; its persistence outcome is unknown.",
            "nlp_status": "unknown", "graph_status": "not_committed",
        }) from exc
    try:
        return response.json()
    except ValueError as exc:
        raise HTTPException(502, detail="NLP service returned invalid JSON; graph analysis was not committed.") from exc


def detect_signals(article: dict, entity_ids: list[str]) -> list[dict]:
    """Keyword evidence only: neither classification accuracy nor risk is claimed."""
    text = f"{article['title']}. {article.get('description', '')}"
    signals = []
    for kind, pattern in SIGNAL_PATTERNS.items():
        found = re.search(pattern, text, re.IGNORECASE)
        if found:
            signals.append({
                "id": f"{article['article_id']}:{kind}", "kind": kind,
                "evidence": text[max(0, found.start() - 80):found.end() + 160],
                "entity_ids": entity_ids, "verification_status": "unverified",
                "detection_method": "keyword_rule_v1",
            })
    return signals


def analyze_news(payload: dict):
    # Validate even direct service calls so RSS cannot bypass the HTTP model.
    try:
        request = AnalyzeNewsRequest.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(422, detail="Submitted articles must be valid manual/mock input; analyze stored RSS articles by ID.") from exc
    extracted = nlp_request("POST", "/api/nlp/analyze", json=request.model_dump(mode="json"))
    return _store_extraction(
        extracted, expected_source_type=request.source_type,
        expected_content_hash=submitted_content_hash(request.title, request.description),
    )


def analyze_stored_news(article_id: str, *, timeout_seconds: float | None = None, expected_article: dict | None = None):
    try:
        require_article_id(article_id)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    options = {"timeout": timeout_seconds} if timeout_seconds is not None else {}
    extracted = nlp_request("POST", f"/api/nlp/analyze/{quote(article_id, safe='')}", **options)
    return _store_extraction(extracted, expected_article_id=article_id, expected_article=expected_article)


def _store_extraction(extracted, *, expected_source_type=None, expected_article_id=None, expected_content_hash=None, expected_article=None):
    try:
        validated = UpstreamAnalysis.model_validate(extracted)
        article = validated.article.model_dump(mode="json")
        annotation = validated.annotation.model_dump(mode="json")
        if expected_source_type is not None and article["source_type"] != expected_source_type:
            raise ValueError("Submitted article acquired different source provenance")
        if expected_article_id is not None and article["article_id"] != expected_article_id:
            raise ValueError("Stored article response has a different identity")
        if expected_content_hash is not None and article["content_hash"] != expected_content_hash:
            raise ValueError("Submitted article response has different normalized content")
        if expected_article is not None and article != expected_article:
            raise ValueError("Recent RSS analysis changed the canonical article or its provenance")
    except (ValidationError, ValueError, TypeError) as exc:
        raise HTTPException(502, detail="NLP response violates the article/annotation contract.") from exc
    article_id = article["article_id"]
    partial = {
        "article_id": article_id, "nlp_status": "stored", "graph_status": "not_committed",
        "retry_endpoint": f"/api/v1/news/analyze/{quote(article_id, safe='')}",
    }
    try:
        nodes = [row["entity"] for row in graph_repository.list_entities(None, 2000, 0)]
    except (Neo4jError, DriverError, OSError, RuntimeError) as exc:
        raise HTTPException(503, detail={"message": "NLP analysis is stored but graph matching is unavailable; retry the stored article.", **partial}) from exc
    matches, seen = [], set()
    for entity in annotation["entities"]:
        if entity.get("entity_type") not in {"COMPANY", "ORGANIZATION", "PORT", "FACILITY"}:
            continue
        key = (entity.get("normalized_name"), entity.get("entity_type"))
        if key not in seen:
            seen.add(key)
            matches.append(match_entity(entity, nodes))
    ids = sorted({match["matched_entity_id"] for match in matches if match["status"] == "matched"})
    signals = detect_signals(article, ids)
    try:
        saved = news_repository.store_analysis(article, annotation, matches, signals)
    except (news_repository.NewsIdentityConflict, news_repository.MissingGraphEntity) as exc:
        raise HTTPException(409, detail={"message": str(exc), **partial}) from exc
    except (Neo4jError, DriverError, OSError, RuntimeError) as exc:
        raise HTTPException(503, detail={"message": "NLP analysis is stored; graph transaction was not committed. Retry the stored article.", **partial}) from exc
    return {
        "article": article, "annotation": annotation, "matches": matches,
        "signals": signals, "matched_entity_ids": ids,
        "article_id": article_id, "nlp_status": "stored", "graph_status": "committed",
        "analysis_revision": saved["analysis_revision"],
        "warnings": [
            "Keyword signals are unverified news mentions, not confirmed disruptions or risk predictions.",
            "Only exact unique names or explicit dataset aliases are matched. Fuzzy matches require review.",
        ],
    }
