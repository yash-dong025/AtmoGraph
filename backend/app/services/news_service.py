"""HTTP bridge to the existing NLP service and conservative graph matching."""
from __future__ import annotations

import re
import httpx
from fastapi import HTTPException
from app.config import get_settings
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
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(503, detail="NLP service unavailable or returned invalid data. Graph analysis was not stored.") from exc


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
    extracted = nlp_request("POST", "/api/nlp/analyze", json=payload)
    try:
        article, annotation = extracted["article"], extracted["annotation"]
        entities = annotation["entities"]
        if (
            not isinstance(entities, list)
            or not isinstance(article.get("article_id"), str)
            or not isinstance(article.get("title"), str)
            or not all(isinstance(entity, dict) and isinstance(entity.get("entity_type"), str)
                       and isinstance(entity.get("normalized_name"), str) for entity in entities)
        ):
            raise ValueError("Malformed NLP output")
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(502, detail="NLP response violates the article/annotation contract.") from exc
    nodes = [row["entity"] for row in graph_repository.list_entities(None, 2000, 0)]
    matches, seen = [], set()
    for entity in entities:
        if entity.get("entity_type") not in {"COMPANY", "ORGANIZATION", "PORT", "FACILITY"}:
            continue
        key = (entity.get("normalized_name"), entity.get("entity_type"))
        if key not in seen:
            seen.add(key)
            matches.append(match_entity(entity, nodes))
    ids = sorted({match["matched_entity_id"] for match in matches if match["status"] == "matched"})
    signals = detect_signals(article, ids)
    news_repository.store_analysis(article, annotation, matches, signals)
    return {
        "article": article, "annotation": annotation, "matches": matches,
        "signals": signals, "matched_entity_ids": ids,
        "warnings": [
            "Keyword signals are unverified news mentions, not confirmed disruptions or risk predictions.",
            "Only exact unique names or explicit dataset aliases are matched. Fuzzy matches require review.",
        ],
    }
