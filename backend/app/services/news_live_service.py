"""Bounded analysis of canonical RSS articles through the existing NLP bridge.

Fetching remains a separate request so a slow extractor never hides fresh
headlines. The cache/lock coordinates this process; database transactions and
canonical IDs keep repeated work safe across workers as well.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import threading
import time

from fastapi import HTTPException
from pydantic import ValidationError

from app.models.news_models import RecentNewsAnalysis, UpstreamArticle
from app.services.news_service import analyze_stored_news, nlp_request


class RecentRSSAnalyzer:
    CACHE_SECONDS = 300
    BUDGET_SECONDS = 45
    NLP_TIMEOUT_SECONDS = 8

    def __init__(self):
        self._lock = threading.Lock()
        self._cache_key = None
        self._cache_at = 0.0
        self._cache_response = None

    def run(self, limit: int = 10):
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
            raise HTTPException(422, detail="Recent RSS analysis limit must be between 1 and 10")
        if not self._lock.acquire(blocking=False):
            raise HTTPException(409, detail="Live RSS analysis is already running. Fetched headlines remain available.")
        try:
            started = time.monotonic()
            payload = nlp_request("GET", "/api/news", params={
                "source_type": "rss", "order": "published_desc", "limit": limit, "offset": 0,
            }, timeout=self.NLP_TIMEOUT_SECONDS)
            try:
                if not isinstance(payload, dict) or not isinstance(payload.get("items"), list) or len(payload["items"]) > limit:
                    raise ValueError("Invalid article page")
                articles = [UpstreamArticle.model_validate(item) for item in payload["items"]]
                ids = [article.article_id for article in articles]
                if any(article.source_type != "rss" for article in articles) or len(ids) != len(set(ids)):
                    raise ValueError("RSS page contains another origin or duplicate identity")
            except (ValidationError, ValueError, TypeError) as exc:
                raise HTTPException(502, detail="NLP returned an invalid canonical RSS page; no recent analysis was started.") from exc
            key = tuple(hashlib.sha256(article.model_dump_json().encode("utf-8")).hexdigest() for article in articles)
            if self._cache_key == key and self._cache_response is not None and started - self._cache_at < self.CACHE_SECONDS:
                result = deepcopy(self._cache_response)
                result["cached"] = True
                return result

            counts = {"requested": len(articles), "analyzed": 0, "failed": 0, "deferred": 0, "signals_detected": 0}
            errors, warnings = [], []
            for index, article in enumerate(articles):
                remaining = self.BUDGET_SECONDS - (time.monotonic() - started)
                if remaining <= 0:
                    counts["deferred"] = len(articles) - index
                    warnings.append("Remaining RSS analyses were deferred to keep this batch bounded. Headlines are already available.")
                    break
                try:
                    result = analyze_stored_news(article.article_id, timeout_seconds=min(self.NLP_TIMEOUT_SECONDS, remaining),
                                                 expected_article=article.model_dump(mode="json"))
                except HTTPException as exc:
                    counts["failed"] += 1
                    errors.append({"article_id": article.article_id, "status_code": exc.status_code,
                                   "message": "Canonical article analysis did not commit; retry through the stored article."})
                    if exc.status_code == 503:
                        counts["deferred"] = len(articles) - index - 1
                        warnings.append("Article analysis is temporarily unavailable. Fetched RSS headlines remain available.")
                        break
                else:
                    counts["analyzed"] += 1
                    counts["signals_detected"] += len(result["signals"])
            incomplete = counts["failed"] + counts["deferred"]
            status = "partial" if incomplete and counts["analyzed"] else "failed" if incomplete else "success"
            result = RecentNewsAnalysis.model_validate({
                "status": status, "analysis": counts, "errors": errors, "warnings": warnings,
                "finished_at": datetime.now(timezone.utc), "cached": False,
            }).model_dump(mode="json")
            if status == "success":
                self._cache_key, self._cache_at, self._cache_response = key, time.monotonic(), deepcopy(result)
            return result
        finally:
            self._lock.release()


_recent_analyzer = RecentRSSAnalyzer()


def analyze_recent_news(limit: int = 10):
    return _recent_analyzer.run(limit)
