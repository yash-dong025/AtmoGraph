"""Single-host, lifespan-owned live-source refresh independent of browser tabs.

One advisory lock owns scheduling across local workers. Source failures never
create substitute news, relationships, probabilities, or model context.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import stat
import threading
import time
import uuid

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[3]
SOURCE_NAMES = ("rss", "sec")
STRUCTURAL_SEC_FORMS = "10-K,10-K/A,10-Q,10-Q/A,20-F,20-F/A"


def _timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError):
        return None


def sec_is_configured():
    from app.services import sec_client
    try:
        sec_client.get_sec_client()
        return True
    except sec_client.SECConfigurationError:
        return False


def refresh_rss():
    from app.services.news_service import nlp_request
    from app.services.news_live_service import analyze_recent_news
    result = nlp_request("POST", "/api/news/ingest/rss", timeout=60)
    keys = ("total_fetched", "total_saved", "duplicates_skipped", "invalid_articles", "feeds_successful", "feeds_failed")
    if (not isinstance(result, dict) or result.get("source") != "rss"
            or result.get("status") not in {"success", "partial", "failed"}
            or any(type(result.get(key)) is not int or result[key] < 0 for key in keys)):
        raise ValueError("Invalid canonical RSS ingestion response")
    counters = {key: result[key] for key in keys}
    errors, warnings = [], []
    if not counters["feeds_successful"]:
        return {"state": "failed", "counters": counters,
                "errors": ["No RSS feed succeeded; existing articles remain available."], "warnings": []}
    state = "partial" if result["status"] != "success" or counters["feeds_failed"] or counters["invalid_articles"] else "success"
    if state == "partial":
        errors.append("Some RSS feeds or articles failed; successful publisher records were preserved.")
    try:
        analysis = analyze_recent_news(10)
        for key in ("requested", "analyzed", "failed", "deferred", "signals_detected"):
            value = analysis.get("analysis", {}).get(key)
            if type(value) is not int or value < 0:
                raise ValueError("Invalid RSS analysis counters")
            counters[f"analysis_{key}"] = value
        counters["analysis_cached"] = int(analysis.get("cached") is True)
        if analysis.get("status") != "success":
            state = "partial"
            errors.append("RSS headlines refreshed, but some article analyses failed or were deferred.")
    except Exception:
        state = "partial"
        errors.append("RSS headlines refreshed; article analysis is unavailable and will be retried.")
    return {"state": state, "counters": counters, "errors": errors, "warnings": warnings,
            "last_success_at": _timestamp(result.get("finished_at"))}


def refresh_sec(ciks, *, stopping=lambda: False):
    from app.services import sec_client, supplier_evidence_service as service
    counters = {"issuers_checked": 0, "filings_seen": 0, "filings_imported": 0,
                "filings_unchanged": 0, "discovery_cached": 0, "import_cached": 0, "filings_deferred": 0,
                "new_filings": 0, "correction_checks": 0, "filing_attempts": 0}
    issuers, success_times = [], []
    errors = []
    for cik in ciks:
        if stopping():
            break
        issuer = {"cik": cik, "company_name": None, "state": "failed", "fetched_at": None,
                  "cached": False, "filings_seen": 0, "filings_imported": 0, "filings_unchanged": 0,
                  "errors": [], "warnings": []}
        counters["issuers_checked"] += 1
        try:
            recent = sec_client.discover(cik, 2)
            structural = sec_client.discover(cik, 1, forms=STRUCTURAL_SEC_FORMS)
            for discovery, maximum in ((recent, 2), (structural, 1)):
                if (not isinstance(discovery, dict) or discovery.get("cik") != cik
                        or not isinstance(discovery.get("filings"), list) or len(discovery["filings"]) > maximum):
                    raise ValueError("Invalid SEC discovery")
            if recent.get("company_name") != structural.get("company_name"):
                raise ValueError("SEC discovery changed issuer identity")
            # Both views filter the same bounded submissions cache before their
            # individual limits. Annual/quarterly filings remain discoverable
            # when several more recent current reports occupy the general list.
            filings = []
            seen = set()
            for row in [*recent["filings"], *structural["filings"]]:
                identity = (row["cik"], row["accession"])
                if identity not in seen:
                    filings.append(row)
                    seen.add(identity)
            fetched_times = [value for value in (_timestamp(recent.get("fetched_at")), _timestamp(structural.get("fetched_at"))) if value]
            discovery = {**recent, "filings": filings, "fetched_at": max(fetched_times) if fetched_times else None,
                         "cached": recent.get("cached") is True and structural.get("cached") is True}
            issuer.update(company_name=discovery.get("company_name"), fetched_at=_timestamp(discovery.get("fetched_at")),
                          cached=discovery.get("cached") is True, filings_seen=len(discovery["filings"]))
            counters["filings_seen"] += issuer["filings_seen"]
            counters["discovery_cached"] += int(issuer["cached"])
            # The repository helper reads identity properties only,
            # avoiding full filing text reads during every scheduled cycle.
            from app.repositories import supplier_evidence_repository as repository
            identities = [(row["cik"], row["accession"]) for row in discovery["filings"]]
            known = repository.known_filing_pairs([cik], [key[1] for key in identities])
            imported_this_issuer = False
            issuer["state"] = "success"
            unseen = [row for row in discovery["filings"] if (row["cik"], row["accession"]) not in known]
            unseen_structural = [row for row in unseen if row.get("form") in STRUCTURAL_SEC_FORMS.split(",")]
            candidate = (unseen_structural[0] if unseen_structural else unseen[0] if unseen
                         else discovery["filings"][0] if discovery["filings"] else None)
            for row in discovery["filings"]:
                key = (row["cik"], row["accession"])
                if key in known:
                    issuer["filings_unchanged"] += 1
                    counters["filings_unchanged"] += 1
                if row is not candidate:
                    if key not in known:
                        counters["filings_deferred"] += 1
                        issuer["state"] = "partial"
                        issuer["warnings"] = ["Additional unseen filings are deferred to the next scheduled check."]
                    continue
                if imported_this_issuer or counters["filing_attempts"] >= 3 or stopping():
                    counters["filings_deferred"] += 1
                    issuer["state"] = "partial"
                    issuer["warnings"] = ["Additional unseen filings are deferred to the next scheduled check."]
                    continue
                counters["filing_attempts"] += 1
                imported = service.import_filing({"cik": cik, "accession": row["accession"]})
                imported_this_issuer = True
                issuer["filings_imported"] += 1
                counters["filings_imported"] += 1
                counters["import_cached"] += int(imported.get("fetch_cached") is True)
                counters["correction_checks" if key in known else "new_filings"] += 1
            if not issuer["cached"] and issuer["fetched_at"]:
                success_times.append(issuer["fetched_at"])
        except Exception:
            issuer["state"] = "partial" if issuer["filings_imported"] else "failed"
            issuer["errors"] = ["SEC discovery or filing storage failed; no substitute evidence or relationship was created."]
            errors.append(f"SEC check failed for CIK {cik}.")
        issuers.append(issuer)
    succeeded = sum(issuer["state"] in {"success", "partial"} for issuer in issuers)
    state = "success" if issuers and all(item["state"] == "success" for item in issuers) else "partial" if succeeded else "failed"
    return {"state": state, "counters": counters, "issuers": issuers, "errors": errors,
            "last_success_at": max(success_times) if success_times else None,
            "warnings": ["Automatic checks import source filings and pending passages only; relationship review and approval remain explicit.",
                         "Each issuer checks up to two latest supported filings and one latest annual/quarterly filing, deduplicated to at most three. At most one document per issuer and three documents per cycle are stored.",
                         "An unseen annual or quarterly filing takes priority over unseen current reports so ongoing current-report arrivals do not starve structural coverage.",
                         "When no unseen filing exists, the latest known filing is checked for a new immutable version. Older documents are not exhaustively monitored.",
                         "Previously stored filings are identified by accession. Their contents are rechecked only when selected for download; stored-document counts include these rechecks."]}


class LiveDataMonitor:
    def __init__(self, enabled=False, rss_interval=300, sec_interval=900,
                 sec_ciks=("320193", "1730168", "1046179", "1045810", "2488"), runtime_dir=None, *,
                 clock=time.monotonic, utc_now=lambda: datetime.now(timezone.utc),
                 rss_job=None, sec_job=None, sec_configured=None):
        if type(enabled) is not bool or type(rss_interval) is not int or not 60 <= rss_interval <= 86400:
            raise ValueError("RSS monitor interval must be 60 to 86400 seconds")
        if type(sec_interval) is not int or not 300 <= sec_interval <= 86400:
            raise ValueError("SEC monitor interval must be 300 to 86400 seconds")
        from app.services.sec_client import _cik
        ciks = tuple(_cik(value) for value in sec_ciks)
        if not 1 <= len(ciks) <= 5 or len(set(ciks)) != len(ciks):
            raise ValueError("SEC watchlist requires 1 to 5 unique CIK identifiers")
        self.enabled = enabled
        self._clock, self._utc_now = clock, utc_now
        self._runtime = Path(runtime_dir) if runtime_dir is not None else ROOT / ".runtime"
        self._leader_path = self._runtime / "live-monitor.lock"
        self._status_path = self._runtime / "live-monitor-status.json"
        self._sec_configured = sec_configured or sec_is_configured
        self._jobs = {"rss": rss_job or refresh_rss,
                      "sec": sec_job or (lambda: self._refresh_sec_rotating(ciks))}
        self._lock = threading.RLock()
        self._cycle = threading.Lock()
        self._stop, self._wake = threading.Event(), threading.Event()
        self._thread = None
        self._descriptor = None
        self._pending = set()
        self._started = False
        self._closed = False
        self._sec_rotation = 0
        self._due = {name: self._clock() for name in SOURCE_NAMES}
        self._state = {"enabled": enabled, "leader_active": False, "started_at": None, "updated_at": None,
                       "running": False, "pending_sources": [], "warnings": []}
        for name, interval in (("rss", rss_interval), ("sec", sec_interval)):
            self._state[name] = {"state": "waiting" if enabled else "disabled", "interval_seconds": interval,
                                 "last_attempt_at": None, "last_success_at": None, "next_check_at": None,
                                 "counters": {}, "errors": [], "warnings": [], "issuers": []}

    def _now(self):
        value = self._utc_now()
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Monitor clock must return a timezone-aware datetime")
        return value.astimezone(timezone.utc)

    def _refresh_sec_rotating(self, ciks):
        start = self._sec_rotation % len(ciks)
        self._sec_rotation = (start + 1) % len(ciks)
        return refresh_sec((*ciks[start:], *ciks[:start]), stopping=self._stop.is_set)

    def _sec_ready(self):
        try:
            return self._sec_configured() is True
        except Exception:
            return False

    def _acquire_leader(self):
        if self._descriptor is not None:
            return True
        descriptor = None
        try:
            self._runtime.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(self._leader_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise OSError("Monitor lock is not a regular file")
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._descriptor = descriptor
            self._state["leader_active"] = True
            self._state["started_at"] = self._now().isoformat()
            self._state["warnings"] = []
            return True
        except (OSError, BlockingIOError):
            if descriptor is not None:
                os.close(descriptor)
            return False

    def _publish(self):
        self._state["updated_at"] = self._now().isoformat()
        self._state["pending_sources"] = sorted(self._pending)
        temporary = self._runtime / f".live-monitor-{uuid.uuid4().hex}.json"
        try:
            serialized = json.dumps(self._state, allow_nan=False).encode("utf-8")
            if len(serialized) > 65536:
                raise ValueError("Monitor status exceeds bound")
            descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(serialized)
            os.replace(temporary, self._status_path)
        except (OSError, ValueError):
            self._state["warnings"] = ["Shared monitor status could not be persisted; this worker still reports its current state."]
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def start(self, *, background=True):
        with self._lock:
            if self._started or self._closed or not self.enabled:
                return
            self._started = True
            self._acquire_leader()
            if self._descriptor is not None:
                self._publish()
            if background:
                self._thread = threading.Thread(target=self._loop, name="atmograph-live-monitor", daemon=False)
                self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            self.run_due()
            self._wake.wait(1)
            self._wake.clear()

    def run_due(self):
        if not self.enabled or self._stop.is_set() or not self._started:
            return False
        with self._lock:
            if not self._acquire_leader():
                return False
        if not self._cycle.acquire(blocking=False):
            return False
        worked = False
        try:
            for name in SOURCE_NAMES:
                if self._stop.is_set():
                    break
                with self._lock:
                    state = self._state[name]
                    if name == "sec" and not self._sec_ready():
                        state.update(state="disabled", next_check_at=None, errors=[],
                                     warnings=["SEC contact is not configured; RSS monitoring remains active."])
                        self._pending.discard(name)
                        self._publish()
                        continue
                    if name not in self._pending and self._clock() < self._due[name]:
                        continue
                    self._pending.discard(name)
                    state.update(state="running", last_attempt_at=self._now().isoformat(), errors=[], warnings=[])
                    self._state["running"] = True
                    self._publish()
                worked = True
                try:
                    result = self._jobs[name]()
                    if not isinstance(result, dict) or result.get("state") not in {"success", "partial", "failed"}:
                        raise ValueError("Invalid monitor job result")
                    # Production jobs provide sanitized fixed messages. Keep
                    # arbitrary exceptions and upstream response bodies private.
                    with self._lock:
                        state.update(state=result["state"], counters=deepcopy(result.get("counters", {})),
                                     errors=deepcopy(result.get("errors", [])), warnings=deepcopy(result.get("warnings", [])),
                                     issuers=deepcopy(result.get("issuers", [])))
                        success_at = _timestamp(result.get("last_success_at"))
                        if success_at and result["state"] in {"success", "partial"}:
                            previous = _timestamp(state["last_success_at"])
                            if previous is None or success_at > previous:
                                state["last_success_at"] = success_at
                except Exception:
                    with self._lock:
                        state.update(state="failed", counters={}, errors=[f"{name.upper()} refresh failed; existing source data remains available."], warnings=[], issuers=[])
                finally:
                    with self._lock:
                        self._due[name] = self._clock() + state["interval_seconds"]
                        state["next_check_at"] = (self._now() + timedelta(seconds=state["interval_seconds"])).isoformat()
                        self._state["running"] = False
                        self._publish()
        finally:
            self._cycle.release()
        return worked

    def request_refresh(self, source="all"):
        if source not in {"rss", "sec", "all"}:
            raise HTTPException(422, detail="Refresh source must be rss, sec, or all")
        with self._lock:
            if not self.enabled or not self._started or self._stop.is_set():
                raise HTTPException(503, detail="Live monitoring is disabled or stopping")
            if self._descriptor is None:
                raise HTTPException(409, detail="This worker is a monitor follower; refresh through the leader worker")
            if self._pending or self._cycle.locked():
                raise HTTPException(409, detail="A live refresh is already queued or running")
            if source == "sec" and not self._sec_ready():
                raise HTTPException(503, detail="SEC contact configuration is missing or invalid")
            sources = [name for name in SOURCE_NAMES if source in {name, "all"} and (name != "sec" or self._sec_ready())]
            self._pending.update(sources)
            queued_at = self._now().isoformat()
            self._publish()
            self._wake.set()
            return {"status": "queued", "sources": sources, "queued_at": queued_at}

    def status(self):
        with self._lock:
            result = deepcopy(self._state)
            if not self.enabled or self._descriptor is not None:
                return result
            descriptor = None
            try:
                descriptor = os.open(self._leader_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    raise OSError("Invalid monitor lock")
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
                    result["leader_active"] = False
                    result["warnings"] = ["No active local monitor leader; this worker will retry leadership."]
                except BlockingIOError:
                    status_descriptor = os.open(self._status_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    if not stat.S_ISREG(os.fstat(status_descriptor).st_mode):
                        os.close(status_descriptor)
                        raise OSError("Invalid monitor status file")
                    with os.fdopen(status_descriptor, "rb") as stream:
                        content = stream.read(65537)
                    if len(content) > 65536:
                        raise ValueError("Oversized monitor status")
                    shared = json.loads(content)
                    # Validate shared status before exposing it to this worker.
                    from app.api.routes.live_data import MonitorStatus
                    result = MonitorStatus.model_validate(shared).model_dump(mode="json")
                    result["leader_active"] = True
            except (OSError, ValueError, RecursionError):
                result["leader_active"] = False
                result["warnings"] = ["Shared monitor status is unavailable; no live-source freshness is assumed."]
            finally:
                if descriptor is not None:
                    os.close(descriptor)
            return result

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()
        # An explicit synchronous test/caller cycle also finishes before the
        # leader lock and database ownership can be released.
        with self._cycle, self._lock:
            if self._descriptor is not None:
                self._pending.clear()
                self._state.update(leader_active=False, running=False)
                self._publish()
                fcntl.flock(self._descriptor, fcntl.LOCK_UN)
                os.close(self._descriptor)
                self._descriptor = None
            self._closed = True


def monitor_from_settings(settings):
    return LiveDataMonitor(enabled=settings.LIVE_MONITOR_ENABLED,
                           rss_interval=settings.LIVE_RSS_INTERVAL_SECONDS,
                           sec_interval=settings.LIVE_SEC_INTERVAL_SECONDS,
                           sec_ciks=settings.LIVE_SEC_CIKS.split(","))
