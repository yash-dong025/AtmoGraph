"""Bounded SEC EDGAR access with identified requests and immutable text versions.

Filing discovery is not relationship verification. Only fixed SEC origins are
requested; user-provided URLs, redirects, and environment proxies are disabled.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
from functools import lru_cache
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import time
import unicodedata

import httpx

ROOT = Path(__file__).resolve().parents[3]
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
MAX_TEXT_BYTES = 1024 * 1024
MAX_HTML_DEPTH = 256
MAX_HTML_EVENTS = 200_000
CACHE_SECONDS = 300
REQUEST_INTERVAL = 0.5
REQUEST_BUDGET_SECONDS = 20
SUPPORTED_FORMS = frozenset({"10-K", "10-K/A", "10-Q", "10-Q/A", "8-K", "8-K/A", "20-F", "20-F/A", "6-K", "6-K/A"})
_RATE_MUTEX = threading.Lock()


class SECInvalidInput(ValueError):
    """Caller supplied an unsupported identifier or limit."""


class SECConfigurationError(RuntimeError):
    """A real public contact is required before contacting SEC."""


class SECUpstreamError(RuntimeError):
    def __init__(self, message: str, *, status_code: int = 503,
                 upstream_status: int | None = None, retry_after_seconds: int | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.upstream_status = upstream_status
        self.retry_after_seconds = retry_after_seconds


def _cik(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,10}", value) or int(value) == 0:
        raise SECInvalidInput("CIK must contain 1 to 10 digits and must not be zero")
    return value.zfill(10)


def _accession(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}", value):
        raise SECInvalidInput("Accession must use the SEC 10-2-6 digit format")
    return value


def _forms(value: str | None) -> frozenset[str] | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > 100:
        raise SECInvalidInput("SEC forms must be a CSV list of at most 10 supported form types")
    forms = [form.strip() for form in value.split(",")]
    if (not 1 <= len(forms) <= 10 or len(set(forms)) != len(forms)
            or any(form not in SUPPORTED_FORMS for form in forms)):
        raise SECInvalidInput("SEC forms must be distinct supported filing types")
    return frozenset(forms)


def _document_name(value: object) -> str:
    if (not isinstance(value, str) or len(value) > 200 or ".." in value
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.(?:html|htm)", value, re.IGNORECASE)):
        raise SECUpstreamError("SEC supplied an unsupported primary document name", status_code=502)
    return value


def _contact(value: object) -> str:
    if not isinstance(value, str) or len(value) > 254 or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]*@[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?\.[A-Za-z]{2,63}", value):
        raise SECConfigurationError("Configure SEC_CONTACT_EMAIL with a real public contact email before SEC requests")
    local, domain = value.rsplit("@", 1)
    if (".." in value or local.endswith(".") or len(local) > 64 or len(domain) > 253
            or any(not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label) for label in domain.split("."))
            or domain.lower() in {"example.com", "example.org", "example.net", "test.com", "localhost.com"}
            or domain.lower().endswith((".invalid", ".localhost", ".test", ".example", ".local"))
            or local.lower() in {"your-email", "your_email", "you", "placeholder", "changeme"}):
        raise SECConfigurationError("Configure SEC_CONTACT_EMAIL with a real public contact email before SEC requests")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _plain(value: object, field: str, maximum: int = 500) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(unicodedata.category(char).startswith("C") for char in value)):
        raise SECUpstreamError(f"SEC supplied invalid {field}", status_code=502)
    return value.strip()


def _filing_date(value: object, field: str, *, optional: bool = False) -> str | None:
    if optional and value == "":
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise SECUpstreamError(f"SEC supplied an invalid {field}", status_code=502)
    try:
        date.fromisoformat(value)
    except ValueError:
        raise SECUpstreamError(f"SEC supplied an invalid {field}", status_code=502) from None
    return value


def _acceptance_datetime(value: object) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})", value):
        raise SECUpstreamError("SEC supplied an invalid acceptance timestamp", status_code=502)
    if value[-1] != "Z" and (int(value[-5:-3]) > 23 or int(value[-2:]) > 59):
        raise SECUpstreamError("SEC supplied an invalid acceptance timestamp", status_code=502)
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError):
        raise SECUpstreamError("SEC supplied an invalid acceptance timestamp", status_code=502) from None


def _unique_json_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON metadata key")
        result[key] = value
    return result


class _FilingTextParser(HTMLParser):
    """Retain visible textual paragraphs only, never executable HTML."""
    _SKIP = {"script", "style", "head", "noscript", "svg", "ix:hidden"}
    _VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    _BLOCK = {"p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table", "br", "hr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._stack: list[tuple[str, bool]] = []
        self._parts: list[str] = []
        self._bytes = 0
        self._events = 0
        self.truncated = False

    def _event(self):
        self._events += 1
        if self._events > MAX_HTML_EVENTS:
            raise ValueError("Unsupported filing HTML complexity")

    def _append(self, text: str):
        encoded = text.encode("utf-8")
        remaining = MAX_TEXT_BYTES - self._bytes
        if len(encoded) > remaining:
            self.truncated = True
            text = encoded[:remaining].decode("utf-8", errors="ignore")
            encoded = text.encode("utf-8")
        if text:
            self._parts.append(text)
            self._bytes += len(encoded)

    def handle_starttag(self, tag, attrs):
        self._event()
        if len(self._stack) >= MAX_HTML_DEPTH:
            raise ValueError("Unsupported filing HTML nesting")
        attributes = dict(attrs)
        style = re.sub(r"\s+", "", attributes.get("style") or "").lower()
        hidden = (bool(self._stack and self._stack[-1][1]) or tag in self._SKIP
                  or "hidden" in attributes or (attributes.get("aria-hidden") or "").lower() == "true"
                  or "display:none" in style or "visibility:hidden" in style)
        if tag in self._BLOCK and not hidden:
            self._append("\n")
        if tag not in self._VOID:
            self._stack.append((tag, hidden))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self._VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        self._event()
        if tag in self._BLOCK and not (self._stack and self._stack[-1][1]):
            self._append("\n")
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][0] == tag:
                del self._stack[index:]
                break

    def handle_data(self, data):
        self._event()
        if self._stack and self._stack[-1][1]:
            return
        clean = "".join(char if not unicodedata.category(char).startswith("C") or char in "\n\r\t" else " " for char in data)
        self._append(clean)

    def text(self) -> str:
        return "\n".join(line for paragraph in "".join(self._parts).splitlines()
                         if (line := " ".join(paragraph.split())))


class SECClient:
    """Small synchronous client with cross-worker pacing and bounded caches."""

    def __init__(self, contact_email: str, *, transport: httpx.BaseTransport | None = None,
                 rate_lock_path: Path | None = None):
        contact = _contact(contact_email)
        self._headers = {"User-Agent": f"AtmoGraph/1.0 {contact}", "Accept-Encoding": "gzip, deflate"}
        self._transport = transport
        self._rate_lock_path = Path(rate_lock_path) if rate_lock_path is not None else ROOT / ".runtime/sec-rate.lock"
        self._submissions: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._documents: OrderedDict[tuple[str, str, str, str], tuple[float, dict]] = OrderedDict()
        self._lock = threading.RLock()

    def _pace(self):
        if not _RATE_MUTEX.acquire(timeout=3):
            raise SECUpstreamError("SEC request pacing is busy; retry later")
        descriptor = None
        locked = False
        try:
            self._rate_lock_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(self._rate_lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise SECUpstreamError("SEC request pacing storage is unavailable")
            deadline = time.monotonic() + 3
            while True:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise SECUpstreamError("SEC request pacing is busy; retry later") from None
                    time.sleep(0.05)
            previous = os.read(descriptor, 64).decode("ascii", errors="ignore")
            try:
                last = float(previous)
            except ValueError:
                last = 0.0
            now = time.time()
            delay = REQUEST_INTERVAL - (now - last)
            if math.isfinite(delay) and delay > 0:
                time.sleep(min(delay, REQUEST_INTERVAL))
            os.lseek(descriptor, 0, os.SEEK_SET)
            os.ftruncate(descriptor, 0)
            os.write(descriptor, str(time.time()).encode("ascii"))
        except OSError:
            raise SECUpstreamError("SEC request pacing storage is unavailable") from None
        finally:
            if descriptor is not None:
                if locked:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)
            _RATE_MUTEX.release()

    @staticmethod
    def _retry_delay(header: str | None) -> int:
        if header is None:
            return 1
        if len(header) > 100:
            return 6
        try:
            if re.fullmatch(r"[0-9]+", header):
                return min(int(header), 3600)
            parsed = parsedate_to_datetime(header)
            if parsed.tzinfo is None:
                return 6
            return min(max(0, math.ceil((parsed - datetime.now(timezone.utc)).total_seconds())), 3600)
        except (ValueError, TypeError, OverflowError):
            return 6

    def _request(self, url: str, *, maximum: int, json_body: bool) -> tuple[bytes, str]:
        # Cooperative budget checked at response/chunk boundaries. HTTPX's
        # phase timeouts also apply; this is not a hard wall-clock cancellation.
        deadline = time.monotonic() + REQUEST_BUDGET_SECONDS
        for attempt in range(2):
            self._pace()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SECUpstreamError("SEC request exceeded its time budget; retry later")
            try:
                with httpx.Client(headers=self._headers, timeout=min(10, remaining), follow_redirects=False,
                                  trust_env=False, transport=self._transport) as client:
                    with client.stream("GET", url, headers={"Accept": "application/json" if json_body else "text/html,application/xhtml+xml"}) as response:
                        if time.monotonic() >= deadline:
                            raise SECUpstreamError("SEC request exceeded its time budget; retry later")
                        status = response.status_code
                        if status in {429, 503}:
                            delay = self._retry_delay(response.headers.get("Retry-After"))
                            if attempt == 0 and delay <= 5:
                                retry_delay = delay
                            else:
                                raise SECUpstreamError("SEC is rate-limited or temporarily unavailable; retry later",
                                                       upstream_status=status, retry_after_seconds=delay)
                        elif status != 200:
                            raise SECUpstreamError("SEC did not provide the requested public filing data",
                                                   upstream_status=status)
                        else:
                            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                            allowed = {"application/json"} if json_body else {"text/html", "application/xhtml+xml"}
                            if content_type not in allowed:
                                raise SECUpstreamError("SEC returned an unexpected document type", status_code=502)
                            length = response.headers.get("Content-Length")
                            if length is not None and (len(length) > 20 or not length.isascii() or not length.isdigit() or int(length) > maximum):
                                raise SECUpstreamError("SEC response exceeds the supported size", status_code=502)
                            chunks, count = [], 0
                            for chunk in response.iter_bytes(chunk_size=65536):
                                if time.monotonic() >= deadline:
                                    raise SECUpstreamError("SEC request exceeded its time budget; retry later")
                                count += len(chunk)
                                if count > maximum:
                                    raise SECUpstreamError("SEC response exceeds the supported size", status_code=502)
                                chunks.append(chunk)
                            return b"".join(chunks), response.encoding or "utf-8"
                if time.monotonic() + retry_delay >= deadline:
                    raise SECUpstreamError("SEC request exceeded its time budget; retry later")
                time.sleep(retry_delay)
            except httpx.HTTPError:
                raise SECUpstreamError("SEC request failed or timed out; retry later") from None
        raise SECUpstreamError("SEC request failed; retry later")

    def _metadata(self, cik: str) -> tuple[dict, bool]:
        now = time.monotonic()
        entry = self._submissions.get(cik)
        if entry is not None and now - entry[0] < CACHE_SECONDS:
            self._submissions.move_to_end(cik)
            return deepcopy(entry[1]), True
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        raw, _ = self._request(url, maximum=MAX_JSON_BYTES, json_body=True)
        try:
            payload = json.loads(raw, object_pairs_hook=_unique_json_keys)
            if not isinstance(payload, dict) or _cik(str(payload.get("cik", ""))) != cik:
                raise ValueError("Issuer mismatch")
            name = _plain(payload.get("name"), "company name")
            recent = payload["filings"]["recent"]
            columns = ("accessionNumber", "form", "filingDate", "reportDate", "primaryDocument")
            if not isinstance(recent, dict) or any(not isinstance(recent.get(column), list) for column in columns):
                raise ValueError("Invalid recent filing arrays")
            size = len(recent["accessionNumber"])
            if any(len(recent[column]) != size for column in columns):
                raise ValueError("Mismatched recent filing arrays")
            acceptance = recent.get("acceptanceDateTime")
            if acceptance is not None and (not isinstance(acceptance, list) or len(acceptance) != size):
                raise ValueError("Mismatched acceptance timestamps")
            retrieved = _utc_now()
            filings = []
            for index in range(min(size, 1000)):
                form = recent["form"][index]
                if not isinstance(form, str):
                    raise ValueError("Invalid filing form")
                if form not in SUPPORTED_FORMS:
                    continue
                accession = _accession(recent["accessionNumber"][index])
                document = _document_name(recent["primaryDocument"][index])
                filings.append({
                    "cik": cik, "company_name": name, "accession": accession, "form": form,
                    "filing_date": _filing_date(recent["filingDate"][index], "filing date"),
                    "report_date": _filing_date(recent["reportDate"][index], "report date", optional=True),
                    "acceptance_datetime": _acceptance_datetime(acceptance[index]) if acceptance is not None else None,
                    "primary_document": document,
                    "source_url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{document}",
                    "filing_metadata_fetched_at": retrieved,
                })
            if len({row["accession"] for row in filings}) != len(filings):
                raise ValueError("Duplicate SEC accessions")
        except (ValueError, TypeError, KeyError, UnicodeDecodeError, RecursionError):
            raise SECUpstreamError("SEC returned invalid filing metadata", status_code=502) from None
        result = {"cik": cik, "company_name": name, "source_url": url, "filings": filings,
                  "fetched_at": retrieved,
                  "warnings": ["Only supported forms among the most recent 1000 submission rows are searched; older filing history is not fetched.",
                               "Filings are source documents, not verified supplier relationships or risk predictions."]}
        self._submissions[cik] = (time.monotonic(), result)
        self._submissions.move_to_end(cik)
        while len(self._submissions) > 32:
            self._submissions.popitem(last=False)
        return deepcopy(result), False

    def discover(self, cik: str, limit: int = 3, forms: str | None = None) -> dict:
        cik = _cik(cik)
        selected_forms = _forms(forms)
        if type(limit) is not int or not 1 <= limit <= 3:
            raise SECInvalidInput("SEC discovery limit must be between 1 and 3")
        with self._lock:
            result, cached = self._metadata(cik)
            filings = result["filings"]
            if selected_forms is not None:
                filings = [row for row in filings if row["form"] in selected_forms]
            result["filings"] = filings[:limit]
            result["cached"] = cached
            return result

    def get_filing(self, cik: str, accession: str) -> dict:
        cik, accession = _cik(cik), _accession(accession)
        with self._lock:
            metadata, _ = self._metadata(cik)
            row = next((row for row in metadata["filings"] if row["accession"] == accession), None)
            if row is None:
                raise SECUpstreamError("Filing not found in supported recent SEC submissions; older filing history is not searched", status_code=404)
            prefix = (cik, accession, row["primary_document"])
            for key, (cached_at, document) in list(self._documents.items()):
                if key[:3] == prefix and time.monotonic() - cached_at < CACHE_SECONDS:
                    self._documents.move_to_end(key)
                    return {**deepcopy(document), "cached": True}
            raw, encoding = self._request(row["source_url"], maximum=MAX_DOCUMENT_BYTES, json_body=False)
            try:
                html = raw.decode(encoding, errors="replace")
                beginning = html[:65536].lower()
                if ("your request originates from an undeclared automated tool" in beginning
                        or "request rate threshold exceeded" in beginning
                        or re.search(r"<(?:title|h[1-3])[^>]*>\s*(?:sec\.gov\s*\|\s*)?access denied\s*<", beginning)):
                    raise SECUpstreamError("SEC returned an access restriction page instead of a filing", upstream_status=200)
                parser = _FilingTextParser()
                parser.feed(html)
                parser.close()
                text = parser.text()
            except (LookupError, ValueError, RecursionError, AssertionError):
                raise SECUpstreamError("SEC returned an unreadable filing document", status_code=502) from None
            if not text:
                raise SECUpstreamError("SEC filing has no supported visible text", status_code=502)
            content_hash = hashlib.sha256(raw).hexdigest()
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            version = hashlib.sha256(f"{cik}:{accession}:{row['primary_document']}:{content_hash}".encode("ascii")).hexdigest()
            result = {**row, "filing_id": f"secfiling_{version}", "content_sha256": content_hash,
                      "text_sha256": text_hash, "text": text, "text_truncated": parser.truncated,
                      "retrieved_at": _utc_now(), "cached": False,
                      "warnings": ["Extracted text is evidence for review, not a verified relationship or risk forecast."]}
            if parser.truncated:
                result["warnings"].append("Visible text was truncated; absence of a claim does not establish absence of a relationship.")
            key = (*prefix, content_hash)
            self._documents[key] = (time.monotonic(), deepcopy(result))
            self._documents.move_to_end(key)
            while len(self._documents) > 16:
                self._documents.popitem(last=False)
            return result


@lru_cache(maxsize=1)
def get_sec_client() -> SECClient:
    from app.config import get_settings
    return SECClient(getattr(get_settings(), "SEC_CONTACT_EMAIL", ""))


def discover(cik: str, limit: int = 3, forms: str | None = None) -> dict:
    _forms(forms)
    if forms is None:
        return get_sec_client().discover(cik, limit)
    return get_sec_client().discover(cik, limit, forms=forms)


def get_filing(cik: str, accession: str) -> dict:
    return get_sec_client().get_filing(cik, accession)
