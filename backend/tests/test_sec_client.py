"""Independent SEC boundary checks. All publisher HTTP uses MockTransport."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import importlib
import json

import httpx
import pytest


CIK = "320193"
ACCESSION = "0000320193-26-000001"
DOCUMENT = "aapl-20260101.htm"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK0000320193.json"
DOCUMENT_URL = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/aapl-20260101.htm"


def submissions(document=DOCUMENT):
    return {"cik": "320193", "name": "Synthetic SEC QA Company", "filings": {"recent": {
        "accessionNumber": [ACCESSION], "filingDate": ["2026-01-02"],
        "reportDate": ["2026-01-01"], "form": ["10-K"], "primaryDocument": [document],
    }}}


@pytest.fixture
def sec():
    return importlib.import_module("app.services.sec_client")


def make_client(sec, tmp_path, handler, contact="qa@atmograph.org"):
    return sec.SECClient(contact, transport=httpx.MockTransport(handler), rate_lock_path=tmp_path / "sec-rate.lock")


@pytest.mark.parametrize("cik", ["", "0", "0000000000", "-1", "1.5", "320193/../../x", "https://evil.com", "1?x=1", "1\nHost:evil", "12345678901", None, True])
def test_invalid_cik_never_reaches_transport(sec, tmp_path, cik):
    def handler(request):
        pytest.fail("Invalid CIK must be rejected before network")
    client = make_client(sec, tmp_path, handler)
    with pytest.raises((sec.SECInvalidInput, ValueError)):
        client.discover(cik)


@pytest.mark.parametrize("accession", ["", "../../etc/passwd", "0000320193-26-000001/x", "https://evil.com", "000032019326000001", "0000320193-2-000001", None])
def test_invalid_accession_never_reaches_transport(sec, tmp_path, accession):
    client = make_client(sec, tmp_path, lambda request: pytest.fail("Invalid accession must not fetch"))
    with pytest.raises((sec.SECInvalidInput, ValueError)):
        client.get_filing(CIK, accession)


@pytest.mark.parametrize("contact", ["", "not-an-email", "a@example.com", "a@test.com", "a@localhost", "qa@atmograph.org\r\nInjected: x"])
def test_missing_or_placeholder_contact_prevents_http(sec, tmp_path, contact):
    with pytest.raises((sec.SECConfigurationError, ValueError)):
        client = make_client(sec, tmp_path, lambda request: pytest.fail("Contact must be valid before HTTP"), contact)
        client.discover(CIK)


def test_discovery_uses_only_fixed_sec_url_and_configured_contact(sec, tmp_path):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=submissions())
    result = make_client(sec, tmp_path, handler).discover(CIK)
    assert [str(request.url) for request in calls] == [SUBMISSIONS_URL]
    assert "qa@atmograph.org" in calls[0].headers["user-agent"]
    assert result["cik"] == "0000320193"
    assert result["filings"][0]["accession"] == ACCESSION
    assert result["filings"][0]["source_url"] == DOCUMENT_URL
    assert result["filings"][0]["form"] == "10-K"


def test_discovery_cache_is_copy_isolated_and_preserves_source_fetch_time(sec, tmp_path):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, json=submissions())
    client = make_client(sec, tmp_path, handler)
    initial = client.discover(CIK)
    fetched = initial["fetched_at"]
    initial["filings"][0]["company_name"] = "Poisoned copy"
    cached = client.discover("0000320193")
    assert len(calls) == 1
    assert cached["cached"] is True
    assert cached["fetched_at"] == fetched
    assert cached["filings"][0]["company_name"] != "Poisoned copy"


def test_real_body_hashes_and_canonical_text_exclude_hidden_content(sec, tmp_path):
    import hashlib
    body = b"<html><head><title>Not passage</title></head><body><script>Invented supplier</script><style>.bad{}</style><p>Parts Company supplies Buyer Company.</p><div hidden>Hidden rival supplies Buyer Company.</div><ix:hidden>Hidden filing context</ix:hidden></body></html>"
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, json=submissions()) if str(request.url) == SUBMISSIONS_URL else httpx.Response(200, content=body, headers={"Content-Type": "text/html"})
    client = make_client(sec, tmp_path, handler)
    first = client.get_filing(CIK, ACCESSION)
    assert calls == [SUBMISSIONS_URL, DOCUMENT_URL]
    assert first["source_url"] == DOCUMENT_URL
    assert first["content_sha256"] == hashlib.sha256(body).hexdigest()
    assert first["text_sha256"] == hashlib.sha256(first["text"].encode()).hexdigest()
    assert "Parts Company supplies Buyer Company." in first["text"]
    for hidden in ["Not passage", "Invented supplier", "Hidden rival", "Hidden filing context"]:
        assert hidden not in first["text"]
    assert first["text_truncated"] is False
    cached = client.get_filing(CIK, ACCESSION)
    assert cached["cached"] is True and cached["retrieved_at"] == first["retrieved_at"]
    assert len(calls) == 2


@pytest.mark.parametrize("document", ["../../evil.htm", "/absolute.htm", "https://evil.com/a.htm", "a.htm?x=1", "a.htm#x", "a%2f.htm", "evil\\a.htm"])
def test_untrusted_metadata_cannot_redirect_archive_path(sec, tmp_path, document):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, json=submissions(document))
    client = make_client(sec, tmp_path, handler)
    with pytest.raises((sec.SECInvalidInput, sec.SECUpstreamError, ValueError)):
        client.get_filing(CIK, ACCESSION)
    assert all(url == SUBMISSIONS_URL for url in calls)


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_redirects_are_rejected_without_following_external_host(sec, tmp_path, status):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(status, headers={"Location": "https://evil.com/leak"})
    with pytest.raises(sec.SECUpstreamError):
        make_client(sec, tmp_path, handler).discover(CIK)
    assert calls == [SUBMISSIONS_URL]


def test_access_denied_error_does_not_leak_body_or_contact(sec, tmp_path):
    def handler(request):
        return httpx.Response(403, text="Private upstream body QA_SECRET_MARKER")
    with pytest.raises(sec.SECUpstreamError) as error:
        make_client(sec, tmp_path, handler).discover(CIK)
    message = str(error.value)
    assert "QA_SECRET_MARKER" not in message and "qa@atmograph.org" not in message
    assert error.value.upstream_status == 403


def test_large_retry_after_returns_clear_error_without_unbounded_retry(sec, tmp_path):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "600"})
    with pytest.raises(sec.SECUpstreamError) as error:
        make_client(sec, tmp_path, handler).discover(CIK)
    assert len(calls) == 1
    assert error.value.upstream_status == 429


def test_timeout_is_sanitized_upstream_failure(sec, tmp_path):
    def handler(request):
        raise httpx.ReadTimeout("secret request detail", request=request)
    with pytest.raises(sec.SECUpstreamError) as error:
        make_client(sec, tmp_path, handler).discover(CIK)
    assert "secret request detail" not in str(error.value)


def test_submissions_stream_size_is_bounded(sec, tmp_path):
    class TooLarge(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(4):
                yield b" " * (1024 * 1024)
    with pytest.raises(sec.SECUpstreamError):
        make_client(sec, tmp_path, lambda request: httpx.Response(200, stream=TooLarge(), headers={"Content-Type": "application/json"})).discover(CIK)


def test_missing_accession_does_not_fabricate_filing(sec, tmp_path):
    client = make_client(sec, tmp_path, lambda request: httpx.Response(200, json=submissions()))
    with pytest.raises((sec.SECInvalidInput, sec.SECUpstreamError)):
        client.get_filing(CIK, "0000320193-26-999999")


@pytest.mark.parametrize("status", [429, 503])
def test_transient_response_retries_once_then_succeeds(sec, tmp_path, status):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(status, headers={"Retry-After": "0"}) if len(calls) == 1 else httpx.Response(200, json=submissions())
    result = make_client(sec, tmp_path, handler).discover(CIK)
    assert len(calls) == 2 and result["filings"]


@pytest.mark.parametrize("status", [429, 503])
def test_repeated_transient_failure_has_only_two_attempts(sec, tmp_path, status):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(status, headers={"Retry-After": "0"})
    with pytest.raises(sec.SECUpstreamError):
        make_client(sec, tmp_path, handler).discover(CIK)
    assert len(calls) == 2


def test_shared_rate_file_requires_delay_between_uncached_requests(sec, tmp_path, monkeypatch):
    delays = []
    monkeypatch.setattr(sec.time, "sleep", delays.append)
    client = make_client(sec, tmp_path, lambda request: httpx.Response(200, json=submissions()))
    client._pace()
    client._pace()
    assert len(delays) == 1 and 0 < delays[0] <= 0.5


def test_rate_lock_symlink_is_rejected_without_network_or_target_mutation(sec, tmp_path):
    target = tmp_path / "unrelated.txt"
    target.write_text("Keep original content")
    lock = tmp_path / "sec-rate.lock"
    lock.symlink_to(target)
    with pytest.raises(sec.SECUpstreamError):
        make_client(sec, tmp_path, lambda request: pytest.fail("Unsafe pacing path must not fetch")).discover(CIK)
    assert target.read_text() == "Keep original content"


@pytest.mark.parametrize("change", [
    {"cik": "999"}, {"name": "\x00issuer"}, {"filings": {"recent": []}},
])
def test_malformed_or_wrong_issuer_metadata_is_not_cached(sec, tmp_path, change):
    payload = {**submissions(), **change}
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=payload)
    client = make_client(sec, tmp_path, handler)
    for _ in range(2):
        with pytest.raises(sec.SECUpstreamError):
            client.discover(CIK)
    assert len(calls) == 2


def test_decompressed_json_size_bound_prevents_gzip_expansion(sec, tmp_path):
    import gzip
    expanded = json.dumps(submissions()).encode() + b" " * (2 * 1024 * 1024)
    compressed = gzip.compress(expanded)
    response = lambda request: httpx.Response(200, content=compressed, headers={"Content-Encoding": "gzip", "Content-Type": "application/json"})
    with pytest.raises(sec.SECUpstreamError):
        make_client(sec, tmp_path, response).discover(CIK)


def test_large_filing_body_rejected_before_text_is_accepted(sec, tmp_path):
    def handler(request):
        if str(request.url) == SUBMISSIONS_URL:
            return httpx.Response(200, json=submissions())
        return httpx.Response(200, content=b"x" * (8 * 1024 * 1024 + 1), headers={"Content-Type": "text/html"})
    with pytest.raises(sec.SECUpstreamError):
        make_client(sec, tmp_path, handler).get_filing(CIK, ACCESSION)


def test_text_truncation_is_explicit_and_utf8_bounded(sec, tmp_path):
    text = "é" * (600 * 1024)
    body = ("<html><body><p>" + text + "</p></body></html>").encode()
    def handler(request):
        if str(request.url) == SUBMISSIONS_URL:
            return httpx.Response(200, json=submissions())
        return httpx.Response(200, content=body, headers={"Content-Type": "text/html; charset=utf-8"})
    result = make_client(sec, tmp_path, handler).get_filing(CIK, ACCESSION)
    assert result["text_truncated"] is True
    assert len(result["text"].encode()) <= 1024 * 1024


@pytest.mark.parametrize("html", ["<div>" * 8000 + "</span>" * 8000, "<br>" * 200_001])
def test_adversarial_html_complexity_rejected_and_not_cached(sec, tmp_path, html):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, json=submissions()) if str(request.url) == SUBMISSIONS_URL else httpx.Response(200, text=html, headers={"Content-Type": "text/html"})
    client = make_client(sec, tmp_path, handler)
    for _ in range(2):
        with pytest.raises(sec.SECUpstreamError) as error:
            client.get_filing(CIK, ACCESSION)
        assert error.value.status_code == 502
    assert calls.count(DOCUMENT_URL) == 2


@pytest.mark.parametrize("body", [
    "<html><title>SEC.gov | Access Denied</title><p>Request cannot be served.</p></html>",
    "<html><p>Your request originates from an undeclared automated tool</p></html>",
])
def test_http_200_access_restriction_is_not_a_canonical_filing(sec, tmp_path, body):
    def handler(request):
        return httpx.Response(200, json=submissions()) if str(request.url) == SUBMISSIONS_URL else httpx.Response(200, text=body, headers={"Content-Type": "text/html"})
    with pytest.raises(sec.SECUpstreamError):
        make_client(sec, tmp_path, handler).get_filing(CIK, ACCESSION)


def test_legitimate_filing_mentions_of_access_denied_are_not_block_pages(sec, tmp_path):
    body = "<html><title>Issuer Form 10-K</title><p>Our supplier systems may report access denied during maintenance.</p></html>"
    def handler(request):
        return httpx.Response(200, json=submissions()) if str(request.url) == SUBMISSIONS_URL else httpx.Response(200, text=body, headers={"Content-Type": "text/html"})
    result = make_client(sec, tmp_path, handler).get_filing(CIK, ACCESSION)
    assert "access denied during maintenance" in result["text"]


def test_optional_acceptance_timestamp_is_utc_and_unknown_is_not_midnight(sec, tmp_path):
    payload = submissions()
    payload["filings"]["recent"]["acceptanceDateTime"] = ["2026-01-02T15:30:00+05:30"]
    client = make_client(sec, tmp_path, lambda request: httpx.Response(200, json=payload))
    assert client.discover(CIK)["filings"][0]["acceptance_datetime"] == "2026-01-02T10:00:00+00:00"
    missing = make_client(sec, tmp_path, lambda request: httpx.Response(200, json=submissions()))
    assert missing.discover(CIK)["filings"][0]["acceptance_datetime"] is None


def test_stream_budget_rejects_a_response_that_arrives_after_deadline(sec, tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(sec.time, "monotonic", lambda: clock[0])
    def handler(request):
        clock[0] = 21.0
        return httpx.Response(200, json=submissions())
    client = make_client(sec, tmp_path, handler)
    monkeypatch.setattr(client, "_pace", lambda: None)
    with pytest.raises(sec.SECUpstreamError, match="time budget"):
        client.discover(CIK)


def test_structural_form_filter_runs_before_limit_and_reuses_canonical_metadata_cache(sec, tmp_path):
    payload = submissions()
    forms = ["8-K", "8-K", "8-K", "10-Q", "10-K", "20-F"]
    recent = payload["filings"]["recent"]
    for key in recent:
        recent[key] = [recent[key][0]] * len(forms)
    recent["form"] = forms
    recent["accessionNumber"] = [f"0000320193-26-{number:06d}" for number in range(1, len(forms) + 1)]
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, json=payload)
    client = make_client(sec, tmp_path, handler)
    default = client.discover(CIK, 3)
    assert [row["form"] for row in default["filings"]] == ["8-K", "8-K", "8-K"]
    annual = client.discover(CIK, 1, forms="10-K,10-Q,20-F")
    assert [row["form"] for row in annual["filings"]] == ["10-Q"]
    assert annual["cached"] is True and len(calls) == 1
    assert annual["fetched_at"] == default["fetched_at"]


@pytest.mark.parametrize("forms", ["", "unsupported", "10-K,unsupported", "10-K/../../x", ["10-K"], True])
def test_invalid_structural_form_filters_never_contact_sec(sec, tmp_path, forms):
    client = make_client(sec, tmp_path, lambda request: pytest.fail("Invalid forms must fail before publisher HTTP"))
    with pytest.raises((sec.SECInvalidInput, ValueError)):
        client.discover(CIK, 1, forms=forms)
