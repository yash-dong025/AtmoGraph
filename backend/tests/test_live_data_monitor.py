"""Independent scheduler tests. Fake source jobs never contact publishers."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import importlib
import json
import os
import threading

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from app.services import live_data_monitor as monitor_module


@pytest.mark.parametrize("kind", ["fifo", "symlink", "deep_json"])
def test_follower_rejects_unsafe_shared_status_without_blocking(tmp_path, kind):
    clock = Clock()
    leader, follower = create_monitor(tmp_path, clock), create_monitor(tmp_path, clock)
    leader.start(background=False)
    follower.start(background=False)
    status_path = tmp_path / "live-monitor-status.json"
    status_path.unlink()
    if kind == "fifo":
        os.mkfifo(status_path)
    elif kind == "symlink":
        target = tmp_path / "unrelated-status.json"
        target.write_text("private fixture, not monitor state")
        status_path.symlink_to(target)
    else:
        status_path.write_text("[" * 30000 + "0" + "]" * 30000)
    result, failures = [], []

    def read():
        try:
            result.append(follower.status())
        except Exception as exc:
            failures.append(exc)

    thread = threading.Thread(target=read, daemon=True)
    try:
        thread.start()
        thread.join(timeout=1)
        assert not thread.is_alive(), "Unsafe shared status blocked the reader"
        assert not failures, f"Unsafe shared status escaped validation: {failures}"
        assert result[0]["leader_active"] is False
        assert result[0]["rss"]["last_success_at"] is None
        assert result[0]["warnings"]
    finally:
        follower.stop()
        leader.stop()


class Clock:
    def __init__(self):
        self.seconds = 0
        self.origin = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
    def monotonic(self):
        return self.seconds
    def utc(self):
        return self.origin + timedelta(seconds=self.seconds)
    def advance(self, seconds):
        self.seconds += seconds


def success(clock, **extra):
    return {"state": "success", "last_success_at": clock.utc().isoformat(), "counters": {"saved": 1}, "errors": [], "warnings": [], **extra}


def create_monitor(tmp_path, clock, **changes):
    return monitor_module.LiveDataMonitor(enabled=True, runtime_dir=tmp_path, clock=clock.monotonic,
        utc_now=clock.utc, rss_job=lambda: success(clock), sec_job=lambda: success(clock), sec_configured=lambda: True, **changes)


def test_background_schedule_runs_without_browser_and_respects_source_intervals(tmp_path):
    clock, calls = Clock(), []
    monitor = monitor_module.LiveDataMonitor(enabled=True, runtime_dir=tmp_path, clock=clock.monotonic, utc_now=clock.utc,
        rss_job=lambda: calls.append("rss") or success(clock), sec_job=lambda: calls.append("sec") or success(clock), sec_configured=lambda: True)
    monitor.start(background=False)
    try:
        assert monitor.run_due() is True
        assert calls == ["rss", "sec"]
        clock.advance(299)
        assert monitor.run_due() is False
        clock.advance(1)
        assert monitor.run_due() is True
        assert calls == ["rss", "sec", "rss"]
        clock.advance(600)
        monitor.run_due()
        assert calls == ["rss", "sec", "rss", "rss", "sec"]
        assert monitor.status()["rss"]["next_check_at"] == (clock.utc() + timedelta(seconds=300)).isoformat()
    finally:
        monitor.stop()


def test_leader_exclusion_shared_status_and_takeover_after_shutdown(tmp_path):
    clock = Clock()
    first, second = create_monitor(tmp_path, clock), create_monitor(tmp_path, clock)
    first.start(background=False)
    second.start(background=False)
    try:
        assert first.run_due() is True
        assert second.run_due() is False
        assert second.status()["rss"]["last_success_at"] == first.status()["rss"]["last_success_at"]
        with pytest.raises(HTTPException) as error:
            second.request_refresh("rss")
        assert error.value.status_code == 409
        first.stop()
        assert second.status()["leader_active"] is False
        assert second.run_due() is True
        assert second.status()["leader_active"] is True
    finally:
        first.stop()
        second.stop()


def test_manual_refresh_is_queued_and_overlapping_request_is_busy(tmp_path):
    clock = Clock()
    monitor = create_monitor(tmp_path, clock)
    monitor.start(background=False)
    try:
        monitor.run_due()
        queued = monitor.request_refresh("rss")
        assert queued["status"] == "queued" and queued["sources"] == ["rss"]
        assert monitor.status()["pending_sources"] == ["rss"]
        with pytest.raises(HTTPException) as error:
            monitor.request_refresh("sec")
        assert error.value.status_code == 409
        assert monitor.run_due() is True
        assert monitor.status()["pending_sources"] == []
    finally:
        monitor.stop()


def test_missing_sec_configuration_disables_only_sec(tmp_path):
    clock, calls = Clock(), []
    monitor = monitor_module.LiveDataMonitor(enabled=True, runtime_dir=tmp_path, clock=clock.monotonic, utc_now=clock.utc,
        rss_job=lambda: calls.append("rss") or success(clock), sec_job=lambda: pytest.fail("Disabled SEC must not fetch"), sec_configured=lambda: False)
    monitor.start(background=False)
    try:
        monitor.run_due()
        assert calls == ["rss"]
        assert monitor.status()["rss"]["state"] == "success"
        assert monitor.status()["sec"]["state"] == "disabled"
        with pytest.raises(HTTPException) as error:
            monitor.request_refresh("sec")
        assert error.value.status_code == 503
        assert monitor.request_refresh("all")["sources"] == ["rss"]
    finally:
        monitor.stop()


def test_source_exception_is_sanitized_and_does_not_stop_other_source(tmp_path):
    clock = Clock()
    def failed():
        raise RuntimeError("PRIVATE_EMAIL_MARKER@example.org private upstream body")
    monitor = monitor_module.LiveDataMonitor(enabled=True, runtime_dir=tmp_path, clock=clock.monotonic, utc_now=clock.utc,
        rss_job=failed, sec_job=lambda: success(clock), sec_configured=lambda: True)
    monitor.start(background=False)
    try:
        monitor.run_due()
        result = monitor.status()
        assert result["rss"]["state"] == "failed" and result["sec"]["state"] == "success"
        assert "PRIVATE_EMAIL_MARKER" not in json.dumps(result)
        assert result["rss"]["last_success_at"] is None
    finally:
        monitor.stop()


def test_cached_checks_and_failures_do_not_advance_source_success_time(tmp_path):
    clock = Clock()
    results = [success(clock), {"state": "success", "counters": {"discovery_cached": 1}, "last_success_at": None}, {"state": "failed", "last_success_at": None}]
    monitor = monitor_module.LiveDataMonitor(enabled=True, runtime_dir=tmp_path, clock=clock.monotonic, utc_now=clock.utc,
        rss_job=lambda: success(clock), sec_job=lambda: results.pop(0), sec_configured=lambda: True)
    monitor.start(background=False)
    try:
        monitor.run_due()
        original = monitor.status()["sec"]["last_success_at"]
        for expected in ["success", "failed"]:
            clock.advance(900)
            monitor.run_due()
            status = monitor.status()["sec"]
            assert status["state"] == expected
            assert status["last_success_at"] == original
    finally:
        monitor.stop()


def test_shutdown_waits_for_active_source_before_releasing_leadership(tmp_path):
    clock, started, release, stopped = Clock(), threading.Event(), threading.Event(), threading.Event()
    def blocking_job():
        started.set()
        assert release.wait(5)
        return success(clock)
    monitor = monitor_module.LiveDataMonitor(enabled=True, runtime_dir=tmp_path, clock=clock.monotonic, utc_now=clock.utc,
        rss_job=blocking_job, sec_job=lambda: pytest.fail("Shutdown must skip remaining SEC job"), sec_configured=lambda: True)
    monitor.start()
    assert started.wait(3)
    stopper = threading.Thread(target=lambda: (monitor.stop(), stopped.set()))
    stopper.start()
    assert not stopped.wait(0.05)
    release.set()
    stopper.join(timeout=3)
    assert stopped.is_set()
    assert monitor.status()["leader_active"] is False
    assert monitor.run_due() is False


def test_disabled_monitor_does_not_create_runtime_or_contact_sources(tmp_path):
    absent = tmp_path / "not-created"
    monitor = monitor_module.LiveDataMonitor(enabled=False, runtime_dir=absent, rss_job=lambda: pytest.fail("Disabled RSS"), sec_job=lambda: pytest.fail("Disabled SEC"))
    monitor.start()
    assert monitor.run_due() is False
    assert monitor.status()["enabled"] is False
    with pytest.raises(HTTPException) as error:
        monitor.request_refresh("all")
    assert error.value.status_code == 503
    monitor.stop()
    assert not absent.exists()


def test_restart_does_not_relabel_persisted_status_as_new_success(tmp_path):
    clock = Clock()
    original = create_monitor(tmp_path, clock)
    original.start(background=False)
    original.run_due()
    old_time = original.status()["rss"]["last_success_at"]
    original.stop()
    clock.advance(86400)
    restarted = create_monitor(tmp_path, clock)
    restarted.start(background=False)
    try:
        status = restarted.status()
        assert status["rss"]["last_success_at"] is None
        assert status["rss"]["state"] == "waiting"
        assert old_time != status["started_at"]
    finally:
        restarted.stop()


@pytest.mark.parametrize("changes", [{"rss_interval": 0}, {"rss_interval": True}, {"sec_interval": 299}, {"sec_ciks": ["0"]}, {"sec_ciks": ["320193", "0000320193"]}])
def test_invalid_schedule_or_watchlist_rejected(tmp_path, changes):
    with pytest.raises(ValueError):
        monitor_module.LiveDataMonitor(enabled=True, runtime_dir=tmp_path, **changes)


def test_monitor_api_queues_bodyless_refresh_and_preserves_typed_status(tmp_path, monkeypatch):
    main = importlib.import_module("app.main")
    clock = Clock()
    monitor = create_monitor(tmp_path, clock)
    monkeypatch.setattr(main, "monitor_from_settings", lambda settings: monitor)
    # Deterministic scheduler: lifespan starts ownership, tests execute cycles.
    real_start = monitor.start
    monkeypatch.setattr(monitor, "start", lambda: real_start(background=False))
    with TestClient(main.app) as client:
        status = client.get("/api/v1/live-data/status")
        assert status.status_code == 200 and status.json()["leader_active"] is True
        result = client.post("/api/v1/live-data/refresh?source=rss")
        assert result.status_code == 202 and result.json()["sources"] == ["rss"]
        assert client.post("/api/v1/live-data/refresh?source=rss").status_code == 409
        assert client.post("/api/v1/live-data/refresh?source=arbitrary").status_code == 422
        assert client.post("/api/v1/live-data/refresh?source=rss", json={"url": "https://evil.com"}).status_code == 422
        assert client.get("/api/v1/live-data/status").json()["pending_sources"] == ["rss"]


def test_lifespan_stops_monitor_before_database_close(monkeypatch):
    main = importlib.import_module("app.main")
    events = []
    class Monitor:
        def start(self):
            events.append("start")
        def stop(self):
            events.append("stop")
    monkeypatch.setattr(main, "monitor_from_settings", lambda settings: Monitor())
    monkeypatch.setattr(main.db, "close", lambda: events.append("db_close"))
    with TestClient(main.app):
        assert events == ["start"]
    assert events == ["start", "stop", "db_close"]


def test_refresh_rss_zero_success_skips_signal_analysis(monkeypatch):
    from app.services import news_service, news_live_service
    monkeypatch.setattr(news_service, "nlp_request", lambda *args, **kwargs: {"source": "rss", "status": "failed", "total_fetched": 0, "total_saved": 0, "duplicates_skipped": 0, "invalid_articles": 0, "feeds_successful": 0, "feeds_failed": 9})
    monkeypatch.setattr(news_live_service, "analyze_recent_news", lambda *args: pytest.fail("No successful feed must not analyze"))
    result = monitor_module.refresh_rss()
    assert result["state"] == "failed" and result.get("last_success_at") is None


def test_refresh_sec_preserves_partial_issuer_failures_and_never_reviews_relationships(monkeypatch):
    from app.services import sec_client, supplier_evidence_service as service
    from app.repositories import supplier_evidence_repository as repository
    ciks = ["0000000001", "0000000002", "0000000003"]
    calls = []
    def discover(cik, limit, forms=None):
        if cik == ciks[1]:
            raise RuntimeError("Private upstream details")
        rows = [{"cik": cik, "accession": f"{int(cik):010d}-26-00000{i}", "form": "10-Q" if i == 2 else "8-K"} for i in range(3)]
        return {"cik": cik, "company_name": "Synthetic Issuer", "fetched_at": "2026-12-09T12:00:00Z", "cached": False,
                "filings": rows[2:] if forms else rows[:limit]}
    monkeypatch.setattr(sec_client, "discover", discover)
    monkeypatch.setattr(repository, "known_filing_pairs", lambda *args: set())
    monkeypatch.setattr(service, "import_filing", lambda payload: calls.append(payload) or {"fetch_cached": False})
    monkeypatch.setattr(service, "create_observation", lambda *args: pytest.fail("Automatic refresh cannot assert relationships"))
    monkeypatch.setattr(service, "review_observation", lambda *args: pytest.fail("Automatic refresh cannot approve relationships"))
    result = monitor_module.refresh_sec(ciks)
    assert result["state"] == "partial"
    assert len(calls) == 2 and len({row["cik"] for row in calls}) == 2
    assert [row["state"] for row in result["issuers"]] == ["partial", "failed", "partial"]
    assert result["counters"]["filings_deferred"] == 4
    assert "Private upstream details" not in json.dumps(result)


def test_sec_cached_metadata_does_not_claim_fresh_publisher_check(monkeypatch):
    from app.services import sec_client, supplier_evidence_service as service
    from app.repositories import supplier_evidence_repository as repository
    cik, accession = "0000000001", "0000000001-26-000001"
    monkeypatch.setattr(sec_client, "discover", lambda *args, **kwargs: {"cik": cik, "company_name": "Synthetic Issuer", "fetched_at": "2026-12-09T10:00:00Z", "cached": True, "filings": [{"cik": cik, "accession": accession, "form": "10-Q"}]})
    monkeypatch.setattr(repository, "known_filing_pairs", lambda *args: {(cik, accession)})
    monkeypatch.setattr(service, "import_filing", lambda payload: {"fetch_cached": True})
    result = monitor_module.refresh_sec([cik])
    assert result["last_success_at"] is None
    assert result["issuers"][0]["fetched_at"] == "2026-12-09T10:00:00+00:00"
    assert result["issuers"][0]["cached"] is True
    assert result["counters"]["correction_checks"] == 1
    assert result["counters"]["new_filings"] == 0


def test_sec_document_attempts_remain_bounded_when_every_import_fails(monkeypatch):
    from app.services import sec_client, supplier_evidence_service as service
    from app.repositories import supplier_evidence_repository as repository
    ciks = [f"{value:010d}" for value in range(1, 6)]
    calls = []
    monkeypatch.setattr(sec_client, "discover", lambda cik, limit, **kwargs: {"cik": cik, "company_name": "Synthetic Issuer", "fetched_at": "2026-12-09T10:00:00Z", "cached": False,
        "filings": [{"cik": cik, "accession": f"{int(cik):010d}-26-000001", "form": "10-Q"}]})
    monkeypatch.setattr(repository, "known_filing_pairs", lambda *args: set())
    def fail(payload):
        calls.append(payload)
        raise RuntimeError("Synthetic import failure")
    monkeypatch.setattr(service, "import_filing", fail)
    result = monitor_module.refresh_sec(ciks)
    assert len(calls) <= 3
    assert result["counters"]["filings_imported"] == 0
    assert result["counters"]["filings_deferred"] >= 2


def test_watchlist_rotation_prevents_tail_issuers_starving_between_cycles(tmp_path, monkeypatch):
    calls = []
    def refresh(ciks, **kwargs):
        calls.append(tuple(ciks))
        return {"state": "success", "counters": {}}
    monkeypatch.setattr(monitor_module, "refresh_sec", refresh)
    monitor = monitor_module.LiveDataMonitor(enabled=True, runtime_dir=tmp_path, sec_ciks=["1", "2", "3", "4", "5"])
    ciks = tuple(f"{value:010d}" for value in range(1, 6))
    for _ in range(5):
        monitor._refresh_sec_rotating(ciks)
    assert [values[0] for values in calls] == list(ciks)
    assert all(set(values) == set(ciks) for values in calls)


def test_monitor_lock_symlink_never_mutates_unrelated_file(tmp_path):
    target = tmp_path / "unrelated.txt"
    target.write_text("Preserve unrelated file")
    (tmp_path / "live-monitor.lock").symlink_to(target)
    clock = Clock()
    monitor = create_monitor(tmp_path, clock)
    monitor.start(background=False)
    try:
        assert monitor.run_due() is False
        assert monitor.status()["leader_active"] is False
        assert target.read_text() == "Preserve unrelated file"
    finally:
        monitor.stop()


def test_monitor_prefers_unseen_structural_filing_when_recent_events_are_all_eight_k(monkeypatch):
    from app.services import sec_client, supplier_evidence_service as service
    from app.repositories import supplier_evidence_repository as repository
    cik = '0001045810'
    structural = {'cik': cik, 'accession': '0001045810-26-000010', 'form': '10-Q'}
    recent = [{'cik': cik, 'accession': f'0001045810-26-00000{i}', 'form': '8-K'} for i in [1, 2]]
    discoveries, imports = [], []
    def discover(requested_cik, limit, forms=None):
        discoveries.append((requested_cik, limit, forms))
        return {'cik': cik, 'company_name': 'Synthetic NVIDIA fixture', 'fetched_at': '2026-12-09T10:00:00Z', 'cached': False,
                'filings': [structural] if forms is not None else recent[:limit]}
    monkeypatch.setattr(sec_client, 'discover', discover)
    monkeypatch.setattr(repository, 'known_filing_pairs', lambda *args: set())
    monkeypatch.setattr(service, 'import_filing', lambda payload: imports.append(payload) or {'fetch_cached': False})
    result = monitor_module.refresh_sec([cik])
    assert any(forms and {'10-K', '10-Q', '20-F'} <= set(forms.split(',')) for _, _, forms in discoveries)
    assert len(imports) == 1
    assert imports[0]['accession'] == structural['accession']
    assert result['counters']['filing_attempts'] == 1


def test_default_watchlist_includes_five_explicit_registrants_without_name_guessing():
    from app.config import Settings
    settings = Settings(_env_file=None)
    ciks = {value.zfill(10) for value in settings.LIVE_SEC_CIKS.split(',')}
    assert ciks == {'0000320193', '0001730168', '0001046179', '0001045810', '0000002488'}
