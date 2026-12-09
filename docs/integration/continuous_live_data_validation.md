# Continuous live-data validation — 9 December 2026

## Result and scope

Continuous source collection now belongs to the local backend. The integrated launcher starts automatic RSS checks every 300 seconds and SEC checks every 900 seconds, independently of browser visibility. A separate Live supplier evidence view displays actual reviewed SEC evidence and source-check state. The research graph and preserved ML inference bundle remain unchanged.

Automatic collection imports source documents, not approved supplier relationships. New observations require explicit review. No risk/delay model, automatic global supplier coverage, public deployment or model retraining is claimed.

## Actual running-source evidence

The monitor started at `2026-12-09T08:04:40.930016+00:00`, with `enabled=true` and an active single-host leader. The startup cycle did not require a browser ingestion request.

- **RSS:** nine actual feeds succeeded; 137 entries were fetched, seven new articles saved and 130 duplicates skipped. Ten real stored RSS articles were analyzed. No keyword signal was fabricated when none was detected. First source success: `08:04:42.542776+00:00`.
- **SEC:** Apple, Broadcom and TSMC submissions were checked using the existing configured contact and identified SEC client. Nine recent supported filings were seen. Three unseen documents were imported during the first bounded cycle; five additional documents were deferred. State was correctly `partial` because of deferred work, not because all sources failed. No source errors were reported.
- **Actual scheduled repeat:** RSS ran again at `08:09:45.002312+00:00`, without a dashboard ingestion POST. The source check succeeded at `08:09:47.134859+00:00`; next due time became `08:14:48.222007+00:00`. The default five-minute recurrence was observed in the running application, not inferred solely from configuration.
- **Manual shared queue:** the browser's Check SEC now action issued one POST and received 202. The button disabled during queued work and became available again after completion. A cached SEC metadata check preserved its original source timestamp rather than relabeling it as fresh retrieval.
- At the recorded check, Neo4j held **eight real SEC filing versions**, the **two existing agent-reviewed observations**, and the **one ongoing reviewed-disclosure edge**. The planned Broadcom/Apple agreement remained excluded. Automatic collection created **zero new approvals**.

The fifteen-minute SEC recurrence is tested with injected clocks; this validation did not wait for an entire default SEC interval. Real startup and manual SEC cycles were observed. Polling does not guarantee that the SEC or news publishers publish new information at every check.

Local raw metadata is in ignored `.runtime/continuous-startup-status.json`, `.runtime/continuous-live-proof.json` and `.runtime/continuous-status-latest.json`. None contains the configured contact address or credentials. These files are not portable seed data and are not committed.

## Tests actually executed

| Command/check | Result |
| --- | --- |
| `.venv/bin/python scripts/run_all_tests.py --live --audit` after final production changes | **All nine groups exit 0**. Backend **290**, NLP **132**, ML **132**, repository integration **141**: **695 Python tests passed**, no Python skips reported. |
| Frontend component/behavior tests in the same runner | **49 passed**, zero failed/skipped. |
| ESLint, TypeScript/Vite production build, Python dependency consistency | Exit 0. No broken Python requirements. |
| npm audit | Exit 0; **zero known vulnerabilities**. |
| `.venv/bin/python -m pytest backend/tests/test_live_data_monitor.py -o addopts='' -q` | **25 passed**, one existing dependency warning, exit 0. |
| Focused scheduler/launcher/real Neo4j checks after service readiness | **75 passed**, one dependency warning, exit 0. |
| `.venv/bin/python -m ml.inference.artifacts verify` | Exit 0; **21 original files verified**. Original training-fingerprint limitations remain documented in the existing artifact manifest. |
| Python compilation and `git diff --check` | Exit 0. |

Final unified raw log: `.runtime/continuous-final-suite.log`. Focused logs: `.runtime/continuous-focused-ready.log` and `.runtime/continuous-monitor-final.log`. Dependency deprecation warnings are retained, not suppressed as proof of compatibility with future versions.

Scheduler tests use injected clocks and synthetic source jobs. They exercise 300/900-second due times without waiting for real intervals, one-leader exclusion, follower reads/takeover, manual overlap rejection, source-specific failure/recovery, cached timestamps, bounded SEC attempts including failures, watchlist rotation and shutdown before database closure. These tests do not pretend to be external publisher retrieval; actual retrieval is recorded separately above.

Frontend tests were updated for the deliberate contract change from browser-triggered ingestion to server-owned collection. They retain manual article, ML, failure and stale-response checks, and add separate SEC graph/provenance/unknown-validity, pending/planned exclusion, isolated node selection, shared queue and read-only polling coverage.

## Defects and operational failures handled

Independent security review found that a follower could block on a FIFO substituted for the shared status file. Reads now use nonblocking/no-follow flags, require regular files, bound content and validate the typed status schema. A later deeper JSON probe reproduced a `RecursionError`; the narrow error handler now reports unavailable status instead. Regression input with 30,000 nested arrays failed before that fix and passed afterward, along with FIFO/symlink cases. No private runtime files or production sources were modified by these temporary-directory probes.

An initial focused database run was started during the intentional service restart and failed with 19 connection/setup errors while 56 non-database tests passed. That is an operational timing failure, not a passing gate. After the services reported ready, the focused run passed 75 checks and the final complete suite passed as recorded above. No tests were removed or weakened to hide the failure.

The launcher now stops the backend before its NLP/Neo4j dependencies, allowing monitor work to finish before database closure. Its backend watchdog permits 600 seconds before forced stop for a stalled process. This is not a hard immediate-cancellation guarantee for arbitrary external stalls.

## Independent browser evidence

Connected Chromium/Playwright checked all four views—Network, News, Links and Live supplier evidence—at **1440×1000**, **768×1024** and **390×844**. All twelve combinations had visible navigation and no horizontal overflow. The four-column mobile navigation did not obscure the SEC action; source and selection controls remained reachable.

The browser observed an actual 31-second visible polling interval: stored-data/status GET requests occurred, with **zero automatic ingestion POSTs**. Manual Check SEC now produced exactly one shared-queue POST with 202, then recovered its enabled state. A source node could be selected with pointer/keyboard without making ML or research traversal calls.

Temporary GET graph/status 503 responses retained the real source records/map and showed unavailable/stale warnings. Routes were restored and the next reads recovered. This is explicit mocked fault coverage, not evidence of a real SEC outage. SEC source links used HTTPS with `noopener noreferrer`. Agent review labels, filed dates and unknown contract validity were visible. Skip navigation and heading focus worked after navigation. Screenshots are ignored under `.runtime/continuous-*-evidence*.png`.

This is bounded browser/keyboard/responsive validation. No physical-device run, full screen-reader/axe audit, Firefox or WebKit certification is claimed. The initial browser profile was occupied; the parent closed its existing Playwright session before the independent tester continued. No browser settings, new automation server or unrelated process was changed.

## Integrity, privacy and remaining limits

Every research entity property and relationship still matches the original importer, excluding only the existing mutable RSS `_news_lock` bookkeeping and absent/null property equivalence: **160 nodes and 319 edges**. The model manifest verifies the original checkpoint and feature/context files. No model, training pipeline, restricted dataset or license notice changed.

The new repository lookup reads only bounded filing identities rather than entire stored document payloads. The monitor status file is atomically replaced with local permissions and sanitized messages. The real SEC contact remains in ignored configuration; no source credentials, headers or exception bodies are returned as public status.

Scope remains a single-host local application. Separate hosts require coordination. Existing explicit developer ingestion/import endpoints remain compatible and can be invoked independently; the scheduler guard coordinates automatic cycles and dashboard manual jobs. Review attribution remains caller asserted, and dated disclosures do not establish continuously verified contracts or calibrated company risk. A stopped backend cannot collect; restarting it resumes polling.

See [continuous operation and configuration](continuous_live_data.md). Open [Live supplier evidence](http://localhost:3000/#evidence) to use the new view.
