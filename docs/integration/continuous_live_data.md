# Continuous live-source updates

The local application now owns source polling in the backend instead of relying on an open browser tab. This extends the existing RSS and SEC integrations; it does not change the trained ML model or automatically approve supplier relationships.

## How updates work

Start the project with:

```bash
.venv/bin/python scripts/run_local.py
```

The integrated launcher enables the lifespan-owned monitor. It checks RSS on startup and every five minutes, and SEC on startup and every fifteen minutes. Checks continue while the backend runs, including when the dashboard is hidden or closed. Stopping the backend stops the monitor. This is periodic polling, not an always-hosted service or a guarantee that publishers disclose new information every interval.

The default SEC watchlist is Apple (`320193`), Broadcom (`1730168`), TSMC (`1046179`), NVIDIA (`1045810`) and AMD (`2488`). SEC requests reuse the identified client, fixed source URLs, response bounds, cache semantics and shared request pacing described in [SEC integration](sec_relationships.md). A real `SEC_CONTACT_EMAIL` remains required. Missing SEC contact disables SEC checks while RSS continues.

RSS checks fetch actual publisher feeds and then analyze a bounded recent batch through the existing NLP/backend adapter. Headlines can exist without disruption keywords. Signals remain unverified news evidence and do not become company-risk predictions.

SEC checks discover recent supported filings, import bounded source documents and retain canonical source passages. Additional unseen filings can be deferred to later cycles. Existing source versions remain immutable. Automatic collection does not create approved supplier claims. Explicit review is still required before an observation appears in the reviewed relationship map.

## Dashboard

Open [Live supplier evidence](http://localhost:3000/#evidence) for the separate reviewed SEC graph, source links, filing dates, scope, agent/human-labeled review attribution, and unknown current contract validity. Planned assertions stay separate from ongoing disclosures. Recent stored filings and records without reviewed assertions make review gaps visible.

The Network overview remains the research graph. SEC evidence does not update the frozen ML graph, enable inference for new entity IDs, or replace research traversal. Link scores remain experimental and uncalibrated.

Browser refreshes read stored news, signals and monitor status. Automatic browser requests do not trigger publisher/SEC ingestion. Visible-page reads refresh every 30 seconds; hiding the tab pauses browser polling while backend collection continues. The Fetch live RSS and Check SEC now buttons request the same guarded backend jobs used by the scheduler. Duplicate queued/running refresh requests return a clear busy response instead of creating overlapping dashboard jobs.

Status labels distinguish source checks, cached source metadata, partial failures, last successful checks and next scheduled checks. Cached data remains visible during outages with a warning. No matching evidence or no new filings does not mean no relationship or zero risk.

## Configuration

The integrated launcher enables the monitor by default. Standalone backend startup leaves it disabled unless explicitly enabled, so tests and developer tools do not unexpectedly contact external sources.

| Environment variable | Default and meaning |
| --- | --- |
| `LIVE_MONITOR_ENABLED` | Standalone default `false`; integrated launcher default `true`. |
| `LIVE_RSS_INTERVAL_SECONDS` | `300`; supported range 60–86,400 seconds. |
| `LIVE_SEC_INTERVAL_SECONDS` | `900`; supported range 300–86,400 seconds. |
| `LIVE_SEC_CIKS` | `320193,1730168,1046179,1045810,2488`; 1–5 unique nonzero CIKs. |
| `SEC_CONTACT_EMAIL` | Real local contact, retained outside Git. |

Restart the backend after changing configuration. Configuration intervals describe scheduling after a completed attempt. A slow source operation can delay later work; missed intervals are not replayed in a burst.

## API and operational boundaries

- `GET /api/v1/live-data/status` reads monitoring state without requesting external data.
- Bodyless `POST /api/v1/live-data/refresh?source=rss`, `sec`, or `all` queues an immediate guarded check and returns 202. Busy/follower requests return 409; disabled or unavailable configuration returns 503. Caller-supplied URLs, source content and arbitrary refresh bodies are not accepted.
- Existing standalone ingestion/import APIs remain compatible developer interfaces. The scheduler guard coordinates automatic cycles and dashboard manual refreshes; it does not turn every historical developer endpoint into a scheduler request.
- One advisory lock elects a monitor leader across workers sharing the same local runtime directory. Followers read the leader's bounded status file and do not run competing automatic cycles. This is a single-host design; separate hosts need separate operational coordination.
- Shared status contains no contact addresses, upstream response bodies, request headers or credentials. It is stored atomically in ignored `.runtime/`. Database source evidence remains in Neo4j.
- Source failures do not erase earlier evidence or fabricate successful source checks. A restarted leader begins a new monitor session; it does not relabel old status as a new retrieval.
- Shutdown signals the monitor, waits for active synchronous work/transactions, then closes the database driver. The launcher stops the backend before NLP/Neo4j and allows a 600-second backend grace period before its existing forced-stop watchdog applies. Existing network timeouts and cooperative budgets apply; this is not a promise of immediate cancellation during an operating-system or database stall.

The source watchlist and recent-filings bounds are deliberately limited. They do not provide complete global supply-chain coverage. New or amended evidence does not automatically revoke older reviewed assertions; explicit source review remains necessary. A production deployment, authenticated review workflow and validated disruption-risk/delay model remain separate work.

## Verification

The implementation uses injected clocks and mocked source jobs for scheduler timing, duplicate-worker exclusion, partial failures, recovery and shutdown tests. These tests are separate from actual publisher/SEC HTTP checks and real Neo4j validation. Frontend tests verify that browser polling is read-only and that source/provenance/error labels remain accurate. Browser checks cover the new evidence view and responsive navigation. See the [completed validation report](continuous_live_data_validation.md) for exact commands, real source checks, browser evidence and remaining limits.
