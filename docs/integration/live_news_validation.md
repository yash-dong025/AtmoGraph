# Live RSS correction validation — 7–8 December 2026

## Outcome

The default dashboard now displays actual publisher-fetched RSS headlines, newest publication dates first. It refreshes on opening and every five minutes while visible, then analyzes recent canonical RSS articles through the existing NLP/Neo4j pipeline. It does not manufacture news, publication dates, graph matches or signals.

The earlier overview showed derived signals rather than current headlines. Three analyzed verification records dominated that view, and the unfiltered article list paginated oldest-ingested entries first. Those records were genuine test artifacts, not real news; their appearance as the default latest-news content was the defect.

The correction preserves manual/mock records without showing them in default headlines, reading lists, counts, signal panels or map highlights. Explicit manual analysis remains separate. Archive APIs retain `source_type=manual|mock|all` access. No records were relabeled or deleted to manufacture a live result.

## Implemented behavior

- Backend news/signals default to `source_type=rss`, with filtering before pagination. Article requests use `order=published_desc`; the standalone NLP API retains its original ingestion-order default for compatibility.
- Publication timestamps sort chronologically in UTC. Undated articles remain undated and follow dated articles. Neo4j compares epoch instants so offset-equivalent timestamps do not reorder ties incorrectly.
- The overview shows actual RSS headline cards with publisher, original URL and local publication date/time. Headlines are independent of whether a keyword signal was detected.
- Refresh fetches real publishers, publishes the headline list immediately, then requests bounded background analysis of at most ten stored RSS articles. Graph/ML interactions and manual drafts remain usable.
- Canonical response binding validates the full returned article against the selected RSS snapshot before graph access. Changed origin, content, publisher, URL or dates fail without a graph read/write.
- Success-only cache reuse is explicit and retains the original analysis completion time. Partial/error/deferred counts are visible. A failed publisher fetch preserves cached headlines and reports failure, including the zero-successful-feed case.
- Old article/signal responses cannot overwrite fresher results. One in-flight refresh per page, visibility-aware polling and cleanup prevent overlapping timers and duplicate calls.
- Signal evidence from an explicit manual submission uses its actual canonical article metadata and never enters RSS state or highlights.

See [the API, cache and timeout details](live_news.md). The 45-second batch budget is cooperative between articles; HTTP/driver operations are not represented as a hard endpoint deadline.

## Actual live data and browser results

Independent Chromium testing confirmed a real automatic RSS refresh:

- **137 entries fetched**, **137 duplicates**, **0 new records**, **9 feeds succeeded**, **0 failed**. A duplicate-only successful fetch is valid; it is not replaced by fabricated new entries.
- **10 canonical RSS articles analyzed**, **2 unverified keyword signals**. A later unchanged-candidate request reused this successful analysis and showed its earlier completion timestamp.
- The first headline cards were current BBC Business/World RSS records, ordered by their original 7 December publication timestamps, with real external source links.
- The default signal endpoint returned only the two RSS-derived records. Explicit all-origin access retained those plus three prior verification records.
- Actual stored-article analysis used a bodyless canonical-ID request and preserved title/source. An article with no configured keyword returned zero signals.

Chromium desktop/tablet/mobile-emulation checks at **1440×1000**, **768×1024** and **390×844**, across all three views, found no horizontal overflow and no synthetic default content. While background analysis was held pending, fetched headlines remained visible, a manual draft stayed editable and actual GraphSAGE inference completed. Mocked publisher/analysis 503 responses retained cached RSS and reported clear failures; actual retry succeeded after removing interception. Only deliberate fault-test console errors occurred.

All interception routes were restored. Screenshots remain local/ignored under `.runtime/rss-final-{1440,768,390}-{network,news,links}.png`. No publisher data or browser scratch was committed as a dataset.

## Automated validation actually run

From the repository root, with the local stack ready:

```bash
.venv/bin/python scripts/run_all_tests.py --live --audit
.venv/bin/python -m ml.inference.artifacts verify
git diff --check
```

| Group | Result |
|---|---|
| Backend/API, including recent-RSS regression tests | **159 passed**, 6.69 seconds |
| Standalone NLP, including publication ordering | **132 passed**, 2.49 seconds |
| ML | **132 passed**, 4.02 seconds |
| Root integration/launcher/actual Neo4j/HTTP | **51 passed**, 6.37 seconds |
| Python total | **474 passed**, no skips |
| Frontend component interaction tests | **41 passed**, no skips |
| Frontend lint | Passed, exit 0 |
| TypeScript/production build | Passed, exit 0 |
| Python dependency consistency | Passed, exit 0 |
| npm audit | **0 vulnerabilities**, exit 0 |
| Model artifact verification | **21 files verified**; recorded training fingerprints matched |
| Diff whitespace check | Passed, exit 0 |

All nine requested runner command groups exited 0. Existing third-party deprecation warnings remain visible. No tests were weakened or skipped to produce these results. Transport fixtures were updated for the documented origin/order query and real new background calls; existing manual/retry/ML assertions were preserved.

New coverage includes filter-before-pagination, timezone-equivalent date ordering, immutable provenance, full canonical candidate/response binding, cache metadata invalidation, concurrent batch rejection, timeout deferral, failed-cache handling, latest-headline rendering without signals, hidden-page polling, unmount cleanup, stale response rejection and zero-feed-success failures. Actual Neo4j tests used exact UUID-owned fixtures and cleaned only those records.

An initial full live run hit the shutdown window during a controlled restart: ports had closed before the previous Neo4j process finished exiting. The launcher consequently refused its existing PID, and live tests failed while services were down. No database files were removed. After graceful completion, the stack was started, all four readiness checks passed, and the entire suite was rerun successfully. The failed attempt remains in ignored `.runtime/live-news-first-suite.log`; the successful final run is `.runtime/live-news-final-suite.log`.

## Scope and remaining limits

- Independent architecture, test and security review accepted the scoped correction. Source/credential checks found no new trust-boundary issue.
- No dependencies, license notices, ML code, weights, graph features or datasets changed. Existing model/data hashes passed.
- News is periodically refreshed RSS, not a tick-by-tick streaming feed. Provider outages or old/undated publisher entries are shown honestly.
- Keyword signals are unverified evidence; matching and source truth remain limited. No risk/delay prediction or model retraining was added.
- Browser testing used Chromium and mobile emulation; other engines, physical devices, complete screen-reader review and axe were not run.

Open [the local dashboard](http://localhost:3000/#network). The real RSS view and refresh controls are available in Network overview and News & signals.

## 8 December revalidation and delivery

The same implementation was rechecked before committing the live-data correction. A real publisher fetch at **2026-12-08T11:43:17 UTC** reached all nine feeds: **137 entries fetched, 95 newly saved, zero feeds failed**. The RSS-only archive contained **516 articles** at that point. The newest three original publication timestamps were `2026-12-08T11:42:25Z`, `2026-12-08T11:35:44Z` and `2026-12-08T11:34:47Z`.

Ten recent canonical RSS articles completed real NLP/graph analysis successfully with **zero new keyword signals**. Existing two genuine RSS signals remained available with their original dates; no signal was fabricated to make the refresh look productive.

The entire unified runner was rerun on 8 December with live tests and audit enabled: **474 Python tests and 41 frontend component tests passed**, no skips, all nine command groups exited zero. Backend/NLP/ML/root counts were 159/132/132/51. Frontend lint, TypeScript/build, dependency consistency and npm audit passed; the npm audit reported zero known vulnerabilities. The trusted artifact manifest again verified all 21 files with no model or dataset changes.

Today's local raw evidence is ignored at `.runtime/live-news-2026-12-08.json` and `.runtime/live-news-2026-12-08-suite.log`. Publisher data, runtime credentials and screenshots remain outside the source commit.
