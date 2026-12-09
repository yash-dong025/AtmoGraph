# Live RSS news and signal provenance

The default dashboard now uses real articles fetched from configured public RSS feeds. Previously, the overview showed the most recently stored **signals**. The displayed signals came from synthetic verification records, so they occupied the overview even though hundreds of real RSS articles were already stored. Earlier analyzed RSS articles without keywords did not create signals. The article list also used original ingestion order before pagination, leaving old headlines on the first page.

## Current workflow

1. Load stored RSS articles and RSS-derived signals immediately.
2. The integrated backend monitor fetches configured publisher feeds at startup and every five minutes, including when the browser is closed. The Fetch live RSS button queues that same guarded backend job.
3. The visible dashboard reads stored headlines and monitor status every 30 seconds. Publisher, original URL and publication date/time remain attached to each article. Source fetching is no longer triggered by automatic browser POST requests.
4. The backend job analyzes at most ten recent canonical stored RSS articles through the existing NLP/backend adapter. No raw text is relabeled as RSS.
5. Browser reads reload RSS-derived keyword signals. A real article with no configured keyword produces no signal; it still remains visible as a real headline. See [continuous source ownership and lifecycle](continuous_live_data.md).

Manual and mock records are preserved. They are excluded from the default reading list, headline cards, counts, signal panels and map highlights. An explicit manual article analysis remains visible in its own submitted-article result. No destructive cleanup, relabeling or replacement of real publisher metadata is used.

## API contract

| Endpoint | Contract |
|---|---|
| `GET /api/v1/news` | Default `source_type=rss`, `order=published_desc`; supports `limit` 1–200 and `offset`. |
| `GET /api/v1/news/signals` | Default `source_type=rss`; filters before ordering and pagination. |
| `POST /api/v1/news/ingest` | Fetches real configured RSS feeds; returns actual feed/save/duplicate counters and completion timestamps. |
| `POST /api/v1/news/analyze-recent?limit=10` | Bodyless, limit 1–10. Analyzes only validated canonical RSS candidates; returns analysis counts, failures, completion time and cache status. |
| Explicit archive access | Use `source_type=manual`, `mock` or `all` on the backend listing endpoints. These origins are never silently promoted to RSS. |

The standalone NLP list retains ingestion order by default for compatibility. The backend explicitly requests `source_type=rss&order=published_desc`. Filtering and ordering occur before pagination and totals reflect the requested origin. Dated articles appear newest first; undated articles come afterward using their actual ingestion time. Missing publication dates remain unknown. Signal ordering compares UTC epoch instants, avoiding timezone-offset tie errors.

Before any recent-analysis graph access, the returned article must exactly match the validated candidate snapshot, including ID, content, origin, publisher, URL and timestamps. A substituted response fails rather than writing a prediction or changing provenance. The existing immutable identity and managed graph transaction rules still apply.

## Refresh, cache and failures

The UI has a separate background refresh state, so RSS retrieval/analysis does not freeze company selection, graph traversal, inference or manual drafts. Per-request versions stop older article/signal reads overwriting newer data. Browser read polling pauses while hidden and timers are cleaned up on unmount. The backend's single-leader queue prevents overlapping scheduled/dashboard refreshes and continues collecting without an open page. The older explicit ingestion/analysis APIs remain available for developer use.

Freshness labels use the server's actual RSS check completion time and feed counters. A successful fetch with zero new articles can be entirely valid because the feed entries are duplicates. Zero successful feeds is a refresh failure, not evidence of fresh data. Previously cached headlines remain available with an explicit warning. Analysis failure does not hide successfully fetched headlines.

Recent analysis has a process-local nonblocking lock, a five-minute cache for successful unchanged canonical candidate snapshots, and a maximum of ten candidates. Cached responses retain the original analysis completion timestamp and are labeled reused. Failed/partial batches are not cached as successful. Changed article content or provenance invalidates the cache.

The 45-second analysis budget is **cooperative between articles**, not a hard endpoint deadline. NLP HTTP requests receive a timeout of up to eight seconds per network phase; an in-flight database operation uses its existing driver timeout and can outlast the cooperative budget. Remaining work is reported as deferred. No database transaction is unsafely cancelled. Canonical IDs and atomic graph snapshots keep repeated processing idempotent across workers; the cache is not a distributed lock.

## Evidence and limits

Validation uses mocked boundary/component tests for error paths, actual temporary NLP stores for chronology, actual UUID-owned Neo4j fixtures for source filtering and timezone ordering, and real HTTP/browser checks against publisher-fetched data. Manual/mock verification records remain explicitly synthetic and are excluded by application defaults even when integration tests preserve them in local stores. Temporary RSS-shaped database fixtures are UUID-owned and removed in test cleanup; they are not publisher-fetched data.

A real local fetch reached all nine configured feeds, read 137 entries and reported duplicates honestly. Recent analysis processed ten real RSS articles and yielded two unverified keyword signals. The default signal endpoint returned only RSS-derived records while the explicit all-origin endpoint retained earlier verification records. Exact final test/browser results are recorded in [the validation report](live_news_validation.md).

RSS is periodically refreshed publisher data, not a tick-by-tick streaming service or independent verification of publisher claims. News signals remain unverified keyword evidence, not calibrated company-risk, confirmed impact, severity or delivery-delay predictions. The ML checkpoint and research graph are unchanged.
