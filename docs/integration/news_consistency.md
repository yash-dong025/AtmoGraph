# Article identity, RSS provenance, and graph consistency

This change fixes the news integration boundary while preserving the ML model, weights, feature context, link score semantics, and inference endpoints.

## Request contracts

- `POST /api/v1/news/analyze` accepts submitted article text with origin `manual` or `mock`; omission defaults to `manual`. Claiming `source_type="rss"` is rejected by request validation. A supplied source name or URL remains a user assertion, not proof that the system fetched it.
- `POST /api/v1/news/analyze/{article_id}` analyzes the canonical article already stored by the NLP service. No request body or metadata override is accepted. The backend calls the corresponding bodyless NLP route. Unknown IDs return `404`.
- The NLP service applies the same restriction at raw `POST /api/nlp/analyze`. Its existing RSS ingestor remains responsible for creating RSS records. The stored-ID route reads the persisted article rather than trusting browser-supplied RSS content.

Explicit article IDs must use 1–128 ASCII letters, digits, underscore, dot, colon, apostrophe, or hyphen; `.` and `..` are excluded. Unsafe IDs are rejected before submission persistence. Empty submission IDs still receive the existing generated content ID. Unsafe legacy records remain preserved and require explicit data review.

The frontend sends only the stored ID for an untouched selected article. Editing content or source clears that ID and changes origin to manual. A graph-save failure that confirms NLP persistence retains the canonical ID so an explicit retry uses the stored route.

## Canonical identity

Identity is resolved under the article-store lock **before extraction**. The resolver returns the actual persisted article. Identical content from the same origin reuses that record and preserves its ID and provenance. It never annotates a rejected incoming record under an unstored ID.

These cases return `409` instead of silently overwriting records:

- An existing ID is supplied with different content.
- A stored URL is reused with changed content.
- A duplicate would cross origins, such as manual content inheriting stored RSS provenance.
- ID, URL, or content keys resolve ambiguously to different stored records.
- A stored identifier is ambiguous or a graph record conflicts with canonical article identity.

Articles are immutable snapshots. To analyze genuinely different manual content, submit it as a separate record without claiming an existing article's URL/ID; do not overwrite the source snapshot. Version-history editing is outside this fix. Existing RSS batch ingestion keeps its deduplication behavior.

Storage uses a shared lock by resolved file path, plus POSIX file locking for supported macOS/Linux execution, so independent storage objects and local worker processes cannot overwrite each other's JSON updates. Article and annotation files remain separate: extraction failure can leave a stored article without an annotation, which is safe to retry. The invariant is that no new annotation points to an article that was rejected by storage.

## Graph transaction boundary

Article provenance, analysis metadata, current signals, and company mention links form one Neo4j managed write transaction. An early article lock serializes replacement of the same article. Canonical identity is checked before analysis replacement.

Successful replacement removes stale signal/mention state, including a reanalysis with no signals. Repeating identical canonical inputs and outputs produces the same analysis revision. A failure rolls back the entire graph snapshot and preserves the prior committed analysis. This does not change unrelated articles or company risk properties.

## Failure and retry semantics

NLP JSON persistence and Neo4j are separate services; there is no distributed transaction between them. A request is not reported as fully complete until graph commit succeeds.

Successful analysis reports canonical `article_id`, `nlp_status="stored"`, `graph_status="committed"`, and `analysis_revision`. When NLP succeeded but graph persistence fails, the response identifies the canonical article, reports NLP as stored and the graph as not committed, and provides an explicit stored-ID retry route. A network timeout before a valid NLP response leaves NLP persistence status unknown; it must not claim that nothing was stored.

Input-schema errors return `422`; unknown stored articles return `404`; identity conflicts return `409`; malformed upstream articles/annotations return `502`; service/database unavailability returns `503`. Typed upstream validation checks safe article/annotation IDs, title, origin, counts, timestamps, nonblank entity names, and entity offsets before matching or graph writes. Raw responses must also match the submitted HTML-normalized content hash; internally valid output for another article is rejected. Case and whitespace normalization still permit canonical duplicate reuse.

## Compatibility and limits

The new stored-ID endpoint is additive. Raw RSS submission is intentionally rejected because it allowed forged provenance; clients must use stored IDs instead. Existing manually submitted news remains supported. Existing graph, disruption, prediction, and ML inference APIs retain their roles.

This change does not introduce a validated disruption classifier, change keyword quality, calibrate model scores, retrospectively authenticate legacy news records, or authorize public deployment. Existing records remain unverified news evidence. Publisher identity and report truth still require independent verification.

See [the validation report](news_consistency_validation.md) for commands, 397 passing tests, real-service evidence, independent review, and blocked browser/lint/dependency checks.
