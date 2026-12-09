# SEC filings and reviewed supplier evidence

This integration discovers public SEC filings, stores bounded source evidence in Neo4j, and records explicit supplier-relationship reviews. It preserves the research graph and the original GraphSAGE inference bundle. It does not train a model, infer disruption probabilities, or automatically approve relationships from company co-mentions.

## Configure identified SEC access

Set `SEC_CONTACT_EMAIL` to a real project contact in the repository-root `.env` file, or in the backend process environment. Keep the actual value out of Git. Both `.env.example` files intentionally leave it blank. Restart the backend after changing configuration; settings and the client are cached per process. This contact identifies requests to SEC; it is not a reviewer identity and is not returned in API responses.

The [SEC access policy](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data) asks automated clients to declare their User-Agent and limits traffic to 10 requests per second. This client identifies AtmoGraph and the configured contact. Local processes sharing the same `.runtime/sec-rate.lock` are paced to at most two request starts per second. Separate hosts must coordinate their combined traffic independently. Missing or placeholder configuration fails before any HTTP request.

Start the existing local stack:

```bash
.venv/bin/python scripts/run_local.py
```

Open [backend API documentation](http://127.0.0.1:8010/docs). New routes are under `/api/v1/supplier-evidence`. This phase adds backend APIs; the current React research graph remains a separate view.

The subsequent [continuous-monitoring integration](continuous_live_data.md) adds scheduled backend collection and a separate [Live supplier evidence dashboard](http://localhost:3000/#evidence). The research graph remains distinct. Direct filing APIs below remain available for explicit developer/reviewer requests.

## API endpoints

All paths below follow `/api/v1/supplier-evidence`:

| Method and path | Purpose |
| --- | --- |
| `GET /sec/status` | Check whether identifying contact configuration is valid, without returning the address or contacting SEC. |
| `GET /sec/companies/{cik}/filings?limit=3` | Discover up to three recent supported filings with source timestamps and cache state. |
| `POST /sec/filings/import` | Import a validated `{ "cik": "1730168", "accession": "0001730168-26-000080" }` selection from issuer submissions. |
| `GET /filings` and `GET /filings/{filing_id}` | Read stored filing metadata and initial source passages, excluding full document text. |
| `POST /filings/{filing_id}/passages/search` | Search stored canonical text using a literal `term` and a `limit` from 1 to 20. Store matching source spans without changing the filing version. |
| `POST /observations` | Submit a pending assertion referencing an existing filing and passage. |
| `GET /observations` and `GET /observations/{observation_id}` | Read assertions and their review history. |
| `POST /observations/{observation_id}/reviews` | Append an approved, rejected or revoked decision using an expected version. |
| `GET /relationships` and `GET /graph` | Read the separate current reviewed-disclosure projection. |

For example, after configuring contact and starting the stack:

```bash
curl 'http://127.0.0.1:8010/api/v1/supplier-evidence/sec/companies/1730168/filings?limit=3'
curl -X POST 'http://127.0.0.1:8010/api/v1/supplier-evidence/sec/filings/import' \
  -H 'Content-Type: application/json' \
  -d '{"cik":"1730168","accession":"0001730168-26-000080"}'
```

The accession example identifies a dated real Broadcom filing; it is not guaranteed to remain within the recent-submissions window. Select a returned accession when an example has aged out. Use the actual returned filing and passage IDs in subsequent requests. The API rejects caller-supplied source URLs, replacement evidence text and automatic approval fields.

An observation supplies `filing_id`, `passage_id`, `supplier_name`, `customer_name`, `relationship_status`, `scope`, and optional `valid_from`/`valid_to`. A review supplies `expected_version`, `decision`, `reviewer`, `reviewer_kind` (`human` or `agent`), and `reason`. Approval additionally requires `supplier_entity_id`, `customer_entity_id`, and `identity_notes` explaining the mapping. IDs must identify existing distinct graph entities; an exact name mention alone does not approve that mapping.

## Source and review workflow

1. Discover a registrant's recent supported filings using its CIK. [SEC submissions APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) expose filing metadata, not normalized supplier/customer relationships. Discovery reads supported forms among at most the most recent 1,000 submission rows; older history is outside this bounded connector.
2. Import a selected accession. The client verifies it against that issuer's submissions metadata and constructs the primary-document URL itself. An accession prefix can identify a filing agent; it must not be assumed to be the issuer CIK. Arbitrary URLs and document paths are not accepted.
3. Store an immutable filing version and hash-bound passages from its canonical visible text. Raw HTML is never executed or rendered. A new source content hash produces a new version; prior observations retain their original evidence. Repeated imports of the same version reuse its first stored provenance rather than inventing a new publication or retrieval time. Initial extraction returns at most 50 keyword passages. Literal passage search can find later claims within the retained text, adding at most 20 source spans per request and 1,000 stored spans per filing. It never inserts names or invented wording into a passage.
4. Submit a supplier/customer assertion using an existing passage ID. Both party names need passage support, or one party may explicitly use the validated filer name as context for statements such as “we” or “our suppliers.” Filer context is marked and does not prove a role. A pending assertion is not an accepted supply edge.
5. Review the source passage, direction, scope, status, entity mappings and any stated validity dates. Approval requires two distinct existing Neo4j entity IDs and an explanation of the mapping. Review decisions are appended with server timestamps and an expected version. Concurrent or stale decisions fail instead of overwriting history.
6. Read the separate reviewed-evidence relationship or graph endpoint. It includes only the latest approved ongoing assertions with eligible stated dates and existing endpoints. Planned, terminated, rejected and revoked records retain their history but do not become ongoing evidence edges.

Reviews are local caller assertions, not authenticated attestations. An agent's review must be labeled as an agent review; a configured SEC contact does not establish human approval. Public or multi-user deployment requires a separate authentication/authorization design.

## Evidence semantics

- Publication/filing date, SEC acceptance time when available, report date, retrieval time, review time and explicit validity dates describe different facts. Unknown validity stays unknown.
- An approved ongoing disclosure with no complete stated validity interval is labeled `current_contract_validity_unknown`. It is not proof of current shipments, a complete commercial supplier graph, or uninterrupted future supply.
- Discovery candidates and keyword-selected passages never approve themselves. A legal relationship, material amount, product scope, forward-looking plan, negation or agreement termination requires source review.
- The reviewed graph is an evidence projection. It does not call the old research `create_relation` function or write `SUPPLIES_TO` edges. Existing research IDs, risk fields, graph feature files and checkpoint embeddings remain unchanged.
- Adding an evidence relationship does not update the model context or make a new entity eligible for ML inference. Link scores remain experimental and uncalibrated.
- Missing filings, missing relationship evidence and unavailable SEC access do not mean no relationship or zero risk.

## Network and failure boundaries

Only fixed HTTPS SEC submissions and archive origins are requested. Paths come from validated identifiers and issuer metadata. Redirects, environment proxies, caller-supplied URLs and unsupported document filenames are disabled. Source metadata and document responses have explicit byte limits; extracted visible text is bounded. Truncation and searched-history limits are reported.

Submissions and document caches are bounded to five minutes and retain original fetch timestamps. Cached data is labeled as cached. Failed refreshes are reported; stale data is not relabeled as a successful live retrieval. SEC 403, throttling, malformed metadata, blocked pages, oversized responses and network failures return clear errors without fabricated filings or relationships. Retry waits are bounded. HTTP timeouts and a cooperative stream deadline limit retrieval; they are not a hard cancellation guarantee for arbitrary operating-system stalls.

The shared rate file and caches are application infrastructure, not evidence authenticity proofs. TLS and a source URL do not establish supplier truth. Source reuse obligations still apply. No SEC source documents, contact addresses, runtime credentials or generated local evidence snapshots are added to Git by validation.

## Storage and compatibility

Additive uniqueness constraints cover `SECFiling`, `SECPassage`, `SupplierRelationshipObservation` and `SupplierRelationshipReview`. Managed Neo4j transactions keep source imports and review updates atomic. No destructive migration or research backfill is performed. Old research endpoints remain available.

The current evidence view reports its generation time. Historical knowledge-as-of queries are intentionally not provided; a past filing date must not backdate a later retrieval or review. Review history remains accessible for future temporal snapshot work.

Amended filings and changed source documents do not automatically revoke earlier assertions. Their versions remain independent evidence. Reviewers must explicitly revoke or replace a superseded claim; cross-version reconciliation is future work. The evidence graph exposes `source_id` and `target_id` with provenance and is not the existing React graph data contract.

## Validation

Use the project runner after starting the local stack:

```bash
.venv/bin/python scripts/run_all_tests.py --live --audit
.venv/bin/python -m ml.inference.artifacts verify
```

Mocked SEC boundary tests verify request construction, failures and caching. Opt-in real Neo4j tests use UUID-owned synthetic fixtures and clean up only those records. These tests are distinct from actual SEC HTTP retrieval and source review. The final validation report records which live requests were run and any external access limitations. No risk-model training is part of these checks.

See [9 December live SEC and Neo4j validation](sec_relationships_validation.md) for actual successful source requests, two agent-reviewed observations, the repaired listing regression, full-suite results and remaining limits.
