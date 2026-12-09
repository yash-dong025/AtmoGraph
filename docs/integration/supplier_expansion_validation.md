# Supplier expansion validation — 9 December 2026

## Result

**PASS for the bounded real-source supplier expansion and read-only prediction-readiness assessment.** Six additional SEC-backed assertions were reviewed with agent attribution. The default live watchlist now covers five companies. Risk and delay forecasting remain blocked by missing verified outcomes; no forecasts or training were fabricated.

The live evidence graph grew from **2 nodes / 1 ongoing edge** to **8 nodes / 7 ongoing edges**. Neo4j contains eight reviewed observations in total, including the original planned Broadcom/Apple agreement, which remains excluded from the ongoing projection. All reviews are explicitly labeled `agent`, not human attestations.

## Actual source and state checks

The original SEC client fetched both actual documents immediately before application. Both fetches were uncached and matched the manifest's document/text fingerprints:

| Source | Actual source check | Reviewed additions |
| --- | --- | --- |
| [NVIDIA annual filing](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm), filed 25 February 2026; report date 25 January 2026 | `2026-12-09T08:52:48.547849+00:00`; HTTP 200; visible text not truncated | TSMC, Samsung Electronics, Micron and SK Hynix supplying NVIDIA |
| [AMD quarterly filing](https://www.sec.gov/Archives/edgar/data/2488/000000248826000191/amd-20260926.htm), filed 4 November 2026; report date 26 September 2026 | `2026-12-09T08:52:49.135730+00:00`; HTTP 200; visible text not truncated | TSMC and GlobalFoundries supplying AMD |

Exact canonical passages, offsets and fingerprints were checked independently against the source. The source/reporting dates are retained; a live retrieval does not turn these dated disclosures into a guarantee of December shipments. All effective dates remain unknown and the evidence view labels current contract validity unknown.

The default preview passed all six cases with **zero write actions**. Explicit application then adopted the existing canonical NVIDIA/AMD identities, stored six observations and recorded six attributed reviews. Final repeat application returned `status="applied"`, six `already_approved` cases, **zero actions and zero write attempts**. No duplicate observations or reviews were created.

NVIDIA and AMD use their existing ticker IDs and exact CIKs from the named research file and original ML node index. Missing country/city remain null/absent and no risk field is assigned. New nodes are `evidence_only=true`; the research graph still matches every original importer node property and relationship, excluding only existing mutable RSS lock bookkeeping and absent/null equivalence: **160 nodes / 319 edges**. No research edges, features, embeddings or checkpoint files changed.

Live monitor status showed all five issuer identifiers. An earlier three-issuer SEC check failed transiently at `08:27`; subsequent automatic retrieval recovered by `08:42` and direct metadata reads returned HTTP 200. That outage was not concealed with fake source records. Periodic source state may remain `partial` when the bounded cycle defers additional unseen documents. Explicit current-source checks for this expansion succeeded separately.

## Prediction-data assessment

The read-only readiness audit inspected the actual existing CSVs:

- Company risk: **130,020 rows, zero populated labels**, all `not_available`; status `blocked`.
- Shipment classification: **156,488 rows**, comprising **155,488 declared synthetic** records and **1,000 unknown synthetic-status** records. These do not establish verified planned/actual delay-day outcomes; status `blocked`.
- The existing inference manifest identifies link prediction. The audit performs no model/estimator deserialization, network request, fitting or dataset write.

Primary-source research covered DataCo/Mendeley provenance limits, DCSA event standards, MSC onboarding, BTS FLOW aggregation and SEC event meanings. No uncertain dataset or private customer columns were downloaded. An authorized carrier/shipper history and adjudicated company outcomes remain prerequisites for separate future baselines. See [prediction data readiness](prediction_data_readiness.md).

## Executed checks

| Check actually run | Result |
| --- | --- |
| `.venv/bin/python scripts/run_all_tests.py --live --audit` after the final replay fix | All **9 command groups exit 0**. Backend **313**, NLP **132**, ML **150**, repository integration **195**: **790 Python tests passed**, no Python skips reported. |
| Frontend tests in the same runner | **49 passed**, zero failed/skipped. |
| ESLint, TypeScript/Vite build, Python dependency consistency | Exit 0; no broken Python requirements. |
| npm audit | Exit 0; **zero known vulnerabilities**. |
| Expansion CLI focused tests | **51 passed**, exit 0; includes finite manifest, fresh-source/passage preparation, GET-only preview, revocation/identity/source mismatch, stale review and unknown persistence cases. |
| Readiness focused tests | **18 passed**, exit 0; includes unavailable/unknown labels, no estimator loading, no training-framework imports and no file mutation. |
| Real Neo4j focused checks | **22 passed**, using UUID-owned synthetic fixtures with cleanup. These are separate from the actual six real-source applications above. |
| `.venv/bin/python -m ml.inference.artifacts verify` | Exit 0; **21 preserved files verified**. Existing historical fingerprint limitations remain documented. |
| Compilation and `git diff --check` | Exit 0. |

Final raw log: ignored `.runtime/supplier-expansion-final-suite.log`. Source, application, idempotence and state evidence are retained in `.runtime/supplier-expansion-live-source-check.json`, `.runtime/supplier-expansion-applied.json`, `.runtime/supplier-expansion-final-idempotence.json` and `.runtime/supplier-expansion-live-proof.json`. Contact values, runtime credentials and full source passages are excluded from Git.

## Negative-path fixes and independent review

Independent review found and resolved three workflow risks before release:

1. Existing entities with a matching ID/name but conflicting kind, dataset or aliases could pass CLI preflight. Those conflicts now fail before claim/review writes.
2. Rejected/revoked relationships could be missed when party aliases differed. Preflight now checks logical identities and historical review mappings; it does not resurrect a revoked decision.
3. A POST could commit server-side and lose its response. Every write is now journaled before dispatch; a lost response reports possible partial writes and unknown persistence, preserving earlier confirmed actions without automatic retry. Four transport regressions cover source, entity, claim and review writes; missing-passage preparation has its own uncertainty test.

Fresh-database replay was also checked. If a pinned passage is outside the initial extraction, apply mode prepares it through canonical literal search and verifies exact ID/text/offset hashes before any identity, claim or review. Missing/wrong search results stop approval. Preview remains read-only. These fresh-state orchestration paths use mocked HTTP; actual source-import/search/storage endpoints were separately exercised against SEC and Neo4j. No real reviewed records were deleted to simulate a fresh database.

The first test run after the action label changed from `observation_created` to the more accurate `observation_stored` had two outdated assertions. Independent QA updated only that operation-label contract while retaining the behavioral checks and adding uncertain-write regressions. The final full suite above supersedes earlier partial gates; tests were not removed to conceal defects.

## Browser evidence

Independent Playwright checks at **1440**, **768** and **390** widths showed all eight evidence nodes inside the graph and no horizontal overflow. NVIDIA selection showed four supplier cards; AMD selection showed two. Pointer and keyboard selection made no ML or research-traversal requests.

The Network view remained 160/319, and NVIDIA/AMD evidence-only nodes were absent from its ML selection lists. The watchlist displayed five companies. SEC links, agent attribution, filed dates and unknown validity labels were visible; planned supply remained separate. Fresh reload recorded zero page exceptions, failed requests, console errors or warnings. Ignored report: `.runtime/supplier-expansion-browser-report.json` with three screenshots.

Firefox/WebKit, physical devices and a full accessibility audit were not run. Security review was scoped to changed identity/source/CLI/readiness boundaries; unavailable Semgrep/Gitleaks/Trivy tools were not claimed as executed. No dependency versions changed.

## Remaining boundaries

This is a reviewed evidence expansion, not complete global supplier coverage. Source revisions require review; approved historical assertions do not automatically transfer to changed versions. Reviews remain caller-asserted local attribution. The finite manifest does not auto-approve future monitored documents. Public deployment/authentication and proper company-risk/delay forecasts remain separate work.

Open [Live supplier evidence](http://localhost:3000/#evidence). Use the [expansion workflow](supplier_expansion.md) to inspect or explicitly replay the pinned snapshot. Keep the original model and data notices; no retraining is required for this expansion.
