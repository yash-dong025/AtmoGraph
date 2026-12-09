# SEC supplier evidence validation — 9 December 2026

## Result

**PASS for on-demand SEC filing retrieval, source-bound observations, and the local Neo4j review workflow.** Actual SEC HTTP requests and database writes were exercised. The existing ML model was not retrained or replaced. This result does not establish a complete live commercial supplier graph or validated company-risk forecasting.

The SEC implementation is in commit `c65ea09`. Today's follow-up fixes an observation-listing query found during real HTTP verification, adds a real Neo4j regression, and records the completed live-source checks.

## Real external-source checks

A real project contact was obtained from public owner-attributed project commit metadata after the owner requested automatic configuration. The address is stored only in ignored local configuration and sent in the identified SEC User-Agent. It is not included in this report, API responses, or committed examples. Contact configuration does not authenticate any reviewer.

The restarted backend reported SEC configuration valid and the existing Neo4j connection healthy. Actual discovery for CIK `0001730168` returned HTTP 200, company `Broadcom Inc.`, and three supported recent filings. The final uncached discovery timestamp was `2026-12-09T07:11:37.506945+00:00`.

Two documents were fetched from SEC, verified against issuer submissions, extracted, and stored:

| Filing | Source | Actual checks |
| --- | --- | --- |
| Broadcom 10-Q, accession `0001730168-26-000080`, filed 10 September 2026; report date 2 August 2026 | [SEC document](https://www.sec.gov/Archives/edgar/data/1730168/000173016826000080/avgo-20260802.htm) | HTTP 200; untruncated visible text; literal search found the TSMC wafer-manufacturing passage; source and text hashes preserved. |
| Broadcom 8-K, accession `0001193125-26-295589`, filed 6 July 2026 | [SEC document](https://www.sec.gov/Archives/edgar/data/1730168/000119312526295589/d84378d8k.htm) | HTTP 200; untruncated visible text; Apple agreement passage retained. The accession's filing-agent prefix correctly differs from the issuer CIK. |

Final re-fetches were uncached at `07:11:38.403787+00:00` and `07:11:38.889521+00:00`. Re-imports retained the first stored retrieval times, `07:05:43.556102+00:00` and `07:05:44.730404+00:00`, rather than rewriting immutable provenance. SEC acceptance timestamps and report dates remained separate from retrieval times.

These are real, dated filings retrieved live on 9 December. Their reporting periods are not relabeled as current commercial activity. No publisher document or contact address is committed.

## Reviewed Neo4j observations

Both assertions were created pending and explicitly reviewed with `reviewer_kind="agent"`, attributed to `AtmoGraph AI-assisted source review`. They are not presented as human approvals or authenticated attestations.

| Assertion | Mapping and interpretation | Stored result |
| --- | --- | --- |
| TSMC supplies Broadcom | `sampoq:ticker:TSM` to `sampoq:ticker:AVGO`. The source explicitly names TSMC; the customer is the validated filing registrant. `filer_context_role="customer"` records that interpretation. Scope is wafer manufacturing during the three fiscal quarters ended 2 August 2026. | Approved version 1, status `reported_ongoing`; included in the reviewed-disclosure projection. Explicit effective dates remain unknown and `current_contract_validity_unknown` is shown. |
| Broadcom/Apple custom ASIC agreement | `sampoq:ticker:AVGO` to `sampoq:ticker:AAPL`. Both parties are explicit in the source. The announced development/supply agreement does not establish completed shipments. | Approved version 1, status `announced_planned`; retained in history and excluded from the ongoing projection. |

Final evidence graph: **2 nodes, 1 ongoing disclosure edge**. Both reviewed observations remain stored. Re-submitting identical assertions preserved their versions and complete histories. Stale review submissions returned HTTP **409** and did not change either decision. Observation listing, detail, filing listing, source discovery, relationships and evidence graph returned HTTP **200**.

Canonical source observations and raw metadata are retained locally in ignored `.runtime/sec-live-workflow-dec9.json` and `.runtime/sec-live-workflow-dec9.log`. The local verification script `.runtime/verify_sec_dec9.py` performs the final HTTP/provenance/idempotency/graph-preservation checks. These local artifacts are validation evidence, not portable seed data or a continuously scheduled collector.

## Defect found and resolved

Real `GET /api/v1/supplier-evidence/observations` initially returned 503 despite a healthy database. Direct repository reproduction showed a Neo4j `CypherSyntaxError`: the query ordered by `o.created_at` after an aggregate `RETURN` had removed `o` from scope.

The narrow fix aggregates review history in `WITH o, collect(...) AS reviews`, orders while `o` remains in scope, then returns the response fields. Initial page selection and per-observation review order remain unchanged.

An independent real Neo4j regression failed before the fix, then passed after it. It covers three UUID-owned observations, tied creation times, deterministic ID ordering, pagination offsets, pending empty histories, and approval/revocation histories. Cleanup is restricted to the test's own records. Final restarted HTTP listing returned 200 and both real reviewed observations.

An early graph fingerprint comparison also failed because the raw graph export includes the existing mutable `_news_lock` counter updated by concurrent RSS analysis. This was not a supplier/model change. Final comparison excludes only that bookkeeping field and treats absent Neo4j properties as equivalent to null importer values. Every remaining research-node property and every research relationship matches the original importer source and remains unchanged before/after SEC operations: **160 nodes, 319 edges**.

## Commands and results

| Check actually run | Result |
| --- | --- |
| Independent new listing regression before the production fix | **1 failed**, expected reproduction of the query defect; 17 deselected. |
| `RUN_NEWS_CONSISTENCY_LIVE=1 .venv/bin/python -m pytest tests/test_supplier_evidence_live.py backend/tests/test_supplier_evidence_api.py -o addopts='' -q --tb=short` after the fix | **61 passed**, 1 dependency warning, exit 0: 18 actual Neo4j tests and 43 API/service tests. |
| `PYTHONPATH=backend .venv/bin/python .runtime/verify_sec_dec9.py` | Exit 0; actual SEC retrieval/re-import, reviewed observations, HTTP 200 listing, stale-review 409, planned exclusion and research graph preservation. |
| `.venv/bin/python scripts/run_all_tests.py --live --audit` after the fix and restart | All **9 command groups exit 0**. Backend **265**, NLP **132**, ML **132**, repository integration **140**: **669 Python tests passed**, no Python skips reported. |
| Frontend tests in the same runner | **41 passed**, zero failed/skipped. |
| Frontend ESLint and TypeScript/Vite production build | Exit 0. |
| Python dependency consistency and npm audit | Exit 0; no broken Python requirements and **0 known npm vulnerabilities**. |
| `.venv/bin/python -m ml.inference.artifacts verify` | Exit 0; **21 files verified**, including the original checkpoint/context. Five graph inputs match recorded original training fingerprints; historical embedding/split limitations in the existing manifest remain unchanged. |
| Python compilation and `git diff --check` | Exit 0. |

Final raw unified log: `.runtime/sec-final-verified-dec9.log`. The earlier `.runtime/sec-final-suite-dec9.log` passed 668 tests but did not include the newly identified listing regression; it is not the final release evidence. The focused database log `.runtime/sec-db-regression-dec9.log` records 18 passes. Existing dependency deprecation warnings remain.

The unified `--live` run includes real checkpoint regression and real local HTTP/Neo4j integration checks. Its SEC transport unit tests use `httpx.MockTransport`; they are separate from the actual external retrieval documented above. No test result is treated as evidence of training a risk model.

## Browser and review scope

Connected Playwright checked Network, News and Links at widths **1440** and **390**. All six views loaded with their expected headings and no horizontal overflow; no page exceptions were recorded. The final console check reported zero errors/warnings. Browser-origin API checks returned 200 for configuration, stored filings, relationships and the evidence graph. Observation listing returned 200 with both reviews labeled `agent`.

This is a browser smoke check of existing UI behavior. No new SEC dashboard, full accessibility audit, physical-device certification, Firefox or WebKit run is claimed. Independent QA reviewed the real database regression. Scoped security review checked the SEC/network/provenance/review boundaries; the parser complexity defect found during implementation was fixed and covered by regression tests. Semgrep/Gitleaks/Trivy were not run because those tools are unavailable. No dependency versions changed in this follow-up.

## Remaining boundaries and startup

- SEC collection is on demand, not an automatic global supplier monitor. Older filing history, cross-version supersession, historical knowledge snapshots and authenticated review are future work.
- The React dashboard still displays the research graph. Reviewed SEC evidence is available through its separate documented API and backend API documentation.
- Current contract validity and present shipments are not guaranteed by a dated reviewed disclosure. Planned relationships remain separate.
- Company-risk/delay forecasting remains unsupported. Existing link inference is experimental and uncalibrated. No ML retraining, checkpoint replacement, dataset rebuild or conversion of link scores into risk was performed.
- The local stack is running at [localhost:3000](http://localhost:3000); API documentation is at [127.0.0.1:8010/docs](http://127.0.0.1:8010/docs). Existing local SEC contact configuration is ready. A new checkout must supply its own real `SEC_CONTACT_EMAIL`, original permitted model artifacts and dependencies as described in the setup documentation. Neo4j runtime records and contact configuration are not shipped through Git.

Start a stopped local stack with `.venv/bin/python scripts/run_local.py`. Use the [SEC workflow guide](sec_relationships.md) to discover, import and review additional real filings.
