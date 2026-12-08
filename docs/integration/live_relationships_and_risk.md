# Live relationship data and company-risk feasibility

Assessment date: 8 December 2026. This is the next development phase, not a claim that live relationship ingestion or company-risk forecasting is complete.

## Decision

Preserve the existing GraphSAGE checkpoint and its original inference context. Begin with source-backed relationship observations and explicit review. Add evidence-based exposure exploration after the reviewed observations can be stored and queried safely. Do not produce a company-risk probability from link scores, keyword counts, sentiment, or dataset confidence values.

The first implemented slice is an **offline relationship-evidence preview**. It validates observations and proposes exact entity matches. It does not fetch sources, approve identities, write Neo4j relationships, update ML features, or serve risk predictions. The bundled observations are manually curated factual paraphrases of a dated real disclosure, not synthetic company relationships and not a continuously refreshed feed.

## Findings from the current repository

- `datasets/training/risk_labels.csv` contains 130,020 rows, all with empty `risk_label` and `label_status=not_available`. `scripts/build_graph_dataset.py` deliberately generates unavailable labels; the dataset manifest says `do_not_train` for company risk.
- Shipment data contains 155,488 synthetic SynDelay records with undocumented class meanings and 1,000 Smart Logistics records with uncertain provenance. Existing random shipment splits do not validate future company interruptions or delay days.
- The existing GraphSAGE adapter is an uncalibrated link predictor. It loads the original node mapping, features and training graph from files. New Neo4j relationships do not change its embeddings. New evidence entities may remain unavailable to ML.
- The named local Neo4j research view is bounded to 160 entities and 319 relationships. Existing graph export is a research view, not a current commercial supplier database. `backend/scripts/import_research_graph.py` currently drops observed edge-year fields when importing; source dataset/confidence alone do not establish present validity.
- `backend/app/repositories/graph_repository.py` merges supply relationships by pair and type. It has no separate observation history or as-of/review filter. New evidence must not silently overwrite these records.
- Existing NLP extraction identifies mentions, not supplier/customer roles. The keyword detector associates matched article entities with keyword signals without proving which company experienced an event. These signals cannot become confirmed company outcomes automatically.
- Existing disruption/prediction APIs store caller-supplied risk/delay values. `record_disruption` also updates `Entity.risk_score`. These fields are not model outputs and must be excluded from future risk labels and exposure calculations unless independently supported.

## Sources checked

### Dated company disclosures

[Apple's 20 October 2026 announcement](https://www.apple.com/newsroom/2026/10/apple-announces-american-manufacturing-program-partners-for-latest-iphone-lineup/) identifies Broadcom, Corning, Coherent and TSMC as component suppliers. Four short factual observations from the supplier bullets are included in `backend/data/relationship_observations.json`. They describe reported ongoing relationships at publication, not guarantees of current shipments or uninterrupted future supply. Future capacity and expected customers in the same announcement must stay separate from ongoing supply claims.

The [Apple reports page](https://www.supplychainreports.apple/home/) links a [supplier list covering FY2023](https://s203.q4cdn.com/367071867/files/doc_downloads/2024/04/Apple-Supplier-List.pdf). A current download URL does not make that reporting period current. It is a historical source, not a live supplier feed. Public availability is not an open-data license. [Apple's website terms](https://www.apple.com/legal/internet-services/terms/site.html) restrict automated access and republication; this phase adds no Apple crawler or mirrored documents. Source reuse status remains explicitly unresolved for the small preview observations.

### SEC EDGAR: preferred next discovery connector

The [official SEC APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) provide submissions and XBRL data without an API key. They update as filings are disseminated. They do **not** provide normalized supplier/customer edges. Discover relevant filings, then extract and review explicit narrative claims from 10-K, 10-Q and 8-K documents.

Follow the [SEC fair-access policy](https://www.sec.gov/about/developer-resources): identify the application and a real contact in User-Agent, limit requests to at most 10 per second across callers, cache responses, back off on throttling, and report unavailable sources honestly. A real project contact is not configured by this phase; do not invent one. Entity CIK/ticker/name links require explicit mapping and review. Preserve filing accession, publication/acceptance timestamp, reporting period, document URL and claim locator.

No complete, continuously live global supplier graph has been established from the free sources checked. Broader commercial coverage would require a separate licensed provider and authorized access. News co-mentions and GDELT sentiment are discovery evidence, not verified supply edges or risk probabilities.

## Offline preview

From the repository root:

```bash
.venv/bin/python scripts/prepare_relationship_evidence.py --help
.venv/bin/python scripts/prepare_relationship_evidence.py
```

The default input is `backend/data/relationship_observations.json`; the lookup is `datasets/processed/graph/nodes.csv`. The command reads local files and emits JSON to standard output. Its lookup covers named SAMPOQ entities in the full research file, which is broader than the 160-node Neo4j view. A proposed ID match does not prove legal identity, availability in Neo4j, or permission to use the source.

The preview preserves supplier-to-customer direction, publisher, URL, publication date precision, observation time, reporting period, explicit validity dates, claim scope, and reuse status. Unknown validity dates remain unknown. All observations remain pending review. Exact name/alias matches are suggestions; ambiguous and unknown entities remain visible with reasons. No fuzzy match is promoted automatically. An observation fingerprint identifies supplied JSON content, not publisher authenticity or a verified source-document hash.

URL checks are lexical input checks only. They do not resolve DNS, authenticate a publisher, or authorize a later fetch. Any network connector must use a fixed permitted origin list and validate redirects and resolved addresses independently; do not reuse this preview's URL validator as an SSRF defense.

## Next implementation tasks and ownership

1. **Aiman: evidence persistence and read API.** Add immutable, idempotent observation records separate from research `SUPPLIES_TO` edges. Version review decisions and entity mappings. Keep publication time, retrieval time, reporting period and stated validity distinct. Query by evidence basis, review state and assessment time. Preserve existing research data and caller-supplied record APIs. Acceptance: duplicate imports do not duplicate evidence; conflicting revisions do not overwrite history; failed transactions leave no partial observation; historical/planned/unresolved records never silently become current operational edges.
2. **Vidhi: filing discovery and claim review.** Add the SEC connector after a truthful User-Agent/contact is configured. Use bounded retrieval, cache/backoff and source health reporting. Extract supplier/customer roles, assertion status, negation, planned versus ongoing scope, and the exact supporting passage locator. Resolve names to reviewed canonical IDs. Acceptance: co-mentions and unsupported fuzzy names never create approved edges; MOU, negated and future claims remain distinct; malformed/unavailable sources fail without manufactured records.
3. **Yash: exposure assessment and outcome specification.** Start from a reviewed disruption observation with explicit company/facility association; an article mentioning several companies must not mark all of them affected. Traverse only eligible reviewed relationship observations with an explicit assessment timestamp. Return direct/indirect paths, evidence IDs, publication dates and coverage gaps. Keep research-only paths separately labeled. No score is returned when evidence is absent; absence is not safety. Acceptance: every reported path traces to eligible evidence; stale/future/unreviewed inputs are excluded or explicitly marked; caller-supplied risk values and link scores are never used as probabilities.
4. **Supraja: evidence and exposure UI.** Show provenance, reporting period, “disclosed as of” date, review state, relationship scope and unknown coverage. Keep link prediction and evidence exposure distinct. Acceptance: future agreements are not drawn as confirmed current operations; unknown and failure states remain visible; every edge opens its evidence; new entities without ML context have a clear unavailable state.
5. **Independent QA/security/review.** Verify real permitted-source discovery, actual module outputs, Neo4j transactions, stale/revised observations, ambiguity and duplicate identities, as-of filtering, source failures, browser behavior and regression tests. Validate source reuse and prevent arbitrary backend URL fetching. Do not claim end-to-end completion from mocked-only tests.

These tasks depend on reviewed identity mapping and a permitted source acquisition path. They are not completed by the offline preview.

## When risk-model training becomes necessary

No retraining is needed for observation collection, review, graph queries, or exposure paths. None of the current saved models supports validated company disruption probability. Adding current graph edges does not change that task distinction.

Before fitting a separate risk model:

1. Define the target, observation unit and forecast horizon. A candidate definition is a verified operational interruption starting within the next 30 days, but the project must agree on interruption criteria, severity and company/facility scope before labels are collected.
2. Collect source-backed event onset/resolution, affected company/facility, record availability time, and adjudication status. Collect reliable non-event follow-up and censoring. No news mention does not establish a negative label.
3. Build historical snapshots using only information available at prediction time. Deduplicate syndicated articles and event clusters. Prevent future publication leakage and source/identity overlap from distorting validation.
4. Evaluate temporal and company/event holdouts against a transparent prevalence/reference baseline. Report PR-AUC, Brier score/log loss, reliability plots, subgroup coverage and uncertainty. Evaluate with realistic prevalence, not a balanced sampled link-pair benchmark.
5. Fit calibration only on separate validation data and reserve an untouched future test window. Promote a probability output only after the target, evidence and validation support it.

At that point a separate risk baseline may need training; the existing GNN need not be retrained. An external pretrained risk service would still require an appropriate target, permitted inputs, applicable validation and licensing. This phase makes no unsupported substitution.

## Completion boundary

The first assessment and offline preparation are useful progress. Live supplier monitoring, reviewed observation persistence, exposure UI, and proper risk forecasting remain separate unfinished tasks. A risk forecast remains blocked by missing verified outcomes, not by an adapter defect. No new deployment, dataset redistribution, checkpoint modification or model training is included.

Subsequent development adds [on-demand SEC filing discovery and reviewed Neo4j observations](sec_relationships.md). That integration is separate from this original offline preview; its validation report determines which real HTTP and database checks were completed. Automated monitoring, exposure UI and risk forecasting remain outside this first evidence phase.

## Validation of this first slice

Executed on 8 December 2026:

- `.venv/bin/python scripts/prepare_relationship_evidence.py`: exit 0 against the actual research node file. Four unique observations, three exact matching candidates, one unresolved supplier (Coherent), zero duplicates. All four observations remain pending review. All four safety flags (`live_feed`, `graph_written`, `ml_context_updated`, `reviewed`) are false.
- Independent QA: `.venv/bin/python -m pytest tests/test_relationship_evidence.py tests/test_local_commands.py tests/test_end_to_end_integration.py -o addopts='' -q`: 110 passed, exit 0, including 71 new evidence tests and 39 existing regressions. Synthetic inputs cover negative/boundary cases; the bundled real disclosure and actual node CSV provide a separate source-backed snapshot check. This is not an automated live-source fetch test.
- `.venv/bin/python scripts/run_all_tests.py --live --audit`: all nine command groups exit 0. Backend 159, NLP 132, ML 132, repository integration 122: **545 Python tests passed**, with no skipped Python tests reported. Frontend **41 passed**, zero skipped. Lint, TypeScript/Vite build, Python dependency consistency and npm audit pass; npm reports zero known vulnerabilities. Raw local log: `.runtime/relationship-foundation-suite.log` (ignored, not committed). Existing dependency deprecation warnings remain.
- `.venv/bin/python -m ml.inference.artifacts verify`: exit 0, 21 files verified; five graph inputs match recorded original training fingerprints. The existing manifest's historical limitations remain unchanged.
- `.venv/bin/python -m py_compile scripts/prepare_relationship_evidence.py` and `git diff --check`: exit 0.
- Independent scoped security review: no confirmed exploitable issue in the offline tool. The lexical URL validation limitation is documented above. No new dependency was added. Semgrep/Gitleaks/Trivy were not run because executables are unavailable; a scoped review is not a comprehensive security certification.

No new browser session or accessibility audit was run for this slice because UI/API/runtime behavior was not changed. Existing real checkpoint regressions and live integration checks ran through the unified suite. The new tool itself does not invoke inference, fetch publisher data or write relationships. Training was not run.
