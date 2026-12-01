# Integrated local demo validation

Date: 2026-12-01 (Asia/Kolkata). Branch: `integration`. No commit, push, merge, public hosting, or teammate message was performed.

## Result

The existing React, backend, Neo4j, NLP, and ML modules are connected and running locally. No other team member or paid account was needed. This is a functional research demo; it does not add validated risk/delay prediction or establish production readiness.

At handoff, the dashboard is **http://localhost:3000**, with backend documentation at **http://127.0.0.1:8010/docs**. Restart instructions are in [the local demo guide](local_demo.md).

## Actual checks and results

Commands below are expressed relative to the repository root; each suite was actually run in its isolated process/environment.

| Check | Command | Result |
|---|---|---|
| ML, backend, API, contract, importer, live graph/NLP/ML integration | `RUN_REAL_ML_SMOKE=1 RUN_LIVE_STACK=1 .venv/bin/python -m pytest -p no:cacheprovider ml/tests backend/tests tests` | **137 passed**, no skips, 12.52 seconds |
| Standalone NLP suite | `PYTHONPATH=atmograph-nlp .venv/bin/python -m pytest -c atmograph-nlp/pytest.ini -p no:cacheprovider atmograph-nlp/tests` | **108 passed**, 2.39 seconds |
| Frontend type check and production bundle | `npm run build` in `frontend/` | TypeScript and Vite passed; 1.00-second Vite build |
| Dataset integrity | `.venv/bin/python scripts/validate_datasets.py` | **40 passed, 0 failed**; generated report timestamp restored |
| Python compilation | `.venv/bin/python -m compileall -q backend scripts/run_local.py atmograph-nlp/app tests` | Exit 0 |
| Diff whitespace | `git diff --check` | Passed after documentation whitespace correction |

Total Python tests: **245 passed**. Existing Torch/PyG/Starlette deprecation warnings remain. Dependency versions were not upgraded to suppress warnings. No checkpoint weights or dataset content were changed.

## Live evidence

- The isolated Neo4j database contains **160 named SAMPOQ companies** and **319 real directed supply relationships**, preserving original IDs shared with the model graph. An importer regression verifies these IDs exist in the original ML node index. No anonymous node was assigned a real company name. No risk or delay values were assigned by import.
- Actual public RSS ingestion saved **136 articles** during verification. Public feeds can fail independently; the original ingestion service reports partial failures and duplicates rather than fabricating articles. Those counters are surfaced in the dashboard.
- A real fetched Ford article passed through the existing spaCy service, produced **four entity mentions**, matched the exact Ford research ID, and persisted its source/URL and annotation in Neo4j. No configured disruption keyword was found, so no disruption signal was invented.
- A separate reproducible Apple/fire input is explicitly labeled **synthetic** with `source_type="mock"`. The live test calls real HTTP APIs, NLP extraction, exact matching, Neo4j persistence, directed traversal, and the real GraphSAGE checkpoint. Direct database queries confirm the signal, article provenance, annotation, and company mention, with no risk values. Repeated submission does not duplicate the signal.
- Unknown ML IDs return `404`; identical source/target IDs return `422`. Real model outputs contain finite scores, experimental status, and calibration warnings, without risk/delay fields. The earlier real-checkpoint regression also matches saved evaluation scores for all three sources within `2e-6`.
- The launcher was stopped and restarted without deleting persisted data. It only stopped its owned processes. The pre-existing Python service on port `8000` remained listening and was not changed.

These checks prove real local module integration. Input marked synthetic is not claimed as real news, and mocked boundary tests are not counted as proof of the live pipeline.

## Browser checks

The actual React dashboard was tested in the in-app browser against the running services:

1. Neo4j connected, NLP ready, 160 entities, and 319 relationships were displayed.
2. D3 rendered 160 selectable graph nodes.
3. Downstream traversal returned **26** reachable connections from Apple and displayed paths.
4. The link-inference button called the real backend/checkpoint and displayed the returned model score with experimental/uncalibrated labels.
5. Live RSS fetch populated the stored-article selector.
6. Submitted synthetic text completed extraction, exact graph matching, and persistence; source text clearly identified the scenario as synthetic.
7. Selecting the real RSS Ford article and analyzing it showed the exact Ford match and unmatched mentions. The UI correctly reported that no keyword signal was found.
8. A **390 × 844** viewport check rendered the responsive dashboard with document width **390 px**, content width **390 px**, and no horizontal overflow. The temporary viewport was reset. The live dashboard tab was left available.

## Implementation scope

- Reused the existing Neo4j repository, schema initialization, and matching adapter. Added a bounded research importer and permitted namespaced IDs/COMPANY entities.
- Reused the existing NLP Article schema, JSON stores, spaCy model, and extractor. Added a submitted-article route and accurate manual-source statistics; no second NLP implementation was created.
- Added the backend HTTP bridge, conservative keyword evidence, provenance storage, and news API routes. Signals remain separate from caller-supplied disruption/risk storage.
- Extended the existing React application with D3, news controls, matching results, downstream paths, and real inference. Corrected downstream TypeScript fields to match actual responses.
- Added an isolated local launcher, startup/architecture/API documentation, meaningful mocked boundary tests, importer checks, and live tests without module mocks.
- Preserved initial uncommitted work, including the separate ML research-dashboard changes. Dataset license notices remain untouched. `.runtime/` is ignored, and generated credentials are not part of source control.

## Remaining limits and manual work

Local demonstration is complete. Production hosting, authentication, deployment security, team review, commit/push, and an approved merge remain separate work. Fresh machines still require documented dependencies, original permitted datasets, and the existing checkpoint. The launcher currently targets macOS/Linux with Java 21.

Keyword evidence is not a validated classifier and does not handle negation. Exact matching intentionally leaves ambiguity and missing entities unresolved. The visible graph is a bounded research subset. Dataset relationships may be historical. Link scores are uncalibrated, and the current symmetric decoder cannot distinguish direction. No calibrated company-risk probability or delivery-delay forecast is claimed.
