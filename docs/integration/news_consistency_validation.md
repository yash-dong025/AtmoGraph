# Backend and NLP consistency validation — 4 December 2026

> Historical 4 December results. See [the final 7 December validation](project_completion_validation.md) for subsequent browser, installation and security verification.
## Outcome

The requested article identity, RSS provenance, and database consistency implementation is complete. Independent security and code review accepted the scoped implementation with no unresolved functional or critical/high security finding. Python/API/live-service validation passed. Overall release verification remains **BLOCKED** by unavailable browser, lint, and dependency-audit checks listed below; this is not a production-readiness claim.

Work remains uncommitted on `integration`, based on `23b1225`. No commit, push, merge, model training, checkpoint change, or dataset edit was performed.

## Defects corrected

- Duplicate URL/content resolution previously could return an incoming article that was never stored, then write an orphan annotation under its ID. Resolution now returns the actual persisted canonical article before extraction.
- Raw clients could label submitted text as RSS. Both raw API boundaries now accept only manual/mock origin. RSS analysis reads a stored article by ID without a request body.
- Changed-content and cross-origin identity collisions could silently inherit or replace provenance. They now return explicit conflicts and preserve stored records.
- Independent JSON store objects/processes could lose concurrent updates. Shared path locks and POSIX file locks coordinate local workers while preserving atomic file replacement.
- Graph operations could leave partial or stale article/signal/mention state. A managed write transaction now validates immutable identity and replaces the complete snapshot atomically, including empty signal/mention results.
- Partial cross-service failures lacked precise retry state. Errors now distinguish confirmed NLP persistence from an uncommitted graph write; the frontend retains the canonical ID for explicit retry.
- Review additionally found and fixed unsafe/unreachable article IDs, a valid upstream response for the wrong submitted content, and numeric timestamp coercion. Regression tests proved these failures before repair.

## Implemented contracts

- Raw `POST /api/v1/news/analyze` and NLP `POST /api/nlp/analyze`: manual/mock text only; manual is default.
- Bodyless `POST /api/v1/news/analyze/{article_id}` and NLP counterpart: use the canonical persisted article, including RSS records. Body overrides are rejected.
- Success includes canonical `article_id`, `nlp_status: "stored"`, `graph_status: "committed"`, and `analysis_revision`, alongside extraction/matching/signal fields.
- Errors: invalid input `422`, unknown stored article `404`, identity conflict `409`, invalid or mismatched upstream output `502`, unavailable service/database `503`.
- Confirmed NLP persistence followed by graph failure includes canonical ID, `graph_status: "not_committed"`, and a bodyless retry endpoint. A timeout before a valid NLP response reports NLP persistence as unknown.
- Typed validation binds raw output to normalized submitted content and checks safe IDs, origin, hash, timestamps, counts, entity names and exact source spans before graph access.

See [the detailed consistency contract](news_consistency.md) and [API documentation](../api/api_contract.md).

## Changed files

NLP implementation:

- `atmograph-nlp/app/api/nlp.py`
- `atmograph-nlp/app/nlp/service.py`
- `atmograph-nlp/app/schemas/submission.py` (new)
- `atmograph-nlp/app/storage/json_storage.py`
- `atmograph-nlp/app/storage/annotation_storage.py`
- `atmograph-nlp/app/storage/file_lock.py` (new)

Backend implementation:

- `backend/app/api/routes/news.py`
- `backend/app/models/news_models.py`
- `backend/app/services/news_service.py`
- `backend/app/repositories/news_repository.py`
- `backend/app/database/neo4j_connection.py`

Frontend compatibility:

- `frontend/src/App.tsx`
- `frontend/src/services/api.ts`
- `frontend/src/types/api.ts`

Tests:

- `atmograph-nlp/tests/test_article_identity.py` (new)
- `backend/tests/test_news_consistency.py` (new)
- `backend/tests/test_news_repository_transactions.py` (new)
- `backend/tests/test_news_integration.py`
- `tests/test_news_consistency_live.py` (new)
- `tests/test_live_stack.py`

Documentation: main, NLP and frontend READMEs; API contract; architecture flow and ownership docs; local demo guide; this report and the consistency contract.

## Commands actually run

From the repository root:

```bash
RUN_REAL_ML_SMOKE=1 RUN_LIVE_STACK=1 RUN_NEWS_CONSISTENCY_LIVE=1 .venv/bin/python -m pytest -p no:cacheprovider ml/tests backend/tests tests
PYTHONPATH=atmograph-nlp .venv/bin/python -m pytest -c atmograph-nlp/pytest.ini -p no:cacheprovider atmograph-nlp/tests
npm run build --prefix frontend
.venv/bin/python -m compileall -q backend/app atmograph-nlp/app
.venv/bin/python -m ml.inference.artifacts verify
git diff --check
```

Observed results:

| Check | Result |
|---|---|
| Combined ML/backend/API/integration/live suites | **270 passed**, no skips, 12.61 seconds, exit 0 |
| Separate standalone NLP suite | **127 passed**, 2.26 seconds, exit 0 |
| Total Python tests | **397 passed** |
| TypeScript and Vite production build | Passed, exit 0 |
| Python compilation | Passed, exit 0 |
| ML artifact verification | Passed: 21 files; recorded training fingerprints matched |
| Diff whitespace check | Passed, exit 0 |
| ML and dataset working diff | Empty |

The combined run emitted 963 dependency deprecation warnings from PyTorch, PyG, and FastAPI/Starlette; the standalone NLP run emitted one FastAPI/Starlette warning. These were not hidden or converted into test passes.

## Real execution versus mocks

- Boundary tests mock HTTP transport and repository writes to exercise malformed output, explicit errors, association validation, and partial-save retry state. These are not end-to-end proof.
- NLP concurrency tests use real temporary JSON stores, a clearly synthetic extractor, separate store/service objects, four subprocess writers, and six annotation-writer threads.
- Eight opt-in tests execute actual Neo4j transactions using UUID-owned synthetic records, then clean only their own records. They verify rollback after replacement writes, missing entities, immutable identity, legacy hash backfill, concurrent complete snapshots, stale signals, changed mentions, empty mentions, and zero-signal analysis.
- Live-stack tests call actual HTTP services, installed spaCy, actual Neo4j, and the preserved GraphSAGE checkpoint. One scenario is explicitly synthetic; another analyzes a real stored RSS article and checks persisted provenance.
- An additional live HTTP ingestion probe fetched **137 articles**, saved **131**, with **9 successful feeds and 0 failed feeds**. Subsequent stored-ID analysis returned 200 with identical canonical article/provenance and committed graph status; a body override returned 422. Raw RSS spoof attempts at both services and an unsafe direct NLP ID returned 422.
- The artifact manifest binds the observed inference bundle. Its existing limitations about historical embedding/split fingerprints remain unchanged.

## Unavailable checks and remaining limits

| Check | Status and exact reason |
|---|---|
| Fresh browser interaction, responsive/keyboard and busy-state verification | **BLOCKED**: native CUA reported `Local browser access is unavailable for this chat` in root and independent QA chats. Frontend source review and TypeScript/build passed; no UI success is claimed. |
| `npm run lint --prefix frontend` | **BLOCKED**, exit 127: `eslint: command not found`. Existing package script lacks an installed ESLint tool/configuration. |
| `npm audit --json` | **BLOCKED**, exit 1: `ENOLOCK`, existing frontend has no lockfile. |
| `.venv/bin/python -m pip_audit --version` | **BLOCKED**, exit 1: `No module named pip_audit`. No Python dependency vulnerability scan completed. |
| Dataset validation | **NOT RUN**: no dataset or preprocessing change; artifact verification and real ML regression inference passed. |
| Production/authentication/performance certification | **NOT RUN**: outside this local consistency task; no public deployment authorized. |

No dependencies were added to mask the unavailable checks. No licenses were removed. NLP JSON and Neo4j remain separate services without distributed ACID. Legacy provenance is not retrospectively authenticated, and conflicting legacy records require explicit review rather than silent migration. POSIX locks are documented for local macOS/Linux execution, not Windows or distributed/NFS storage. Keyword signals remain unverified and have no claimed negation/classifier accuracy. Link scores remain experimental, uncalibrated model scores; no validated risk or delay model was added.

## Remaining manual work

1. In a browser-enabled session, verify stored RSS selection/analysis, editing to manual, conflict messages, busy controls, and retry after a confirmed NLP save plus graph failure.
2. Establish the project's ESLint configuration and dependency-audit tooling/lockfile policy, then rerun the blocked checks before release.
3. Review the working diff and commit/push only when explicitly requested. No merge to `main` or deployment is included.

The local stack remains available at `http://localhost:3000`; backend docs are at `http://127.0.0.1:8010/docs`. Startup instructions remain in [the local demo guide](local_demo.md).
