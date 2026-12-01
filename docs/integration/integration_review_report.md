# AtmoGraph Integration Review Report

This report records the earlier ML adapter task. The subsequent local full-stack integration is documented in [the local demo guide](local_demo.md); its validation is separate from the adapter-only snapshot below.

**Date:** 2026-12-01

**Branch:** `integration`
**Scope:** ML-to-backend inference boundary and link-prediction API contract.

---

## 1. Executive Summary

The ML module supports directed supplier/customer link prediction only. It does not contain a disruption-risk model or a delay-forecast model. This review adds a backend adapter that returns the existing `LinkPredictionRecord` contract, rejects unknown ML node IDs, and reports missing checkpoints without fabricating a score.

Existing dashboard changes were preserved. Frontend changes are limited to separate link-inference types/client support, accurate documentation, and the missing Vite type declaration. NLP and Neo4j functionality was not changed.

---

## 2. Initial State and Findings

Inspection found branch `integration` with 20 modified or untracked paths. The link predictor, backend service, request model, route, and focused tests were already partly implemented in those uncommitted changes. The dashboard changes were unrelated and preserved. Read-only `git ls-remote` confirmed the remote integration tip matched local `aed6db54516347ac3c6aa94b5702b37034c511ec`; the branch was 25 commits ahead of main and 0 behind. No fetch, merge, commit, or push was performed.

The following historical findings describe the committed branch before that partial work:

- `ml/inference/predict.py` defined the output contract but no checkpoint-backed scorer on `integration`.
- The backend had no ML inference route; it only stored caller-supplied disruptions and predictions.
- Backend demo entity IDs (`supplier_india`, `mumbai_port`, etc.) do not overlap with ML graph node IDs (`sampoq:*`, `icsplc:*`, `anonnet:*`). There is no ID mapping.
- The ML graph has 130,020 nodes and 166,690 directed edges. The preserved checkpoint uses a 136-feature contract (8 flags + 128 IC-SPLC embedding dimensions).
- The prior end-to-end test converted `link_score * 100` into `risk_score` and invented `predicted_delay_days=2.0`. That was scientifically invalid and has been removed.
- `ml/experiments/graphsage_link_prediction/checkpoint.pt` is gitignored and may be absent in a fresh clone.
- The frontend labeled risk/delay storage as Member 3 ML predictions. Separate `LinkPredictionRequest` / `LinkPredictionResponse` types and `apiService.predictLink()` now represent link inference; existing storage types remain separate. The UI does not yet render link results.

Inspection of the partial implementation found additional gaps: no OpenAPI response model; whitespace IDs reached predictor loading; returned IDs were not checked against the request; invalid model values could be classified as request errors; and non-finite logits could saturate through sigmoid. Regression tests reproduced eight failures before the fixes. Real inference then exposed tuple/list warning serialization, which was corrected in `LinkPredictionRecord.to_dict()`.

The exact mismatch was `PredictionCreate` requiring `entity_id`, `horizon_days`, `predicted_delay_days`, and `risk_score`, while ML produced `source_id`, `target_id`, and `link_score`. These represent different tasks. Disruption and risk/delay storage models remain separate; no link score is converted to satisfy them.

---

## 3. Changes

### ML inference
- Added `ml/inference/link_predictor.py` with `LinkPredictionPredictor`.
- Loads the checkpoint and validates ordered feature names, `in_channels`, and categorical cardinalities where applicable.
- Rebuilds the training-edge context from `datasets/training/edge_index.csv` and the reproduced original split.
- Rejects unknown source/target node IDs with `UnknownNodeError` and no score.
- Rejects model/feature drift with `CheckpointCompatibilityError`.
- Validates opaque IDs, metadata IDs, and one finite floating-point logit per pair before sigmoid. Invalid shape, NaN, and positive/negative infinity fail explicitly.
- Returns only `LinkPredictionRecord` fields; no risk, severity, horizon, or delay fields. Warning arrays serialize as lists.
- Original training uses persisted edge splits independently of optimization seed. Protocol A uses its regenerated split. Regression tests verify both paths.

### Backend adapter
- Added `POST /api/v1/link-predictions`.
- Added `LinkPredictionRequest` with `extra="forbid"`, printable IDs without whitespace, a 200-character limit, and a source/target inequality check. Added strict `LinkPredictionResponse`, declared in OpenAPI, with bounded finite scores and shared ML contract validation. Returned IDs must match the requested pair.
- Added `backend/app/services/ml_inference_service.py` with lazy ML imports and explicit error translation:
  - unknown ML node -> `404`
  - malformed/self-pair request -> `422`
  - missing checkpoint/dependencies -> `503`
  - invalid predictor record -> `502`
- Confirmed `POST /api/v1/predictions` remains a separate storage endpoint for caller-supplied risk/delay values.

### Tests
- Added `ml/tests/test_link_predictor.py`.
- Added `backend/tests/test_link_prediction_api.py` and opt-in `backend/tests/test_real_link_inference.py`. Synthetic model fixtures and mocked adapter tests are distinct from the real-artifact smoke test.
- Replaced the fabricated risk/delay conversion test in `tests/test_end_to_end_integration.py` with contract separation checks.

### Documentation
- Corrected `docs/api/api_contract.md` section 4.
- Updated `docs/architecture/system_architecture.md`.
- Updated `ml/README.md` and root `README.md`.

---

## 4. API Contract

Request:

```json
{
  "source_id": "sampoq:0000320193",
  "target_id": "anonnet:n0"
}
```

Response: `LinkPredictionRecord` with `task=link_prediction`, `score_type=model_score`, `probability_calibrated=false`, and an uncalibrated `link_score` in `[0, 1]`.

The response never includes `risk_score`, `risk_level`, `predicted_delay_days`, or `horizon_days`.

---

## 5. Verification Actually Run

Commands were run with the existing repository `.venv` (Python 3.13, Torch 2.15.0, PyG 2.8.1). Commands below assume the repository root.

| Check | Command | Observed result |
|---|---|---|
| ML, backend, adapter, API schema, integration, and real model regression | `RUN_REAL_ML_SMOKE=1 .venv/bin/python -m pytest -p no:cacheprovider ml/tests backend/tests tests` | **124 passed**, no skips, 6.33 seconds |
| Separate real-model smoke test | `RUN_REAL_ML_SMOKE=1 .venv/bin/python -m pytest -p no:cacheprovider backend/tests/test_real_link_inference.py` | **1 passed**, 5.84 seconds |
| Dataset integrity | `.venv/bin/python scripts/validate_datasets.py` | **40 passed, 0 failed**; tracked report timestamp restored to avoid unrelated changes |
| Python compilation | `.venv/bin/python -m compileall -q ml/inference backend/app backend/tests ml/tests` | Exit 0 |
| Frontend type check and production build | `npm run build` in `frontend/` | Exit 0; TypeScript and Vite build passed |
| Diff whitespace | `git diff --check` | Passed after documentation whitespace correction |

The real-artifact test runs FastAPI in process with TestClient and uses the real backend service, real checkpoint, graph files, feature builder, encoder, and decoder without mocks. It checks one unsaturated saved evaluation score from each of IC-SPLC, SAMPOQ, and AnonNet, matching to absolute tolerance `2e-6`. It also confirms unknown source and target IDs return 404 with no score. This proves the ML/backend inference boundary; it does not prove a live network, NLP, Neo4j, or React workflow.

All requested error categories are covered: invalid IDs, unknown source/target, missing checkpoint, missing graph/features, loading failure, malformed records, non-finite/wrong-shape logits, invalid response scores, and adapter failure. Mocked loading failures and synthetic checkpoints test failure paths; the opt-in smoke test uses the real preserved artifact.

Dependency deprecation warnings remain (Torch, PyG, Starlette/httpx); they did not fail checks. Frontend dependency installation reported two npm audit findings (one moderate, one high) in existing dependency ranges; no dependency upgrades were performed.

---

## 6. Remaining Limitations

- No verified company-level disruption labels; risk prediction remains unsupported.
- No delay model is exposed by the ML module.
- No mapping exists between backend demo entities and ML research nodes. A future mapping must be explicit and validated; it must not be inferred silently.
- The predictor rebuilds the full 130k-node graph context on first use and caches it. Memory and startup cost are not production-tuned.
- The adapter supports checkpoints trained on the original random split. Other protocol-specific checkpoints are rejected rather than scored with the wrong graph context.
- The checkpoint is gitignored; fresh clones need the existing trusted artifact. This task did not train or change model weights.
- The graph is fragmented and embedding coverage is low, so link scores are experimental.

- Although training edges are directed, the existing dot-product decoder is symmetric: reversed pairs receive the same score. Cross-source pairs were excluded from evaluation, so cross-source score performance is unverified.
- The original checkpoint has no graph fingerprint or persisted fitted scaler. Original datasets and splits must remain intact; feature-name compatibility alone does not prove dataset identity.
- The full NLP / Neo4j / React workflow was not tested by this task.

## 7. Files Changed in This Follow-up

Existing uncommitted adapter work was completed in place:

- `ml/inference/link_predictor.py`, `ml/inference/predict.py`
- `backend/app/models/integration_models.py`, `backend/app/services/ml_inference_service.py`, `backend/app/api/routes/integrations.py`
- `ml/tests/test_link_predictor.py`, `ml/tests/test_inference_contract.py`, `backend/tests/test_link_prediction_api.py`, `backend/tests/test_real_link_inference.py`
- `frontend/src/types/api.ts`, `frontend/src/services/api.ts`, `frontend/src/vite-env.d.ts`
- `docs/api/api_contract.md`, this report, `ml/README.md`, `frontend/README.md`, and root `README.md`

Other initial modified files, including dashboard files and the previous contract-separation integration test correction, were preserved.

## 8. Manual Handoff and Completion

The ML/backend adapter task is complete and locally validated. No new ML task or next integration phase was started. No commit or push was made.

Review the [API contract](../api/api_contract.md#43-backend-inference-adapter) with Aiman. Start the backend from the repository root with `python -m uvicorn app.main:app --app-dir backend --port 8000`; use real ML node IDs. If selecting another compatible artifact, set `ML_LINK_CHECKPOINT` in the process environment before startup. Restart the backend after changing checkpoint or graph files. Fresh clones need the checkpoint and graph files listed in the API contract; this working copy already has them. No external message was sent.
