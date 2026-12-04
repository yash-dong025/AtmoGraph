# ML completion record

Date: 2026-12-04. Branch: `integration`. Scope: compare existing models/baselines, finish reproducible ML handoff, and validate existing inference without retraining.

## Delivered

1. **Selection evidence:** `model_selection.py` consolidates four existing experiment families into 182 candidate/source records and 16 comparable cohorts. Predictions are checked for missing/invalid rows, pair identity, labels, score bounds, and validation/test overlap. Selection uses validation AP only; test metrics do not affect the winner. JSON, CSV, and Markdown outputs preserve results and missing-provenance caveats.
2. **Model decision:** the model card distinguishes pooled Protocol B directed PA, SAMPOQ-specific undirected PA, temporal Protocol D GNN evidence, and the original served compatibility reference. It explicitly records the weak original SAMPOQ results and why a baseline score cannot silently replace a sigmoid link score.
3. **Artifact manifest:** 21 required files have relative paths, sizes, and SHA-256 hashes. All five graph hashes recorded in the original training metadata match. The manifest separately identifies observed-only embedding/split hashes and records tested environment/package versions.
4. **Checkpoint safety:** existing weights now load with `weights_only=True`, without unrestricted pickle fallback. Invalid or unsafe serialization fails with a clear no-score error. No model weights or datasets were modified.
5. **Handoff:** documented acquisition requirements, a top-level tested dependency snapshot, verification commands, three-source real inference smoke, and explicit license/distribution restrictions. No dataset bundle or external upload was created.
6. **Independent regression tests:** artifact corruption/path boundaries, checkpoint contracts, unsafe pickle rejection, validation-only selection, and malformed evaluation evidence are covered. Tests found additional defects during implementation; fixes were verified without weakening assertions.

## Actual validation

Commands below assume repository root; all were actually run with the existing `.venv`.

| Check | Command | Observed result |
|---|---|---|
| ML/backend/API/integration regressions, including real checkpoint regression | `RUN_REAL_ML_SMOKE=1 .venv/bin/python -m pytest -p no:cacheprovider ml/tests backend/tests tests` | **206 passed, 2 skipped**, exit 0, 8.00 seconds |
| Independent focused selection/handoff/checkpoint tests | `.venv/bin/python -m pytest -p no:cacheprovider ml/tests/test_artifact_handoff.py ml/tests/test_model_selection.py ml/tests/test_checkpoint_loading.py` | **73 passed**, exit 0 |
| Existing experiment consolidation | `.venv/bin/python -m ml.reports.model_selection` | Exit 0; 182 records, 16 cohorts; deployment unchanged |
| Integrity preflight | `.venv/bin/python -m ml.inference.artifacts verify` | Exit 0; all 21 files verified |
| Real checkpoint/context inference | `.venv/bin/python -m ml.inference.artifacts smoke` | Exit 0; all three saved source-specific scores reproduced within `2e-6`; unknown source/target rejected |
| Python compilation | `.venv/bin/python -m compileall -q ml/inference ml/reports/model_selection.py ml/tests` | Exit 0 |
| Diff whitespace | `git diff --check` | Exit 0 |

The two skipped tests are opt-in live NLP/Neo4j pipeline tests outside this ML change. They were not claimed as rerun. The real backend/checkpoint test was enabled and passed. Frontend build/browser, standalone NLP, and broad dependency scans were not rerun because no frontend/NLP/dependency ranges changed. This task does not claim project-wide deployment approval.

A separate copied handoff directory, `/private/tmp/atmograph-ml-final-handoff-gk7htgyh`, was populated with the 21 fingerprinted files and manifest. A new Python process with `PYTHONPATH` removed ran the smoke command there successfully, exit 0. This uses the existing installed Python environment on the same machine; it is **not** proof of a clean dependency install or another operating system. No repository-relative data/code lookup depended on the original checkout.

Real reproduced scores:

| Source | Saved score | Reproduced score |
|---|---:|---:|
| AnonNet | 0.44214982 | 0.442149817943573 |
| IC-SPLC | 0.08487526 | 0.08487526327371597 |
| SAMPOQ | 0.27475950 | 0.2747595012187958 |

## Decision and remaining boundaries

**No retraining was needed.** Original weights, graph files, split files, and experiment artifacts were preserved. The backend's default model and public response contract were not changed. The original model remains an experimental reference, not a competitive winner for named SAMPOQ companies.

Pooled reverse-aware ranking favors directed Preferential Attachment (validation AP 0.698759, test AP 0.698602); the best existing pooled GNN there is `c5_current_struct_cat` (0.651078 / 0.655651). These are validation-selected ranking results, not production risk probabilities.

Permission clearance for combined data/checkpoint redistribution, a genuinely fresh-machine setup, protocol-specific serving of a new candidate, and further research on feature quality/directionality remain separate decisions. Missing historical Week 3 metadata and original validation prediction rows are documented rather than reconstructed by invention. No commit, push, external sharing, or training was performed by this ML task.
