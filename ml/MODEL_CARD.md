# AtmoGraph link prediction: model decision and serving card

## Supported task

Rank possible relationships between known research graph entities. The graph stores directed observations; the preserved GraphSAGE dot-product decoder is symmetric. This is transductive research inference, not evidence of calibrated link probabilities, causal ripple effects, company disruption risk, severity, or delivery delay in days.

## Decision

There is no single best model across all datasets and evaluation protocols. Use validation Average Precision (AP) for ranking comparisons, with candidate scores evaluated on identical validation/test pair populations. The selection report groups by protocol, source, and canonical pair/label fingerprints. Test scores describe the chosen candidate; they never choose it.

| Use case | Existing validation-selected candidate | Validation AP | Held-out test AP | Decision |
|---|---|---:|---:|---|
| Pooled link ranking, reverse-aware Protocol B | Directed Preferential Attachment | 0.698759 | 0.698602 | Strongest existing pooled structural baseline in this protocol |
| Best existing GNN in pooled Protocol B | GraphSAGE `c5_current_struct_cat` | 0.651078 | 0.655651 | Experimental GNN reference; does not beat the selected baseline on AP |
| Named SAMPOQ companies, Protocol B | Undirected Preferential Attachment | 0.637672 | 0.631844 | Better validation ranking evidence than the current GNN for this source; direction is not modeled by this baseline |
| IC-SPLC chronological Protocol D | GraphSAGE `c5_current_struct_cat` | 0.660997 | 0.650083 | A separate temporal research setting; not transferable as named-company evidence |
| AnonNet-only recovery Protocol E, best GNN | GraphSAGE with recovered product inputs (`c6_anonnet_products`) | 0.842082 | 0.836119 | Later GNN evidence; still below its undirected PA baseline (validation AP 0.911028, test AP 0.905404) |

These are single-seed saved experiments, not estimates of production precision or statistically established improvements. The balanced sampled-pair evaluation differs from real-world link prevalence. AP values across different pair populations/protocols must not be ranked as if they were the same test.

The recommendation for a future **ranking** implementation is the appropriate source/protocol-specific PA baseline, with GNN comparison retained. This does not mean raw PA degree products can replace sigmoid link scores in the current API: their scale and semantics differ.

## What remains served

The backend continues serving `ml/experiments/graphsage_link_prediction/checkpoint.pt` as a **compatibility reference**, not the benchmark winner. No weights, training split, protocol, threshold, or API score semantics were silently changed during this work.

The existing adapter rebuilds the original random-split graph context, supports the preserved checkpoint and compatible Protocol A variants, and rejects other protocol contexts. Protocol B/C/D/E models need the correct message-passing edges and matching structural/categorical inputs before a serving change can be justified. The later recovery checkpoints do not become deployable merely because their files exist.

The default checkpoint has two GraphSAGE layers, 136 selected node features, 64 hidden channels, 32 output channels, dropout 0.2, seed 42, and a dot-product decoder. Its original saved pooled results are ROC-AUC 0.672708 and AP 0.609413. SAMPOQ-only results are ROC-AUC **0.532022** and AP **0.512072**, close to chance in the balanced experiment. Pooled scores must not be presented as demonstrated quality on the named-company dashboard.

## Data and feature limits

The combined graph has 130,020 nodes and 166,690 directed edges from SAMPOQ, IC-SPLC, and AnonNet. The UI imports a small named SAMPOQ subset; anonymous graph IDs are not reverse-mapped to companies. The model uses the full original graph context, with train edges only for message passing.

Original input includes eight static flags and 128 IC-SPLC embedding dimensions. All 13,372 SAMPOQ nodes share one original 136-dimensional feature vector; AnonNet has four unique original rows. IC-SPLC embedding coverage is partial. The original checkpoint does not consume candidate-edge features. Adding features of an unknown candidate relationship would be unavailable at inference and can introduce leakage.

The original split has documented reverse-edge leakage. Protocol B groups reverse pairs; Protocol C removes reverse counterparts from training; Protocol D is a chronological IC-SPLC-only experiment. The evidence generator also found one repeated sampled negative between validation and test in A/C/E cohorts; it records the overlap without changing the historical evidence. Positive overlap or inconsistent pair labels is rejected.

## Existing experiment provenance

All four local families are inventoried: original GraphSAGE, Phase 2, Week 3 pooled recovery, and Week 3 AnonNet-only recovery. The Week 3 directories contain prediction CSVs and checkpoints but lack complete saved metric/run summary metadata. Their AP/AUC is recovered directly from existing prediction rows. That does not reconstruct missing original run provenance.

Original validation prediction rows are not available; reported original validation metrics remain a separate reference and are excluded from automatic pair-verified selection. The original saved baseline table does not contain every alternative described in JSON, so missing alternatives remain explicitly reported-only. No missing predictions, training histories, or metrics are fabricated.

See [the generated comparison](reports/model_selection.md), [full JSON](reports/model_selection.json), and [candidate CSV](reports/model_selection.csv). The generator validates prediction IDs/labels/scores and keeps comparison cohorts separate.

## Separate shipment experiments

Smart Logistics binary classification and SynDelay multiclass classification are separate feasibility tasks. Their features, labels, and metrics do not evaluate company-level graph risk or a delay-days forecast. The selection report inventories their available saved results separately; absent validation/prediction evidence is recorded. SynDelay is synthetic with undocumented class meanings; Smart Logistics provenance remains uncertain. These results are not candidates for replacing the link API.

## Handoff, integrity, and operation

The [artifact guide](artifacts/README.md) and [manifest](artifacts/inference_manifest.json) record checkpoint, graph inputs, code, metadata, hashes, and tested package versions. All five original recorded graph fingerprints match. Embeddings and split files have companion observed hashes, not retroactive proof of missing historical fingerprints. The existing checkpoint loads with restricted tensor loading and no unrestricted pickle fallback.

Run these from the repository root, without retraining:

```bash
.venv/bin/python -m ml.reports.model_selection
.venv/bin/python -m ml.inference.artifacts verify
.venv/bin/python -m ml.inference.artifacts smoke
```

Smoke verification uses the real checkpoint and graph, reproduces one saved unsaturated score per source within absolute tolerance `2e-6`, and checks unknown IDs. The artifact manifest does not automatically run inside the existing backend; run preflight before starting/replacing the model bundle.

## Further training decision

**No retraining is required to complete the current evaluation and integration handoff.** Existing experiments already identify the competitive baselines and GNN limitations. Blindly rerunning training cannot supply missing SAMPOQ company attributes or validated risk labels.

Only begin a new versioned experiment after defining a measurable objective and justified data/feature or decoder change. Preserve a validation-selected baseline, source-specific evaluation, leakage control, and an untouched final test. A directional decoder or richer permitted features can be researched separately; neither was added here. Calibration in historical balanced experiments must not be advertised as real-world probability calibration.

## Boundaries outside this ML task

Fresh-machine installation on another OS, public artifact sharing, dataset permission clearance, frontend/NLP correctness, public deployment security, and team approval remain separate gates. This task does not publish artifacts or alter unrelated modules. AnonNet/SynDelay redistribution rights remain unverified, and the manifest does not grant those rights.
