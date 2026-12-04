# Saved model selection evidence

Generated from preserved prediction CSVs; no training, inference deployment, or test-driven model selection.

## Selection rule

Compare only candidates with identical protocol, source, and canonical validation/test pair identities and labels. Select the highest validation AP separately for baselines and GNNs; exact ties use candidate ID. Test AP is descriptive only. Original validation pairs are unavailable, so original reported validation metrics are not entered into automatic selection.

## Validation-selected candidates by cohort

| Protocol | Source | Validation pair hash | Kind | Candidate | Validation AP | Test AP | Current adapter compatible |
|---|---|---|---|---|---:|---:|---|
| A | anonnet | `43df8361780a` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.913244 | 0.909838 | no |
| A | anonnet | `43df8361780a` | gnn | `graphsage_phase2/c5_current_struct_cat` | 0.832005 | 0.829827 | no |
| A | ic_splc | `1337038e541f` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.636153 | 0.628364 | no |
| A | ic_splc | `1337038e541f` | gnn | `graphsage_phase2/c2_flags8` | 0.638841 | 0.632634 | yes (static) |
| A | pooled | `c5e5911637b9` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.702824 | 0.696760 | no |
| A | pooled | `c5e5911637b9` | gnn | `graphsage_phase2/c5_current_struct_cat` | 0.666809 | 0.659027 | no |
| A | sampoq | `e0b513795dba` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.647856 | 0.651199 | no |
| A | sampoq | `e0b513795dba` | gnn | `graphsage_phase2/c2_flags8` | 0.493976 | 0.505839 | yes (static) |
| B | anonnet | `41462e27c09e` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.910691 | 0.913235 | no |
| B | anonnet | `41462e27c09e` | gnn | `week3_goal_b/c6_anonnet_products` | 0.826873 | 0.820611 | no |
| B | ic_splc | `a5a1d436fb3a` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.632030 | 0.631618 | no |
| B | ic_splc | `a5a1d436fb3a` | gnn | `graphsage_phase2/c5_current_struct_cat` | 0.624977 | 0.629692 | no |
| B | pooled | `6bfc80717351` | baseline | `graphsage_phase2/directed_preferential_attachment` | 0.698759 | 0.698602 | no |
| B | pooled | `6bfc80717351` | gnn | `graphsage_phase2/c5_current_struct_cat` | 0.651078 | 0.655651 | no |
| B | sampoq | `3ea8ed04da2e` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.637672 | 0.631844 | no |
| B | sampoq | `3ea8ed04da2e` | gnn | `graphsage_phase2/c2_flags8` | 0.493877 | 0.498380 | no |
| C | anonnet | `43df8361780a` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.905930 | 0.902696 | no |
| C | anonnet | `43df8361780a` | gnn | `graphsage_phase2/c5_current_struct_cat` | 0.824693 | 0.824034 | no |
| C | ic_splc | `1337038e541f` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.635783 | 0.627997 | no |
| C | ic_splc | `1337038e541f` | gnn | `graphsage_phase2/c5_current_struct_cat` | 0.637954 | 0.628999 | no |
| C | pooled | `c5e5911637b9` | baseline | `graphsage_phase2/directed_preferential_attachment` | 0.700354 | 0.696886 | no |
| C | pooled | `c5e5911637b9` | gnn | `graphsage_phase2/c5_current_struct_cat` | 0.663236 | 0.655813 | no |
| C | sampoq | `e0b513795dba` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.638864 | 0.643365 | no |
| C | sampoq | `e0b513795dba` | gnn | `graphsage_phase2/c2_flags8` | 0.489943 | 0.502878 | no |
| D | ic_splc | `acf97cb2a611` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.563924 | 0.559310 | no |
| D | ic_splc | `acf97cb2a611` | gnn | `graphsage_phase2/c5_current_struct_cat` | 0.660997 | 0.650083 | no |
| D | pooled | `acf97cb2a611` | baseline | `graphsage_phase2/undirected_preferential_attachment` | 0.563924 | 0.559310 | no |
| D | pooled | `acf97cb2a611` | gnn | `graphsage_phase2/c5_current_struct_cat` | 0.660997 | 0.650083 | no |
| E | anonnet | `58f861e58277` | baseline | `week3_anonnet_recovery/undirected_preferential_attachment` | 0.911028 | 0.905404 | no |
| E | anonnet | `58f861e58277` | gnn | `week3_anonnet_recovery/c6_anonnet_products` | 0.842082 | 0.836119 | no |
| E | pooled | `58f861e58277` | baseline | `week3_anonnet_recovery/undirected_preferential_attachment` | 0.911028 | 0.905404 | no |
| E | pooled | `58f861e58277` | gnn | `week3_anonnet_recovery/c6_anonnet_products` | 0.842082 | 0.836119 | no |

## Deployment recommendation

Keep current default as an explicitly experimental compatibility reference. For pooled reverse-controlled Protocol B, directed preferential attachment is the validation-selected baseline and outperforms every saved GNN candidate on AP. No globally universal champion exists.

Current adapter rejects B/C/D/E graph protocols and lacks train-structural/product feature reconstruction. Protocol A c1/c2/c4 are statically compatible; do not silently deploy a validation winner with a different context. This report does not execute checkpoint inference.

SAMPOQ-only named-company inference remains experimental. The original saved source-specific held-out AP is approximately 0.512; feature collapse and symmetric decoding remain documented limitations. Later AnonNet product experiments do not resolve named SAMPOQ data gaps.

## Original experiment reference

| Candidate | Source | Reported validation AP | Test AP | Test evidence |
|---|---|---:|---:|---|
| common_neighbors | anonnet | 0.807679 | 0.804660 | reported only |
| common_neighbors | ic_splc | 0.555828 | 0.548942 | reported only |
| common_neighbors | pooled | 0.617725 | 0.612225 | reported only |
| common_neighbors | sampoq | 0.514962 | 0.511495 | reported only |
| original_graphsage | anonnet | 0.593943 | 0.589471 | recomputed CSV |
| original_graphsage | ic_splc | 0.659391 | 0.651088 | recomputed CSV |
| original_graphsage | pooled | 0.617076 | 0.609413 | recomputed CSV |
| original_graphsage | sampoq | 0.516673 | 0.512072 | recomputed CSV |
| preferential_attachment | anonnet | 0.912855 | 0.914600 | recomputed CSV |
| preferential_attachment | ic_splc | 0.636085 | 0.628926 | recomputed CSV |
| preferential_attachment | pooled | 0.702751 | 0.698271 | recomputed CSV |
| preferential_attachment | sampoq | 0.644888 | 0.643802 | recomputed CSV |

## Separate shipment-classification feasibility tasks

These are not company-risk, graph-link, or delay-days forecasts. Their values are reported from saved task artifacts; prediction tables are not present for independent recomputation here.

| Dataset | Variant | Selection status | Test macro F1 | Test ROC-AUC |
|---|---|---|---:|---:|
| Smart Logistics | week1_reference | not_selected_validation_predictions_unavailable | 0.713321 | 0.764525 |
| SynDelay | week1_reference | not_selected_validation_predictions_unavailable | 0.244128 | 0.506377 |
| SynDelay | week1_geography_only | not_selected | 0.244128 | 0.506377 |
| SynDelay | week2_numeric_only | not_selected | 0.244481 | 0.502172 |
| SynDelay | week2_numeric_plus_categorical | validation_macro_f1_winner | 0.415024 | 0.715758 |

SynDelay classes 0/1/2 have undocumented semantics and its split is random, not temporal. Smart Logistics has uncertain provenance. Neither task is a validated company-risk or delivery-delay-days model.

## Provenance and limits

- Each source/protocol/pair realization is a separate cohort; do not rank AP across cohorts.
- Original validation scores are reported only: original validation pair files are absent.
- Original common-neighbors prediction rows are absent; its reported metrics are not used for automatic selection.
- Week3 metric/summary JSON is absent locally; CSV metrics are recomputed, but complete provenance is missing.
- Phase2 A/C and Week3 E contain one shared sampled negative between validation/test; this is disclosed, not silently resampled. Positive overlap is rejected.
- A single seed and balanced sampled non-edges do not establish significance or production precision.
- Source-specific winner selection is retrospective exploratory analysis, not a separately held-out router evaluation.
- Protocol A has reverse-edge leakage; B/C are cleaner random-split evidence. D is IC-SPLC temporal only; E is AnonNet only.
- The original default has SAMPOQ AP near random; the named-company dashboard must not imply demonstrated predictive quality.
- No risk, severity, delivery-delay-days, causal ripple, calibrated real-world probability, or license clearance is inferred.
- Checkpoint presence is recorded, but no checkpoint is deserialized by this generator; binary provenance requires independent verification.

## Reproduce

```bash
.venv/bin/python -m ml.reports.model_selection
```

The JSON contains every candidate, exact relative artifact paths, pair/label hashes, original references, auxiliary tasks, and compatibility caveats. The CSV flattens all candidate metrics for inspection. Missing or malformed saved data raises an error rather than being silently dropped. No timestamp is embedded, so identical evidence produces deterministic report content.
