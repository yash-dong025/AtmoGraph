# ML inference artifact handoff

This handoff describes the **existing** GraphSAGE compatibility reference used by the backend. It is not a new model, a declaration that this GNN beats the structural baselines, or permission to redistribute datasets. The selection decision and per-source comparisons are in [the model selection report](../reports/model_selection.md).

## Obtain the existing artifacts

Checkpoint weights are excluded from Git. Some graph context, including `datasets/training/node_embeddings.parquet`, is already tracked in the current repository; the historical manifest `not_in_git` list is not a statement of current Git tracking. Verify every required file rather than assuming its presence or absence. Obtain missing trusted experiment artifacts from the project owner and missing dataset files through their original permitted acquisition process. Do not substitute a new checkpoint, invent an anonymous-to-company mapping, or retrain merely to make setup work.

Required artifact paths, byte sizes, and SHA-256 hashes are recorded in [`inference_manifest.json`](inference_manifest.json). It lists:

- `ml/experiments/graphsage_link_prediction/checkpoint.pt`
- `datasets/processed/graph/{nodes.csv,edges.csv,node_features.csv}`
- `datasets/training/{node_index_mapping.csv,edge_index.csv,node_embeddings.parquet,dataset_splits.json}`
- Required model/feature/inference code, original training metadata, the saved test predictions used for smoke checks, graph metadata, and the existing license notice.

Use the project checkout for code and tracked metadata; these are not independent downloadable binaries. The manifest records observed package versions and the actual Python/platform used. [`requirements-inference-tested.txt`](../requirements-inference-tested.txt) pins the top-level packages exercised locally. This is not a full transitive lock and is not proof of compatibility on another operating system.

From the repository root, in a prepared Python 3.13 environment:

```bash
python -m pip install -r ml/requirements-inference-tested.txt
python -m ml.inference.artifacts verify
python -m ml.inference.artifacts smoke
```

Use `.venv/bin/python` in place of `python` for the existing repository environment. Verification returns nonzero for missing files, hash mismatches, unsafe paths, incomplete historical fingerprint coverage, mismatched model metadata, or altered smoke expectations. It does not modify weights or data. `smoke` first verifies the manifest, then loads the actual checkpoint and graph and reproduces one unsaturated saved score from each graph source within absolute tolerance `2e-6`. Unknown source and target IDs must fail without a score.

The backend itself does not automatically verify this handoff manifest. Run preflight before starting the backend and after replacing any artifact. This keeps existing serving/API behavior unchanged. The standalone smoke command does not require Neo4j, NLP, React, or the backend and does not establish their correctness.

## What the manifest proves

Five graph input hashes match those recorded in original training metadata. The original metadata did not hash `node_embeddings.parquet` or `dataset_splits.json`, and the checkpoint did not persist a fitted scaler or a complete training fingerprint. The companion manifest binds those **observed local files** to a successfully smoke-tested inference bundle. It cannot retroactively prove their historical training provenance.

The manifest is checked into source control and must come from a trusted revision. Hashes detect changes relative to it; they are not digital signatures. Someone who controls both a file and the manifest can replace both. Checkpoint loading uses `torch.load(..., weights_only=True)` without fallback to unrestricted pickle. Restricted loading reduces deserialization exposure; do not load untrusted or arbitrarily large model files. See [PyTorch serialization guidance](https://docs.pytorch.org/docs/2.15/notes/serialization.html).

Use `python -m ml.inference.artifacts build` only to inventory a deliberately reviewed bundle. It is a maintenance operation, not an error-repair command. Never regenerate the manifest to hide a failed integrity check. After intentional runtime-code changes, regenerate, inspect the diff, and run smoke again. Original training fingerprint mismatches remain failures.

## Sharing and licenses

No archive, dataset upload, external sharing link, or checkpoint publication is created by this task. The combined graph includes AnonNet, whose redistribution rights remain unverified in [the repository license notice](../../datasets/metadata/source_licenses.md). SynDelay rights also remain unverified; Smart Logistics provenance is uncertain. Restricted CC BY-NC disruption material is not part of this inference handoff.

Therefore the manifest explicitly sets `automatic_redistribution_allowed: false`. Resolve rights with the dataset owner before transferring a combined bundle or publishing derived artifacts. Share the code, hashes, documented acquisition requirements, and evaluation limitations without treating local file availability as permission.

## Operational decision

The API continues serving the original GraphSAGE checkpoint as an experimental compatibility reference. It emits a sigmoid link score in `[0, 1]`; that value is not a calibrated probability, disruption-risk score, or delivery delay. Structural PA ranking scores have a different scale and must not be silently inserted into this contract.

The existing adapter rejects Protocol B/C/D/E checkpoints that require different graph contexts. The later GNN candidates additionally require their matching structural/categorical feature contexts. A future serving promotion must implement the correct context, verify its score regression, and explicitly version any contract changes. This task does not promote a new model or train anything.
