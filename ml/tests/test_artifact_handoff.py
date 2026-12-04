"""Independent handoff checks using a tiny synthetic repository bundle."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from ml.inference import artifacts


TRAINING_PATHS = (
    "datasets/processed/graph/nodes.csv",
    "datasets/processed/graph/edges.csv",
    "datasets/processed/graph/node_features.csv",
    "datasets/training/node_index_mapping.csv",
    "datasets/training/edge_index.csv",
)


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "repo"
    for relative in (*artifacts.DATA_PATHS, *artifacts.CODE_PATHS, *artifacts.REFERENCE_PATHS):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"Synthetic fixture for {relative}\n")
    checkpoint = root / artifacts.CHECKPOINT
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": {"weight": torch.tensor([1.0])},
        "feature_names": ["fixture_feature"],
        "model_config": {"in_channels": 1, "hidden_channels": 2, "out_channels": 1, "dropout": 0.0},
        "model_name": "sage", "model_class": "AtmoGraphSAGE", "seed": 42,
        "dataset_version": "synthetic-fixture-v1",
    }, checkpoint)
    metadata = {
        "version": "synthetic-fixture-v1",
        "files": {str(index): artifacts.file_record(root, relative, "training_input")
                  for index, relative in enumerate(TRAINING_PATHS)},
    }
    (root / artifacts.TRAINING_METADATA).write_text(json.dumps(metadata))
    with (root / artifacts.EVALUATION).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source", "source_company_id", "target_company_id", "score"])
        writer.writeheader()
        for source in ("sampoq", "ic_splc", "anonnet"):
            writer.writerow({"source": source, "source_company_id": f"{source}:a", "target_company_id": f"{source}:b", "score": 0.4})
    manifest = artifacts.build_manifest(root)
    path = root / "handoff.json"
    path.write_text(json.dumps(manifest))
    return root, path, manifest


def rewrite_manifest(path, manifest):
    path.write_text(json.dumps(manifest))


def refresh_record(root, manifest, relative):
    for record in manifest["files"]:
        if record["path"] == relative:
            record.update(artifacts.file_record(root, relative, record["role"]))
            return
    raise AssertionError(f"Fixture file absent from manifest: {relative}")


def test_complete_synthetic_handoff_verifies(bundle):
    root, path, manifest = bundle
    result = artifacts.verify_manifest(path, root)
    assert result["status"] == "pass"
    assert set(result["training_identity"]["matched_paths"]) == set(TRAINING_PATHS)
    assert manifest["serving_role"] == "compatibility_reference_not_benchmark_winner"
    assert manifest["distribution"]["automatic_redistribution_allowed"] is False


@pytest.mark.parametrize("mutation", ["missing", "same_size_corruption"])
def test_missing_or_modified_artifact_never_verifies(bundle, mutation):
    root, path, _ = bundle
    target = root / artifacts.DATA_PATHS[0]
    if mutation == "missing":
        target.unlink()
    else:
        raw = target.read_bytes()
        target.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(artifacts.ArtifactVerificationError):
        artifacts.verify_manifest(path, root)


@pytest.mark.parametrize("relative", ["../outside", "/tmp/outside", "datasets/../../outside", "datasets\\outside"])
def test_manifest_path_escape_rejected(bundle, relative):
    root, path, manifest = bundle
    manifest["files"][0]["path"] = relative
    rewrite_manifest(path, manifest)
    with pytest.raises(artifacts.ArtifactVerificationError):
        artifacts.verify_manifest(path, root)


def test_symlink_escape_rejected_even_when_content_hash_matches(bundle, tmp_path):
    root, path, _ = bundle
    target = root / artifacts.DATA_PATHS[0]
    outside = tmp_path / "outside.csv"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(artifacts.ArtifactVerificationError, match="escapes"):
        artifacts.verify_manifest(path, root)


def test_duplicate_and_omitted_required_file_records_rejected(bundle):
    root, path, manifest = bundle
    manifest["files"].append(dict(manifest["files"][0]))
    rewrite_manifest(path, manifest)
    with pytest.raises(artifacts.ArtifactVerificationError, match="Duplicate"):
        artifacts.verify_manifest(path, root)
    manifest["files"].pop()
    manifest["files"] = manifest["files"][1:]
    rewrite_manifest(path, manifest)
    with pytest.raises(artifacts.ArtifactVerificationError, match="omits"):
        artifacts.verify_manifest(path, root)


@pytest.mark.parametrize("invalid", [{}, [], None, {"schema_version": 1, "task": "link_prediction", "files": []}])
def test_empty_or_malformed_manifest_is_not_a_success(bundle, invalid):
    root, path, _ = bundle
    path.write_text(json.dumps(invalid))
    with pytest.raises(artifacts.ArtifactVerificationError):
        artifacts.verify_manifest(path, root)


@pytest.mark.parametrize("mutation", ["missing_model", "empty_model", "wrong_feature_count", "wrong_feature_names"])
def test_handoff_rejects_incomplete_or_inconsistent_model_metadata(bundle, mutation):
    root, path, manifest = bundle
    if mutation == "missing_model":
        manifest.pop("model")
    elif mutation == "empty_model":
        manifest["model"] = {}
    elif mutation == "wrong_feature_count":
        manifest["model"]["config"]["in_channels"] = 2
    else:
        manifest["model"]["feature_names"] = ["not_the_checkpoint_feature"]
    rewrite_manifest(path, manifest)
    with pytest.raises(artifacts.ArtifactVerificationError):
        artifacts.verify_manifest(path, root)


def test_rehashed_data_does_not_override_original_training_fingerprint(bundle):
    root, path, manifest = bundle
    relative = TRAINING_PATHS[0]
    (root / relative).write_text("Different training data, with updated handoff digest")
    refresh_record(root, manifest, relative)
    rewrite_manifest(path, manifest)
    with pytest.raises(artifacts.ArtifactVerificationError, match="training fingerprint mismatch"):
        artifacts.verify_manifest(path, root)


@pytest.mark.parametrize("mutation", ["empty", "omitted", "duplicate"])
def test_original_training_fingerprint_set_cannot_be_weakened(bundle, mutation):
    root, path, manifest = bundle
    metadata_path = root / artifacts.TRAINING_METADATA
    metadata = json.loads(metadata_path.read_text())
    if mutation == "empty":
        metadata["files"] = {}
    elif mutation == "omitted":
        metadata["files"].pop(next(iter(metadata["files"])))
    else:
        values = list(metadata["files"].values())
        metadata["files"]["duplicate"] = dict(values[0])
    metadata_path.write_text(json.dumps(metadata))
    refresh_record(root, manifest, artifacts.TRAINING_METADATA)
    rewrite_manifest(path, manifest)
    with pytest.raises(artifacts.ArtifactVerificationError):
        artifacts.verify_manifest(path, root)


@pytest.mark.parametrize("mutation", ["missing", "empty", "repeated_source", "nonfinite"])
def test_smoke_reference_metadata_must_cover_each_source(bundle, mutation):
    root, path, manifest = bundle
    if mutation == "missing":
        manifest.pop("smoke_cases")
    elif mutation == "empty":
        manifest["smoke_cases"] = []
    elif mutation == "repeated_source":
        manifest["smoke_cases"][1] = dict(manifest["smoke_cases"][0])
    else:
        manifest["smoke_cases"][0]["expected_score"] = float("nan")
    rewrite_manifest(path, manifest)
    with pytest.raises(artifacts.ArtifactVerificationError):
        artifacts.verify_manifest(path, root)


def test_cli_invalid_manifest_fails_nonzero_without_loading_inference(tmp_path):
    path = tmp_path / "bad-manifest.json"
    path.write_text("{}")
    env = {**os.environ, "PYTHONPATH": str(artifacts.ROOT)}
    result = subprocess.run([sys.executable, "-m", "ml.inference.artifacts", "verify", "--manifest", str(path)],
                            cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert json.loads(result.stderr)["status"] == "fail"
    assert "Traceback" not in result.stderr


def test_corrupt_checkpoint_is_safe_verification_failure_even_after_rehash(bundle):
    root, path, manifest = bundle
    (root / artifacts.CHECKPOINT).write_bytes(b"not-a-checkpoint")
    refresh_record(root, manifest, artifacts.CHECKPOINT)
    rewrite_manifest(path, manifest)
    with pytest.raises(artifacts.ArtifactVerificationError):
        artifacts.verify_manifest(path, root)


@pytest.mark.parametrize("mutation", ["empty_features", "missing_channels", "wrong_channels", "unsupported_protocol"])
def test_manifest_build_does_not_bless_incomplete_checkpoint_contract(bundle, mutation):
    root, _, _ = bundle
    checkpoint_path = root / artifacts.CHECKPOINT
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    if mutation == "empty_features":
        checkpoint["feature_names"] = []
    elif mutation == "missing_channels":
        checkpoint["model_config"].pop("in_channels")
    elif mutation == "wrong_channels":
        checkpoint["model_config"]["in_channels"] = 2
    else:
        checkpoint["protocol"] = "B"
    torch.save(checkpoint, checkpoint_path)
    with pytest.raises(artifacts.ArtifactVerificationError):
        artifacts.build_manifest(root)
