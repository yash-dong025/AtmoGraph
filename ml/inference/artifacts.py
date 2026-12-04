"""Versioned local handoff and fresh-process verification for existing inference.

This module never trains, changes weights, copies datasets, or grants permission
to distribute them. Build records observed artifacts; verify checks a previously
reviewed manifest. A hash is an integrity check, not a signature or a license.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path, PurePosixPath
import platform
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "ml/artifacts/inference_manifest.json"
CHECKPOINT = "ml/experiments/graphsage_link_prediction/checkpoint.pt"
TRAINING_METADATA = "ml/experiments/graphsage_link_prediction/dataset_metadata.json"
EVALUATION = "ml/experiments/graphsage_link_prediction/test_predictions.csv"
DATA_PATHS = (
    "datasets/processed/graph/nodes.csv",
    "datasets/processed/graph/edges.csv",
    "datasets/processed/graph/node_features.csv",
    "datasets/training/node_index_mapping.csv",
    "datasets/training/edge_index.csv",
    "datasets/training/node_embeddings.parquet",
    "datasets/training/dataset_splits.json",
)
CODE_PATHS = (
    "ml/inference/predict.py",
    "ml/inference/link_predictor.py",
    "ml/inference/artifacts.py",
    "ml/models/gcn_model.py",
    "ml/models/phase2_graphsage.py",
    "ml/preprocessing/feature_engineering.py",
    "ml/training/phase2_utils.py",
    "ml/training/evaluate_link_prediction_baseline.py",
)
REFERENCE_PATHS = (
    TRAINING_METADATA, EVALUATION,
    "ml/requirements-inference-tested.txt",
    "datasets/metadata/source_licenses.md",
    "datasets/processed/graph/graph_metadata.json",
)
PACKAGES = ("torch", "torch-geometric", "numpy", "pandas", "scipy", "scikit-learn", "pyarrow")


class ArtifactVerificationError(ValueError):
    """A required local file or manifest invariant could not be verified."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ArtifactVerificationError("Manifest paths must be repository-relative POSIX paths")
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or parts.as_posix() != relative or relative == ".":
        raise ArtifactVerificationError(f"Unsafe manifest path: {relative}")
    base = root.resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ArtifactVerificationError(f"Manifest path escapes the repository: {relative}")
    return path


def file_record(root: Path, relative: str, role: str) -> dict[str, Any]:
    path = safe_path(root, relative)
    if not path.is_file():
        raise ArtifactVerificationError(f"Missing required {role}: {relative}")
    return {"path": relative, "role": role, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def check_training_fingerprints(root: Path, recorded_files: dict[str, dict]) -> dict:
    """Check only the five inputs actually fingerprinted by original training."""
    payload = json.loads(safe_path(root, TRAINING_METADATA).read_text())
    files = payload.get("files")
    if not isinstance(files, dict) or not files:
        raise ArtifactVerificationError("Original training metadata has no file fingerprints")
    expected_paths = set(DATA_PATHS) - {"datasets/training/node_embeddings.parquet", "datasets/training/dataset_splits.json"}
    paths = [record.get("path") for record in files.values()]
    if len(paths) != len(set(paths)) or set(paths) != expected_paths:
        raise ArtifactVerificationError("Original training fingerprints must cover all five recorded graph inputs exactly once")
    matched = []
    for record in files.values():
        relative = record["path"]
        current = recorded_files.get(relative)
        if current is None or current["sha256"] != record["sha256"] or current["bytes"] != record["bytes"]:
            raise ArtifactVerificationError(f"Original training fingerprint mismatch: {relative}")
        matched.append(relative)
    return {
        "status": "matched_recorded_training_fingerprints",
        "matched_paths": sorted(matched),
        "observed_only_paths": sorted(set(DATA_PATHS) - set(matched)),
        "limitation": "Original training metadata did not fingerprint embeddings/splits or save fitted preprocessing. Companion hashes bind the observed smoke-tested bundle, not historical proof for those inputs.",
    }


def smoke_cases(root: Path) -> list[dict]:
    cases = {}
    with safe_path(root, EVALUATION).open(newline="") as stream:
        for row in csv.DictReader(stream):
            score = float(row["score"])
            if math.isfinite(score) and 0.01 < score < 0.99:
                cases.setdefault(row["source"], {
                    "source_id": row["source_company_id"], "target_id": row["target_company_id"],
                    "expected_score": score, "source_dataset": row["source"], "absolute_tolerance": 2e-6,
                })
    if set(cases) != {"sampoq", "ic_splc", "anonnet"}:
        raise ArtifactVerificationError("Saved evaluation must provide an unsaturated smoke pair for each source")
    return [cases[source] for source in sorted(cases)]


def checkpoint_contract(checkpoint: dict) -> dict:
    features = checkpoint.get("feature_names")
    config = checkpoint.get("model_config")
    if (
        not isinstance(features, list) or not features
        or not all(isinstance(name, str) and name.strip() for name in features)
        or len(set(features)) != len(features)
    ):
        raise ArtifactVerificationError("Checkpoint feature names must be non-empty unique strings")
    if not isinstance(config, dict):
        raise ArtifactVerificationError("Checkpoint model_config must be an object")
    for name in ("in_channels", "hidden_channels", "out_channels"):
        value = config.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ArtifactVerificationError(f"Checkpoint {name} must be a positive integer")
    if config["in_channels"] != len(features):
        raise ArtifactVerificationError("Checkpoint feature count must match in_channels")
    dropout = config.get("dropout")
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ArtifactVerificationError("Checkpoint dropout must be finite in [0, 1)")
    protocol = checkpoint.get("protocol") or "original_random_split"
    if protocol not in {"original_random_split", "original", "A"}:
        raise ArtifactVerificationError("Default handoff requires the original/A checkpoint protocol")
    model_name = checkpoint.get("model_name") or checkpoint.get("model_type")
    if not isinstance(model_name, str) or model_name.lower() not in {"sage", "graphsage", "atmographsage"}:
        raise ArtifactVerificationError("Default handoff requires the standard GraphSAGE model family")
    if checkpoint.get("model_class") not in {None, "AtmoGraphSAGE"}:
        raise ArtifactVerificationError("Checkpoint class does not match standard GraphSAGE")
    if not isinstance(checkpoint.get("model_state_dict"), dict) or not checkpoint["model_state_dict"]:
        raise ArtifactVerificationError("Checkpoint model weights must be a non-empty state dictionary")
    return {"name": checkpoint.get("model_name"), "class": checkpoint.get("model_class"),
            "config": checkpoint["model_config"], "feature_names": checkpoint["feature_names"],
            "seed": checkpoint.get("seed"), "protocol": protocol,
            "dataset_version": checkpoint.get("dataset_version")}


def build_manifest(root: Path = ROOT) -> dict:
    from ml.inference.predict import load_link_checkpoint

    files = [file_record(root, CHECKPOINT, "checkpoint")]
    files += [file_record(root, path, "graph_context") for path in DATA_PATHS]
    files += [file_record(root, path, "runtime_code") for path in CODE_PATHS]
    files += [file_record(root, path, "reference") for path in REFERENCE_PATHS]
    fingerprints = check_training_fingerprints(root, {row["path"]: row for row in files})
    checkpoint = load_link_checkpoint(safe_path(root, CHECKPOINT))
    return {
        "schema_version": 1, "task": "link_prediction", "checkpoint": CHECKPOINT,
        "serving_role": "compatibility_reference_not_benchmark_winner",
        "model": checkpoint_contract(checkpoint),
        "files": files, "training_identity": fingerprints,
        "environment": {"python": platform.python_version(), "platform": platform.system(),
                        "machine": platform.machine(), "torch_device": "cpu",
                        "packages": {name: metadata.version(name) for name in PACKAGES}},
        "smoke_cases": smoke_cases(root),
        "distribution": {
            "automatic_redistribution_allowed": False,
            "reason": "Combined graph includes AnonNet with unverified redistribution rights. Do not upload this bundle or assume checkpoint rights from local availability.",
            "license_reference": "datasets/metadata/source_licenses.md",
            "acquisition_reference": "ml/artifacts/README.md",
            "not_in_git": [CHECKPOINT, "datasets/training/node_embeddings.parquet"],
        },
        "warnings": ["Hashes detect changes relative to a trusted manifest; they do not authenticate its author.",
                     "Scores are experimental, uncalibrated, and symmetric; no risk or delay model is provided.",
                     "Existing checkpoint has not been retrained or selected as the best ranking model."],
    }


def verify_manifest(manifest_path: Path = DEFAULT_MANIFEST, root: Path = ROOT) -> dict:
    try:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema_version") != 1 or manifest.get("task") != "link_prediction":
            raise ArtifactVerificationError("Unsupported manifest schema/task")
        records = manifest.get("files")
        if not isinstance(records, list) or not records:
            raise ArtifactVerificationError("Manifest must contain required file records")
        seen = set()
        for record in records:
            relative = record["path"]
            path = safe_path(root, relative)
            if relative in seen:
                raise ArtifactVerificationError(f"Duplicate manifest path: {relative}")
            seen.add(relative)
            digest = record["sha256"]
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ArtifactVerificationError(f"Invalid SHA-256 for {relative}")
            if not path.is_file():
                raise ArtifactVerificationError(f"Missing required artifact: {relative}")
            if path.stat().st_size != record["bytes"] or sha256_file(path) != digest:
                raise ArtifactVerificationError(f"Artifact integrity mismatch: {relative}")
        required = {CHECKPOINT, *DATA_PATHS, *CODE_PATHS, *REFERENCE_PATHS}
        if not required <= seen or manifest.get("checkpoint") != CHECKPOINT:
            raise ArtifactVerificationError("Manifest omits required default inference files or changes the checkpoint")
        fingerprints = check_training_fingerprints(root, {record["path"]: record for record in records})
        if manifest.get("smoke_cases") != smoke_cases(root):
            raise ArtifactVerificationError("Smoke cases do not match the fingerprinted saved evaluation")
        from ml.inference.predict import load_link_checkpoint
        actual = checkpoint_contract(load_link_checkpoint(safe_path(root, CHECKPOINT)))
        if json.dumps(manifest.get("model"), sort_keys=True) != json.dumps(actual, sort_keys=True):
            raise ArtifactVerificationError("Manifest model metadata does not match the fingerprinted checkpoint")
        return {"status": "pass", "verified_file_count": len(seen), "training_identity": fingerprints,
                "manifest": manifest}
    except ArtifactVerificationError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ArtifactVerificationError(f"Invalid or unreadable artifact manifest: {exc}") from exc


def run_smoke(verification: dict, root: Path = ROOT) -> dict:
    from ml.inference.link_predictor import LinkPredictionPredictor, UnknownNodeError

    manifest = verification["manifest"]
    predictor = LinkPredictionPredictor(safe_path(root, manifest["checkpoint"]))
    cases = manifest.get("smoke_cases")
    if not isinstance(cases, list) or len(cases) != 3:
        raise ArtifactVerificationError("Manifest must contain three saved evaluation smoke cases")
    if cases != smoke_cases(root):
        raise ArtifactVerificationError("Smoke cases do not match the fingerprinted saved evaluation")
    results = []
    for case in cases:
        result = predictor.score_pair(case["source_id"], case["target_id"])
        expected, tolerance = case["expected_score"], case["absolute_tolerance"]
        if (
            isinstance(expected, bool) or not isinstance(expected, (int, float))
            or not math.isfinite(expected) or not 0 <= expected <= 1
            or isinstance(tolerance, bool) or tolerance != 2e-6
        ):
            raise ArtifactVerificationError("Invalid smoke expectation/tolerance")
        if not math.isclose(result["link_score"], expected, rel_tol=0, abs_tol=tolerance):
            raise ArtifactVerificationError(f"Saved score regression failed for source {case['source_dataset']}")
        results.append({"source_dataset": case["source_dataset"], "source_id": result["source_id"],
                        "target_id": result["target_id"], "expected_score": expected, "actual_score": result["link_score"]})
    for source_id, target_id in [("unknown:missing", cases[0]["target_id"]), (cases[0]["source_id"], "unknown:missing")]:
        try:
            predictor.score_pair(source_id, target_id)
        except UnknownNodeError:
            continue
        raise ArtifactVerificationError("Unknown entity unexpectedly received a score")
    return {"status": "pass", "real_checkpoint_inference": True, "cases": results,
            "unknown_source_and_target_rejected": True, "training_performed": False}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "verify", "smoke"])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)
    try:
        if args.action == "build":
            result = build_manifest()
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(json.dumps({"status": "pass", "action": "build", "files": len(result["files"]),
                              "note": "Observed bundle inventoried. Run smoke before accepting a new manifest."}))
        else:
            verified = verify_manifest(args.manifest)
            result = run_smoke(verified) if args.action == "smoke" else {key: value for key, value in verified.items() if key != "manifest"}
            print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ArtifactVerificationError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(json.dumps({"status": "fail", "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
