"""Audit existing prediction evidence without fitting models or producing estimates.

A populated label or a saved metric does not establish verified outcome truth.
This read-only report intentionally cannot certify a future model for deployment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
MAX_CSV_BYTES = 64 * 1024 * 1024
MAX_ROWS = 2_000_000


class ReadinessError(ValueError):
    pass


def _rows(path: Path, required: set[str]):
    if path.stat().st_size > MAX_CSV_BYTES:
        raise ReadinessError(f"Evidence CSV exceeds the supported bound: {path.name}")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not required.issubset(names):
            raise ReadinessError(f"Evidence CSV is missing unique required columns: {path.name}")
        for number, row in enumerate(reader, start=1):
            if number > MAX_ROWS or None in row or any(value is None for value in row.values()):
                raise ReadinessError(f"Evidence CSV exceeds its row/schema bound: {path.name}")
            yield row


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(root: Path = ROOT) -> dict:
    root = Path(root)
    risk_path = root / "datasets/training/risk_labels.csv"
    delay_path = root / "datasets/training/delay_labels.csv"
    manifest_path = root / "ml/artifacts/inference_manifest.json"
    risk_statuses, risk_sources = Counter(), Counter()
    risk_rows = populated = 0
    for row in _rows(risk_path, {"node_id", "risk_label", "label_status", "label_source"}):
        risk_rows += 1
        populated += bool(row["risk_label"].strip())
        risk_statuses[row["label_status"] or "unspecified"] += 1
        risk_sources[row["label_source"] or "unspecified"] += 1
    delay_sources, delay_semantics, synthetic = Counter(), Counter(), Counter()
    delay_rows = 0
    for row in _rows(delay_path, {"shipment_id", "target_name", "target_value", "target_type", "is_synthetic", "label_semantics", "source_dataset"}):
        flag = row["is_synthetic"].strip().casefold()
        if flag in {"true", "1"}:
            category = "synthetic"
        elif flag in {"false", "0"}:
            category = "declared_non_synthetic_not_independently_verified"
        elif not flag:
            category = "unknown"
        else:
            raise ReadinessError("Shipment labels contain an unsupported synthetic-status value")
        delay_rows += 1
        synthetic[category] += 1
        delay_sources[row["source_dataset"] or "unspecified"] += 1
        delay_semantics[row["label_semantics"] or "unspecified"] += 1
    if manifest_path.stat().st_size > 2 * 1024 * 1024:
        raise ReadinessError("Inference manifest exceeds the supported bound")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ReadinessError("Inference manifest is not a valid JSON object") from exc
    if not isinstance(manifest, dict) or manifest.get("task") != "link_prediction":
        raise ReadinessError("Expected the existing link-prediction inference manifest")
    artifacts = root / "ml/artifacts"
    estimator_files = sorted(path.name for path in artifacts.iterdir()
                             if path.is_file() and path.suffix.lower() in {".joblib", ".pkl", ".pickle"})
    return {
        "audit_status": "complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "training_performed": False,
        "training_recommended_now": False,
        "company_risk": {
            "status": "blocked" if not populated else "needs_review",
            "rows": risk_rows,
            "populated_labels": populated,
            "label_status_counts": dict(sorted(risk_statuses.items())),
            "label_source_counts": dict(sorted(risk_sources.items())),
            "reason": "No populated company outcomes exist." if not populated else "Populated labels require independent provenance, target and temporal-validation review.",
            "required_evidence": [
                "Agreed company/facility interruption definition and forecast horizon",
                "Reviewed onset/resolution, source publication and availability timestamps",
                "Complete follow-up for negative outcomes; censored/unknown records kept separate",
                "Temporal and company/event holdouts, realistic prevalence and calibration evaluation",
            ],
        },
        "shipment_delay_days": {
            "status": "blocked",
            "classification_rows": delay_rows,
            "source_counts": dict(sorted(delay_sources.items())),
            "synthetic_status_counts": dict(sorted(synthetic.items())),
            "label_semantics_counts": dict(sorted(delay_semantics.items())),
            "verified_delay_day_outcomes_established": False,
            "reason": "Shipment classification tables do not establish authorized planned/actual arrival outcomes or a validated delay-days estimator.",
            "required_evidence": [
                "Authorized carrier/shipper provenance and pseudonymous shipment/leg identifiers",
                "Prediction timestamp and promised arrival as known at that timestamp",
                "Actual arrival, outcome availability, milestone, timezone and cancellation/censoring status",
                "Frozen delay target, temporal/order separation, MAE or quantile coverage evaluation",
            ],
        },
        "existing_inference": {
            "task": manifest["task"],
            "serving_role": manifest.get("serving_role", "unspecified"),
            "probability_calibrated": False,
            "risk_or_delay_estimator_files_in_artifact_directory": estimator_files,
            "estimator_validity": "A filename alone does not establish task suitability or validated performance.",
            "artifact_integrity": "Run python -m ml.inference.artifacts verify separately; this audit does not load weights.",
        },
        "source_fingerprints": {
            "datasets/training/risk_labels.csv": _fingerprint(risk_path),
            "datasets/training/delay_labels.csv": _fingerprint(delay_path),
            "ml/artifacts/inference_manifest.json": _fingerprint(manifest_path),
        },
        "warnings": [
            "Link scores, graph confidence, sentiment and news keyword counts are not company-risk probabilities.",
            "Unspecified synthetic status is unknown, not proof of real operational data.",
            "Saved classification metrics do not establish delay-days or company-risk forecasts.",
            "A separate risk/delay baseline may need training after verified outcomes exist; retraining GraphSAGE is not a substitute.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository containing the existing evidence files")
    args = parser.parse_args(argv)
    try:
        report = audit(args.root)
    except (OSError, csv.Error, UnicodeError, ReadinessError) as exc:
        print(f"Prediction readiness audit failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
