"""Consolidate saved link-prediction evidence without training or test selection.

Run from the repository root with ``python -m ml.reports.model_selection``.
Only the three sibling model_selection report files are written. Checkpoint
weights are never deserialized, altered, or selected using test performance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("graphsage_phase2", "week3_goal_b", "week3_anonnet_recovery")
PAIR_COLUMNS = ("source_company_id", "target_company_id", "source")
REQUIRED_COLUMNS = (*PAIR_COLUMNS, "label", "score")


class EvidenceError(ValueError):
    """Saved evidence is malformed or inconsistent; do not generate a report."""


def validate_predictions(frame: pd.DataFrame, *, probability_score: bool = False) -> pd.DataFrame:
    """Return a checked copy; reject missing IDs, duplicates and invalid values."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise EvidenceError(f"Missing prediction columns: {missing}")
    if frame.empty:
        raise EvidenceError("Prediction table must not be empty")
    result = frame.copy()
    for column in PAIR_COLUMNS:
        if result[column].isna().any() or not result[column].map(
            lambda value: isinstance(value, str) and bool(value.strip())
        ).all():
            raise EvidenceError(f"{column} must contain non-empty strings")
    if (result.source_company_id == result.target_company_id).any():
        raise EvidenceError("Self pairs are not valid link-prediction evidence")
    if result.duplicated(list(PAIR_COLUMNS)).any():
        raise EvidenceError("Duplicate pair identities in a prediction table")
    for column in ("label", "score"):
        if result[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise EvidenceError(f"{column} must be numeric, not boolean")
        try:
            result[column] = pd.to_numeric(result[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise EvidenceError(f"{column} must be numeric") from exc
        if not np.isfinite(result[column].to_numpy(dtype=float)).all():
            raise EvidenceError(f"{column} contains non-finite values")
    if set(result.label.unique()) != {0, 1}:
        raise EvidenceError("Labels must be binary with both classes present")
    result["label"] = result.label.astype(np.int64)
    if probability_score and not result.score.between(0, 1).all():
        raise EvidenceError("GNN sigmoid scores must be within [0, 1]")
    for column in ("source_index", "target_index"):
        if column in result:
            values = pd.to_numeric(result[column], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
                raise EvidenceError(f"{column} must contain finite non-negative integers")
    return result


def canonical_pair_hash(frame: pd.DataFrame, *, include_labels: bool = False) -> str:
    """Hash sorted research IDs/source, independently of CSV row order/scores."""
    columns = [*PAIR_COLUMNS, *(["label"] if include_labels else [])]
    rows = frame[columns].sort_values(list(PAIR_COLUMNS)).values.tolist()
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def ranking_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute AP/AUC from checked rows; no threshold or test tuning is used."""
    return {
        "average_precision": float(average_precision_score(frame.label, frame.score)),
        "roc_auc": float(roc_auc_score(frame.label, frame.score)),
        "count": int(len(frame)),
        "positive_count": int(frame.label.sum()),
        "negative_count": int(len(frame) - frame.label.sum()),
    }


def validate_split_pair(validation: pd.DataFrame, test: pd.DataFrame) -> dict[str, int]:
    """Reject positive/cross-label leakage and disclose shared sampled negatives."""
    overlap = validation.merge(test, on=list(PAIR_COLUMNS), how="inner", suffixes=("_validation", "_test"))
    if (overlap.label_validation != overlap.label_test).any():
        raise EvidenceError("Validation/test overlap has inconsistent labels")
    if (overlap.label_validation == 1).any():
        raise EvidenceError("Positive pair overlap between validation and test is leakage")
    return {"shared_negative_pairs": int(len(overlap)), "shared_positive_pairs": 0}


def cohort_key(record: dict[str, Any]) -> tuple:
    """Only identical protocol/source/validation/test pair populations compare."""
    return (
        record["protocol"], record["source"], record["validation_pair_hash"],
        record["test_pair_hash"], record["validation_label_hash"], record["test_label_hash"],
    )


def select_winners(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select baseline/GNN independently by validation AP only.

    Exact AP ties use lexicographic candidate IDs. Test metrics and checkpoint
    availability never influence ranking. Missing validation pairs are retained
    in the report but cannot enter pair-verified model selection.
    """
    groups: dict[tuple, list[dict[str, Any]]] = {}
    label_registry: dict[tuple, str] = {}
    for record in records:
        if not record["selection_eligible"]:
            continue
        for split in ("validation", "test"):
            identity = (record["protocol"], record["source"], split, record[f"{split}_pair_hash"])
            labels = record[f"{split}_label_hash"]
            if identity in label_registry and label_registry[identity] != labels:
                raise EvidenceError("Same pair identities have inconsistent labels within a protocol/source")
            label_registry[identity] = labels
        if not math.isfinite(record["validation"]["average_precision"]):
            raise EvidenceError("Validation AP must be finite")
        groups.setdefault(cohort_key(record), []).append(record)
    results = []
    for key, candidates in sorted(groups.items()):
        protocol, source, validation_hash, test_hash, *_ = key
        winners = {}
        for kind in ("baseline", "gnn"):
            options = [candidate for candidate in candidates if candidate["kind"] == kind]
            if options:
                winner = min(options, key=lambda candidate: (-candidate["validation"]["average_precision"], candidate["candidate_id"]))
                winners[kind] = {
                    "candidate_id": winner["candidate_id"],
                    "name": winner["name"], "family": winner["family"],
                    "validation": winner["validation"], "test": winner["test"],
                    "checkpoint_path": winner.get("checkpoint_path"),
                    "current_adapter_compatible": winner.get("current_adapter_compatible", False),
                }
        results.append({
            "protocol": protocol, "source": source,
            "validation_pair_hash": validation_hash, "test_pair_hash": test_hash,
            "candidate_count": len(candidates), "winners": winners,
        })
    return results


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(), parse_constant=lambda token: (_ for _ in ()).throw(EvidenceError(f"Non-finite JSON constant: {token}")))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"Cannot read evidence JSON: {path.name}") from exc


def relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise EvidenceError("Evidence paths must remain within the repository") from exc


def read_predictions(path: Path, *, probability_score: bool) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, dtype={column: str for column in PAIR_COLUMNS})
        return validate_predictions(frame, probability_score=probability_score)
    except (OSError, pd.errors.ParserError, ValueError) as exc:
        raise EvidenceError(f"Invalid prediction evidence in {path.name}: {exc}") from exc


def metric_slice(metrics: dict | None, split: str, source: str) -> dict | None:
    if metrics is None:
        return None
    section = metrics.get(split, {})
    if source != "pooled":
        section = section.get("per_source", {}).get(source, {})
    if not section:
        return None
    return {name: section[name] for name in ("average_precision", "roc_auc", "f1", "precision", "recall", "threshold") if name in section}


def make_record(
    *, family: str, protocol: str, name: str, source: str,
    validation: pd.DataFrame | None, test: pd.DataFrame,
    validation_path: str | None, test_path: str,
    metadata: dict | None = None, metadata_path: str | None = None,
    checkpoint_path: str | None = None, checkpoint_exists: bool = False,
) -> dict[str, Any]:
    kind = "gnn" if name.startswith("c") or "graphsage" in name else "baseline"
    compatible = kind == "gnn" and protocol in {"A", "original_random_split"} and name in {
        "original_graphsage", "original_graphsage_reference", "c1_current_136", "c2_flags8", "c4_current_cat",
    }
    overlap = validate_split_pair(validation, test) if validation is not None else None
    return {
        "candidate_id": f"{family}/{protocol}/{name}/{source}",
        "family": family, "protocol": protocol, "source": source,
        "name": name, "kind": kind,
        "validation": ranking_metrics(validation) if validation is not None else metric_slice(metadata, "validation", source),
        "test": ranking_metrics(test),
        "reported_validation": metric_slice(metadata, "validation", source),
        "reported_test": metric_slice(metadata, "test", source),
        "validation_pair_hash": canonical_pair_hash(validation) if validation is not None else None,
        "validation_label_hash": canonical_pair_hash(validation, include_labels=True) if validation is not None else None,
        "test_pair_hash": canonical_pair_hash(test),
        "test_label_hash": canonical_pair_hash(test, include_labels=True),
        "validation_path": validation_path, "test_path": test_path,
        "metadata_path": metadata_path,
        "selection_eligible": validation is not None,
        "evidence_status": "recomputed_validation_and_test" if validation is not None else "test_recomputed_validation_pairs_unavailable",
        "checkpoint_path": checkpoint_path, "checkpoint_exists": checkpoint_exists,
        "current_adapter_compatible": compatible and checkpoint_exists,
        "compatibility_basis": "Static current protocol/feature support; not a checkpoint-loading smoke test",
        "seed": metadata.get("seed", (metadata.get("training") or {}).get("seed")) if metadata else None,
        "validation_test_overlap": overlap,
        "provenance_gaps": (["Metric/protocol summary JSON absent; scores recomputed from preserved CSVs, checkpoint metadata not deserialized"] if metadata is None else [])
        + (["Validation prediction pairs absent; reported validation metrics are not used for automatic selection"] if validation is None else [])
        + ([f"{overlap['shared_negative_pairs']} sampled negative pair(s) shared between validation and test; preserved as an evaluation caveat"] if overlap and overlap["shared_negative_pairs"] else []),
    }


def prediction_records(root: Path) -> tuple[list[dict], list[dict]]:
    records, inventory = [], []
    for family in FAMILIES:
        base = root / "ml/experiments" / family
        prediction_dir = base / "predictions"
        if not prediction_dir.is_dir():
            raise EvidenceError(f"Expected experiment predictions are missing: {family}")
        if not any(path.is_dir() for path in prediction_dir.iterdir()):
            raise EvidenceError(f"No protocol evidence directories in {family}")
        family_count = 0
        for protocol_dir in sorted(prediction_dir.iterdir()):
            if not protocol_dir.is_dir():
                continue
            validation_names = {path.name[:-8] for path in protocol_dir.glob("*_val.csv")}
            test_names = {path.name[:-9] for path in protocol_dir.glob("*_test.csv")}
            if validation_names != test_names:
                raise EvidenceError(f"Unpaired validation/test CSVs in {family}/{protocol_dir.name}")
            if not validation_names:
                raise EvidenceError(f"No prediction evidence in {family}/{protocol_dir.name}")
            for name in sorted(validation_names):
                gnn = name.startswith("c") or "graphsage" in name
                val_path, test_path = protocol_dir / f"{name}_val.csv", protocol_dir / f"{name}_test.csv"
                val = read_predictions(val_path, probability_score=gnn)
                test = read_predictions(test_path, probability_score=gnn)
                if set(val.source.unique()) != set(test.source.unique()):
                    raise EvidenceError("Validation and test source sets disagree")
                metadata_path = base / "metrics" / protocol_dir.name / f"{name}.json"
                metadata = read_json(metadata_path) if metadata_path.is_file() else None
                if metadata is not None and not isinstance(metadata, dict):
                    raise EvidenceError("Metric JSON must be an object")
                checkpoint = base / "checkpoints" / protocol_dir.name / f"{name}.pt"
                if name == "original_graphsage_reference":
                    checkpoint = root / "ml/experiments/graphsage_link_prediction/checkpoint.pt"
                for source in ["pooled", *sorted(val.source.unique())]:
                    val_part = val if source == "pooled" else val[val.source == source]
                    test_part = test if source == "pooled" else test[test.source == source]
                    # Subgroups must retain both classes; do not silently omit them.
                    validate_predictions(val_part, probability_score=gnn)
                    validate_predictions(test_part, probability_score=gnn)
                    records.append(make_record(
                        family=family, protocol=protocol_dir.name, name=name, source=source,
                        validation=val_part, test=test_part,
                        validation_path=relative(val_path, root), test_path=relative(test_path, root),
                        metadata=metadata, metadata_path=relative(metadata_path, root) if metadata else None,
                        checkpoint_path=relative(checkpoint, root) if gnn else None,
                        checkpoint_exists=checkpoint.is_file() if gnn else False,
                    ))
                    family_count += 1
        inventory.append({"family": family, "records": family_count,
                          "summary_present": (base / "summary.json").is_file(),
                          "metrics_directory_present": (base / "metrics").is_dir()})
    return records, inventory


def original_records(root: Path) -> list[dict]:
    base = root / "ml/experiments/graphsage_link_prediction"
    metrics_path = base / "metrics.json"
    original = read_json(metrics_path)
    baseline_path = base / "baseline_metrics.json"
    baseline = read_json(baseline_path)
    baseline_table_path = base / "baseline_test_predictions.csv"
    baseline_table = pd.read_csv(baseline_table_path, dtype={column: str for column in PAIR_COLUMNS})
    if "baseline" not in baseline_table or baseline_table.baseline.isna().any():
        raise EvidenceError("Original baseline table requires named baseline values")
    groups = [("original_graphsage", read_predictions(base / "test_predictions.csv", probability_score=True), original, metrics_path, base / "test_predictions.csv")]
    reported_only = []
    for entry in [baseline["baseline"], *baseline["alternatives"]]:
        subset = baseline_table[baseline_table.baseline == entry["name"]]
        if subset.empty:
            # Only PA prediction rows were preserved; report missing CN evidence
            # explicitly without inventing a table or comparing reported scores.
            for source in ["pooled", *sorted(entry["test"].get("per_source", {}))]:
                reported_only.append({
                    "candidate_id": f"graphsage_link_prediction/original_random_split/{entry['name']}/{source}",
                    "family": "graphsage_link_prediction", "protocol": "original_random_split",
                    "source": source, "name": entry["name"], "kind": "baseline",
                    "validation": metric_slice(entry, "validation", source),
                    "test": metric_slice(entry, "test", source),
                    "reported_validation": metric_slice(entry, "validation", source),
                    "reported_test": metric_slice(entry, "test", source),
                    "validation_pair_hash": None, "validation_label_hash": None,
                    "test_pair_hash": None, "test_label_hash": None,
                    "validation_path": None, "test_path": None,
                    "metadata_path": relative(baseline_path, root),
                    "selection_eligible": False,
                    "evidence_status": "reported_only_prediction_pairs_unavailable",
                    "checkpoint_path": None, "checkpoint_exists": False,
                    "current_adapter_compatible": False,
                    "compatibility_basis": "No serving checkpoint: structural baseline",
                    "seed": baseline.get("seed"), "validation_test_overlap": None,
                    "provenance_gaps": ["Original alternative prediction rows are absent; metrics are reported only, excluded from automatic selection"],
                })
            continue
        subset = validate_predictions(subset)
        groups.append((entry["name"], subset, entry, baseline_path, baseline_table_path))
    observed_names = set(baseline_table.baseline.unique())
    if observed_names != {group[0] for group in groups[1:]}:
        raise EvidenceError("Original baseline table and metadata names disagree")
    records = []
    for name, test, metadata, meta_path, table_path in groups:
        for source in ["pooled", *sorted(test.source.unique())]:
            part = test if source == "pooled" else test[test.source == source]
            validate_predictions(part, probability_score=name == "original_graphsage")
            checkpoint = base / "checkpoint.pt"
            records.append(make_record(
                family="graphsage_link_prediction", protocol="original_random_split", name=name, source=source,
                validation=None, test=part, validation_path=None, test_path=relative(table_path, root),
                metadata=metadata, metadata_path=relative(meta_path, root),
                checkpoint_path=relative(checkpoint, root) if name == "original_graphsage" else None,
                checkpoint_exists=checkpoint.is_file() if name == "original_graphsage" else False,
            ))
    return records + reported_only


def auxiliary_tasks(root: Path) -> list[dict]:
    """Keep shipment classification feasibility metrics separate from graph links."""
    baseline_path = root / "ml/artifacts/baseline_metrics.json"
    data = read_json(baseline_path)
    if not isinstance(data, list):
        raise EvidenceError("Baseline metrics must be a list of task records")
    tasks = [{
        "task": entry["task"], "dataset": "Smart Logistics" if entry["task"] == "delay_classification_binary" else "SynDelay",
        "variant": "week1_reference", "model": entry["model"], "rows": entry["rows"],
        "feature_count": entry["feature_count"], "validation": None,
        "reported_test": {key: value for key, value in entry.items() if key.startswith("test_")},
        "selection_status": "not_selected_validation_predictions_unavailable",
        "evidence_path": relative(baseline_path, root), "caveat": entry["caveat"],
        "serving_status": "not_connected_to_company_graph_API",
    } for entry in data]
    path = root / "ml/artifacts/syndelay_baseline_metrics.json"
    syndelay = read_json(path)
    variants = syndelay["variants"]
    if not variants:
        raise EvidenceError("SynDelay variants are missing")
    for variant in variants:
        value = variant["validation"]["macro_f1"]
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise EvidenceError("SynDelay validation macro F1 must be finite")
    winner = min(variants, key=lambda row: (-row["validation"]["macro_f1"], row["name"]))["name"]
    for variant in variants:
        tasks.append({
            "task": syndelay["task"], "dataset": "SynDelay", "variant": variant["name"],
            "model": variant["model"], "rows": syndelay["feature_table"]["rows"],
            "feature_count": variant["numeric_feature_count"] + variant["categorical_feature_count"],
            "validation": {key: variant["validation"][key] for key in ("accuracy", "macro_f1", "roc_auc_ovr_macro")},
            "reported_test": {key: variant["test"][key] for key in ("accuracy", "macro_f1", "roc_auc_ovr_macro")},
            "selection_status": "validation_macro_f1_winner" if variant["name"] == winner else "not_selected",
            "evidence_path": relative(path, root), "caveat": syndelay["caveat"],
            "serving_status": "not_connected_to_company_graph_API; no saved fitted classifier inspected",
        })
    return tasks


def build_report(root: Path = ROOT) -> dict[str, Any]:
    records, inventory = prediction_records(root)
    records.extend(original_records(root))
    records.sort(key=lambda row: row["candidate_id"])
    return {
        "schema_version": 1,
        "task": "link_prediction",
        "selection_policy": {
            "primary_metric": "validation.average_precision", "tie_break": "candidate_id ascending",
            "test_metrics_used_for_selection": False,
            "cohort_identity": "protocol + source + sorted validation/test research-ID pair hashes and labels",
            "original_missing_validation_pairs": "report metrics but exclude from pair-verified automatic selection",
        },
        "inventory": inventory, "records": records, "cohorts": select_winners(records),
        "auxiliary_tasks": auxiliary_tasks(root),
        "deployment": {
            "changed": False,
            "default_checkpoint": "ml/experiments/graphsage_link_prediction/checkpoint.pt",
            "recommendation": "Keep current default as an explicitly experimental compatibility reference. For pooled reverse-controlled Protocol B, directed preferential attachment is the validation-selected baseline and outperforms every saved GNN candidate on AP. No globally universal champion exists.",
            "checkpoint_limitations": "Current adapter rejects B/C/D/E graph protocols and lacks train-structural/product feature reconstruction. Protocol A c1/c2/c4 are statically compatible; do not silently deploy a validation winner with a different context. This report does not execute checkpoint inference.",
        },
        "caveats": [
            "Each source/protocol/pair realization is a separate cohort; do not rank AP across cohorts.",
            "Original validation scores are reported only: original validation pair files are absent.",
            "Original common-neighbors prediction rows are absent; its reported metrics are not used for automatic selection.",
            "Week3 metric/summary JSON is absent locally; CSV metrics are recomputed, but complete provenance is missing.",
            "Phase2 A/C and Week3 E contain one shared sampled negative between validation/test; this is disclosed, not silently resampled. Positive overlap is rejected.",
            "A single seed and balanced sampled non-edges do not establish significance or production precision.",
            "Source-specific winner selection is retrospective exploratory analysis, not a separately held-out router evaluation.",
            "Protocol A has reverse-edge leakage; B/C are cleaner random-split evidence. D is IC-SPLC temporal only; E is AnonNet only.",
            "The original default has SAMPOQ AP near random; the named-company dashboard must not imply demonstrated predictive quality.",
            "No risk, severity, delivery-delay-days, causal ripple, calibrated real-world probability, or license clearance is inferred.",
            "Checkpoint presence is recorded, but no checkpoint is deserialized by this generator; binary provenance requires independent verification.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Saved model selection evidence", "",
        "Generated from preserved prediction CSVs; no training, inference deployment, or test-driven model selection.", "",
        "## Selection rule", "",
        "Compare only candidates with identical protocol, source, and canonical validation/test pair identities and labels. Select the highest validation AP separately for baselines and GNNs; exact ties use candidate ID. Test AP is descriptive only. Original validation pairs are unavailable, so original reported validation metrics are not entered into automatic selection.", "",
        "## Validation-selected candidates by cohort", "",
        "| Protocol | Source | Validation pair hash | Kind | Candidate | Validation AP | Test AP | Current adapter compatible |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for cohort in report["cohorts"]:
        for kind, winner in cohort["winners"].items():
            lines.append(f"| {cohort['protocol']} | {cohort['source']} | `{cohort['validation_pair_hash'][:12]}` | {kind} | `{winner['family']}/{winner['name']}` | {winner['validation']['average_precision']:.6f} | {winner['test']['average_precision']:.6f} | {'yes (static)' if winner['current_adapter_compatible'] else 'no'} |")
    lines.extend(["", "## Deployment recommendation", "", report["deployment"]["recommendation"], "", report["deployment"]["checkpoint_limitations"], "", "SAMPOQ-only named-company inference remains experimental. The original saved source-specific held-out AP is approximately 0.512; feature collapse and symmetric decoding remain documented limitations. Later AnonNet product experiments do not resolve named SAMPOQ data gaps.", "", "## Original experiment reference", "", "| Candidate | Source | Reported validation AP | Test AP | Test evidence |", "|---|---|---:|---:|---|"])
    for record in report["records"]:
        if record["family"] == "graphsage_link_prediction":
            val = record["validation"]
            value = f"{val['average_precision']:.6f}" if val else "unavailable"
            evidence = "reported only" if record["test_path"] is None else "recomputed CSV"
            lines.append(f"| {record['name']} | {record['source']} | {value} | {record['test']['average_precision']:.6f} | {evidence} |")
    lines.extend(["", "## Separate shipment-classification feasibility tasks", "", "These are not company-risk, graph-link, or delay-days forecasts. Their values are reported from saved task artifacts; prediction tables are not present for independent recomputation here.", "", "| Dataset | Variant | Selection status | Test macro F1 | Test ROC-AUC |", "|---|---|---|---:|---:|"])
    for task in report["auxiliary_tasks"]:
        metrics = task["reported_test"]
        f1 = metrics.get("macro_f1", metrics.get("test_macro_f1"))
        auc = metrics.get("roc_auc_ovr_macro", metrics.get("test_roc_auc", metrics.get("test_roc_auc_ovr_macro")))
        lines.append(f"| {task['dataset']} | {task['variant']} | {task['selection_status']} | {f1:.6f} | {auc:.6f} |")
    lines.extend(["", "SynDelay classes 0/1/2 have undocumented semantics and its split is random, not temporal. Smart Logistics has uncertain provenance. Neither task is a validated company-risk or delivery-delay-days model.", "", "## Provenance and limits", ""])
    lines.extend(f"- {caveat}" for caveat in report["caveats"])
    lines.extend(["", "## Reproduce", "", "```bash", ".venv/bin/python -m ml.reports.model_selection", "```", "", "The JSON contains every candidate, exact relative artifact paths, pair/label hashes, original references, auxiliary tasks, and compatibility caveats. The CSV flattens all candidate metrics for inspection. Missing or malformed saved data raises an error rather than being silently dropped. No timestamp is embedded, so identical evidence produces deterministic report content.", ""])
    return "\n".join(lines)


def write_report(report: dict[str, Any], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model_selection.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    columns = ["candidate_id", "family", "protocol", "source", "name", "kind", "selection_eligible", "validation_ap", "validation_auc", "test_ap", "test_auc", "validation_pair_hash", "test_pair_hash", "validation_label_hash", "test_label_hash", "validation_path", "test_path", "metadata_path", "checkpoint_path", "checkpoint_exists", "current_adapter_compatible", "evidence_status"]
    with (directory / "model_selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for record in report["records"]:
            row = {column: record.get(column) for column in columns}
            for split in ("validation", "test"):
                metrics = record.get(split) or {}
                row[f"{split}_ap"] = metrics.get("average_precision")
                row[f"{split}_auc"] = metrics.get("roc_auc")
            writer.writerow(row)
    (directory / "model_selection.md").write_text(render_markdown(report))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = build_report()
    write_report(report, ROOT / "ml/reports")
    print(json.dumps({"records": len(report["records"]), "cohorts": len(report["cohorts"]), "deployment_changed": False, "outputs": [f"ml/reports/model_selection.{suffix}" for suffix in ("json", "csv", "md")]}, sort_keys=True))


if __name__ == "__main__":
    main()
