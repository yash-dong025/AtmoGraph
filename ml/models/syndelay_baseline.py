"""Week 2 SynDelay baseline with restored numeric and categorical features.

This reruns the Week 1 3-class delay baseline with a dedicated SynDelay feature
table instead of the two geographic columns exposed by the combined logistics
table. It keeps the Week 1 geography-only result as an explicit reference.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.preprocessing.syndelay_features import (
    CATEGORICAL_FEATURES,
    FEATURES_PATH,
    NUMERIC_FEATURES,
    feature_stats,
    load_feature_table,
)

LABELS_PATH = PROJECT_ROOT / "datasets" / "training" / "delay_labels.csv"
SPLITS_PATH = PROJECT_ROOT / "datasets" / "training" / "dataset_splits.json"
COMBINED_FEATURES_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "logistics" / "logistics_features.csv"
)
ARTIFACT_JSON = PROJECT_ROOT / "ml" / "artifacts" / "syndelay_baseline_metrics.json"
REPORT_MD = PROJECT_ROOT / "ml" / "reports" / "syndelay_feature_baseline_report.md"

TASK = "delay_classification_3class"
OLD_FEATURES = ["latitude", "longitude"]
MODEL_PARAMS = {
    "max_iter": 100,
    "learning_rate": 0.1,
    "max_leaf_nodes": 31,
    "random_state": 42,
    "early_stopping": False,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def load_labels(task: str = TASK, labels_path: Path = LABELS_PATH) -> pd.DataFrame:
    labels = pd.read_csv(labels_path)
    required = {"shipment_id", "task", "target_value"}
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(f"Delay labels are missing required columns: {missing}")
    task_labels = labels.loc[labels["task"] == task, ["shipment_id", "target_value"]].copy()
    if task_labels.empty:
        raise ValueError(f"No labels found for task {task}")
    if task_labels["shipment_id"].duplicated().any():
        raise ValueError(f"Duplicate shipment_id values for task {task}")
    task_labels["target_value"] = pd.to_numeric(
        task_labels["target_value"], errors="raise"
    ).astype(int)
    return task_labels


def split_masks(
    shipment_ids: pd.Series,
    task: str = TASK,
    splits_path: Path = SPLITS_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(splits_path, "r", encoding="utf-8") as fh:
        splits = json.load(fh)
    task_splits = splits.get("delay_splits", {}).get(task)
    if not task_splits:
        raise ValueError(f"Missing delay split for task {task}")

    masks = []
    for split_name in ("train", "val", "test"):
        split_ids = set(task_splits.get(split_name, []))
        masks.append(shipment_ids.isin(split_ids).to_numpy(dtype=bool))
    if not all(mask.any() for mask in masks):
        raise ValueError(f"One or more {task} splits are empty")
    if (masks[0] & masks[1]).any() or (masks[0] & masks[2]).any() or (masks[1] & masks[2]).any():
        raise ValueError(f"{task} splits overlap")
    return tuple(masks)  # type: ignore[return-value]


def _merge_features_and_labels(
    features: pd.DataFrame, labels: pd.DataFrame, task: str
) -> pd.DataFrame:
    merged = features.merge(labels, on="shipment_id", how="inner", validate="one_to_one")
    if len(merged) != len(labels) or len(merged) != len(features):
        raise ValueError(
            f"Feature/label mismatch for {task}: "
            f"{len(merged)} merged, {len(features)} features, {len(labels)} labels"
        )
    return merged


def load_new_data(
    features_path: Path = FEATURES_PATH,
    labels_path: Path = LABELS_PATH,
    splits_path: Path = SPLITS_PATH,
    task: str = TASK,
) -> tuple[pd.DataFrame, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    features = load_feature_table(features_path)
    labels = load_labels(task, labels_path)
    merged = _merge_features_and_labels(features, labels, task)
    return merged, split_masks(merged["shipment_id"], task, splits_path)


def load_old_data(
    labels_path: Path = LABELS_PATH,
    splits_path: Path = SPLITS_PATH,
    task: str = TASK,
) -> tuple[pd.DataFrame, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    combined = pd.read_csv(COMBINED_FEATURES_PATH)
    if "source_dataset" not in combined.columns:
        raise ValueError("Combined logistics features are missing source_dataset")
    features = combined.loc[
        combined["source_dataset"].eq("syndelay"), ["shipment_id", "latitude", "longitude"]
    ].copy()
    labels = load_labels(task, labels_path)
    merged = _merge_features_and_labels(features, labels, task)
    return merged, split_masks(merged["shipment_id"], task, splits_path)


def _make_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        transformers.append(("num", "passthrough", list(numeric_features)))
    if categorical_features:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                list(categorical_features),
            )
        )
    if not transformers:
        raise ValueError("At least one feature column is required")
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    max_iter: int = 100,
) -> Pipeline:
    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=MODEL_PARAMS["learning_rate"],
        max_leaf_nodes=MODEL_PARAMS["max_leaf_nodes"],
        random_state=MODEL_PARAMS["random_state"],
        early_stopping=MODEL_PARAMS["early_stopping"],
    )
    return Pipeline(
        steps=[
            ("preprocess", _make_preprocessor(numeric_features, categorical_features)),
            ("model", model),
        ]
    )


def _metric_block(
    y_true: pd.Series, predictions: np.ndarray, probabilities: np.ndarray, classes: np.ndarray
) -> dict[str, Any]:
    labels = [int(value) for value in classes]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predictions, labels=labels, average=None, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, predictions, labels=labels, average="macro", zero_division=0
    )

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=labels).tolist(),
        "confusion_matrix_labels": labels,
        "per_class": {
            str(label): {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
        "predicted_distribution": {
            str(int(label)): int(count)
            for label, count in pd.Series(predictions).value_counts().sort_index().items()
        },
        "classification_report": classification_report(
            y_true, predictions, labels=labels, output_dict=True, zero_division=0
        ),
    }
    try:
        metrics["roc_auc_ovr_macro"] = float(
            roc_auc_score(
                y_true, probabilities, labels=labels, multi_class="ovr", average="macro"
            )
        )
    except Exception as exc:
        metrics["roc_auc_ovr_macro_error"] = str(exc)
    try:
        metrics["log_loss"] = float(log_loss(y_true, probabilities, labels=labels))
    except Exception as exc:
        metrics["log_loss_error"] = str(exc)

    one_hot = np.zeros_like(probabilities)
    y_values = y_true.to_numpy(dtype=int)
    for index, label in enumerate(labels):
        one_hot[:, index] = (y_values == label).astype(float)
    metrics["brier_multiclass"] = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    return metrics


def evaluate_variant(
    name: str,
    frame: pd.DataFrame,
    masks: tuple[np.ndarray, np.ndarray, np.ndarray],
    numeric_features: list[str],
    categorical_features: list[str],
    max_iter: int = 100,
) -> dict[str, Any]:
    train_mask, val_mask, test_mask = masks
    columns = list(numeric_features) + list(categorical_features)
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Variant {name} is missing feature columns: {missing}")

    X = frame[columns]
    y = frame["target_value"].astype(int)
    model = make_pipeline(numeric_features, categorical_features, max_iter=max_iter)
    model.fit(X.loc[train_mask], y.loc[train_mask])

    preprocessor = model.named_steps["preprocess"]
    transformed = preprocessor.transform(X.loc[train_mask])
    classes = model.named_steps["model"].classes_
    validation_probabilities = model.predict_proba(X.loc[val_mask])
    test_probabilities = model.predict_proba(X.loc[test_mask])

    unknown_category_counts = {
        column: int(
            (~X.loc[test_mask, column].isin(set(X.loc[train_mask, column]))).sum()
        )
        for column in categorical_features
    }
    return {
        "name": name,
        "features": columns,
        "numeric_feature_count": len(numeric_features),
        "categorical_feature_count": len(categorical_features),
        "transformed_feature_count": int(transformed.shape[1]),
        "train_rows": int(train_mask.sum()),
        "validation_rows": int(val_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "model": (
            "HistGradientBoostingClassifier("
            f"max_iter={max_iter}, learning_rate={MODEL_PARAMS['learning_rate']}, "
            f"max_leaf_nodes={MODEL_PARAMS['max_leaf_nodes']}, "
            f"random_state={MODEL_PARAMS['random_state']}, early_stopping=False)"
        ),
        "categorical_cardinalities_train": {
            column: int(X.loc[train_mask, column].nunique(dropna=True))
            for column in categorical_features
        },
        "unknown_category_counts_test": unknown_category_counts,
        "validation": _metric_block(
            y.loc[val_mask],
            model.predict(X.loc[val_mask]),
            validation_probabilities,
            classes,
        ),
        "test": _metric_block(
            y.loc[test_mask],
            model.predict(X.loc[test_mask]),
            test_probabilities,
            classes,
        ),
    }


def _assert_same_split_ids(
    old_frame: pd.DataFrame,
    old_masks: tuple[np.ndarray, np.ndarray, np.ndarray],
    new_frame: pd.DataFrame,
    new_masks: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    for index, split_name in enumerate(("train", "val", "test")):
        old_ids = set(old_frame.loc[old_masks[index], "shipment_id"])
        new_ids = set(new_frame.loc[new_masks[index], "shipment_id"])
        if old_ids != new_ids:
            raise ValueError(f"Old and new {split_name} shipment IDs differ")


def _comparison(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    metrics = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "roc_auc_ovr_macro",
        "log_loss",
        "brier_multiclass",
    ]
    result: dict[str, Any] = {}
    for metric in metrics:
        old_value = old.get(metric)
        new_value = new.get(metric)
        result[metric] = {
            "week1_geography_only": old_value,
            "week2_full_features": new_value,
            "delta": (
                float(new_value - old_value)
                if old_value is not None and new_value is not None
                else None
            ),
        }
    return result


def evaluate_baseline(
    features_path: Path = FEATURES_PATH,
    labels_path: Path = LABELS_PATH,
    splits_path: Path = SPLITS_PATH,
    task: str = TASK,
    max_iter: int = 100,
) -> dict[str, Any]:
    new_frame, new_masks = load_new_data(features_path, labels_path, splits_path, task)
    old_frame, old_masks = load_old_data(labels_path, splits_path, task)
    _assert_same_split_ids(old_frame, old_masks, new_frame, new_masks)

    variants = [
        evaluate_variant(
            "week1_geography_only", old_frame, old_masks, OLD_FEATURES, [], max_iter
        ),
        evaluate_variant(
            "week2_numeric_only", new_frame, new_masks, NUMERIC_FEATURES, [], max_iter
        ),
        evaluate_variant(
            "week2_numeric_plus_categorical",
            new_frame,
            new_masks,
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            max_iter,
        ),
    ]
    full = variants[-1]
    return {
        "experiment": "syndelay_week2_feature_baseline",
        "generated_at": _utc_now(),
        "task": task,
        "seed": MODEL_PARAMS["random_state"],
        "feature_table": feature_stats(new_frame),
        "class_distribution": {
            str(int(label)): int(count)
            for label, count in new_frame["target_value"].value_counts().sort_index().items()
        },
        "split_sizes": {
            "train": int(new_masks[0].sum()),
            "validation": int(new_masks[1].sum()),
            "test": int(new_masks[2].sum()),
        },
        "variants": variants,
        "comparison": _comparison(variants[0]["test"], full["test"]),
        "caveat": (
            "SynDelay is synthetic and its 0/1/2 class meanings are undocumented. "
            "The split is random and stratified, not temporal. These are baseline "
            "feasibility metrics, not real-world delay-prediction claims."
        ),
    }


def _format_metric(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.4f}"


def render_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# SynDelay Feature Baseline Report",
        "",
        f"Generated by `ml/models/syndelay_baseline.py` at `{results['generated_at']}`.",
        "",
        "This report closes the Week 2 SynDelay feature gap by using a dedicated feature "
        "table built from the raw 41-column file. It is still a feasibility baseline, "
        "not evidence of real-world delay-prediction capability.",
        "",
        "## What changed",
        "",
        "- Week 1 used only `latitude` and `longitude` from the combined logistics table.",
        f"- Week 2 restores {len(NUMERIC_FEATURES)} numeric and {len(CATEGORICAL_FEATURES)} categorical fields from the raw SynDelay file.",
        "- Categorical one-hot encoding is fit on the training split only; unknown validation/test categories are ignored.",
        "- `label`, `order_status`, dates, and identifier-like columns remain excluded to preserve the leakage controls.",
        "",
        "## Results",
        "",
        "| Variant | Raw features | Encoded features | Test accuracy | Macro precision | Macro recall | Macro F1 | ROC-AUC (OvR) | Log loss | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in results["variants"]:
        test = variant["test"]
        lines.append(
            f"| `{variant['name']}` | {len(variant['features'])} | "
            f"{variant['transformed_feature_count']} | {_format_metric(test['accuracy'])} | "
            f"{_format_metric(test['macro_precision'])} | {_format_metric(test['macro_recall'])} | "
            f"{_format_metric(test['macro_f1'])} | {_format_metric(test.get('roc_auc_ovr_macro'))} | "
            f"{_format_metric(test.get('log_loss'))} | {_format_metric(test.get('brier_multiclass'))} |"
        )

    full = next(
        variant for variant in results["variants"] if variant["name"] == "week2_numeric_plus_categorical"
    )
    test = full["test"]
    lines += [
        "",
        "## Full-feature test details",
        "",
        f"- Class distribution: `{results['class_distribution']}`",
        f"- Split sizes: `{results['split_sizes']}`",
        f"- Confusion matrix labels: `{test['confusion_matrix_labels']}`",
        f"- Confusion matrix: `{test['confusion_matrix']}`",
        f"- Predicted distribution: `{test['predicted_distribution']}`",
        f"- Per-class metrics: `{json.dumps(test['per_class'], sort_keys=True)}`",
        f"- Test ROC-AUC (OvR macro): `{_format_metric(test.get('roc_auc_ovr_macro'))}`",
        f"- Test log loss: `{_format_metric(test.get('log_loss'))}`",
        f"- Test multiclass Brier score: `{_format_metric(test.get('brier_multiclass'))}`",
        "",
        "## Old versus new",
        "",
        "| Metric | Week 1 geography only | Week 2 full features | Delta |",
        "|---|---:|---:|---:|",
    ]
    for metric, values in results["comparison"].items():
        lines.append(
            f"| `{metric}` | {_format_metric(values['week1_geography_only'])} | "
            f"{_format_metric(values['week2_full_features'])} | {_format_metric(values['delta'])} |"
        )
    lines += [
        "",
        "The restored features materially improve macro F1 and ranking quality. Accuracy "
        "is slightly lower because the model no longer collapses to the majority class. "
        "Class 1 recall remains low, so this is a better baseline rather than a solved model.",
        "",
        "## Caveats",
        "",
        f"- {results['caveat']}",
        "- The raw SynDelay licence is unspecified; the data is synthetic.",
        "- The model is a tabular baseline, not a GNN and not a disruption-risk model.",
        "- No company-level risk labels exist, so no risk model was trained.",
        "",
        "## Reproduce",
        "",
        "```bash",
        ".venv/bin/python ml/preprocessing/syndelay_features.py",
        ".venv/bin/python ml/models/syndelay_baseline.py",
        ".venv/bin/python -m pytest -p no:cacheprovider -q",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Week 2 SynDelay feature baseline")
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--splits", type=Path, default=SPLITS_PATH)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--max-iter", type=int, default=100)
    args = parser.parse_args()

    results = evaluate_baseline(
        features_path=args.features,
        labels_path=args.labels,
        splits_path=args.splits,
        task=args.task,
        max_iter=args.max_iter,
    )
    ARTIFACT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACT_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=_json_default)
        fh.write("\n")
    with open(REPORT_MD, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(results))
        fh.write("\n")
    print(
        json.dumps(
            {
                "report": str(REPORT_MD.relative_to(PROJECT_ROOT)),
                "artifact": str(ARTIFACT_JSON.relative_to(PROJECT_ROOT)),
                "test_macro_f1": results["comparison"]["macro_f1"],
                "test_roc_auc_ovr_macro": results["comparison"]["roc_auc_ovr_macro"],
            },
            indent=2,
            default=_json_default,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
