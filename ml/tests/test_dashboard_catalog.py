import json
from pathlib import Path

import pandas as pd

from ml.reports.dashboard_data import (
    build_experiment_catalog,
    build_product_feature_metadata,
    build_week3_evaluation,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _write_predictions(
    directory: Path,
    model_name: str,
    test_scores: list[float],
    source: str = "anonnet",
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    labels = [1, 0, 1, 0, 1, 0]
    validation_scores = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3]
    pd.DataFrame(
        {
            "label": labels,
            "score": validation_scores,
            "source": [source] * len(labels),
        }
    ).to_csv(directory / f"{model_name}_val.csv", index=False)
    pd.DataFrame(
        {
            "label": labels,
            "score": test_scores,
            "source": [source] * len(labels),
        }
    ).to_csv(directory / f"{model_name}_test.csv", index=False)


def test_catalog_separates_original_and_phase2_dimensions(tmp_path):
    original_dir = tmp_path / "original"
    _write_json(
        original_dir / "experiment.json",
        {
            "experiment_id": "original",
            "task": "directed_link_prediction",
            "status": "completed",
            "dataset_version": "v1",
        },
    )
    _write_json(
        original_dir / "config.json",
        {"model": "GraphSAGE", "model_class": "AtmoGraphSAGE", "status": "completed"},
    )
    _write_json(
        original_dir / "metrics.json",
        {
            "test": {
                "roc_auc": 0.67,
                "average_precision": 0.61,
                "precision_at_100": 0.6,
                "threshold": 0.12,
            }
        },
    )
    summary_path = tmp_path / "phase2" / "summary.json"
    _write_json(
        summary_path,
        {
            "experiment": "graphsage_phase2",
            "status": "completed",
            "configs": {"c1_current_136": {"label": "Current 136"}},
            "protocols": {"A": {"label": "Existing split"}},
            "comparison": [
                {
                    "protocol": "A",
                    "model_type": "gnn",
                    "model_name": "c1_current_136",
                    "source": "pooled",
                    "roc_auc": 0.64,
                    "average_precision": 0.58,
                },
                {
                    "protocol": "A",
                    "model_type": "baseline",
                    "model_name": "directed_preferential_attachment",
                    "source": "pooled",
                    "roc_auc": 0.63,
                    "average_precision": 0.69,
                },
            ],
        },
    )

    catalog = build_experiment_catalog(original_dir, summary_path)

    assert catalog["catalog_version"] == 1
    assert catalog["phase2_available"] is True
    assert catalog["experiment_count"] == 3
    assert catalog["experiments"][0]["experiment_type"] == "original"
    assert catalog["experiments"][0]["protocol"] == "original_random_split"
    assert catalog["experiments"][0]["metrics"]["average_precision"] == 0.61
    phase2 = catalog["experiments"][1]
    assert phase2["experiment_type"] == "phase2"
    assert phase2["model_type"] == "GraphSAGE"
    assert phase2["feature_config"] == "c1_current_136"
    assert phase2["dataset_source"] == "pooled"
    assert phase2["protocol_label"] == "Existing split"
    assert phase2["metrics"]["average_precision"] == 0.58
    assert catalog["experiments"][2]["model_type"] == "structural_baseline"
    assert catalog["filters"]["dataset_source"] == ["pooled"]


def test_catalog_degrades_gracefully_without_phase2_summary(tmp_path):
    original_dir = tmp_path / "original"
    _write_json(
        original_dir / "experiment.json",
        {"experiment_id": "original", "status": "completed"},
    )
    catalog = build_experiment_catalog(original_dir, tmp_path / "missing.json")
    assert catalog["phase2_available"] is False
    assert catalog["experiment_count"] == 1
    assert catalog["experiments"][0]["experiment_type"] == "original"


def test_week3_evaluation_recomputes_current_protocol_e_metrics(tmp_path):
    e_dir = tmp_path / "E"
    _write_predictions(e_dir, "c2_flags8", [0.60, 0.40, 0.55, 0.45, 0.50, 0.35])
    _write_predictions(e_dir, "c3_current_struct", [0.70, 0.30, 0.65, 0.35, 0.60, 0.25])
    _write_predictions(e_dir, "c5_current_struct_cat", [0.90, 0.88, 0.86, 0.84, 0.70, 0.10])
    _write_predictions(e_dir, "c6_anonnet_products", [0.90, 0.85, 0.80, 0.20, 0.70, 0.30])
    _write_predictions(e_dir, "directed_preferential_attachment", [0.99, 0.01, 0.98, 0.02, 0.97, 0.03])

    companies_path = tmp_path / "companies_anonnet.csv"
    pd.DataFrame(
        {
            "company_id": ["a", "b", "c", "d"],
            "products": ["Alpha, Beta, Gamma", "Alpha", "", "Alpha, Beta"],
            "product_count": [3, 1, None, 2],
        }
    ).to_csv(companies_path, index=False)
    mappings_path = tmp_path / "category_mappings.json"
    _write_json(
        mappings_path,
        {
            "country": {"US": 0},
            "industry": {},
            "product_category": {"X": 0},
        },
    )

    evaluation = build_week3_evaluation(
        protocol_e_predictions_dir=e_dir,
        protocol_b_predictions_dir=tmp_path / "missing_B",
        companies_path=companies_path,
        category_mappings_path=mappings_path,
    )

    assert evaluation["available"] is True
    assert evaluation["status"] == "current"
    assert len(evaluation["models"]) == 5
    models = {model["name"]: model for model in evaluation["models"]}
    assert models["c6_anonnet_products"]["metrics"]["counts"] == {
        "positive": 3,
        "negative": 3,
        "rows": 6,
    }
    c6c5 = evaluation["deltas"]["c6_minus_c5_anonnet_only"]
    c6pa = evaluation["deltas"]["c6_minus_directed_pa_anonnet_only"]
    assert c6c5["average_precision"] > 0
    assert c6pa["average_precision"] < 0
    assert evaluation["pooled_protocol_b"]["available"] is False
    metadata = evaluation["feature_metadata"]
    assert metadata["nodes"] == 4
    assert metadata["nodes_with_product_list"] == 3
    assert metadata["nodes_missing_product_list"] == 1
    assert metadata["nodes_multi_product"] == 2
    assert metadata["secondary_product_vocabulary"] == 1
    assert metadata["tertiary_product_vocabulary"] == 1
    assert metadata["categorical_cardinalities"] == [2, 2, 6]
    assert metadata["extended_category_cardinalities"] == [2, 1, 2, 2, 2, 6]


def test_week3_evaluation_degrades_gracefully_without_predictions(tmp_path):
    evaluation = build_week3_evaluation(
        protocol_e_predictions_dir=tmp_path / "missing_E",
        protocol_b_predictions_dir=tmp_path / "missing_B",
        companies_path=tmp_path / "missing_companies.csv",
        category_mappings_path=tmp_path / "missing_mappings.json",
    )

    assert evaluation["available"] is False
    assert evaluation["status"] == "unavailable"
    assert evaluation["models"] == []
    assert evaluation["feature_metadata"] is None


def test_product_feature_metadata_handles_missing_source(tmp_path):
    assert build_product_feature_metadata(tmp_path / "missing.csv", tmp_path / "missing.json") is None
