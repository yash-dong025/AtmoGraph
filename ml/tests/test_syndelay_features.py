import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.models.syndelay_baseline import (
    TASK,
    evaluate_variant,
    load_new_data,
    split_masks,
)
from ml.preprocessing.syndelay_features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_syndelay_features,
    validate_feature_table,
)


def _write_raw_fixture(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    rows = []
    for index in range(60):
        row = {
            "order_id": 1000 + index,
            "order_item_id": 2000 + index,
            "profit_per_order": float(index) - 10.0,
            "sales_per_customer": 100.0 + index,
            "order_item_discount": float(index % 7),
            "order_item_discount_rate": (index % 5) / 10.0,
            "order_item_product_price": 10.0 + index,
            "order_item_profit_ratio": (index % 9) / 10.0 - 0.4,
            "order_item_quantity": float(index % 4 + 1),
            "sales": 50.0 + index * 2,
            "order_item_total_amount": 45.0 + index * 2,
            "order_profit_per_order": 5.0 + index,
            "latitude": 10.0 + index / 100.0,
            "longitude": -20.0 - index / 100.0,
            "product_price": 9.0 + index,
            "payment_type": ["PAYMENT", "DEBIT", "CASH"][index % 3],
            "category_name": ["Alpha", "Beta", "Gamma"][index % 3],
            "customer_segment": ["Consumer", "Corporate"][index % 2],
            "market": ["LATAM", "Africa", "Pacific Asia"][index % 3],
            "order_region": ["Caribbean", "West Asia"][index % 2],
            "shipping_mode": ["Standard Class", "Second Class"][index % 2],
            "department_name": ["Outdoors", "Apparel"][index % 2],
            "customer_country": ["Puerto Rico", "Martinica"][index % 2],
            "order_country": ["Puerto Rico", "Zambia", "Turkey"][index % 3],
            "label": index % 3,
            "order_status": "COMPLETE",
            "order_date": 42000.0 + index,
            "shipping_date": 42001.0 + index,
        }
        rows.append(row)
    raw = pd.DataFrame(rows)
    path = tmp_path / "syndelay.csv"
    raw.to_csv(path, index=False)
    return path, raw


def _write_splits(tmp_path: Path, shipment_ids: list[str]) -> Path:
    splits = {
        "delay_splits": {
            TASK: {
                "train": shipment_ids[:40],
                "val": shipment_ids[40:50],
                "test": shipment_ids[50:],
            }
        }
    }
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(splits))
    return path


def test_syndelay_feature_builder_restores_allowed_columns_and_excludes_leakage(tmp_path):
    raw_path, raw = _write_raw_fixture(tmp_path)
    features = build_syndelay_features(raw_path)

    expected_columns = ["shipment_id"] + NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert list(features.columns) == expected_columns
    assert len(features) == len(raw)
    assert features["shipment_id"].is_unique
    assert features.loc[0, "shipment_id"] == "syndelay:1000:2000:0"
    assert features.loc[59, "shipment_id"] == "syndelay:1059:2059:59"
    for excluded in ("label", "order_status", "order_date", "shipping_date"):
        assert excluded not in features.columns
    assert features.loc[0, "profit_per_order"] == pytest.approx(-10.0)
    assert features.loc[1, "category_name"] == "Beta"
    validate_feature_table(features)


def test_syndelay_feature_builder_rejects_missing_required_columns(tmp_path):
    raw_path, raw = _write_raw_fixture(tmp_path)
    raw.drop(columns=["latitude"]).to_csv(raw_path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        build_syndelay_features(raw_path)


def test_syndelay_load_and_split_contract(tmp_path):
    raw_path, _ = _write_raw_fixture(tmp_path)
    features = build_syndelay_features(raw_path)
    features_path = tmp_path / "features.csv"
    features.to_csv(features_path, index=False)

    labels = pd.DataFrame(
        {
            "shipment_id": features["shipment_id"],
            "task": TASK,
            "target_value": [index % 3 for index in range(len(features))],
        }
    )
    labels_path = tmp_path / "labels.csv"
    labels.to_csv(labels_path, index=False)
    splits_path = _write_splits(tmp_path, features["shipment_id"].tolist())

    merged, masks = load_new_data(features_path, labels_path, splits_path)
    assert len(merged) == len(features)
    assert [int(mask.sum()) for mask in masks] == [40, 10, 10]
    assert not (masks[0] & masks[1]).any()
    assert not (masks[0] & masks[2]).any()
    assert not (masks[1] & masks[2]).any()

    direct_masks = split_masks(merged["shipment_id"], TASK, splits_path)
    assert all(np.array_equal(left, right) for left, right in zip(masks, direct_masks))


def test_syndelay_pipeline_handles_unseen_categories(tmp_path):
    raw_path, _ = _write_raw_fixture(tmp_path)
    features = build_syndelay_features(raw_path)
    features["target_value"] = [index % 3 for index in range(len(features))]
    features.loc[50:, "category_name"] = "Unseen"

    masks = (
        np.array([True] * 40 + [False] * 20),
        np.array([False] * 40 + [True] * 10 + [False] * 10),
        np.array([False] * 50 + [True] * 10),
    )
    result = evaluate_variant(
        "fixture",
        features,
        masks,
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        max_iter=5,
    )

    assert result["test_rows"] == 10
    assert result["unknown_category_counts_test"]["category_name"] == 10
    assert result["transformed_feature_count"] > len(NUMERIC_FEATURES)
    assert 0.0 <= result["test"]["accuracy"] <= 1.0
    assert "confusion_matrix" in result["test"]
