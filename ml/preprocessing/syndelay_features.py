"""Build a dedicated SynDelay feature table for the Week 2 delay baseline.

The combined ``logistics_features.csv`` table only carries latitude and
longitude for SynDelay. This module reads the raw 41-column SynDelay file and
restores the leakage-safe numeric and categorical fields that were identified
during preprocessing. It does not modify the raw or processed dataset files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "datasets" / "raw" / "syndelay" / "repo" / "data" / "syndelay_v1.csv"
FEATURES_PATH = PROJECT_ROOT / "ml" / "artifacts" / "syndelay_features.csv"
SCHEMA_PATH = PROJECT_ROOT / "ml" / "artifacts" / "syndelay_feature_schema.json"

NUMERIC_FEATURES = [
    "profit_per_order",
    "sales_per_customer",
    "order_item_discount",
    "order_item_discount_rate",
    "order_item_product_price",
    "order_item_profit_ratio",
    "order_item_quantity",
    "sales",
    "order_item_total_amount",
    "order_profit_per_order",
    "latitude",
    "longitude",
    "product_price",
]
CATEGORICAL_FEATURES = [
    "payment_type",
    "category_name",
    "customer_segment",
    "market",
    "order_region",
    "shipping_mode",
    "department_name",
    "customer_country",
    "order_country",
]
ID_COLUMNS = ["order_id", "order_item_id"]
REQUIRED_RAW_COLUMNS = ID_COLUMNS + NUMERIC_FEATURES + CATEGORICAL_FEATURES
EXCLUDED_COLUMNS = {
    "label": "target variable",
    "order_status": "direct status proxy for the target",
    "order_date": "date field excluded from the advance-prediction contract",
    "shipping_date": "date field excluded from the advance-prediction contract",
    "customer_id": "identifier",
    "order_id": "identifier",
    "order_item_id": "identifier",
    "order_customer_id": "identifier",
    "order_item_cardprod_id": "identifier",
    "product_card_id": "identifier",
    "customer_zipcode": "high-cardinality identifier-like field",
}
MISSING_CATEGORY = "__missing__"


def _clean_category(value: Any) -> str:
    if value is None or pd.isna(value):
        return MISSING_CATEGORY
    text = str(value).replace("\u00a0", " ").strip()
    return text or MISSING_CATEGORY


def _id_component(value: Any) -> str:
    if value is None or pd.isna(value):
        return "na"
    return str(int(value))


def build_shipment_ids(frame: pd.DataFrame) -> pd.Series:
    frame = frame.reset_index(drop=True)
    row_index = pd.Series(frame.index.astype(str), index=frame.index)
    return (
        "syndelay:"
        + frame["order_id"].map(_id_component)
        + ":"
        + frame["order_item_id"].map(_id_component)
        + ":"
        + row_index
    )


def validate_feature_table(features: pd.DataFrame) -> None:
    required = ["shipment_id"] + NUMERIC_FEATURES + CATEGORICAL_FEATURES
    missing = sorted(set(required) - set(features.columns))
    if missing:
        raise ValueError(f"SynDelay feature table is missing required columns: {missing}")
    if features["shipment_id"].isna().any():
        raise ValueError("SynDelay feature table contains a missing shipment_id")
    if features["shipment_id"].duplicated().any():
        raise ValueError("SynDelay feature table contains duplicate shipment_id values")
    forbidden = sorted(set(EXCLUDED_COLUMNS) & set(features.columns))
    if forbidden:
        raise ValueError(f"SynDelay feature table contains excluded columns: {forbidden}")

    numeric_values = features[NUMERIC_FEATURES].to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("SynDelay numeric features contain missing or non-finite values")

    categorical_values = features[CATEGORICAL_FEATURES].astype(str)
    if categorical_values.eq("").any().any():
        raise ValueError("SynDelay categorical features contain empty strings")
    if features[CATEGORICAL_FEATURES].isna().any().any():
        raise ValueError("SynDelay categorical features contain missing values")


def build_syndelay_features(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    frame = pd.read_csv(raw_path).reset_index(drop=True)
    missing = sorted(set(REQUIRED_RAW_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Raw SynDelay file is missing required columns: {missing}")

    features = pd.DataFrame(index=frame.index)
    features["shipment_id"] = build_shipment_ids(frame)
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    for column in CATEGORICAL_FEATURES:
        features[column] = frame[column].map(_clean_category).astype(str)

    features = features[["shipment_id"] + NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    validate_feature_table(features)
    return features


def feature_stats(features: pd.DataFrame) -> dict[str, Any]:
    validate_feature_table(features)
    return {
        "rows": int(len(features)),
        "numeric_feature_count": len(NUMERIC_FEATURES),
        "categorical_feature_count": len(CATEGORICAL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "categorical_cardinalities_full_data": {
            column: int(features[column].nunique(dropna=True))
            for column in CATEGORICAL_FEATURES
        },
        "excluded_columns": dict(EXCLUDED_COLUMNS),
        "shipment_id_format": "syndelay:<int(order_id)>:<int(order_item_id)>:<row_index>",
        "encoding_note": (
            "Categorical values are kept as strings here. The baseline fits one-hot "
            "encoding on the training split only."
        ),
    }


def write_syndelay_features(
    raw_path: Path = RAW_PATH,
    output_path: Path = FEATURES_PATH,
    schema_path: Path = SCHEMA_PATH,
) -> dict[str, Any]:
    features = build_syndelay_features(raw_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)

    stats = feature_stats(features)
    stats["feature_table_path"] = str(output_path.relative_to(PROJECT_ROOT))
    stats["schema_path"] = str(schema_path.relative_to(PROJECT_ROOT))
    with open(schema_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
        fh.write("\n")
    return stats


def load_feature_table(path: Path = FEATURES_PATH, raw_path: Path = RAW_PATH) -> pd.DataFrame:
    if path.exists():
        features = pd.read_csv(path, dtype={"shipment_id": str})
    else:
        features = build_syndelay_features(raw_path)
    validate_feature_table(features)
    return features


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the dedicated SynDelay feature table")
    parser.add_argument("--raw", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, default=FEATURES_PATH)
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    args = parser.parse_args()
    stats = write_syndelay_features(args.raw, args.output, args.schema)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
