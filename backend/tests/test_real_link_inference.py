"""Opt-in real artifact test: no predictor, service, graph, or model mocks."""

import csv
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import ml_inference_service


@pytest.mark.skipif(os.getenv("RUN_REAL_ML_SMOKE") != "1", reason="Set RUN_REAL_ML_SMOKE=1; requires local checkpoint and datasets")
def test_real_backend_inference_matches_saved_evaluation():
    # Saved evaluation scores belong to the preserved original checkpoint.
    root = Path(__file__).resolve().parents[2]
    checkpoint = root / "ml/experiments/graphsage_link_prediction/checkpoint.pt"
    ml_inference_service.reset_predictor_cache()
    predictor = ml_inference_service.get_predictor()
    assert predictor.checkpoint_path == checkpoint, "Run this smoke test with ML_LINK_CHECKPOINT unset"
    with (checkpoint.parent / "test_predictions.csv").open() as stream:
        # Check one unsaturated score per source against the original evaluation.
        cases = {}
        for row in csv.DictReader(stream):
            if 0.01 < float(row["score"]) < 0.99:
                cases.setdefault(row["source"], row)
            if len(cases) == 3:
                break
    assert len(cases) == 3
    try:
        with TestClient(app) as client:
            for row in cases.values():
                payload = {"source_id": row["source_company_id"], "target_id": row["target_company_id"]}
                direct = predictor.score_pair(**payload)
                response = client.post("/api/v1/link-predictions", json=payload)
                assert response.status_code == 200, response.text
                result = response.json()
                assert result["link_score"] == pytest.approx(float(row["score"]), abs=2e-6)
                assert result["link_score"] == pytest.approx(direct["link_score"], abs=2e-6)
                assert result["source_id"] == payload["source_id"]
                assert result["target_id"] == payload["target_id"]
                assert result["probability_calibrated"] is False
                assert result["prediction_status"] == "experimental"
                assert result["warnings"]
                assert "risk_score" not in result
            for role in ("source", "target"):
                invalid = {**payload, f"{role}_id": "unknown:missing"}
                response = client.post("/api/v1/link-predictions", json=invalid)
                assert response.status_code == 404
                assert "link_score" not in response.json()
    finally:
        ml_inference_service.reset_predictor_cache()
