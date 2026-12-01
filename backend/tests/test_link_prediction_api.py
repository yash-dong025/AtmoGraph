import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import ml_inference_service


def _record() -> dict:
    return {
        "task": "link_prediction",
        "source_id": "sampoq:1",
        "target_id": "anonnet:n0",
        "link_score": 0.42,
        "score_type": "model_score",
        "score_semantics": "Uncalibrated link score.",
        "probability_calibrated": False,
        "prediction_status": "experimental",
        "source": {"id": "sampoq:1", "source_dataset": "sampoq"},
        "target": {"id": "anonnet:n0", "source_dataset": "anonnet"},
        "model": {"name": "GraphSAGE", "version": "test"},
        "warnings": [],
    }


def test_link_prediction_endpoint_returns_ml_record(monkeypatch):
    monkeypatch.setattr(
        ml_inference_service,
        "predict_link",
        lambda source_id, target_id: _record(),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/link-predictions",
            json={"source_id": "sampoq:1", "target_id": "anonnet:n0"},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["task"] == "link_prediction"
    assert payload["score_type"] == "model_score"
    assert payload["probability_calibrated"] is False
    assert "risk_score" not in payload


def test_link_prediction_endpoint_rejects_unknown_node(monkeypatch):
    def _raise(source_id, target_id):
        raise ml_inference_service.UnknownMlNode(
            f"Unknown source node_id: {source_id}. No score was generated."
        )

    monkeypatch.setattr(ml_inference_service, "predict_link", _raise)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/link-predictions",
            json={"source_id": "supplier_india", "target_id": "anonnet:n0"},
        )
    assert response.status_code == 404
    assert "No score was generated" in response.json()["detail"]


def test_link_prediction_endpoint_reports_checkpoint_unavailable(monkeypatch):
    def _raise(source_id, target_id):
        raise ml_inference_service.MlInferenceUnavailable(
            "Link-prediction checkpoint is unavailable. No score was generated."
        )

    monkeypatch.setattr(ml_inference_service, "predict_link", _raise)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/link-predictions",
            json={"source_id": "sampoq:1", "target_id": "anonnet:n0"},
        )
    assert response.status_code == 503
    assert "No score was generated" in response.json()["detail"]


def test_link_prediction_endpoint_reports_invalid_ml_response(monkeypatch):
    def _raise(source_id, target_id):
        raise ml_inference_service.InvalidMlResponse("invalid record")

    monkeypatch.setattr(ml_inference_service, "predict_link", _raise)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/link-predictions",
            json={"source_id": "sampoq:1", "target_id": "anonnet:n0"},
        )
    assert response.status_code == 502


def test_link_prediction_endpoint_rejects_self_pair_and_extra_fields():
    with TestClient(app) as client:
        same = client.post(
            "/api/v1/link-predictions",
            json={"source_id": "sampoq:1", "target_id": "sampoq:1"},
        )
        extra = client.post(
            "/api/v1/link-predictions",
            json={
                "source_id": "sampoq:1",
                "target_id": "anonnet:n0",
                "risk_score": 88.0,
            },
        )
    assert same.status_code == 422
    assert extra.status_code == 422


def test_service_returns_validated_record(monkeypatch):
    class _Predictor:
        def score_pair(self, source_id, target_id):
            return _record()

    monkeypatch.setattr(ml_inference_service, "get_predictor", lambda: _Predictor())
    result = ml_inference_service.predict_link("sampoq:1", "anonnet:n0")
    assert result["task"] == "link_prediction"
    assert result["link_score"] == 0.42
    assert "risk_score" not in result


def test_service_rejects_unknown_node_from_predictor(monkeypatch):
    from ml.inference.link_predictor import UnknownNodeError

    class _Predictor:
        def score_pair(self, source_id, target_id):
            raise UnknownNodeError("Unknown target node_id: missing. No score was generated.")

    monkeypatch.setattr(ml_inference_service, "get_predictor", lambda: _Predictor())
    with pytest.raises(ml_inference_service.UnknownMlNode, match="No score was generated"):
        ml_inference_service.predict_link("sampoq:1", "missing")


def test_service_rejects_malformed_predictor_record(monkeypatch):
    class _Predictor:
        def score_pair(self, source_id, target_id):
            return {"task": "link_prediction", "link_score": 0.5}

    monkeypatch.setattr(ml_inference_service, "get_predictor", lambda: _Predictor())
    with pytest.raises(ml_inference_service.InvalidMlResponse):
        ml_inference_service.predict_link("sampoq:1", "anonnet:n0")


def test_service_reports_missing_checkpoint(tmp_path):
    ml_inference_service.reset_predictor_cache()
    with pytest.raises(ml_inference_service.MlInferenceUnavailable, match="No score was generated"):
        ml_inference_service.get_predictor(str(tmp_path / "missing.pt"))


@pytest.mark.parametrize("field", ["source_id", "target_id"])
@pytest.mark.parametrize("value", ["", "   ", "bad id", "a\n", 123, None, []])
def test_invalid_ids_rejected_before_loading_predictor(monkeypatch, field, value):
    def unexpected_load():
        pytest.fail("Invalid request must not load the model")

    monkeypatch.setattr(ml_inference_service, "get_predictor", unexpected_load)
    payload = {"source_id": "sampoq:1", "target_id": "anonnet:n0", field: value}
    with TestClient(app) as client:
        response = client.post("/api/v1/link-predictions", json=payload)
    assert response.status_code == 422


def test_service_rejects_record_for_different_pair(monkeypatch):
    class Predictor:
        def score_pair(self, source_id, target_id):
            return _record()

    monkeypatch.setattr(ml_inference_service, "get_predictor", lambda: Predictor())
    with pytest.raises(ml_inference_service.InvalidMlResponse):
        ml_inference_service.predict_link("different:source", "different:target")


def test_openapi_declares_link_response_schema():
    operation = app.openapi()["paths"]["/api/v1/link-predictions"]["post"]
    schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert schema.get("$ref", "").endswith("/LinkPredictionResponse")


@pytest.mark.parametrize("field,value", [
    ("link_score", float("nan")),
    ("link_score", float("inf")),
    ("link_score", -0.1),
    ("link_score", 1.1),
    ("link_score", True),
    ("link_score", "0.5"),
    ("source", {"id": "wrong"}),
    ("target", {"id": "wrong"}),
    ("task", "disruption_risk"),
    ("probability_calibrated", True),
    ("prediction_status", "validated"),
    ("risk_score", 42),
])
def test_invalid_predictor_record_returns_502(monkeypatch, field, value):
    class Predictor:
        def score_pair(self, source_id, target_id):
            return {**_record(), field: value}

    monkeypatch.setattr(ml_inference_service, "get_predictor", lambda: Predictor())
    with TestClient(app) as client:
        response = client.post("/api/v1/link-predictions", json={
            "source_id": "sampoq:1", "target_id": "anonnet:n0",
        })
    assert response.status_code == 502
    assert "link_score" not in response.json()


@pytest.mark.parametrize("role", ["source", "target"])
def test_unknown_ids_from_predictor_return_404(monkeypatch, role):
    from ml.inference.link_predictor import UnknownNodeError

    class Predictor:
        def score_pair(self, source_id, target_id):
            raise UnknownNodeError(f"Unknown {role} node_id: missing. No score was generated.")

    monkeypatch.setattr(ml_inference_service, "get_predictor", lambda: Predictor())
    with TestClient(app) as client:
        response = client.post("/api/v1/link-predictions", json={
            "source_id": "sampoq:1", "target_id": "anonnet:n0", f"{role}_id": "missing",
        })
    assert response.status_code == 404
    assert role in response.json()["detail"]


def test_nonfinite_model_output_is_server_error(monkeypatch):
    from ml.inference.predict import InvalidModelOutputError

    class Predictor:
        def score_pair(self, source_id, target_id):
            raise InvalidModelOutputError("Non-finite logits. No score was generated.")

    monkeypatch.setattr(ml_inference_service, "get_predictor", lambda: Predictor())
    with TestClient(app) as client:
        response = client.post("/api/v1/link-predictions", json={
            "source_id": "sampoq:1", "target_id": "anonnet:n0",
        })
    assert response.status_code == 502


@pytest.mark.parametrize("error", [FileNotFoundError("Missing node_features.csv"), RuntimeError("Bad weights")])
def test_predictor_loading_failure_returns_503(monkeypatch, tmp_path, error):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.touch()

    def fail(*args):
        raise error

    monkeypatch.setattr("ml.inference.link_predictor.LinkPredictionPredictor", fail)
    ml_inference_service.reset_predictor_cache()
    with pytest.raises(ml_inference_service.MlInferenceUnavailable, match=str(error)):
        ml_inference_service.get_predictor(str(checkpoint))


def test_unexpected_adapter_failure_returns_503(monkeypatch):
    def fail(*args):
        raise RuntimeError("Unexpected adapter failure")

    monkeypatch.setattr(ml_inference_service, "predict_link", fail)
    with TestClient(app) as client:
        response = client.post("/api/v1/link-predictions", json={
            "source_id": "sampoq:1", "target_id": "anonnet:n0",
        })
    assert response.status_code == 503
    assert response.json() == {"detail": "ML adapter failed; no score was generated."}


def test_route_validates_response_even_if_adapter_bypasses_validation(monkeypatch):
    monkeypatch.setattr(ml_inference_service, "predict_link", lambda *args: {"link_score": 0.5})
    with TestClient(app) as client:
        response = client.post("/api/v1/link-predictions", json={
            "source_id": "sampoq:1", "target_id": "anonnet:n0",
        })
    assert response.status_code == 502


def test_service_validates_request_before_model_load(monkeypatch):
    def fail():
        pytest.fail("Invalid request must not load the model")

    monkeypatch.setattr(ml_inference_service, "get_predictor", fail)
    for source_id, target_id in [(" ", "b"), ("a", []), ("a", "a")]:
        with pytest.raises(ml_inference_service.InvalidMlRequest):
            ml_inference_service.predict_link(source_id, target_id)
