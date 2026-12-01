import numpy as np
import pandas as pd
import pytest
import torch

from ml.inference.link_predictor import (
    CheckpointCompatibilityError,
    LinkPredictionPredictor,
    UnknownNodeError,
    validate_checkpoint_contract,
)
from ml.inference.predict import CheckpointUnavailableError, InvalidModelOutputError
from ml.models.gcn_model import build_gnn
from ml.training.phase2_utils import FLAG_NAMES, Phase2Data


def _data(feature_names=None) -> Phase2Data:
    names = list(feature_names or FLAG_NAMES)
    x = np.arange(4 * len(names), dtype=np.float32).reshape(4, len(names)) * 0.01
    x[:, :3] = np.array(
        [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32
    )
    edge_index = np.array([[0, 1], [1, 2]], dtype=np.int64)
    original_split = np.array(["train", "train"], dtype=object)
    return Phase2Data(
        node_ids=["a", "b", "c", "d"],
        num_nodes=4,
        x=x,
        feature_names=names,
        x_cat=np.zeros((4, 3), dtype=np.int64),
        cat_cardinalities=[10, 10, 10],
        emb_mask=np.zeros(4, dtype=bool),
        node_sources=np.array(["sampoq", "sampoq", "ic_splc", "anonnet"], dtype=object),
        source_ids=np.array([0, 0, 1, 2], dtype=np.int64),
        node_train_mask=np.ones(4, dtype=bool),
        edge_df=pd.DataFrame(),
        edge_index=edge_index,
        edge_ids=["e1", "e2"],
        edge_attr=np.zeros((2, 1), dtype=np.float32),
        edge_feature_names=["dummy"],
        current_x=x,
        flags_x=x,
        current_indices=np.arange(len(names), dtype=np.int64),
        flag_indices=np.arange(len(names), dtype=np.int64),
        original_split=original_split,
        split_reproduction={},
    )


def _checkpoint(path, feature_names=None, protocol=None) -> str:
    names = list(feature_names or FLAG_NAMES)
    model = build_gnn(
        "sage",
        in_channels=len(names),
        hidden_channels=8,
        out_channels=4,
        dropout=0.2,
    )
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "feature_names": names,
        "model_config": {
            "in_channels": len(names),
            "hidden_channels": 8,
            "out_channels": 4,
            "dropout": 0.2,
        },
        "model_name": "sage",
        "model_class": "AtmoGraphSAGE",
        "dataset_version": "synthetic",
        "seed": 42,
        "threshold": 0.5,
    }
    if protocol is not None:
        checkpoint["protocol"] = protocol
    torch.save(checkpoint, path)
    return str(path)


def test_checkpoint_contract_accepts_matching_features():
    checkpoint = {
        "feature_names": list(FLAG_NAMES),
        "model_config": {"in_channels": len(FLAG_NAMES)},
    }
    validate_checkpoint_contract(checkpoint, list(FLAG_NAMES), None)


def test_checkpoint_contract_rejects_feature_name_drift():
    checkpoint = {
        "feature_names": list(FLAG_NAMES),
        "model_config": {"in_channels": len(FLAG_NAMES)},
    }
    with pytest.raises(CheckpointCompatibilityError, match="Feature names"):
        validate_checkpoint_contract(checkpoint, list(reversed(FLAG_NAMES)), None)


def test_predictor_scores_known_pair_without_risk_fields(tmp_path):
    predictor = LinkPredictionPredictor(
        _checkpoint(tmp_path / "checkpoint.pt"), data=_data()
    )
    record = predictor.score_pair("a", "b")
    assert record["task"] == "link_prediction"
    assert record["score_type"] == "model_score"
    assert record["probability_calibrated"] is False
    assert 0.0 <= record["link_score"] <= 1.0
    assert record["source"]["source_dataset"] == "sampoq"
    assert record["target"]["id"] == "b"
    assert "risk_score" not in record
    assert "predicted_delay_days" not in record


def test_predictor_rejects_unknown_node_without_score(tmp_path):
    predictor = LinkPredictionPredictor(
        _checkpoint(tmp_path / "checkpoint.pt"), data=_data()
    )
    with pytest.raises(UnknownNodeError, match="No score was generated"):
        predictor.score_pair("a", "missing")
    with pytest.raises(UnknownNodeError, match="No score was generated"):
        predictor.score_pair("missing", "b")


def test_predictor_rejects_feature_drift(tmp_path):
    checkpoint_path = _checkpoint(
        tmp_path / "checkpoint.pt",
        feature_names=list(FLAG_NAMES) + ["unknown_feature"],
    )
    with pytest.raises(CheckpointCompatibilityError, match="missing from the current graph"):
        LinkPredictionPredictor(checkpoint_path, data=_data())


def test_predictor_rejects_unsupported_protocol(tmp_path):
    checkpoint_path = _checkpoint(tmp_path / "checkpoint.pt", protocol="B")
    with pytest.raises(CheckpointCompatibilityError, match="protocol-specific"):
        LinkPredictionPredictor(checkpoint_path, data=_data())


def test_predictor_rejects_missing_checkpoint(tmp_path):
    with pytest.raises(CheckpointUnavailableError, match="No score was generated"):
        LinkPredictionPredictor(tmp_path / "missing.pt", data=_data())


@pytest.mark.parametrize("value", ["", " ", "a b", "a\n", "a\x00", "a" * 201, None, 4, []])
def test_predictor_validates_ids_before_lookup(tmp_path, value):
    predictor = LinkPredictionPredictor(_checkpoint(tmp_path / "checkpoint.pt"), data=_data())
    with pytest.raises(ValueError, match="source_id"):
        predictor.score_pair(value, "b")
    with pytest.raises(ValueError, match="target_id"):
        predictor.score_pair("a", value)


@pytest.mark.parametrize("logits", [
    torch.tensor([float("nan")]),
    torch.tensor([float("inf")]),
    torch.tensor([float("-inf")]),
    torch.tensor([]),
    torch.tensor([0.1, 0.2]),
    torch.tensor([[0.1]]),
    torch.tensor([1]),
    [0.1],
])
def test_predictor_rejects_invalid_logits(tmp_path, monkeypatch, logits):
    predictor = LinkPredictionPredictor(_checkpoint(tmp_path / "checkpoint.pt"), data=_data())
    monkeypatch.setattr(predictor.model, "decode", lambda *args: logits)
    with pytest.raises(InvalidModelOutputError, match="No score was generated"):
        predictor.score_pair("a", "b")


def test_pair_indices_and_batch_order_match_ids(tmp_path):
    predictor = LinkPredictionPredictor(_checkpoint(tmp_path / "checkpoint.pt"), data=_data())
    records = predictor.score_pairs([("d", "a"), ("b", "c")])
    assert [(r["source_id"], r["target_id"]) for r in records] == [("d", "a"), ("b", "c")]
    assert [(r["source"]["node_index"], r["target"]["node_index"]) for r in records] == [(3, 0), (1, 2)]
    assert records[0]["link_score"] == pytest.approx(predictor.score_pair("d", "a")["link_score"])


def test_missing_graph_context_is_not_replaced(tmp_path, monkeypatch):
    def missing_graph(**kwargs):
        raise FileNotFoundError("Missing node_features.csv")

    monkeypatch.setattr("ml.inference.link_predictor.load_phase2_data", missing_graph)
    with pytest.raises(FileNotFoundError, match="node_features.csv"):
        LinkPredictionPredictor(_checkpoint(tmp_path / "checkpoint.pt"))


@pytest.mark.parametrize("protocol,expected_seed", [(None, 42), ("A", 17)])
def test_split_context_is_independent_of_original_optimization_seed(tmp_path, monkeypatch, protocol, expected_seed):
    path = _checkpoint(tmp_path / "checkpoint.pt", protocol=protocol)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["seed"] = 17
    torch.save(checkpoint, path)
    data = _data()
    # Original training reads persisted splits. Protocol A regenerates splits.
    data.edge_df = pd.DataFrame({"split": ["train", "test"]})
    seeds = []

    def load_data(seed):
        seeds.append(seed)
        return data

    monkeypatch.setattr("ml.inference.link_predictor.load_phase2_data", load_data)
    predictor = LinkPredictionPredictor(path)
    assert seeds == [expected_seed]
    assert predictor.train_edge_index.shape[1] == (2 if protocol == "A" else 1)
