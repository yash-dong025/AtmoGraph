import pytest
import torch
import pickle
from pathlib import Path

from ml.inference.predict import load_link_checkpoint


def test_checkpoint_loader_reads_required_metadata(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": {"weight": torch.tensor([1.0, 2.0])},
            "feature_names": ["source_sampoq"],
            "model_config": {"hidden_channels": 8},
            "dataset_version": "synthetic",
        },
        path,
    )
    checkpoint = load_link_checkpoint(path)
    assert checkpoint["feature_names"] == ["source_sampoq"]
    assert checkpoint["model_config"]["hidden_channels"] == 8
    assert checkpoint["dataset_version"] == "synthetic"


def test_checkpoint_loader_rejects_missing_keys(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save({"model_state_dict": {}}, path)
    with pytest.raises(ValueError, match="missing keys"):
        load_link_checkpoint(path)


def _write_deserialization_marker(marker):
    Path(marker).write_text("Unsafe pickle code executed")
    return {}


class _UnsafeCheckpointPayload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (_write_deserialization_marker, (str(self.marker),))


def test_checkpoint_loader_never_falls_back_to_executable_pickle(tmp_path):
    checkpoint = tmp_path / "untrusted.pt"
    marker = tmp_path / "should-not-exist"
    torch.save({
        "model_state_dict": {}, "feature_names": ["f"], "model_config": {},
        "extra": _UnsafeCheckpointPayload(marker),
    }, checkpoint)
    with pytest.raises((pickle.UnpicklingError, ValueError, RuntimeError)):
        load_link_checkpoint(checkpoint)
    assert not marker.exists(), "Checkpoint loading executed untrusted pickle code"


@pytest.mark.parametrize("payload", [None, [], 5, "not a checkpoint"])
def test_checkpoint_loader_rejects_non_mapping_payload(tmp_path, payload):
    checkpoint = tmp_path / "invalid.pt"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="dictionary"):
        load_link_checkpoint(checkpoint)
