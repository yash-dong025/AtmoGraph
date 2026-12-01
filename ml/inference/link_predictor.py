"""Checkpoint-backed inference for directed supplier/customer link prediction.

This module is HTTP-free. It rebuilds the graph feature context used by the
checkpoint, validates the checkpoint feature contract and node IDs, and scores
directed pairs. It never returns a disruption-risk score, delay forecast, or a
calibrated probability.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from ml.inference.predict import (
    DEFAULT_WARNINGS,
    InvalidModelOutputError,
    build_link_prediction_record,
    load_link_checkpoint,
    validate_entity_id,
)
from ml.models.gcn_model import build_gnn
from ml.models.phase2_graphsage import AtmoGraphSAGESourceCat
from ml.training.phase2_utils import (
    SOURCE_ORDER,
    Phase2Data,
    load_phase2_data,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

STANDARD_MODEL_TYPES = {"sage", "graphsage", "atmographsage"}
CATEGORICAL_MODEL_TYPES = {"sage_cat", "atmographsagesourcecat"}


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint cannot be applied to the current graph features."""


class UnknownNodeError(KeyError):
    """Raised when a requested node ID is not present in the graph."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else self.__class__.__name__


def portable_path(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def resolve_node_index(node_ids: list[str], node_id: str) -> int:
    validate_entity_id(node_id)
    try:
        return node_ids.index(node_id)
    except ValueError as exc:
        raise UnknownNodeError(
            f"Unknown node_id: {node_id}. No score was generated."
        ) from exc


def checkpoint_model_type(checkpoint: dict[str, Any]) -> str:
    model_config = checkpoint.get("model_config", {})
    raw = (
        checkpoint.get("model_type")
        or checkpoint.get("model_name")
        or model_config.get("model_class")
        or model_config.get("model")
        or ""
    )
    return str(raw).strip()


def is_categorical_checkpoint(checkpoint: dict[str, Any]) -> bool:
    return checkpoint_model_type(checkpoint).lower() in CATEGORICAL_MODEL_TYPES


def validate_checkpoint_contract(
    checkpoint: dict[str, Any],
    feature_names: list[str],
    categorical_cardinalities: list[int] | None,
) -> None:
    expected_features = list(checkpoint.get("feature_names", []))
    if not expected_features:
        raise CheckpointCompatibilityError(
            "Checkpoint does not declare its ordered feature names."
        )
    if feature_names != expected_features:
        raise CheckpointCompatibilityError(
            "Feature names do not match the checkpoint. "
            f"Expected {len(expected_features)} features, built {len(feature_names)}."
        )
    model_config = checkpoint.get("model_config", {})
    in_channels = int(model_config.get("in_channels", -1))
    if in_channels != len(feature_names):
        raise CheckpointCompatibilityError(
            f"Checkpoint expects {in_channels} input channels, built {len(feature_names)}."
        )
    if is_categorical_checkpoint(checkpoint):
        expected_cardinalities = list(checkpoint.get("categorical_cardinalities") or [])
        if not expected_cardinalities:
            raise CheckpointCompatibilityError(
                "Categorical checkpoint is missing categorical_cardinalities."
            )
        if categorical_cardinalities is None:
            raise CheckpointCompatibilityError(
                "Checkpoint requires categorical inputs but none were built."
            )
        if list(categorical_cardinalities) != expected_cardinalities:
            raise CheckpointCompatibilityError(
                "Categorical cardinalities do not match the checkpoint. "
                f"Expected {expected_cardinalities}, built {list(categorical_cardinalities)}."
            )


def build_features(
    data: Phase2Data, checkpoint: dict[str, Any]
) -> tuple[np.ndarray, list[str]]:
    feature_names = list(checkpoint.get("feature_names", []))
    name_to_index = {name: index for index, name in enumerate(data.feature_names)}
    missing = [name for name in feature_names if name not in name_to_index]
    if missing:
        raise CheckpointCompatibilityError(
            "Checkpoint features are missing from the current graph: "
            f"{missing[:10]}{'...' if len(missing) > 10 else ''}"
        )
    indices = np.array([name_to_index[name] for name in feature_names], dtype=np.int64)
    x = np.asarray(data.x[:, indices], dtype=np.float32)
    if not np.isfinite(x).all():
        raise CheckpointCompatibilityError(
            "Checkpoint features contain non-finite values; no score was generated."
        )
    return x, feature_names


class LinkPredictionPredictor:
    """Local checkpoint-backed directed link scorer."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        data: Phase2Data | None = None,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint = load_link_checkpoint(self.checkpoint_path)
        raw_protocol = str(
            self.checkpoint.get("protocol") or "original_random_split"
        )
        if raw_protocol not in {"original_random_split", "original", "A"}:
            raise CheckpointCompatibilityError(
                f"Checkpoint protocol {raw_protocol!r} requires a protocol-specific "
                "graph context that this adapter does not rebuild."
            )
        self.protocol_name = "original_random_split"
        self.device = torch.device(device)
        # Original training uses the persisted seed-42 edge split independently
        # of its optimization seed. Phase 2 Protocol A regenerates its split.
        context_seed = int(self.checkpoint.get("seed", 42)) if raw_protocol == "A" else 42
        self.data = (
            data
            if data is not None
            else load_phase2_data(seed=context_seed)
        )
        self.node_ids = list(self.data.node_ids)
        if len(set(self.node_ids)) != len(self.node_ids):
            raise CheckpointCompatibilityError("Graph node IDs are not unique.")
        self.node_index = {node_id: index for index, node_id in enumerate(self.node_ids)}

        self.x_np, self.feature_names = build_features(self.data, self.checkpoint)
        self.categorical = is_categorical_checkpoint(self.checkpoint)
        self.categorical_cardinalities = (
            [int(value) for value in self.data.cat_cardinalities]
            if self.categorical
            else []
        )
        validate_checkpoint_contract(
            self.checkpoint,
            self.feature_names,
            self.categorical_cardinalities if self.categorical else None,
        )

        self.x = torch.from_numpy(self.x_np).float().to(self.device)
        self.x_cat = torch.from_numpy(self.data.x_cat).long().to(self.device)
        self.source_id = torch.from_numpy(self.data.source_ids).long().to(self.device)
        split = self.data.original_split
        if raw_protocol != "A" and "split" in self.data.edge_df:
            split = self.data.edge_df["split"].to_numpy()
        train_mask = np.asarray(split, dtype=object) == "train"
        self.train_edge_index = torch.from_numpy(
            self.data.edge_index[:, train_mask]
        ).long().to(self.device)
        self.model = self._build_model()
        self.model.load_state_dict(self.checkpoint["model_state_dict"], strict=True)
        self.model.eval()
        self._embeddings: torch.Tensor | None = None

    def _build_model(self) -> torch.nn.Module:
        model_config = self.checkpoint["model_config"]
        model_key = checkpoint_model_type(self.checkpoint).lower()
        if model_key in CATEGORICAL_MODEL_TYPES:
            model = AtmoGraphSAGESourceCat(
                in_channels=len(self.feature_names),
                cardinalities=self.categorical_cardinalities,
                source_count=len(SOURCE_ORDER),
                categorical_dim=int(model_config.get("categorical_dim_per_field", 16)),
                hidden_channels=int(model_config["hidden_channels"]),
                out_channels=int(model_config["out_channels"]),
                dropout=float(model_config["dropout"]),
            )
        elif model_key in STANDARD_MODEL_TYPES:
            model = build_gnn(
                "sage",
                in_channels=len(self.feature_names),
                hidden_channels=int(model_config["hidden_channels"]),
                out_channels=int(model_config["out_channels"]),
                dropout=float(model_config["dropout"]),
            )
        else:
            raise CheckpointCompatibilityError(
                f"Unsupported checkpoint model type: {model_key!r}"
            )
        return model.to(self.device)

    def _encode(self) -> torch.Tensor:
        if self._embeddings is None:
            with torch.no_grad():
                if self.categorical:
                    self._embeddings = self.model.encode(
                        self.x,
                        self.train_edge_index,
                        self.x_cat,
                        self.source_id,
                    )
                else:
                    self._embeddings = self.model.encode(
                        self.x, self.train_edge_index
                    )
        return self._embeddings

    def _node_metadata(self, node_id: str) -> dict[str, Any]:
        index = self.node_index[node_id]
        metadata: dict[str, Any] = {
            "id": node_id,
            "node_index": index,
            "source_dataset": str(self.data.node_sources[index]),
            "has_embedding": bool(self.data.emb_mask[index]),
        }
        if self.data.x_cat.shape[1] >= 3:
            metadata["country_code"] = int(self.data.x_cat[index, 0])
            metadata["industry_code"] = int(self.data.x_cat[index, 1])
            metadata["product_category_code"] = int(self.data.x_cat[index, 2])
        return metadata

    def _model_metadata(self) -> dict[str, Any]:
        model_config = self.checkpoint["model_config"]
        model_key = checkpoint_model_type(self.checkpoint)
        seed = int(self.checkpoint.get("seed", 42))
        return {
            "name": "GraphSAGE",
            "type": model_key or "AtmoGraphSAGE",
            "version": f"{model_key or 'GraphSAGE'}:link_prediction:seed{seed}",
            "dataset_version": self.checkpoint.get("dataset_version", "unknown"),
            "protocol": self.protocol_name,
            "feature_config": self.checkpoint.get("feature_config"),
            "checkpoint_path": portable_path(self.checkpoint_path),
            "threshold": self.checkpoint.get("threshold"),
            "feature_dim": len(self.feature_names),
            "categorical_cardinalities": self.categorical_cardinalities,
            "hidden_channels": int(model_config.get("hidden_channels", 64)),
            "out_channels": int(model_config.get("out_channels", 32)),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "task": "link_prediction",
            "score_type": "model_score",
            "probability_calibrated": False,
            "node_count": len(self.node_ids),
            "model": self._model_metadata(),
            "warnings": list(DEFAULT_WARNINGS),
        }

    def score_pair(self, source_id: str, target_id: str) -> dict[str, Any]:
        return self.score_pairs([(source_id, target_id)])[0]

    def score_pairs(self, pairs: Iterable[tuple[str, str]]) -> list[dict[str, Any]]:
        pair_list = list(pairs)
        if not pair_list:
            return []
        indices: list[tuple[int, int]] = []
        for source_id, target_id in pair_list:
            validate_entity_id(source_id, "source_id")
            validate_entity_id(target_id, "target_id")
            if source_id == target_id:
                raise ValueError("source_id and target_id must be different")
            source_index = self.node_index.get(source_id)
            target_index = self.node_index.get(target_id)
            if source_index is None:
                raise UnknownNodeError(
                    f"Unknown source node_id: {source_id}. No score was generated."
                )
            if target_index is None:
                raise UnknownNodeError(
                    f"Unknown target node_id: {target_id}. No score was generated."
                )
            indices.append((source_index, target_index))

        embeddings = self._encode()
        pair_index = torch.tensor(
            np.asarray(indices, dtype=np.int64).T, dtype=torch.long, device=self.device
        )
        with torch.no_grad():
            logits = self.model.decode(embeddings, pair_index)
        if (
            not isinstance(logits, torch.Tensor)
            or logits.shape != (len(pair_list),)
            or not logits.is_floating_point()
            or not torch.isfinite(logits).all().item()
        ):
            raise InvalidModelOutputError(
                "Model must return one finite logit per pair. No score was generated."
            )
        scores = torch.sigmoid(logits.detach().cpu()).numpy()
        model_metadata = self._model_metadata()
        records = []
        for (source_id, target_id), score in zip(pair_list, scores):
            records.append(
                build_link_prediction_record(
                    source_id=source_id,
                    target_id=target_id,
                    link_score=float(score),
                    source=self._node_metadata(source_id),
                    target=self._node_metadata(target_id),
                    model_name=model_metadata["name"],
                    model_version=model_metadata["version"],
                    model_type=model_metadata["type"],
                    dataset_version=model_metadata["dataset_version"],
                    protocol=model_metadata["protocol"],
                    feature_config=model_metadata["feature_config"],
                    checkpoint_path=model_metadata["checkpoint_path"],
                )
            )
        return records


__all__ = [
    "CheckpointCompatibilityError",
    "LinkPredictionPredictor",
    "UnknownNodeError",
    "build_features",
    "checkpoint_model_type",
    "is_categorical_checkpoint",
    "portable_path",
    "resolve_node_index",
    "validate_checkpoint_contract",
]
