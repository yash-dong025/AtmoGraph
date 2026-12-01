"""Adapter from the backend API to the local ML link-prediction predictor.

The ML graph uses namespaced research node IDs (``sampoq:*``, ``icsplc:*``,
``anonnet:*``). These are intentionally not mapped onto the backend demo entity
IDs. Unknown IDs are rejected instead of receiving a fabricated score.

This module never derives disruption-risk scores or delay forecasts from a link
score. Those tasks remain unsupported until verified labels and a dedicated
model exist.
"""

from __future__ import annotations

import os
import logging
from functools import lru_cache
from pathlib import Path
from app.models.integration_models import LinkPredictionResponse
from ml.inference.predict import validate_entity_id

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = Path(
    os.getenv(
        "ML_LINK_CHECKPOINT",
        str(PROJECT_ROOT / "ml" / "experiments" / "graphsage_link_prediction" / "checkpoint.pt"),
    )
)


class MlInferenceError(Exception):
    """Base class for adapter errors translated to HTTP responses."""


class MlInferenceUnavailable(MlInferenceError):
    """The checkpoint, ML dependencies, or graph context are unavailable."""


class UnknownMlNode(MlInferenceError):
    """A requested node ID is not present in the ML graph."""


class InvalidMlRequest(MlInferenceError):
    """The scan request is invalid for the link-prediction model."""


class InvalidMlResponse(MlInferenceError):
    """The predictor returned a record that violates the public contract."""


@lru_cache(maxsize=1)
def get_predictor(checkpoint_path: str = str(DEFAULT_CHECKPOINT)):
    try:
        from ml.inference.link_predictor import LinkPredictionPredictor
        from ml.inference.predict import CheckpointUnavailableError
    except Exception as exc:  # pragma: no cover - depends on optional ML deps
        raise MlInferenceUnavailable(
            "ML inference dependencies are unavailable; no score was generated."
        ) from exc

    path = Path(checkpoint_path)
    if not path.is_file():
        raise MlInferenceUnavailable(
            f"Link-prediction checkpoint is unavailable: {path}. No score was generated."
        )
    try:
        return LinkPredictionPredictor(path)
    except CheckpointUnavailableError as exc:
        raise MlInferenceUnavailable(str(exc)) from exc
    except Exception as exc:
        raise MlInferenceUnavailable(
            f"Link-prediction predictor could not be initialized: {exc}. "
            "No score was generated."
        ) from exc


def reset_predictor_cache() -> None:
    get_predictor.cache_clear()


def predict_link(source_id: str, target_id: str) -> dict:
    try:
        validate_entity_id(source_id, "source_id")
        validate_entity_id(target_id, "target_id")
        if source_id == target_id:
            raise ValueError("source_id and target_id must be different")
    except ValueError as exc:
        raise InvalidMlRequest(str(exc)) from exc

    try:
        from ml.inference.link_predictor import UnknownNodeError
        from ml.inference.predict import InvalidModelOutputError
    except Exception as exc:  # pragma: no cover - depends on optional ML deps
        raise MlInferenceUnavailable(
            "ML inference dependencies are unavailable; no score was generated."
        ) from exc

    try:
        predictor = get_predictor()
        record = predictor.score_pair(source_id, target_id)
    except UnknownNodeError as exc:
        raise UnknownMlNode(str(exc)) from exc
    except InvalidModelOutputError as exc:
        raise InvalidMlResponse(str(exc)) from exc
    except MlInferenceUnavailable:
        raise
    except Exception as exc:
        logger.exception("Link-prediction scoring failed")
        raise MlInferenceUnavailable(
            "Link-prediction scoring failed. No score was generated."
        ) from exc

    try:
        response = LinkPredictionResponse.model_validate(record)
        if response.source_id != source_id or response.target_id != target_id:
            raise ValueError("Returned entity IDs do not match the requested pair")
        return response.model_dump()
    except (TypeError, ValueError) as exc:
        raise InvalidMlResponse(
            f"Predictor returned an invalid link-prediction record: {exc}"
        ) from exc
