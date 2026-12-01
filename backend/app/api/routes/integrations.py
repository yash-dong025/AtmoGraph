import logging
from fastapi import APIRouter, HTTPException
from pydantic import ValidationError
from app.models.integration_models import (
    DisruptionCreate,
    LinkPredictionRequest,
    LinkPredictionResponse,
    PredictionCreate,
)
from app.repositories import graph_repository as repo
from app.services import ml_inference_service
from app.services.graph_service import ensure_entity

router = APIRouter(prefix="/api/v1", tags=["Team Integrations"])
logger = logging.getLogger(__name__)


@router.post("/disruptions", status_code=201)
def post_disruption(payload: DisruptionCreate):
    ensure_entity(payload.entity_id)
    rows = repo.record_disruption(payload.model_dump(mode="json"))
    return rows[0] if rows else {"detail": "Already recorded"}


@router.post("/predictions", status_code=201)
def post_prediction(payload: PredictionCreate):
    ensure_entity(payload.entity_id)
    rows = repo.record_prediction(payload.model_dump(mode="json"))
    return rows[0] if rows else {"detail": "Already recorded"}


@router.get("/predictions/{entity_id}")
def get_predictions(entity_id: str):
    ensure_entity(entity_id)
    return [row["prediction"] for row in repo.predictions(entity_id)]


@router.post(
    "/link-predictions",
    response_model=LinkPredictionResponse,
    responses={
        404: {"description": "Unknown source or target ML entity"},
        502: {"description": "Invalid model output"},
        503: {"description": "Model inference unavailable"},
    },
)
def post_link_prediction(payload: LinkPredictionRequest):
    try:
        return LinkPredictionResponse.model_validate(
            ml_inference_service.predict_link(payload.source_id, payload.target_id)
        )
    except ml_inference_service.UnknownMlNode as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except ml_inference_service.InvalidMlRequest as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    except ml_inference_service.MlInferenceUnavailable as exc:
        raise HTTPException(503, detail=str(exc)) from exc
    except ml_inference_service.InvalidMlResponse as exc:
        raise HTTPException(502, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(502, detail="Invalid link-prediction response; no score was returned.") from exc
    except Exception as exc:
        logger.exception("ML adapter failed")
        raise HTTPException(503, detail="ML adapter failed; no score was generated.") from exc
