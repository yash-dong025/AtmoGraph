from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator
from ml.inference.predict import LinkPredictionRecord, validate_entity_id


class DisruptionKind(str, Enum):
    flood = "FLOOD"
    strike = "STRIKE"
    port_closure = "PORT_CLOSURE"
    fire = "FIRE"
    earthquake = "EARTHQUAKE"
    transport_delay = "TRANSPORT_DELAY"
    other = "OTHER"


class DisruptionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=100)
    entity_id: str
    kind: DisruptionKind
    severity: str = Field(pattern=r"^(LOW|MEDIUM|HIGH|CRITICAL)$")
    description: str = Field(min_length=1, max_length=2000)
    observed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    risk_score: float = Field(ge=0, le=100)


class PredictionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=100)
    entity_id: str
    horizon_days: int = Field(ge=1, le=365)
    predicted_delay_days: float = Field(ge=0)
    risk_score: float = Field(ge=0, le=100)
    model_name: str = Field(min_length=1, max_length=100)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class LinkPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str = Field(min_length=1, max_length=200)
    target_id: str = Field(min_length=1, max_length=200)

    @field_validator("source_id", "target_id")
    @classmethod
    def valid_entity_id(cls, value: str) -> str:
        return validate_entity_id(value)

    @model_validator(mode="after")
    def source_and_target_must_differ(self):
        if self.source_id == self.target_id:
            raise ValueError("source_id and target_id must be different")
        return self


class LinkPredictionResponse(BaseModel):
    """Experimental model output, separate from caller-supplied risk records."""

    model_config = ConfigDict(extra="forbid", strict=True)
    task: Literal["link_prediction"]
    source_id: str
    target_id: str
    link_score: float = Field(ge=0, le=1, allow_inf_nan=False)
    score_type: Literal["model_score"]
    score_semantics: str = Field(min_length=1)
    probability_calibrated: Literal[False]
    prediction_status: Literal["experimental"]
    source: dict[str, Any]
    target: dict[str, Any]
    model: dict[str, Any]
    warnings: list[str]

    @model_validator(mode="after")
    def valid_ml_record(self):
        LinkPredictionRecord(**self.model_dump()).validate()
        return self
