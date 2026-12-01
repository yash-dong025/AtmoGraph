from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator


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
    """Actual ML task: supplier/customer link inference, not disruption risk."""

    model_config = ConfigDict(extra="forbid", strict=True)
    source_id: str = Field(min_length=1, max_length=200)
    target_id: str = Field(min_length=1, max_length=200)

    @field_validator("source_id", "target_id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not value.isprintable() or any(char.isspace() for char in value):
            raise ValueError("Node ID cannot contain whitespace or control characters")
        return value

    @model_validator(mode="after")
    def distinct_nodes(self):
        if self.source_id == self.target_id:
            raise ValueError("Source and target node IDs must differ")
        return self


class LinkPredictionResponse(BaseModel):
    """Strict contract for Member 3's experimental GraphSAGE link scorer."""

    model_config = ConfigDict(extra="forbid", strict=True)
    source_id: str
    target_id: str
    link_score: float = Field(ge=0, le=1, allow_inf_nan=False)
    source: dict[str, Any]
    target: dict[str, Any]
    model: dict[str, Any]
    task: Literal["link_prediction"]
    score_type: Literal["model_score"]
    score_semantics: str = Field(min_length=1)
    probability_calibrated: Literal[False]
    prediction_status: Literal["experimental"]
    warnings: list[str]

    @model_validator(mode="after")
    def check_contract(self):
        if self.source_id == self.target_id:
            raise ValueError("Source and target must differ")
        if self.source.get("id") != self.source_id:
            raise ValueError("source.id must equal source_id")
        if self.target.get("id") != self.target_id:
            raise ValueError("target.id must equal target_id")
        if not self.model.get("name") or not self.model.get("version"):
            raise ValueError("Model must include name and version")
        return self
