"""Strict local-review contracts for source-backed SEC relationship evidence."""
from __future__ import annotations

from datetime import date
import re
import unicodedata
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EvidenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    @field_validator("*", mode="before")
    @classmethod
    def no_controls(cls, value):
        if isinstance(value, str) and any(unicodedata.category(char).startswith("C") for char in value):
            raise ValueError("Text fields must not contain control characters")
        return value


class SecImportRequest(EvidenceRequest):
    cik: str = Field(strict=True, pattern=r"^[0-9]{1,10}$")
    accession: str = Field(strict=True, pattern=r"^[0-9]{10}-[0-9]{2}-[0-9]{6}$")

    @field_validator("cik")
    @classmethod
    def nonzero_cik(cls, value):
        if int(value) == 0:
            raise ValueError("CIK must identify a nonzero registrant")
        return value.zfill(10)


class PassageSearch(EvidenceRequest):
    term: str = Field(strict=True, min_length=2, max_length=100)
    limit: int = Field(default=10, strict=True, ge=1, le=20)


class EvidenceEntityImportRequest(EvidenceRequest):
    entity_id: str = Field(strict=True, pattern=r"^sampoq:[A-Za-z0-9_.:-]{1,193}$", max_length=200)
    expected_cik: str | None = Field(default=None, strict=True, pattern=r"^[0-9]{1,10}$")

    @field_validator("expected_cik")
    @classmethod
    def normalize_expected_cik(cls, value):
        if value is not None:
            if int(value) == 0:
                raise ValueError("Expected CIK must be a nonzero SEC identifier")
            return value.zfill(10)
        return None


class ObservationCreate(EvidenceRequest):
    filing_id: str = Field(strict=True, pattern=r"^secfiling_[0-9a-f]{64}$")
    passage_id: str = Field(strict=True, pattern=r"^secpass_[0-9a-f]{64}$")
    supplier_name: str = Field(strict=True, min_length=1, max_length=200)
    customer_name: str = Field(strict=True, min_length=1, max_length=200)
    relationship_status: Literal["reported_ongoing", "announced_planned", "terminated", "unknown"]
    scope: str = Field(strict=True, min_length=10, max_length=2000)
    valid_from: str | None = None
    valid_to: str | None = None

    @field_validator("valid_from", "valid_to")
    @classmethod
    def calendar_date(cls, value):
        if value is not None:
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                raise ValueError("Validity dates must be YYYY-MM-DD")
            date.fromisoformat(value)
        return value

    @model_validator(mode="after")
    def ordered_dates_and_names(self):
        if self.valid_from is not None and self.valid_to is not None and self.valid_from > self.valid_to:
            raise ValueError("valid_from must not follow valid_to")
        if " ".join(self.supplier_name.casefold().split()) == " ".join(self.customer_name.casefold().split()):
            raise ValueError("Supplier and customer names must differ")
        return self


class ReviewCreate(EvidenceRequest):
    expected_version: int = Field(strict=True, ge=0)
    decision: Literal["approved", "rejected", "revoked"]
    reviewer: str = Field(strict=True, min_length=2, max_length=200)
    reviewer_kind: Literal["human", "agent"]
    reason: str = Field(strict=True, min_length=10, max_length=2000)
    supplier_entity_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.:-]{1,200}$")
    customer_entity_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.:-]{1,200}$")
    identity_notes: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def approved_identity_basis(self):
        if self.decision == "approved":
            if not self.supplier_entity_id or not self.customer_entity_id:
                raise ValueError("Approval requires explicit existing supplier and customer entity IDs")
            if self.supplier_entity_id == self.customer_entity_id:
                raise ValueError("Supplier and customer entity IDs must differ")
            if self.identity_notes is None or len(self.identity_notes) < 20:
                raise ValueError("Approval requires at least 20 characters explaining the entity mapping")
        elif self.supplier_entity_id is not None or self.customer_entity_id is not None:
            raise ValueError("Only approvals may supply entity mappings")
        return self


class EvidenceOutput(BaseModel):
    """Response allowlist; canonical source text is never whitespace-normalized."""

    model_config = ConfigDict(extra="forbid")


class SecStatusResponse(EvidenceOutput):
    configured: bool
    source: Literal["SEC EDGAR"]
    automatic_approval: Literal[False]
    message: str


class ImportedEvidenceEntity(EvidenceOutput):
    id: str
    name: str
    kind: str
    country: str | None = None
    city: str | None = None
    aliases: list[str] | None = None
    source_dataset: str
    cik: str | None = None
    ml_available: bool | None = None
    evidence_only: bool | None = None


class EvidenceEntityImportResponse(EvidenceOutput):
    entity: ImportedEvidenceEntity
    created: bool
    identity_basis: Literal["canonical_named_sampoq_and_training_index"]
    warnings: list[str]


class FilingMetadata(EvidenceOutput):
    cik: str
    company_name: str
    accession: str
    form: str
    filing_date: str
    report_date: str | None
    acceptance_datetime: str | None = None
    primary_document: str
    source_url: str
    filing_metadata_fetched_at: str


class DiscoveryResponse(EvidenceOutput):
    cik: str
    company_name: str
    source_url: str
    filings: list[FilingMetadata]
    fetched_at: str
    cached: bool
    warnings: list[str]


class PassageResponse(EvidenceOutput):
    id: str = Field(pattern=r"^secpass_[0-9a-f]{64}$")
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=1500)


class FilingResponse(FilingMetadata):
    filing_id: str = Field(pattern=r"^secfiling_[0-9a-f]{64}$")
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    text_truncated: bool
    retrieved_at: str
    passages: list[PassageResponse]
    warnings: list[str]


class ImportedFilingResponse(FilingResponse):
    fetch_cached: bool
    fetch_retrieved_at: str


class PassageSearchResponse(EvidenceOutput):
    filing_id: str
    term: str
    items: list[PassageResponse]
    limit: int
    warnings: list[str]


class ReviewResponse(ReviewCreate):
    model_config = ConfigDict(extra="forbid")
    version: int
    observation_id: str
    review_id: str
    reviewed_at: str


class ObservationPayload(EvidenceOutput):
    observation_id: str
    filing_id: str
    passage_id: str
    supplier_name: str
    customer_name: str
    relationship_status: Literal["reported_ongoing", "announced_planned", "terminated", "unknown"]
    scope: str
    valid_from: str | None
    valid_to: str | None
    evidence: str
    source_url: str
    source_published_on: str
    retrieved_at: str
    content_sha256: str
    acceptance_datetime: str | None = None
    filer_context_role: Literal["supplier", "customer"] | None
    created_at: str


class ObservationResponse(ObservationPayload):
    version: int
    review_status: Literal["pending", "approved", "rejected", "revoked"]
    reviews: list[ReviewResponse]


class ReviewedRelationship(ObservationPayload):
    source_id: str
    source_name: str | None
    source_kind: str | None
    source_country: str | None
    target_id: str
    target_name: str | None
    target_kind: str | None
    target_country: str | None
    review: ReviewResponse
    validity_status: Literal["stated_interval", "current_contract_validity_unknown"]
    relationship_basis: Literal["reviewed_sec_disclosure"]


Item = TypeVar("Item")


class EvidencePage(EvidenceOutput, Generic[Item]):
    items: list[Item]
    limit: int
    offset: int


class RelationshipsResponse(EvidencePage[ReviewedRelationship]):
    generated_at: str
    view: Literal["reviewed_sec_disclosures"]
    warnings: list[str]


class EvidenceNode(EvidenceOutput):
    id: str
    name: str | None
    kind: str | None
    country: str | None


class EvidenceGraphResponse(EvidenceOutput):
    nodes: list[EvidenceNode]
    edges: list[ReviewedRelationship]
    generated_at: str
    view: Literal["reviewed_sec_disclosures"]
    warnings: list[str]
