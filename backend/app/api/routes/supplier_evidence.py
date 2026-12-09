"""Local SEC discovery and explicitly reviewed relationship evidence APIs."""
from fastapi import APIRouter, Path, Query

from app.models.supplier_evidence_models import (
    DiscoveryResponse, EvidenceEntityImportRequest, EvidenceEntityImportResponse,
    EvidenceGraphResponse, EvidencePage, FilingResponse,
    ImportedFilingResponse, ObservationCreate, ObservationResponse, PassageSearch,
    PassageResponse, PassageSearchResponse, RelationshipsResponse, ReviewCreate, SecImportRequest,
    SecStatusResponse,
)
from app.services import supplier_evidence_service as service

router = APIRouter(prefix="/api/v1/supplier-evidence", tags=["SEC supplier evidence"])


@router.get("/sec/status", response_model=SecStatusResponse)
def sec_status():
    return service.sec_status()


@router.post("/entities/import", response_model=EvidenceEntityImportResponse)
def import_evidence_entity(payload: EvidenceEntityImportRequest):
    return service.import_evidence_entity(payload.model_dump(mode="json"))


@router.get("/sec/companies/{cik}/filings", response_model=DiscoveryResponse)
def discover_filings(cik: str = Path(pattern=r"^[0-9]{1,10}$"), limit: int = Query(3, ge=1, le=3),
                     forms: str | None = Query(None, max_length=100)):
    return service.discover_filings(cik, limit, forms)


@router.post("/sec/filings/import", response_model=ImportedFilingResponse)
def import_filing(payload: SecImportRequest):
    return service.import_filing(payload.model_dump(mode="json"))


@router.get("/filings", response_model=EvidencePage[FilingResponse])
def list_filings(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    return service.list_filings(limit, offset)


@router.get("/filings/{filing_id}", response_model=FilingResponse)
def get_filing(filing_id: str = Path(pattern=r"^secfiling_[0-9a-f]{64}$")):
    return service.get_filing(filing_id)


@router.post("/filings/{filing_id}/passages/search", response_model=PassageSearchResponse)
def search_passages(payload: PassageSearch, filing_id: str = Path(pattern=r"^secfiling_[0-9a-f]{64}$")):
    return service.search_passages(filing_id, payload.model_dump(mode="json"))


@router.get("/filings/{filing_id}/passages/{passage_id}", response_model=PassageResponse)
def get_passage(filing_id: str = Path(pattern=r"^secfiling_[0-9a-f]{64}$"),
                passage_id: str = Path(pattern=r"^secpass_[0-9a-f]{64}$")):
    return service.get_passage(filing_id, passage_id)


@router.post("/observations", response_model=ObservationResponse)
def create_observation(payload: ObservationCreate):
    return service.create_observation(payload.model_dump(mode="json"))


@router.get("/observations", response_model=EvidencePage[ObservationResponse])
def list_observations(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    return service.list_observations(limit, offset)


@router.get("/observations/{observation_id}", response_model=ObservationResponse)
def get_observation(observation_id: str = Path(pattern=r"^secobs_[0-9a-f]{64}$")):
    return service.get_observation(observation_id)


@router.post("/observations/{observation_id}/reviews", response_model=ObservationResponse)
def review_observation(payload: ReviewCreate, observation_id: str = Path(pattern=r"^secobs_[0-9a-f]{64}$")):
    return service.review_observation(observation_id, payload.model_dump(mode="json"))


@router.get("/relationships", response_model=RelationshipsResponse)
def list_relationships(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
    return service.list_relationships(limit, offset)


@router.get("/graph", response_model=EvidenceGraphResponse)
def evidence_graph(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
    return service.evidence_graph(limit, offset)
