export type EntityKind = 'COMPANY' | 'SUPPLIER' | 'MANUFACTURER' | 'PORT' | 'WAREHOUSE' | 'RETAILER';

export type RelationKind = 'SUPPLIES_TO' | 'SHIPS_TO' | 'DISTRIBUTES_TO';

export type DisruptionSeverity = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';

export type DisruptionKind =
  | 'FLOOD'
  | 'STRIKE'
  | 'PORT_CLOSURE'
  | 'FIRE'
  | 'EARTHQUAKE'
  | 'TRANSPORT_DELAY'
  | 'OTHER';

export interface Entity {
  id: string;
  name: string;
  kind: EntityKind;
  country: string;
  city?: string | null;
  risk_score: number;
}

export interface Relationship {
  source_id: string;
  target_id: string;
  kind: RelationKind;
  transit_days: number;
}

export interface GraphNode {
  id: string;
  name: string;
  kind: EntityKind;
  country: string | null;
  city?: string;
  risk_score?: number | null;
  source_dataset?: string;
  ml_available?: boolean;
}

export interface GraphEdge {
  source: string;
  target: string;
  kind: RelationKind;
  transit_days: number | null;
  confidence?: number | null;
  source_dataset?: string;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface DownstreamNode {
  entity_id: string;
  name: string;
  kind: EntityKind;
  country: string | null;
  hops: number;
  path: string[];
}

export interface DownstreamResponse {
  source_id: string;
  max_hops: number;
  downstream: DownstreamNode[];
}

export interface DisruptionEvent {
  id: string;
  entity_id: string;
  kind: DisruptionKind;
  severity: DisruptionSeverity;
  description: string;
  observed_at: string;
  risk_score: number;
}

export interface PredictionRecord {
  id: string;
  entity_id: string;
  horizon_days: number;
  predicted_delay_days: number;
  risk_score: number;
  model_name: string;
  generated_at: string;
}

export interface LinkPredictionRequest {
  source_id: string;
  target_id: string;
}

// Experimental link scores are not calibrated risk or delay predictions.
export interface LinkPredictionResponse extends LinkPredictionRequest {
  task: 'link_prediction';
  link_score: number;
  score_type: 'model_score';
  score_semantics: string;
  probability_calibrated: false;
  prediction_status: 'experimental';
  source: { id: string; [key: string]: unknown };
  target: { id: string; [key: string]: unknown };
  model: { name: string; version: string; [key: string]: unknown };
  warnings: string[];
}

export interface HealthStatus {
  status: string;
  database: string;
}

export interface NewsArticle {
  article_id?: string;
  title: string;
  description: string;
  source: string;
  url: string;
  source_type: 'manual' | 'rss' | 'mock';
  published_at?: string | null;
  ingested_at?: string;
}

export interface NewsIngestionResponse {
  status: 'success' | 'partial' | 'failed';
  source: 'rss';
  total_fetched: number;
  total_saved: number;
  duplicates_skipped: number;
  invalid_articles: number;
  feeds_successful: number;
  feeds_failed: number;
  errors: string[];
  started_at: string;
  finished_at: string;
}

export interface RecentNewsAnalysisResponse {
  status: 'success' | 'partial' | 'failed';
  analysis: { requested: number; analyzed: number; failed: number; deferred: number; signals_detected: number };
  finished_at: string;
  cached: boolean;
  errors: { article_id: string; status_code: number; message: string }[];
  warnings: string[];
}

export interface NewsSignal {
  id: string;
  kind: string;
  evidence: string;
  verification_status: 'unverified';
  detection_method: string;
  entity_ids: string[];
  title?: string;
  article_id?: string;
  url?: string;
  source?: string;
  source_type?: string;
  published_at?: string | null;
}

export interface NewsAnalysis {
  article_id: string;
  nlp_status: 'stored';
  graph_status: 'committed';
  analysis_revision: string;
  article: NewsArticle;
  annotation: {
    model_name: string;
    entity_count: number;
    entities: {text: string; normalized_name: string; entity_type: string; extraction_method: string}[];
  };
  matches: {name: string; status: string; matched_entity_id: string | null; matched_name?: string;
    suggestions: {id: string; name: string; similarity?: number}[]}[];
  matched_entity_ids: string[];
  signals: NewsSignal[];
  warnings: string[];
}


export type LiveSource = 'rss' | 'sec';
export interface LiveIssuerStatus {
  cik: string;
  company_name: string | null;
  state: 'success' | 'partial' | 'failed' | 'disabled';
  fetched_at: string | null;
  cached: boolean;
  filings_seen: number;
  filings_imported: number;
  filings_unchanged: number;
  errors: string[];
  warnings: string[];
}
export interface LiveSourceStatus {
  state: 'disabled' | 'waiting' | 'running' | 'success' | 'partial' | 'failed';
  interval_seconds: number;
  last_attempt_at: string | null;
  last_success_at: string | null;
  next_check_at: string | null;
  counters: Record<string, number>;
  errors: string[];
  warnings: string[];
  issuers: LiveIssuerStatus[];
}
export interface LiveDataStatus {
  enabled: boolean;
  leader_active: boolean;
  started_at: string | null;
  updated_at: string | null;
  running: boolean;
  pending_sources: LiveSource[];
  rss: LiveSourceStatus;
  sec: LiveSourceStatus;
  warnings: string[];
}
export interface QueuedLiveRefresh {
  status: 'queued';
  sources: LiveSource[];
  queued_at: string;
}
export interface SupplierReview {
  expected_version: number;
  decision: 'approved' | 'rejected' | 'revoked';
  reviewer: string;
  reviewer_kind: 'human' | 'agent';
  reason: string;
  supplier_entity_id: string | null;
  customer_entity_id: string | null;
  identity_notes: string | null;
  version: number;
  observation_id: string;
  review_id: string;
  reviewed_at: string;
}
export interface SupplierObservation {
  observation_id: string;
  filing_id: string;
  passage_id: string;
  supplier_name: string;
  customer_name: string;
  relationship_status: 'reported_ongoing' | 'announced_planned' | 'terminated' | 'unknown';
  scope: string;
  valid_from: string | null;
  valid_to: string | null;
  evidence: string;
  source_url: string;
  source_published_on: string;
  retrieved_at: string;
  content_sha256: string;
  acceptance_datetime: string | null;
  filer_context_role: 'supplier' | 'customer' | null;
  created_at: string;
  version: number;
  review_status: 'pending' | 'approved' | 'rejected' | 'revoked';
  reviews: SupplierReview[];
}
export interface ReviewedSupplierRelationship extends Omit<SupplierObservation, 'version' | 'review_status' | 'reviews'> {
  source_id: string;
  source_name: string | null;
  source_kind: EntityKind | null;
  source_country: string | null;
  target_id: string;
  target_name: string | null;
  target_kind: EntityKind | null;
  target_country: string | null;
  review: SupplierReview;
  validity_status: 'stated_interval' | 'current_contract_validity_unknown';
  relationship_basis: 'reviewed_sec_disclosure';
}
export interface SupplierEvidenceGraph {
  nodes: { id: string; name: string | null; kind: EntityKind | null; country: string | null }[];
  edges: ReviewedSupplierRelationship[];
  generated_at: string;
  view: 'reviewed_sec_disclosures';
  warnings: string[];
}
export interface SECFiling {
  cik: string;
  company_name: string;
  accession: string;
  form: string;
  filing_date: string;
  report_date: string | null;
  acceptance_datetime: string | null;
  primary_document: string;
  source_url: string;
  filing_metadata_fetched_at: string;
  filing_id: string;
  content_sha256: string;
  text_sha256: string;
  text_truncated: boolean;
  retrieved_at: string;
  passages: { id: string; start_char: number; end_char: number; text: string }[];
  warnings: string[];
}
export interface EvidencePage<T> {
  items: T[];
  limit: number;
  offset: number;
}
