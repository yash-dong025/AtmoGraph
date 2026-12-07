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

