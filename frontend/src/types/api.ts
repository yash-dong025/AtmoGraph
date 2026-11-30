export type EntityKind = 'SUPPLIER' | 'MANUFACTURER' | 'PORT' | 'WAREHOUSE' | 'RETAILER';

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
  country: string;
  city?: string;
  risk_score: number;
}

export interface GraphEdge {
  source: string;
  target: string;
  kind: RelationKind;
  transit_days: number;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface DownstreamNode {
  id: string;
  name: string;
  kind: EntityKind;
  country: string;
  hops: number;
  risk_score: number;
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

export interface HealthStatus {
  status: string;
  database: string;
}

