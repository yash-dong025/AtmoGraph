import axios from 'axios';
import type {
  Entity,
  Relationship,
  GraphData,
  DownstreamResponse,
  DisruptionEvent,
  PredictionRecord,
  HealthStatus,
} from '../types/api';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

const client = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 10000,
});

export const apiService = {
  // Health
  checkHealth: async (): Promise<HealthStatus> => {
    const response = await client.get<HealthStatus>('/health');
    return response.data;
  },

  // Graph Explorer
  getGraph: async (limit: number = 500): Promise<GraphData> => {
    const response = await client.get<GraphData>(`/api/v1/graph?limit=${limit}`);
    return response.data;
  },

  // Downstream Ripple Effect
  getDownstream: async (entityId: string, maxHops: number = 3, limit: number = 100): Promise<DownstreamResponse> => {
    const response = await client.get<DownstreamResponse>(
      `/api/v1/graph/downstream/${encodeURIComponent(entityId)}?max_hops=${maxHops}&limit=${limit}`
    );
    return response.data;
  },

  // Entity Management
  createEntity: async (entity: Entity): Promise<Entity> => {
    const response = await client.post<Entity>('/api/v1/entities', entity);
    return response.data;
  },

  getEntity: async (entityId: string): Promise<Entity> => {
    const response = await client.get<Entity>(`/api/v1/entities/${encodeURIComponent(entityId)}`);
    return response.data;
  },

  // Relationship Management
  createRelationship: async (relation: Relationship): Promise<Relationship> => {
    const response = await client.post<Relationship>('/api/v1/relationships', relation);
    return response.data;
  },

  // Disruption Events (from Member 2 NLP)
  postDisruption: async (disruption: DisruptionEvent): Promise<DisruptionEvent> => {
    const response = await client.post<DisruptionEvent>('/api/v1/disruptions', disruption);
    return response.data;
  },

  // Predictions (from Member 3 ML)
  postPrediction: async (prediction: PredictionRecord): Promise<PredictionRecord> => {
    const response = await client.post<PredictionRecord>('/api/v1/predictions', prediction);
    return response.data;
  },

  getPredictions: async (entityId: string): Promise<PredictionRecord[]> => {
    const response = await client.get<PredictionRecord[]>(`/api/v1/predictions/${encodeURIComponent(entityId)}`);
    return response.data;
  },
};

