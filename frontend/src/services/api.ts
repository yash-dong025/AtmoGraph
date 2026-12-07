import axios from 'axios';
import type {
  Entity,
  Relationship,
  GraphData,
  DownstreamResponse,
  DisruptionEvent,
  PredictionRecord,
  LinkPredictionRequest,
  LinkPredictionResponse,
  HealthStatus,
  NewsArticle, NewsAnalysis, NewsSignal,
} from '../types/api';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

const client = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 90000,
});

export const apiService = {
  getNews: async (): Promise<{items: NewsArticle[]; total: number}> => (await client.get('/api/v1/news?limit=200')).data,
  getSignals: async (): Promise<NewsSignal[]> => (await client.get('/api/v1/news/signals')).data,
  ingestNews: async (): Promise<{total_saved: number; feeds_successful: number; feeds_failed: number; status: string}> => (await client.post('/api/v1/news/ingest')).data,
  analyzeNews: async (article: NewsArticle): Promise<NewsAnalysis> => {
    if (article.article_id) {
      return (await client.post(`/api/v1/news/analyze/${encodeURIComponent(article.article_id)}`)).data;
    }
    const {title, description, source, url, source_type, published_at} = article;
    return (await client.post('/api/v1/news/analyze', {title, description, source, url, source_type, published_at})).data;
  },
  checkNlp: async (): Promise<{model_available: boolean; status: string}> => (await client.get('/api/v1/news/health')).data,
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

  // Experimental ML link inference. Use ML graph IDs, not backend demo IDs.
  predictLink: async (pair: LinkPredictionRequest): Promise<LinkPredictionResponse> => {
    const response = await client.post<LinkPredictionResponse>('/api/v1/link-predictions', pair);
    return response.data;
  },

  // Storage for caller-supplied risk/delay records; separate from ML link inference.
  postPrediction: async (prediction: PredictionRecord): Promise<PredictionRecord> => {
    const response = await client.post<PredictionRecord>('/api/v1/predictions', prediction);
    return response.data;
  },

  getPredictions: async (entityId: string): Promise<PredictionRecord[]> => {
    const response = await client.get<PredictionRecord[]>(`/api/v1/predictions/${encodeURIComponent(entityId)}`);
    return response.data;
  },
};

