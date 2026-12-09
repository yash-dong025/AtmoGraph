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
  HealthStatus, LiveDataStatus, LiveSource, QueuedLiveRefresh, SupplierEvidenceGraph, SECFiling, SupplierObservation, EvidencePage,
  NewsArticle, NewsAnalysis, NewsSignal, NewsIngestionResponse, RecentNewsAnalysisResponse,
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
  getLiveDataStatus: async (): Promise<LiveDataStatus> => (await client.get('/api/v1/live-data/status')).data,
  requestLiveRefresh: async (source: LiveSource): Promise<QueuedLiveRefresh> =>
    (await client.post(`/api/v1/live-data/refresh?source=${source}`)).data,
  getSupplierEvidence: async (): Promise<SupplierEvidenceGraph> =>
    (await client.get('/api/v1/supplier-evidence/graph?limit=100')).data,
  getSECFilings: async (): Promise<EvidencePage<SECFiling>> =>
    (await client.get('/api/v1/supplier-evidence/filings?limit=20')).data,
  getSupplierObservations: async (): Promise<EvidencePage<SupplierObservation>> =>
    (await client.get('/api/v1/supplier-evidence/observations?limit=100')).data,
  getNews: async (): Promise<{items: NewsArticle[]; total: number}> => {
    const { data } = await client.get<{items: NewsArticle[]; total: number}>('/api/v1/news?limit=200&source_type=rss&order=published_desc');
    const items = data.items.filter(article => article.source_type === 'rss');
    return { items, total: items.length === data.items.length ? data.total : items.length };
  },
  getSignals: async (): Promise<NewsSignal[]> => {
    const { data } = await client.get<NewsSignal[]>('/api/v1/news/signals?source_type=rss');
    return data.filter(signal => signal.source_type === 'rss');
  },
  ingestNews: async (): Promise<NewsIngestionResponse> => (await client.post('/api/v1/news/ingest')).data,
  analyzeRecentNews: async (): Promise<RecentNewsAnalysisResponse> => (await client.post('/api/v1/news/analyze-recent?limit=10')).data,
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

