import React, { useState, useEffect } from 'react';
import { apiService } from './services/api';
import type { GraphData, DownstreamResponse, HealthStatus } from './types/api';

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [selectedEntity, setSelectedEntity] = useState<string>('mumbai_port');
  const [downstream, setDownstream] = useState<DownstreamResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadInitialData() {
      try {
        setLoading(true);
        const [healthRes, graphRes] = await Promise.all([
          apiService.checkHealth().catch(() => ({ status: 'unavailable', database: 'disconnected' })),
          apiService.getGraph(100).catch(() => ({ nodes: [], edges: [] })),
        ]);
        setHealth(healthRes);
        setGraphData(graphRes);
        if (graphRes.nodes.length > 0) {
          setSelectedEntity(graphRes.nodes[0].id);
        }
      } catch (err: any) {
        setError(err.message || 'Failed to load initial data');
      } finally {
        setLoading(false);
      }
    }
    loadInitialData();
  }, []);

  const handleQueryDownstream = async () => {
    if (!selectedEntity) return;
    try {
      setLoading(true);
      const res = await apiService.getDownstream(selectedEntity, 3);
      setDownstream(res);
      setError(null);
    } catch (err: any) {
      setError(err.message || 'Downstream query failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ fontFamily: 'system-ui, -apple-system, sans-serif', padding: '24px', maxWidth: '1200px', margin: '0 auto', color: '#1e293b' }}>
      <header style={{ borderBottom: '1px solid #e2e8f0', paddingBottom: '16px', marginBottom: '24px' }}>
        <h1 style={{ fontSize: '28px', fontWeight: 'bold', margin: '0 0 8px 0', color: '#0f172a' }}>
          AtmoGraph Supply Chain Ripple Effect Predictor
        </h1>
        <p style={{ margin: 0, color: '#64748b' }}>
          Real-time Graph Intelligence, News Disruption Extraction, and GNN Link Prediction
        </p>
        <div style={{ marginTop: '12px', display: 'flex', gap: '16px', fontSize: '14px' }}>
          <span>
            API Status:{' '}
            <strong style={{ color: health?.status === 'healthy' ? '#16a34a' : '#dc2626' }}>
              {health?.status || 'checking...'}
            </strong>
          </span>
          <span>
            Database:{' '}
            <strong style={{ color: health?.database === 'connected' ? '#16a34a' : '#dc2626' }}>
              {health?.database || 'disconnected'}
            </strong>
          </span>
        </div>
      </header>

      {error && (
        <div style={{ background: '#fef2f2', border: '1px solid #f87171', color: '#b91c1c', padding: '12px 16px', borderRadius: '6px', marginBottom: '20px' }}>
          {error}
        </div>
      )}

      <main style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px' }}>
        <section style={{ border: '1px solid #e2e8f0', borderRadius: '8px', padding: '20px', background: '#ffffff' }}>
          <h2 style={{ fontSize: '18px', fontWeight: '600', marginTop: 0, marginBottom: '16px' }}>
            Supply Chain Network Nodes ({graphData?.nodes.length || 0})
          </h2>
          <div style={{ maxHeight: '400px', overflowY: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '14px' }}>
              <thead>
                <tr style={{ background: '#f8fafc', borderBottom: '1px solid #e2e8f0', textAlign: 'left' }}>
                  <th style={{ padding: '8px' }}>ID</th>
                  <th style={{ padding: '8px' }}>Name</th>
                  <th style={{ padding: '8px' }}>Kind</th>
                  <th style={{ padding: '8px' }}>Risk</th>
                </tr>
              </thead>
              <tbody>
                {graphData?.nodes.map((node) => (
                  <tr
                    key={node.id}
                    onClick={() => setSelectedEntity(node.id)}
                    style={{
                      borderBottom: '1px solid #f1f5f9',
                      cursor: 'pointer',
                      background: selectedEntity === node.id ? '#e0f2fe' : 'transparent',
                    }}
                  >
                    <td style={{ padding: '8px', fontWeight: '500' }}>{node.id}</td>
                    <td style={{ padding: '8px' }}>{node.name}</td>
                    <td style={{ padding: '8px' }}>{node.kind}</td>
                    <td style={{ padding: '8px', color: node.risk_score > 50 ? '#dc2626' : '#16a34a' }}>
                      {node.risk_score}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section style={{ border: '1px solid #e2e8f0', borderRadius: '8px', padding: '20px', background: '#ffffff' }}>
          <h2 style={{ fontSize: '18px', fontWeight: '600', marginTop: 0, marginBottom: '16px' }}>
            Downstream Ripple Effect Analysis
          </h2>
          <div style={{ display: 'flex', gap: '8px', marginBottom: '16px' }}>
            <input
              type="text"
              value={selectedEntity}
              onChange={(e) => setSelectedEntity(e.target.value)}
              placeholder="Entity ID (e.g. mumbai_port)"
              style={{ flex: 1, padding: '8px 12px', border: '1px solid #cbd5e1', borderRadius: '6px' }}
            />
            <button
              onClick={handleQueryDownstream}
              disabled={loading}
              style={{
                background: '#2563eb',
                color: '#ffffff',
                border: 'none',
                padding: '8px 16px',
                borderRadius: '6px',
                cursor: 'pointer',
                fontWeight: '500',
              }}
            >
              Analyze Ripple
            </button>
          </div>

          {downstream && (
            <div>
              <p style={{ fontSize: '14px', color: '#64748b' }}>
                Found <strong>{downstream.downstream.length}</strong> downstream entities from{' '}
                <code>{downstream.source_id}</code> within {downstream.max_hops} hops:
              </p>
              <ul style={{ paddingLeft: '20px', fontSize: '14px', lineHeight: '1.6' }}>
                {downstream.downstream.map((item, idx) => (
                  <li key={idx}>
                    <strong>{item.name}</strong> ({item.kind}) &mdash; Hop distance: {item.hops}, Risk: {item.risk_score}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </main>
    </div>
  );
};

export default App;

