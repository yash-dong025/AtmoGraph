import { useCallback, useEffect, useMemo, useState } from 'react';
import { Activity, ArrowUpRight, GitBranch, Globe2, Link2, Newspaper, Radio, RefreshCw, Search, ShieldCheck } from 'lucide-react';
import axios from 'axios';
import { apiService } from './services/api';
import { NetworkGraph } from './components/NetworkGraph';
import type { DownstreamResponse, GraphData, LinkPredictionResponse, NewsAnalysis, NewsArticle, NewsSignal } from './types/api';
import './styles.css';

const emptyGraph: GraphData = {nodes: [], edges: []};
const blankArticle: NewsArticle = {title: '', description: '', source: 'Submitted article', url: '', source_type: 'manual'};
function message(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    return typeof detail === 'string' ? detail : error.message;
  }
  return error instanceof Error ? error.message : 'Request failed';
}

export default function App() {
  const [graph, setGraph] = useState<GraphData>(emptyGraph);
  const [selected, setSelected] = useState('sampoq:ticker:AAPL');
  const [target, setTarget] = useState('');
  const [search, setSearch] = useState('');
  const [health, setHealth] = useState('Checking services');
  const [nlpReady, setNlpReady] = useState(false);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [downstream, setDownstream] = useState<DownstreamResponse | null>(null);
  const [prediction, setPrediction] = useState<LinkPredictionResponse | null>(null);
  const [signals, setSignals] = useState<NewsSignal[]>([]);
  const [news, setNews] = useState<NewsArticle[]>([]);
  const [article, setArticle] = useState<NewsArticle>(blankArticle);
  const [analysis, setAnalysis] = useState<NewsAnalysis | null>(null);
  const editArticle = (field: 'title' | 'description' | 'source' | 'url', value: string) => {
    setArticle(current => ({...current, [field]: value, source_type: 'manual'}));
    setAnalysis(null);
  };
  const refresh = useCallback(async () => {
    const [status, network, storedSignals] = await Promise.all([
      apiService.checkHealth(), apiService.getGraph(500), apiService.getSignals(),
    ]);
    setHealth(status.database === 'connected' ? 'Neo4j connected' : 'Database unavailable');
    setGraph(network); setSignals(storedSignals);
    setSelected(current => network.nodes.some(n => n.id === current) ? current : network.nodes[0]?.id || '');
    setTarget(current => current || network.nodes.find(n => n.id !== 'sampoq:ticker:AAPL')?.id || '');
  }, []);
  useEffect(() => {
    refresh().catch(e => {setHealth('Backend unavailable'); setError(message(e));});
    apiService.checkNlp().then(result => setNlpReady(result.model_available)).catch(() => setNlpReady(false));
    apiService.getNews().then(result => setNews(result.items)).catch(() => undefined);
  }, [refresh]);
  const run = async (name: string, action: () => Promise<void>) => {
    setBusy(name); setError(''); setNotice('');
    try {await action();} catch (e) {setError(message(e));} finally {setBusy('');}
  };
  const selectNode = (id: string) => {setSelected(id); setDownstream(null); setPrediction(null);};
  const node = graph.nodes.find(n => n.id === selected);
  const filtered = graph.nodes.filter(n => `${n.name} ${n.id}`.toLowerCase().includes(search.toLowerCase()));
  const reached = useMemo(() => new Set(downstream?.downstream.map(n => n.entity_id) || []), [downstream]);
  const mentioned = useMemo(() => new Set(signals.flatMap(s => s.entity_ids)), [signals]);
  const handleAnalyze = () => run('Analyzing article', async () => {
    const result = await apiService.analyzeNews(article);
    setAnalysis(result);
    if (result.matched_entity_ids[0]) selectNode(result.matched_entity_ids[0]);
    await refresh();
    setNotice(`${result.annotation.entity_count} entity mentions extracted; ${result.matched_entity_ids.length} graph entities matched. Analysis saved in Neo4j.`);
  });

  return <div className="app-shell">
    <aside className="sidebar">
      <a className="brand" href="#overview"><span className="brand-mark"><GitBranch size={24}/></span><span>AtmoGraph<small>SUPPLY CHAIN INTELLIGENCE</small></span></a>
      <div className="workspace-label">RESEARCH WORKSPACE</div>
      <nav><a className="nav-active" href="#overview"><Globe2 size={18}/>Network overview</a><a href="#news"><Newspaper size={18}/>News & signals</a><a href="#inference"><Link2 size={18}/>Link inference</a></nav>
      <div className="sidebar-note"><ShieldCheck size={20}/><strong>Evidence before prediction</strong><p>Research relationships, unverified news signals, and experimental ML scores. Each stays clearly labeled.</p></div>
      <div className="sidebar-footer">AtmoGraph / Integration<br/><span>Local research environment</span></div>
    </aside>
    <main id="overview">
      <header className="topbar"><span>WORKSPACE <span className="slash">/</span> Network overview</span><span className="environment"><span className={health === 'Neo4j connected' ? 'status-dot' : 'status-dot offline'}/>{health}</span></header>
      <div className="page-content">
        <div className="page-heading"><div><div className="eyebrow">CONNECTED SUPPLY CHAINS</div><h1>See the connections.<br/><span>Understand the ripple.</span></h1><p>Explore real supplier relationships and trace news mentions through the network.</p></div><button className="button secondary" disabled={!!busy} onClick={() => run('Refreshing', refresh)}><RefreshCw size={16}/>Refresh data</button></div>
        {error && <div role="alert" className="alert error">{error}</div>}
        {notice && <div role="status" className="alert success">{notice}</div>}
        {busy && <div className="busy" role="status"><Activity size={16}/>{busy}…</div>}
        <section className="stats-grid" aria-label="Workspace statistics">
          <div><span>Research entities</span><strong>{graph.nodes.length}<Globe2/></strong><small>Shared graph and ML IDs</small></div>
          <div><span>Directed relationships</span><strong>{graph.edges.length}<GitBranch/></strong><small>Imported from SAMPOQ</small></div>
          <div><span>Unverified signals</span><strong>{signals.length}<Radio/></strong><small>Keyword evidence, not confirmed events</small></div>
          <div><span>NLP extraction</span><strong className="text-stat">{nlpReady ? 'Ready' : 'Unavailable'}<Activity/></strong><small>Existing spaCy model and rules</small></div>
        </section>
        <div className="network-grid">
          <section className="panel network-panel"><div className="panel-heading"><div><h2>Supply chain network</h2><p>Supplier to customer · scroll to zoom · click a node</p></div><span className="tag">SAMPOQ RESEARCH VIEW</span></div>
            {graph.nodes.length ? <NetworkGraph graph={graph} selected={selected} reached={reached} mentioned={mentioned} onSelect={id => {if (!busy) selectNode(id);}}/> : <div className="empty-state">Connect the backend and import research graph to explore relationships.</div>}
            <div className="network-legend"><span><i className="legend-dot selected"/>Selected entity</span><span><i className="legend-dot news"/>News mention</span><span><i className="legend-dot reached"/>Downstream reachable</span></div>
          </section>
          <section className="panel entity-panel"><div className="panel-heading"><div><h2>Explore an entity</h2><p>Names keep their original research IDs.</p></div></div>
            <label className="search-field"><Search size={16}/><input aria-label="Search graph entities" placeholder="Search companies…" value={search} onChange={e => setSearch(e.target.value)}/></label>
            <select aria-label="Selected graph entity" disabled={!!busy} size={5} value={selected} onChange={e => selectNode(e.target.value)}>{filtered.map(n => <option key={n.id} value={n.id}>{n.name}</option>)}</select>
            <div className="selected-detail"><span className="eyebrow">SELECTED ENTITY</span><h3>{node?.name || 'Select an entity'}</h3><code>{selected || 'No graph loaded'}</code><div className="detail-row"><span>Source</span><strong>{node?.source_dataset || 'Not recorded'}</strong></div><div className="detail-row"><span>Country</span><strong>{node?.country || 'Not recorded'}</strong></div></div>
            <button className="button primary full" disabled={!!busy || !selected} onClick={() => run('Tracing downstream', async () => setDownstream(await apiService.getDownstream(selected, 3)))}><GitBranch size={16}/>Trace downstream</button>
            <p className="microcopy">Graph reachability shows connections. It does not predict disruption probability or delivery delays.</p>
          </section>
        </div>
        {downstream && <section className="panel results-panel"><div className="panel-heading"><div><h2>Downstream connections <span className="count">{downstream.downstream.length}</span></h2><p>Up to {downstream.max_hops} hops from {node?.name}. These entities are reachable, not confirmed affected.</p></div></div>
          <div className="table-scroll"><table><thead><tr><th>Entity</th><th>Hop distance</th><th>Path</th></tr></thead><tbody>{downstream.downstream.map(d => <tr key={d.entity_id}><td><button className="text-button" onClick={() => selectNode(d.entity_id)}>{d.name}</button></td><td>{d.hops}</td><td className="path">{d.path.map(id => graph.nodes.find(n => n.id === id)?.name || id).join(' / ')}</td></tr>)}</tbody></table>{!downstream.downstream.length && <p className="empty-state">No downstream entities found within this view.</p>}</div></section>}
        <div className="work-grid">
          <section id="news" className="panel"><div className="panel-heading"><div><span className="eyebrow">NEWS INTELLIGENCE</span><h2>From article to graph</h2><p>Extract entities, match exact names, and store unverified signals.</p></div><Newspaper size={20}/></div>
            <div className="form-content"><div className="feed-actions"><button className="button secondary" disabled={!!busy} onClick={() => run('Fetching public RSS', async () => {const result = await apiService.ingestNews(); const items = await apiService.getNews(); setNews(items.items); setNotice(`RSS ingestion finished. ${result.total_saved} new articles saved. ${items.total} articles available. ${result.feeds_successful} feeds succeeded; ${result.feeds_failed} unavailable.`);})}><RefreshCw size={14}/>Fetch live RSS</button><span>{news.length} articles loaded</span></div>
              {!!news.length && <label>Stored article<select aria-label="Choose stored article" value="" onChange={e => {const found = news.find(n => n.article_id === e.target.value); if (found) {setArticle(found); setAnalysis(null);}}}><option value="">Choose article to analyze…</option>{news.map(n => <option key={n.article_id} value={n.article_id}>[{n.source_type}] {n.title}</option>)}</select></label>}
              <label>Headline<input value={article.title} onChange={e => editArticle('title', e.target.value)} placeholder="Paste a real headline"/></label>
              <label>Article text<textarea rows={5} value={article.description} onChange={e => editArticle('description', e.target.value)} placeholder="Paste article summary or body. Names must match known graph companies."/></label>
              <div className="field-grid"><label>Source<input value={article.source} onChange={e => editArticle('source', e.target.value)}/></label><label>Source URL<input type="url" value={article.url} onChange={e => editArticle('url', e.target.value)} placeholder="https://…"/></label></div>
              <div className="form-footer"><span>Origin: {article.source_type}</span><button className="button primary" disabled={!!busy || !article.title.trim()} onClick={handleAnalyze}>Analyze & save</button></div>
              {analysis && <div className="analysis-results"><h3>Extraction results <span className="tag">{analysis.annotation.model_name}</span></h3><div className="entity-chips">{analysis.annotation.entities.map((e,i) => <span key={i}>{e.normalized_name}<small>{e.entity_type}</small></span>)}</div>
                <h3>Graph matching</h3>{analysis.matches.length ? analysis.matches.map((m,i) => <div key={i} className="match-row"><strong>{m.name}</strong><span className={`match-status ${m.status}`}>{m.status}</span>{m.status === 'matched' && <button className="text-button" onClick={() => selectNode(m.matched_entity_id!)}>View entity</button>}{m.suggestions.length > 0 && <small>Review suggestions: {m.suggestions.map(s => s.name).join(', ')}</small>}</div>) : <p>No company/facility mentions extracted.</p>}
                {!analysis.signals.length && <p>No configured disruption keywords found. Article and annotations were still saved.</p>}</div>}
            </div>
          </section>
          <section id="inference" className="panel inference-panel"><div className="panel-heading"><div><span className="eyebrow">GRAPH MACHINE LEARNING</span><h2>Explore a possible link</h2><p>Score a pair with the existing GraphSAGE checkpoint.</p></div><Link2 size={20}/></div>
            <div className="form-content"><span className="tag experimental">EXPERIMENTAL · UNCALIBRATED</span><label>Source entity<select disabled={!!busy} value={selected} onChange={e => selectNode(e.target.value)}><option value="">Select source</option>{graph.nodes.map(n => <option key={n.id} value={n.id}>{n.name}</option>)}</select></label><label>Target entity<select disabled={!!busy} value={target} onChange={e => {setTarget(e.target.value); setPrediction(null);}}><option value="">Select target</option>{graph.nodes.filter(n => n.id !== selected).map(n => <option key={n.id} value={n.id}>{n.name}</option>)}</select></label>
              <button className="button primary full" disabled={!!busy || !selected || !target || target === selected} onClick={() => run('Running GraphSAGE inference', async () => {setPrediction(null); setPrediction(await apiService.predictLink({source_id: selected, target_id: target}));})}>Run link inference</button>
              {prediction && <div className="prediction-result" role="status"><span>LINK MODEL SCORE</span><strong>{prediction.link_score.toFixed(4)}</strong><div className="score-track"><div style={{width: `${prediction.link_score * 100}%`}}/></div><p>{prediction.model.name} · {prediction.prediction_status}</p><code>{prediction.model.version}</code></div>}
              <div className="inference-note"><ShieldCheck size={19}/><div><strong>A link score, not a risk forecast.</strong><p>No validated disruption-risk or delay model is connected. The current decoder is symmetric and cannot distinguish pair direction.</p></div></div>
              {prediction && <ul className="warnings">{prediction.warnings.map(w => <li key={w}>{w}</li>)}</ul>}
            </div>
          </section>
        </div>
        <section className="panel signals-panel"><div className="panel-heading"><div><span className="eyebrow">STORED IN NEO4J</span><h2>News signals</h2><p>Keyword evidence and exact company mentions. Every signal requires verification.</p></div><span className="tag">UNVERIFIED</span></div>
          {signals.length ? <div className="signal-list">{signals.map(signal => <article key={signal.id} className="signal-card"><span className="signal-kind">{signal.kind.replace(/_/g,' ')}</span><h3>{signal.title || signal.article_id}</h3><p>{signal.evidence}</p><div className="signal-meta"><span>{signal.source} · {signal.source_type}</span><span>{signal.entity_ids.length} matched entities</span>{signal.url?.startsWith('https://') && <a href={signal.url} target="_blank" rel="noreferrer">View source<ArrowUpRight size={14}/></a>}</div><div className="entity-chips">{signal.entity_ids.map(id => <button key={id} onClick={() => selectNode(id)}>{graph.nodes.find(n => n.id === id)?.name || id}</button>)}</div></article>)}</div> : <div className="empty-state"><Radio size={25}/><h3>No news signals yet</h3><p>Fetch RSS or submit article text above. No example disruption is presented as real news.</p></div>}
        </section>
        <footer>AtmoGraph · Research integration workspace<span>Relationships describe dataset observations. News signals and ML scores require independent validation.</span></footer>
      </div>
    </main>
  </div>;
}
