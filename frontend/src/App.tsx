import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity, ArrowDownRight, ArrowRight, ArrowUpRight, Building2, Check, CheckCircle2,
  ChevronRight, HelpCircle, FileText, GitBranch, Globe2, Layers3, Link2, Loader2,
  Network, Newspaper, Plus, Radio, RefreshCw, Search, ShieldCheck, Sparkles, X,
} from 'lucide-react';
import axios from 'axios';
import { apiService } from './services/api';
import { NetworkGraph } from './components/NetworkGraph';
import type { DownstreamResponse, GraphData, LinkPredictionResponse, NewsAnalysis, NewsArticle, NewsSignal, NewsIngestionResponse, RecentNewsAnalysisResponse } from './types/api';
import './styles.css';

type View = 'network' | 'news' | 'links';
type Resource = 'health' | 'graph' | 'signals' | 'nlp' | 'news';
const emptyGraph: GraphData = { nodes: [], edges: [] };
const blankArticle: NewsArticle = { title: '', description: '', source: 'Submitted article', url: '', source_type: 'manual' };
const newsRefreshInterval = 5 * 60 * 1000;
const views = {
  network: { label: 'Network overview', title: 'A clearer view of your supply chain.', description: 'Explore companies, follow connections, and see where the network leads.', icon: Network },
  news: { label: 'News & signals', title: 'Put the news in context.', description: 'Turn article mentions into traceable evidence across your network.', icon: Newspaper },
  links: { label: 'Link explorer', title: 'Explore the connections between companies.', description: 'Compare a pair of companies with the existing experimental graph model.', icon: Link2 },
};
function readView(): View {
  const hash = typeof window === 'undefined' ? '' : window.location.hash.slice(1);
  return hash === 'news' ? 'news' : hash === 'links' || hash === 'inference' ? 'links' : 'network';
}
function message(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    if (typeof detail === 'string') return detail;
    if (typeof detail?.message === 'string') return detail.message;
    if (Array.isArray(detail)) return detail.map(item => typeof item.msg === 'string' ? item.msg : 'Check your input').join('. ');
    return error.message;
  }
  return error instanceof Error ? error.message : 'Something went wrong. Please try again.';
}
function originLabel(origin: NewsArticle['source_type']) {
  return origin === 'rss' ? 'Fetched RSS' : origin === 'mock' ? 'Test input' : 'Manual';
}
function dateLabel(value?: string | null) {
  if (!value) return 'Date not recorded';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? 'Date not recorded' : date.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
}
function refreshTimeLabel(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? 'Refresh time not recorded' : date.toLocaleString();
}
function EmptyState({ icon: Icon, title, children }: { icon: typeof Network; title: string; children: React.ReactNode }) {
  return <div className="empty-state"><span className="empty-icon"><Icon size={23} /></span><h3>{title}</h3><p>{children}</p></div>;
}

export default function App() {
  const [view, setView] = useState<View>(readView);
  const [graph, setGraph] = useState<GraphData>(emptyGraph);
  const [selected, setSelected] = useState('sampoq:ticker:AAPL');
  const [target, setTarget] = useState('');
  const [search, setSearch] = useState('');
  const [health, setHealth] = useState<'checking' | 'connected' | 'unavailable'>('checking');
  const [nlpReady, setNlpReady] = useState(false);
  const [loading, setLoading] = useState(true);
  const [issues, setIssues] = useState<Partial<Record<Resource, string>>>({});
  const [busy, setBusy] = useState('');
  const operation = useRef(false);
  const loadVersion = useRef(0);
  const newsVersion = useRef(0);
  const signalsVersion = useRef(0);
  const newsRefreshInFlight = useRef(false);
  const lastNewsAttempt = useRef<number | null>(null);
  const [newsRefreshing, setNewsRefreshing] = useState(false);
  const [newsRefreshState, setNewsRefreshState] = useState<'cache' | 'updating' | 'fetched' | 'failed'>('cache');
  const [newsRefreshError, setNewsRefreshError] = useState('');
  const [newsIngestion, setNewsIngestion] = useState<NewsIngestionResponse | null>(null);
  const [recentNewsAnalysis, setRecentNewsAnalysis] = useState<RecentNewsAnalysisResponse | null>(null);
  const [newsAnalysisPending, setNewsAnalysisPending] = useState(false);
  const [ready, setReady] = useState<Partial<Record<Resource, boolean>>>({});
  const mounted = useRef(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [downstream, setDownstream] = useState<DownstreamResponse | null>(null);
  const [prediction, setPrediction] = useState<LinkPredictionResponse | null>(null);
  const [signals, setSignals] = useState<NewsSignal[]>([]);
  const [news, setNews] = useState<NewsArticle[]>([]);
  const [newsTotal, setNewsTotal] = useState(0);
  const [articleSearch, setArticleSearch] = useState('');
  const [newsMode, setNewsMode] = useState<'stored' | 'manual'>('stored');
  const [article, setArticle] = useState<NewsArticle>(blankArticle);
  const [manualDraft, setManualDraft] = useState<NewsArticle>(blankArticle);
  const [storedSelection, setStoredSelection] = useState('');
  const [analysis, setAnalysis] = useState<NewsAnalysis | null>(null);
  const mainHeading = useRef<HTMLHeadingElement>(null);

  const refresh = useCallback(async () => {
    const version = ++loadVersion.current;
    const articleVersion = ++newsVersion.current;
    const signalVersion = ++signalsVersion.current;
    const failures: string[] = [];
    const failureText: Record<Resource, string> = {
      health: 'Service status is unavailable.',
      graph: 'The network could not be refreshed. Any previous data remains visible.',
      signals: 'News signals could not be refreshed.',
      nlp: 'Article extraction is unavailable.',
      news: 'Stored articles could not be refreshed.',
    };
    const current = (resource: Resource) => mounted.current && version === loadVersion.current
      && (resource !== 'news' || articleVersion === newsVersion.current)
      && (resource !== 'signals' || signalVersion === signalsVersion.current);
    async function observe<T>(resource: Resource, request: Promise<T>, apply: (value: T) => string | void) {
      try {
        const value = await request;
        if (!current(resource)) return;
        const issue = apply(value);
        setReady(previous => ({ ...previous, [resource]: true }));
        setIssues(previous => ({ ...previous, [resource]: issue || undefined }));
        if (issue) failures.push(issue);
      } catch {
        if (!current(resource)) return;
        if (resource === 'health') setHealth('unavailable');
        if (resource === 'nlp') setNlpReady(false);
        failures.push(failureText[resource]);
        setIssues(previous => ({ ...previous, [resource]: failureText[resource] }));
      }
    }
    await Promise.all([
      observe('health', apiService.checkHealth(), status => { setHealth(status.database === 'connected' ? 'connected' : 'unavailable'); }),
      observe('graph', apiService.getGraph(500), network => { setGraph(network); }),
      observe('signals', apiService.getSignals(), saved => { setSignals(saved.filter(signal => signal.source_type === 'rss')); }),
      observe('nlp', apiService.checkNlp(), nlp => { setNlpReady(nlp.model_available); return nlp.model_available ? undefined : failureText.nlp; }),
      observe('news', apiService.getNews(), articles => { setNews(articles.items.filter(item => item.source_type === 'rss')); setNewsTotal(articles.total); }),
    ]);
    if (mounted.current && version === loadVersion.current) setLoading(false);
    return failures;
  }, []);

  const fetchNews = useCallback(async () => {
    if (newsRefreshInFlight.current || !mounted.current) return;
    newsRefreshInFlight.current = true;
    lastNewsAttempt.current = Date.now();
    setNewsRefreshing(true); setNewsRefreshState('updating'); setNewsRefreshError('');
    try {
      const result = await apiService.ingestNews();
      if (!mounted.current) return;
      if (result.source !== 'rss' || !['success', 'partial', 'failed'].includes(result.status)
        || !Number.isFinite(Date.parse(result.finished_at))) throw new Error('The RSS service returned an invalid refresh result.');
      setNewsIngestion(result);
      // Keep cached headlines visible during ingestion. Invalidate older reads
      // only once the publisher fetch has finished and a fresh read begins.
      const version = ++newsVersion.current;
      const articles = await apiService.getNews();
      if (!mounted.current) return;
      if (version === newsVersion.current) {
        setNews(articles.items.filter(item => item.source_type === 'rss')); setNewsTotal(articles.total);
        setReady(current => ({ ...current, news: true }));
        setIssues(current => ({ ...current, news: undefined }));
      }
      if (result.status === 'failed' || result.feeds_successful === 0) {
        setNewsRefreshState('failed');
        setNewsRefreshError('The RSS feeds could not be refreshed. Previously stored articles remain available.');
        return;
      }
      setNewsRefreshState('fetched'); setNewsAnalysisPending(true);
      try {
        const batch = await apiService.analyzeRecentNews();
        if (!mounted.current) return;
        setRecentNewsAnalysis(batch);
        // Analysis finishes after headline loading. A separate signal ticket
        // rejects cached signal reads without invalidating newer headlines.
        const signalVersion = ++signalsVersion.current;
        const savedSignals = await apiService.getSignals();
        if (!mounted.current || signalVersion !== signalsVersion.current) return;
        setSignals(savedSignals.filter(signal => signal.source_type === 'rss'));
        setReady(current => ({ ...current, signals: true }));
        setIssues(current => ({ ...current, signals: undefined }));
      } catch (failure) {
        if (mounted.current) setNewsRefreshError(`RSS headlines are available. Signal analysis could not finish: ${message(failure)}`);
      } finally { if (mounted.current) setNewsAnalysisPending(false); }
    } catch (failure) {
      if (mounted.current) {
        setNewsRefreshState('failed');
        setNewsRefreshError(`Live RSS refresh failed. Cached articles remain available. ${message(failure)}`);
      }
    } finally {
      newsRefreshInFlight.current = false;
      if (mounted.current) setNewsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    void refresh();
    const refreshWhenVisible = () => {
      if (document.visibilityState !== 'hidden'
        && (lastNewsAttempt.current === null || Date.now() - lastNewsAttempt.current >= newsRefreshInterval)) void fetchNews();
    };
    refreshWhenVisible();
    const timer = window.setInterval(refreshWhenVisible, newsRefreshInterval);
    document.addEventListener('visibilitychange', refreshWhenVisible);
    const onHashChange = () => { setView(readView()); mainHeading.current?.focus(); };
    window.addEventListener('hashchange', onHashChange);
    return () => {
      mounted.current = false;
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', refreshWhenVisible);
      window.removeEventListener('hashchange', onHashChange);
    };
  }, [refresh, fetchNews]);
  useEffect(() => {
    const source = graph.nodes.some(node => node.id === selected) ? selected : graph.nodes[0]?.id || '';
    if (source !== selected) { setSelected(source); setPrediction(null); setDownstream(null); }
    if (!graph.nodes.some(node => node.id === target && node.id !== source)) {
      setTarget(graph.nodes.find(node => node.id !== source)?.id || '');
      setPrediction(null);
    }
  }, [graph.nodes, selected, target]);

  const navigate = (next: View) => {
    if (window.location.hash !== `#${next}`) window.location.hash = next;
    setView(next);
  };
  const run = async (name: string, action: () => Promise<void>) => {
    if (operation.current) return;
    operation.current = true;
    setBusy(name); setError(''); setNotice('');
    try { await action(); } catch (failure) { if (mounted.current) setError(message(failure)); }
    finally { operation.current = false; if (mounted.current) setBusy(''); }
  };
  const selectNode = (id: string) => {
    if (operation.current) return;
    setSelected(id); setDownstream(null); setPrediction(null);
  };
  const viewEntity = (id: string) => { if (!operation.current) { selectNode(id); navigate('network'); } };
  const editArticle = (field: 'title' | 'description' | 'source' | 'url', value: string) => {
    if (operation.current) return;
    const next = { ...article, [field]: value, source_type: 'manual' as const, article_id: undefined };
    setArticle(next);
    setManualDraft(next);
    setAnalysis(null);
  };
  const chooseArticle = (item: NewsArticle) => {
    if (operation.current) return;
    setArticle(item); setStoredSelection(item.article_id || ''); setAnalysis(null); setError('');
  };
  const switchNewsMode = (mode: 'stored' | 'manual') => {
    if (operation.current) return;
    setNewsMode(mode); setAnalysis(null); setError('');
    setArticle(mode === 'manual' ? manualDraft : news.find(item => item.article_id === storedSelection) || blankArticle);
  };
  const copyArticle = () => {
    if (operation.current) return;
    const copy: NewsArticle = { ...article, article_id: undefined, source_type: 'manual', url: '', published_at: null };
    setManualDraft(copy); setArticle(copy); setNewsMode('manual'); setAnalysis(null); setError('');
    setNotice('Editing a manual copy. The original article stays unchanged.');
  };
  const handleAnalyze = () => run('Analyzing article', async () => {
    const submitted = article;
    let result: NewsAnalysis;
    try { result = await apiService.analyzeNews(submitted); }
    catch (failure) {
      if (axios.isAxiosError(failure)) {
        const detail = failure.response?.data?.detail;
        if (detail?.nlp_status === 'stored' && typeof detail.article_id === 'string') {
          const retry = { ...submitted, article_id: detail.article_id };
          setArticle(retry);
          if (newsMode === 'manual') setManualDraft(retry);
        }
      }
      throw failure;
    }
    setArticle(result.article); setAnalysis(result);
    if (newsMode === 'manual') setManualDraft(result.article);
    else setStoredSelection(result.article_id);
    setBusy('Refreshing workspace');
    const failures = await refresh();
    setNotice(failures.length ? 'Analysis saved. Some workspace data could not be refreshed; your saved result is shown below.'
      : `Analysis saved. ${result.annotation.entity_count} mentions found; ${result.matched_entity_ids.length} companies matched.`);
  });

  const node = graph.nodes.find(item => item.id === selected);
  const targetNode = graph.nodes.find(item => item.id === target);
  const filtered = graph.nodes.filter(item => `${item.name} ${item.id}`.toLowerCase().includes(search.toLowerCase()));
  const visibleArticles = news.filter(item => `${item.title} ${item.source}`.toLowerCase().includes(articleSearch.toLowerCase()));
  const currentDownstream = downstream?.source_id === selected ? downstream : null;
  const currentPrediction = prediction?.source_id === selected && prediction.target_id === target ? prediction : null;
  const reached = useMemo(() => new Set(currentDownstream?.downstream.map(item => item.entity_id) || []), [currentDownstream]);
  const mentioned = useMemo(() => new Set(signals.flatMap(signal => signal.entity_ids)), [signals]);
  const suppliers = graph.edges.filter(edge => edge.target === selected).length;
  const customers = graph.edges.filter(edge => edge.source === selected).length;
  const readOnly = newsMode === 'stored';
  const canAnalyze = !!article.title.trim() && nlpReady && (!readOnly || !!article.article_id);
  const header = views[view];

  const signalCards = (items: NewsSignal[]) => items.map(signal => <article className="signal-card" key={signal.id}>
    <div className="signal-card-top"><span className="badge amber"><Radio size={12} />{signal.kind.replace(/_/g, ' ')}</span><span className="meta-text">Unverified</span></div>
    <h3>{signal.title || 'Untitled article'}</h3><p>{signal.evidence}</p>
    <div className="entity-chips">{signal.entity_ids.map(id => <button disabled={!!busy} key={id} onClick={() => viewEntity(id)}><Building2 size={12} />{graph.nodes.find(item => item.id === id)?.name || id}<ArrowUpRight size={12} /></button>)}</div>
    <div className="signal-footer"><span>{signal.source || 'Source not recorded'} · {signal.source_type || 'Origin not recorded'}</span>{/^https?:\/\//i.test(signal.url || '') && <a href={signal.url} target="_blank" rel="noreferrer">Read source<ArrowUpRight size={13} /></a>}</div>
  </article>);

  const refreshStatusLabel = {
    cache: 'Cached RSS', updating: 'Updating live RSS', fetched: 'RSS fetched', failed: 'Refresh failed',
  }[newsRefreshState];
  const rssStatus = <div className="rss-refresh-status" aria-live="polite" aria-busy={newsRefreshing}>
    <div className="rss-refresh-heading"><span className={`rss-status ${newsRefreshState}`} role="status">{newsRefreshing ? <Loader2 size={14} className="spin" /> : <Radio size={14} />}{refreshStatusLabel}</span>{newsIngestion && <time dateTime={newsIngestion.finished_at}>RSS check: {refreshTimeLabel(newsIngestion.finished_at)}</time>}</div>
    <p>{newsIngestion ? `${newsIngestion.feeds_successful} feeds succeeded · ${newsIngestion.feeds_failed} failed · ${newsIngestion.total_saved} new articles saved.` : 'Showing stored RSS articles. Live refresh runs on opening and every 5 minutes while this page is visible.'}</p>
    {newsAnalysisPending && <p>Headlines are ready. Checking recent RSS articles for unverified keyword signals…</p>}
    {!newsAnalysisPending && recentNewsAnalysis && <p>{recentNewsAnalysis.cached ? 'Reused recent analysis' : 'Recent analysis'}: {recentNewsAnalysis.analysis.analyzed} analyzed · {recentNewsAnalysis.analysis.failed} failed · {recentNewsAnalysis.analysis.deferred} deferred · {recentNewsAnalysis.analysis.signals_detected} keyword signals. <time dateTime={recentNewsAnalysis.finished_at}>{refreshTimeLabel(recentNewsAnalysis.finished_at)}</time></p>}
    {newsRefreshError && <p className="rss-refresh-warning" role="status">{newsRefreshError}</p>}
    {newsIngestion && newsIngestion.status !== 'success' && newsIngestion.errors.length > 0 && <p className="rss-refresh-warning">Some feeds are unavailable. Stored articles keep their original publication dates.</p>}
    {recentNewsAnalysis?.warnings.map(warning => <p className="rss-refresh-warning" key={warning}>{warning}</p>)}
  </div>;
  const headlineCards = (items: NewsArticle[]) => items.map(item => <article className="rss-headline" key={item.article_id || item.url}>
    <div className="rss-headline-meta"><strong>{item.source}</strong><span className="badge teal">RSS</span></div>
    <h3>{/^https?:\/\//i.test(item.url) ? <a href={item.url} target="_blank" rel="noreferrer">{item.title}<ArrowUpRight size={15} /></a> : item.title}</h3>
    {item.description && <p>{item.description}</p>}
    <div className="rss-headline-footer">{item.published_at && Number.isFinite(Date.parse(item.published_at)) ? <time dateTime={item.published_at}>Published {refreshTimeLabel(item.published_at)}</time> : <span>Publication date not recorded</span>}{/^https?:\/\//i.test(item.url) && <a href={item.url} target="_blank" rel="noreferrer">Read source<ArrowUpRight size={13} /></a>}</div>
  </article>);

  return <div className="app-shell">
    <a className="skip-link" href="#workspace-main" onClick={event => { event.preventDefault(); mainHeading.current?.focus(); }}>Skip to workspace</a>
    <aside className="sidebar">
      <a className="brand" href="#network" aria-label="AtmoGraph home"><span className="brand-mark"><GitBranch size={23} strokeWidth={2.2} /></span><span>AtmoGraph<small>Supply chain intelligence</small></span></a>
      <div className="workspace-switch"><span className="workspace-avatar">A</span><div><strong>Research workspace</strong><small>Local environment</small></div><Layers3 size={15} /></div>
      <span className="nav-caption">WORKSPACE</span>
      <nav aria-label="Main navigation">{(Object.keys(views) as View[]).map(key => { const Icon = views[key].icon; return <a key={key} href={`#${key}`} aria-current={view === key ? 'page' : undefined} className={view === key ? 'nav-active' : ''}><Icon size={19} /><span>{views[key].label}</span>{key === 'news' && signals.length > 0 && <span className="nav-count">{signals.length}</span>}</a>; })}</nav>
      <div className="sidebar-bottom"><div className="research-note"><ShieldCheck size={20} /><strong>Built for exploration.</strong><p>Research data and experimental scores, with the evidence always in view.</p><a href="#links">Understand link scores<ArrowUpRight size={13} /></a></div><div className="sidebar-status"><span className={`status-dot ${nlpReady ? '' : 'offline'}`} /><span>{nlpReady ? 'Article extraction ready' : 'Article extraction unavailable'}</span></div></div>
    </aside>
    <main id="workspace-main">
      <header className="topbar"><div className="breadcrumb"><span>Workspace</span><ChevronRight size={14} /><strong>{header.label}</strong></div><div className="topbar-actions"><span className={`connection ${health === 'connected' ? '' : 'connection-offline'}`}><span className={`status-dot ${health === 'connected' ? '' : 'offline'}`} />{health === 'checking' ? 'Checking connection' : health === 'connected' ? 'Connected' : 'Service unavailable'}</span><button className="button secondary compact" disabled={!!busy || loading} onClick={() => run('Refreshing data', async () => { const failures = await refresh(); setNotice(failures.length ? 'Refresh finished with unavailable services. Previous data is kept where available.' : 'Workspace is up to date.'); })}><RefreshCw size={15} />Refresh data</button></div></header>
      <div className="page-content">
        <div className="page-heading"><div><span className="eyebrow"><span />{view === 'network' ? 'THE BIG PICTURE' : view === 'news' ? 'FROM SOURCE TO SIGNAL' : 'GRAPH MACHINE LEARNING'}</span><h1 ref={mainHeading} tabIndex={-1}>{header.title}</h1><p>{header.description}</p></div>{view === 'network' && <button className="button primary" onClick={() => navigate('news')}><Plus size={16} />Analyze an article</button>}</div>
        <div className="feedback-area" aria-busy={!!busy || loading}>
          {error && <div className="alert error" role="alert"><HelpCircle size={19} /><div><strong>We couldn’t complete that action.</strong><p>{error}</p></div><button className="icon-button" aria-label="Dismiss error" onClick={() => setError('')}><X size={16} /></button></div>}
          {notice && <div className="alert success" role="status"><CheckCircle2 size={18} /><p>{notice}</p><button className="icon-button" aria-label="Dismiss notification" onClick={() => setNotice('')}><X size={16} /></button></div>}
          {Object.values(issues).some(Boolean) && <div className="alert warning" role="status"><Activity size={18} /><div><strong>Some services need attention.</strong><p>{Object.values(issues).filter(Boolean).join(' ')}</p></div></div>}
          {(busy || loading) && <div className="busy" role="status"><Loader2 size={16} className="spin" />{busy || 'Loading your workspace'}<span>Please wait</span></div>}
        </div>

        {view === 'network' && <>
          <section className="stats-grid" aria-label="Workspace statistics">
            <div className="stat-card"><span className="stat-icon violet"><Building2 size={19} /></span><div><span>Companies in view</span><strong>{ready.graph ? graph.nodes.length.toLocaleString() : '—'}</strong><small>Named research entities</small></div></div>
            <div className="stat-card"><span className="stat-icon teal"><GitBranch size={19} /></span><div><span>Supply relationships</span><strong>{ready.graph ? graph.edges.length.toLocaleString() : '—'}</strong><small>Observed directed links</small></div></div>
            <div className="stat-card"><span className="stat-icon amber"><Radio size={19} /></span><div><span>RSS signals</span><strong>{ready.signals ? signals.length.toLocaleString() : '—'}</strong><small>Unverified keyword evidence</small></div></div>
            <div className="stat-card"><span className="stat-icon blue"><Newspaper size={19} /></span><div><span>RSS articles</span><strong>{ready.news ? newsTotal.toLocaleString() : '—'}</strong><small>Publisher feed records</small></div></div>
          </section>
          <div className="network-grid">
            <section className="panel network-panel"><div className="panel-heading"><div className="title-with-icon"><span className="heading-icon"><Network size={18} /></span><div><h2>Relationship map</h2><p>Select a company to explore its connections.</p></div></div><span className="badge neutral"><span className="tiny-dot" />SAMPOQ dataset</span></div>
              {graph.nodes.length ? <NetworkGraph graph={graph} selected={selected} reached={reached} mentioned={mentioned} onSelect={selectNode} disabled={!!busy} /> : <EmptyState icon={Network} title={loading ? 'Loading the network' : 'Your network will appear here'}>{loading ? 'Preparing the research graph.' : 'Check the service connection, then refresh your workspace.'}</EmptyState>}
            </section>
            <section className="panel entity-panel"><div className="panel-heading"><h2>Company explorer</h2><span className="badge neutral">{graph.nodes.length}</span></div>
              <div className="entity-search"><Search size={16} /><input aria-label="Search companies" placeholder="Find a company…" value={search} onChange={event => setSearch(event.target.value)} /></div>
              <div className="company-list" aria-label="Companies">{filtered.map(item => <button key={item.id} className={`company-row ${item.id === selected ? 'selected' : ''}`} disabled={!!busy} aria-pressed={item.id === selected} onClick={() => selectNode(item.id)}><span className="company-avatar">{item.name.slice(0, 1).toUpperCase()}</span><span>{item.name}</span>{item.id === selected ? <Check size={15} /> : <ChevronRight size={14} />}</button>)}{!filtered.length && <p className="list-empty">{search ? 'No companies match your search.' : 'No companies available.'}</p>}</div>
              <div className="selected-detail"><span className="eyebrow">SELECTED COMPANY</span><h3>{node?.name || 'Choose a company'}</h3><div className="company-location"><Globe2 size={13} />{node?.country || 'Country not recorded'}<span>·</span>{node?.kind?.replace(/_/g, ' ').toLowerCase() || 'Research entity'}</div><div className="company-metrics"><div><strong>{suppliers}</strong><span>Incoming links</span></div><div><strong>{customers}</strong><span>Outgoing links</span></div></div><button className="button primary full" disabled={!!busy || !selected} onClick={() => run('Tracing downstream', async () => { const source = selected; setDownstream(await apiService.getDownstream(source, 3)); })}><GitBranch size={16} />Trace downstream<ArrowRight size={15} /></button><p className="microcopy">Explore reachable companies up to 3 hops away. Connections do not confirm impact.</p><details className="technical-details"><summary>Research details</summary><span>Dataset: {node?.source_dataset || 'Not recorded'}</span><code>{selected || 'No company selected'}</code></details></div>
            </section>
          </div>
          {currentDownstream && <section className="panel results-panel"><div className="panel-heading"><div><h2>Downstream connections <span className="inline-count">{currentDownstream.downstream.length}</span></h2><p>Reachable from {node?.name} within {currentDownstream.max_hops} hops. These companies are not confirmed affected.</p></div><button className="button ghost compact" onClick={() => setDownstream(null)}>Clear</button></div><div className="table-scroll"><table><thead><tr><th>Company</th><th>Hops</th><th>Connection path</th></tr></thead><tbody>{currentDownstream.downstream.map(item => <tr key={item.entity_id}><td><button className="text-button" disabled={!!busy} onClick={() => selectNode(item.entity_id)}>{item.name}<ArrowUpRight size={12} /></button></td><td><span className="hop-count">{item.hops}</span></td><td className="path">{item.path.map(id => graph.nodes.find(company => company.id === id)?.name || id).join(' / ')}</td></tr>)}</tbody></table>{!currentDownstream.downstream.length && <EmptyState icon={GitBranch} title="No downstream connections">No reachable companies were found within this view.</EmptyState>}</div></section>}
          <section className="overview-lower"><div className="panel recent-news"><div className="panel-heading"><div><h2>Latest RSS news</h2><p>Publisher headlines, newest publication dates first.</p></div><button className="text-button" onClick={() => navigate('news')}>View all<ArrowRight size={14} /></button></div>{rssStatus}{news.length ? <div className="rss-headline-list">{headlineCards(news.slice(0, 4))}</div> : <EmptyState icon={Newspaper} title={newsRefreshState === 'updating' ? 'Checking RSS publishers' : 'No RSS articles available'}>Live feed articles will appear here when a publisher fetch succeeds. Manual and test submissions are kept separate.</EmptyState>}</div><div className="link-callout"><span className="callout-icon"><Sparkles size={23} /></span><span className="eyebrow">LOOK A LITTLE FURTHER</span><h2>Could these companies be connected?</h2><p>Explore a pair with the existing graph model. Every result stays clearly marked as experimental.</p><button className="button dark" onClick={() => navigate('links')}>Open link explorer<ArrowUpRight size={16} /></button><span className="callout-footnote">Model score · not a risk forecast</span></div></section>
        </>}

        {view === 'news' && <>
          <div className="section-toolbar"><div className="segmented" aria-label="Article input mode"><button aria-pressed={newsMode === 'stored'} disabled={!!busy} onClick={() => switchNewsMode('stored')}><Newspaper size={15} />Stored articles<span>{newsTotal}</span></button><button aria-pressed={newsMode === 'manual'} disabled={!!busy} onClick={() => switchNewsMode('manual')}><FileText size={15} />Write article</button></div><button className="button secondary" disabled={newsRefreshing} onClick={() => void fetchNews()}><RefreshCw size={15} className={newsRefreshing ? 'spin' : undefined} />Fetch live RSS</button></div>
          {rssStatus}
          <div className={`news-workspace ${newsMode === 'manual' ? 'manual-workspace' : ''}`}>
            {newsMode === 'stored' && <section className="panel article-library"><div className="panel-heading"><div><h2>RSS reading list</h2><p>{news.length} loaded{newsTotal > news.length ? ` of ${newsTotal}` : ''} · Newest publication dates first · Select an article to analyze</p></div></div><div className="entity-search"><Search size={16} /><input aria-label="Search articles" placeholder="Search headlines or sources…" value={articleSearch} onChange={event => setArticleSearch(event.target.value)} /></div><div className="article-list">{visibleArticles.map(item => <button className={`article-item ${article.article_id === item.article_id ? 'active' : ''}`} key={item.article_id} disabled={!!busy} aria-pressed={article.article_id === item.article_id} onClick={() => chooseArticle(item)}><span className="article-item-meta"><span className={`source-dot ${item.source_type}`} />{item.source}<span>{originLabel(item.source_type)}</span></span><strong>{item.title}</strong><span className="article-item-date">{dateLabel(item.published_at)}<ArrowUpRight size={13} /></span></button>)}{!visibleArticles.length && <EmptyState icon={Newspaper} title={articleSearch ? 'No matching articles' : 'No RSS articles available'}>{articleSearch ? 'Try another headline or publisher.' : 'Fetch live RSS to add publisher articles. Use Write article for separate manual input.'}</EmptyState>}</div></section>}
            <section className="panel article-editor"><div className="panel-heading"><div className="title-with-icon"><span className="heading-icon"><FileText size={18} /></span><div><h2>{readOnly ? 'Article workspace' : 'Write or paste an article'}</h2><p>{readOnly ? 'Analyze the saved original, with its source intact.' : 'Submitted text is always labeled as manual input.'}</p></div></div>{article.title && <span className={`badge ${article.source_type === 'rss' ? 'teal' : 'neutral'}`}>{originLabel(article.source_type)}</span>}</div>
              {readOnly && !article.article_id ? <EmptyState icon={FileText} title="Select something to read">Choose an article from your reading list. Its text and source will appear here.</EmptyState> : <form className="form-content" onSubmit={event => { event.preventDefault(); if (canAnalyze) void handleAnalyze(); }}>
                {readOnly && <div className="article-provenance"><span><ShieldCheck size={14} />Stored original · {dateLabel(article.published_at)}</span><button className="text-button" type="button" disabled={!!busy} onClick={copyArticle}>Edit as manual copy<ArrowUpRight size={13} /></button></div>}
                <label>Headline<input required maxLength={1000} readOnly={readOnly} disabled={!!busy} value={article.title} onChange={event => editArticle('title', event.target.value)} placeholder="What happened?" /></label>
                <label>Article text<textarea maxLength={readOnly ? undefined : 20000} readOnly={readOnly} disabled={!!busy} rows={8} value={article.description} onChange={event => editArticle('description', event.target.value)} placeholder="Paste the article summary or body here…" /></label>
                <div className="field-grid"><label>Source<input required maxLength={200} readOnly={readOnly} disabled={!!busy} value={article.source} onChange={event => editArticle('source', event.target.value)} placeholder="Publisher or source name" /></label><label>Source URL <span className="optional">optional</span><input type="url" maxLength={2048} readOnly={readOnly} disabled={!!busy} value={article.url} onChange={event => editArticle('url', event.target.value)} placeholder="https://…" /></label></div>
                <div className="form-footer"><p><ShieldCheck size={14} />Mentions are evidence, not confirmed disruptions.</p><button className="button primary" disabled={!!busy || !canAnalyze} type="submit"><Sparkles size={15} />Analyze & save<ArrowRight size={15} /></button></div>
                {!nlpReady && <p className="inline-warning">Article extraction is unavailable. Check the services, then refresh data.</p>}
              </form>}
              {analysis && <div className="analysis-results"><div className="analysis-heading"><span className="badge teal"><CheckCircle2 size={13} />Saved to graph</span><span className="meta-text">{analysis.annotation.entity_count} mentions · {analysis.matched_entity_ids.length} matched companies</span></div><h3>Extracted mentions</h3><div className="entity-chips">{analysis.annotation.entities.map((entity, index) => <span key={`${entity.normalized_name}-${index}`}>{entity.normalized_name}<small>{entity.entity_type.toLowerCase().replace(/_/g, ' ')}</small></span>)}</div>{!analysis.annotation.entities.length && <p>No entity mentions were found in this article.</p>}<h3>Company matches</h3>{analysis.matches.map((match, index) => <div className="match-row" key={`${match.name}-${index}`}><strong>{match.name}</strong><span className={`badge ${match.status === 'matched' ? 'teal' : 'neutral'}`}>{match.status.replace(/_/g, ' ')}</span>{match.matched_entity_id && <button className="text-button" disabled={!!busy} onClick={() => viewEntity(match.matched_entity_id!)}>View in network<ArrowUpRight size={13} /></button>}{match.suggestions.length > 0 && <small>Review suggestions: {match.suggestions.map(item => item.name).join(', ')}</small>}</div>)}{!analysis.matches.length && <p>No company or facility mentions could be matched.</p>}{!analysis.signals.length && <p className="analysis-summary">No configured disruption keywords were found. Article and annotations are still saved.</p>}<details className="technical-details"><summary>Extraction details & limitations</summary><span>Extractor: {analysis.annotation.model_name}</span>{analysis.warnings.map(warning => <p key={warning}>{warning}</p>)}</details></div>}
            </section>
            {newsMode === 'manual' && <aside className="writing-guide"><span className="heading-icon"><HelpCircle size={20} /></span><h3>Good context makes better matches.</h3><p>Include company names and the original article text. Exact names help connect mentions to the research network.</p><div><span>01</span><p>Paste the headline and article body.</p></div><div><span>02</span><p>Add a source so evidence stays traceable.</p></div><div><span>03</span><p>Review extracted mentions and company matches.</p></div><p className="microcopy">Manual source details are user supplied. They do not establish publisher verification.</p></aside>}
          </div>
          {analysis && analysis.article.source_type !== 'rss' && analysis.signals.length > 0 && <section className="panel signals-panel"><div className="panel-heading"><div><h2>Signals from this submitted article</h2><p>This explicit analysis is separate from the live RSS feed and its map highlights.</p></div><span className="badge neutral">{originLabel(analysis.article.source_type)}</span></div><div className="signal-list">{signalCards(analysis.signals.map(signal => ({ ...signal,
            article_id: analysis.article.article_id, title: analysis.article.title,
            source: analysis.article.source, source_type: analysis.article.source_type,
            url: analysis.article.url, published_at: analysis.article.published_at,
          })))}</div></section>}
          <section className="panel signals-panel"><div className="panel-heading"><div><h2>RSS signals to review <span className="inline-count">{signals.length}</span></h2><p>Keyword evidence from fetched RSS articles. A mention does not confirm that a company is affected.</p></div><span className="badge amber">Unverified</span></div>{signals.length ? <div className="signal-list">{signalCards(signals)}</div> : <EmptyState icon={Radio} title="No RSS signals to review">RSS headlines remain available above even when no keywords are detected. Manual and test signals are not included here.</EmptyState>}</section>
        </>}

        {view === 'links' && <div className="link-workspace"><section className="panel pair-panel"><div className="panel-heading"><div className="title-with-icon"><span className="heading-icon"><Link2 size={19} /></span><div><h2>Choose your companies</h2><p>Explore one pair at a time.</p></div></div><span className="badge violet">Experimental</span></div><form className="form-content" onSubmit={event => { event.preventDefault(); if (!selected || !target || selected === target) return; void run('Running link inference', async () => { const pair = { source_id: selected, target_id: target }; setPrediction(null); const result = await apiService.predictLink(pair); if (result.source_id !== pair.source_id || result.target_id !== pair.target_id || !Number.isFinite(result.link_score) || result.link_score < 0 || result.link_score > 1) throw new Error('The model returned an invalid result. Please try again.'); setPrediction(result); }); }}><div className="pair-visual" aria-hidden="true"><span><Building2 size={25} /></span><i /><Link2 size={18} /><i /><span><Building2 size={25} /></span></div><label>Source entity<select value={selected} disabled={!!busy || !graph.nodes.length} onChange={event => selectNode(event.target.value)}><option value="">Choose a company</option>{graph.nodes.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label><div className="pair-connector"><Link2 size={14} /><span>Compare with</span></div><label>Target entity<select value={target} disabled={!!busy || !graph.nodes.length} onChange={event => { if (operation.current) return; setTarget(event.target.value); setPrediction(null); }}><option value="">Choose another company</option>{graph.nodes.filter(item => item.id !== selected).map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label><button className="button primary full" disabled={!!busy || !selected || !target || selected === target} type="submit"><Sparkles size={16} />Run link inference<ArrowRight size={16} /></button><p className="microcopy">The current model is symmetric: changing pair direction does not change the score.</p></form></section>
          <section className="panel score-panel"><div className="panel-heading"><div><h2>Link exploration</h2><p>{currentPrediction ? `${node?.name || selected} & ${targetNode?.name || target}` : 'Your result will appear here.'}</p></div><span className="badge neutral">Model score</span></div>{currentPrediction ? <div className="prediction-result" role="status"><span className="prediction-pair">{node?.name || selected} &amp; {targetNode?.name || target}</span><span className="eyebrow">EXPERIMENTAL LINK SCORE</span><strong>{currentPrediction.link_score.toFixed(4)}</strong><p>A model score for this pair, not a calibrated probability.</p><div className="score-track" aria-hidden="true"><div style={{ width: `${currentPrediction.link_score * 100}%` }} /></div><div className="score-scale"><span>0 · Lower model score</span><span>1 · Higher model score</span></div><div className="model-meta"><span><CheckCircle2 size={15} />Inference complete</span><strong>{currentPrediction.model.name}</strong></div><details className="technical-details"><summary>Model details & warnings</summary><code>{currentPrediction.model.version}</code>{currentPrediction.warnings.map(warning => <p key={warning}>{warning}</p>)}</details></div> : <EmptyState icon={Link2} title="A new connection to explore">Choose two companies and run inference. The score comes from the existing graph model.</EmptyState>}<div className="inference-note"><ShieldCheck size={19} /><div><strong>A link score is not a risk forecast.</strong><p>No validated company disruption-risk or delivery-delay model is connected. Use this result as experimental relationship evidence.</p></div></div></section><div className="link-context"><span><Layers3 size={17} /><strong>GraphSAGE</strong>Existing model</span><span><ShieldCheck size={17} /><strong>Uncalibrated</strong>Research use</span><span><ArrowDownRight size={17} /><strong>Symmetric</strong>Pair direction has no effect</span></div></div>}
        <footer><span><GitBranch size={13} />AtmoGraph<span className="footer-divider">/</span>Research workspace</span><span>Observed relationships. Unverified signals. Experimental scores.</span></footer>
      </div>
    </main>
  </div>;
}
