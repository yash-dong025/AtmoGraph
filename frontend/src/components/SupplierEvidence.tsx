import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, ArrowUpRight, Building2, Clock3, FileText, GitBranch, Loader2, Radio, RefreshCw, ShieldCheck } from 'lucide-react';
import axios from 'axios';
import { apiService } from '../services/api';
import { NetworkGraph } from './NetworkGraph';
import type { GraphData, LiveDataStatus, LiveSource, SECFiling, SupplierEvidenceGraph, SupplierObservation } from '../types/api';

function timeLabel(value: string | null | undefined) {
  if (!value || !Number.isFinite(Date.parse(value))) return 'Not recorded';
  return new Date(value).toLocaleString();
}
function sourceError(error: unknown) {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    if (typeof detail === 'string') return detail;
    if (typeof detail?.message === 'string') return detail.message;
    return error.message;
  }
  return error instanceof Error ? error.message : 'The source data could not be loaded.';
}
function publicSource(value: string) {
  try {
    const url = new URL(value);
    return url.protocol === 'https:' && (url.hostname === 'sec.gov' || url.hostname.endsWith('.sec.gov')) && !url.username && !url.password ? url.href : null;
  } catch { return null; }
}
function SourceLink({ url }: { url: string }) {
  const href = publicSource(url);
  return href ? <a className="text-button" href={href} target="_blank" rel="noopener noreferrer">Read SEC source<ArrowUpRight size={13} /></a> : <span className="meta-text">Source link unavailable</span>;
}

export function LiveSourceSummary({ source, status, unavailable = false, queued = false }: {
  source: LiveSource; status: LiveDataStatus | null; unavailable?: boolean; queued?: boolean;
}) {
  const detail = status?.[source];
  const title = source === 'rss' ? 'RSS news' : 'SEC filings';
  const healthy = !!status?.enabled && !!status.leader_active && !unavailable;
  const running = healthy && (queued || detail?.state === 'running' || !!status?.pending_sources.includes(source));
  const labels = { disabled: 'Automatic checks disabled', waiting: 'Scheduled', running: 'Checking sources', success: 'Source check completed', partial: 'Partial source check', failed: 'Source check failed' };
  const label = unavailable ? 'Update status unavailable' : !detail ? 'Checking update status' : !healthy ? 'Automatic checks inactive' : running ? 'Checking sources' : labels[detail.state];
  return <div className="rss-refresh-status live-source-summary" aria-live="polite" aria-busy={running}>
    <div className="rss-refresh-heading"><span className={`rss-status ${unavailable || detail?.state === 'failed' ? 'failed' : running ? 'updating' : detail?.state === 'success' ? 'fetched' : 'cache'}`} role="status">{running && !unavailable ? <Loader2 size={14} className="spin" /> : <Radio size={14} />}{title}: {label}</span></div>
    <p>{healthy && detail?.state !== 'disabled' ? `Backend checks every ${Math.round(detail ? detail.interval_seconds / 60 : 0)} minutes, including when this browser is closed.` : 'Automatic source monitoring is not confirmed active. Stored data remains available.'}</p>
    <div className="live-source-times"><span>Last successful source check: <time dateTime={detail?.last_success_at || undefined}>{timeLabel(detail?.last_success_at)}</time></span><span>Next scheduled check: <time dateTime={detail?.next_check_at || undefined}>{timeLabel(detail?.next_check_at)}</time></span></div>
    {detail?.last_attempt_at && <p className="meta-text">Last attempt: {timeLabel(detail.last_attempt_at)}. Publication and reporting dates stay attached to the original records.</p>}
    {source === 'rss' && detail && Object.keys(detail.counters).length > 0 && <p>{detail.counters.feeds_successful ?? 0} feeds succeeded · {detail.counters.feeds_failed ?? 0} failed · {detail.counters.total_saved ?? 0} new articles saved.</p>}
    {detail?.errors.map((error, index) => <p className="rss-refresh-warning" key={`error-${index}`}>{error}</p>)}
    {detail?.warnings.map((warning, index) => <p className="rss-refresh-warning" key={`warning-${index}`}>{warning}</p>)}
    {unavailable && <p className="rss-refresh-warning">Showing previous data. The displayed check time is not a new successful fetch.</p>}
    {!unavailable && status && !status.leader_active && <p className="rss-refresh-warning">No active update worker is confirmed. Start the local backend monitor to resume scheduled checks.</p>}
  </div>;
}

export function SupplierEvidence({ status, statusUnavailable, refreshBusy, queued, onRequestRefresh }: {
  status: LiveDataStatus | null;
  statusUnavailable: boolean;
  refreshBusy: boolean;
  queued: boolean;
  onRequestRefresh: () => Promise<void>;
}) {
  const [evidence, setEvidence] = useState<SupplierEvidenceGraph | null>(null);
  const [filings, setFilings] = useState<SECFiling[]>([]);
  const [observations, setObservations] = useState<SupplierObservation[]>([]);
  const [loaded, setLoaded] = useState({ graph: false, filings: false, observations: false });
  const [errors, setErrors] = useState<Partial<Record<'graph' | 'filings' | 'observations' | 'request', string>>>({});
  const [selected, setSelected] = useState('');
  const mounted = useRef(false);
  const loading = useRef(false);
  const requestInFlight = useRef(false);
  const version = useRef(0);

  const readEvidence = useCallback(async () => {
    if (loading.current || !mounted.current || document.visibilityState === 'hidden') return;
    loading.current = true;
    const ticket = ++version.current;
    async function read<T>(resource: 'graph' | 'filings' | 'observations', request: Promise<T>, apply: (value: T) => void) {
      try {
        const result = await request;
        if (!mounted.current || ticket !== version.current) return;
        apply(result);
        setLoaded(current => ({ ...current, [resource]: true }));
        setErrors(current => ({ ...current, [resource]: undefined }));
      } catch (error) {
        if (mounted.current && ticket === version.current) setErrors(current => ({ ...current, [resource]: `${sourceError(error)} Previously loaded evidence is kept.` }));
      }
    }
    try {
      await Promise.all([
        read('graph', apiService.getSupplierEvidence(), result => setEvidence(current => current && JSON.stringify([current.nodes, current.edges, current.warnings]) === JSON.stringify([result.nodes, result.edges, result.warnings]) ? current : result)),
        read('filings', apiService.getSECFilings(), result => setFilings(result.items)),
        read('observations', apiService.getSupplierObservations(), result => setObservations(result.items)),
      ]);
    } finally { loading.current = false; }
  }, []);
  useEffect(() => {
    mounted.current = true;
    void readEvidence();
    const visible = () => { if (document.visibilityState !== 'hidden') void readEvidence(); };
    const timer = window.setInterval(visible, 30000);
    document.addEventListener('visibilitychange', visible);
    return () => {
      mounted.current = false;
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', visible);
    };
  }, [readEvidence]);
  useEffect(() => { void readEvidence(); }, [status?.sec.state, status?.sec.last_attempt_at, readEvidence]);

  const eligible = useMemo(() => (evidence?.edges || []).filter(edge => edge.review.decision === 'approved'
    && edge.relationship_status === 'reported_ongoing' && edge.relationship_basis === 'reviewed_sec_disclosure'), [evidence]);
  const graph = useMemo<GraphData>(() => {
    const linkedIds = new Set(eligible.flatMap(edge => [edge.source_id, edge.target_id]));
    const nodes = (evidence?.nodes || []).flatMap(node => node.kind && linkedIds.has(node.id) ? [{ id: node.id, name: node.name || node.id, kind: node.kind, country: node.country }] : []);
    const ids = new Set(nodes.map(node => node.id));
    return { nodes, edges: eligible.filter(edge => ids.has(edge.source_id) && ids.has(edge.target_id)).map(edge => ({ source: edge.source_id, target: edge.target_id, kind: 'SUPPLIES_TO', transit_days: null, source_dataset: 'reviewed_sec_disclosure' })) };
  }, [evidence, eligible]);
  const selectedNode = graph.nodes.find(node => node.id === selected) || graph.nodes[0];
  const shownEdges = selectedNode ? eligible.filter(edge => edge.source_id === selectedNode.id || edge.target_id === selectedNode.id) : eligible;
  const pending = observations.filter(item => item.review_status === 'pending');
  const planned = observations.filter(item => item.relationship_status === 'announced_planned');
  const unreviewedFilings = filings.filter(filing => !observations.some(item => item.filing_id === filing.filing_id && item.review_status !== 'pending'));
  const requestRefresh = async () => {
    if (requestInFlight.current) return;
    requestInFlight.current = true;
    setErrors(current => ({ ...current, request: undefined }));
    try { await onRequestRefresh(); }
    catch (error) { if (mounted.current) setErrors(current => ({ ...current, request: sourceError(error) })); }
    finally { requestInFlight.current = false; }
  };

  return <div className="supplier-evidence">
    <div className="section-toolbar"><div className="evidence-intro"><ShieldCheck size={18} /><span>Reviewed disclosures stay separate from the historical research graph.</span></div><button className="button secondary" disabled={refreshBusy} onClick={() => void requestRefresh()}><RefreshCw size={15} className={queued || status?.sec.state === 'running' ? 'spin' : undefined} />Check SEC now</button></div>
    <LiveSourceSummary source="sec" status={status} unavailable={statusUnavailable} queued={queued} />
    {Object.values(errors).some(Boolean) && <div className="alert warning" role="status"><FileText size={18} /><div><strong>Some evidence could not be refreshed.</strong><p>{Object.values(errors).filter(Boolean).join(' ')}</p></div></div>}
    <section className="stats-grid" aria-label="SEC evidence statistics">
      <div className="stat-card"><span className="stat-icon teal"><GitBranch size={19} /></span><div><span>Ongoing disclosures</span><strong>{loaded.graph ? eligible.length : '—'}</strong><small>Approved records in this view</small></div></div>
      <div className="stat-card"><span className="stat-icon amber"><Clock3 size={19} /></span><div><span>Pending assertions</span><strong>{loaded.observations ? pending.length : '—'}</strong><small>Awaiting explicit source review</small></div></div>
      <div className="stat-card"><span className="stat-icon violet"><FileText size={19} /></span><div><span>Unreviewed filings</span><strong>{loaded.filings && loaded.observations ? unreviewedFilings.length : '—'}</strong><small>No reviewed assertion in this page</small></div></div>
      <div className="stat-card"><span className="stat-icon blue"><Building2 size={19} /></span><div><span>Announced / planned</span><strong>{loaded.observations ? planned.length : '—'}</strong><small>Excluded from ongoing links</small></div></div>
    </section>
    <div className="evidence-grid">
      <section className="panel network-panel"><div className="panel-heading"><div><h2>Reviewed SEC relationship map</h2><p>Supplier to customer. Select a company to read its supporting disclosures.</p></div><span className="badge teal">SEC evidence</span></div>
        {graph.nodes.length ? <NetworkGraph graph={graph} selected={selectedNode?.id || ''} reached={new Set()} mentioned={new Set()} onSelect={setSelected} /> : <div className="empty-state"><ShieldCheck size={26} /><h3>{loaded.graph ? 'No approved ongoing disclosures yet' : errors.graph ? 'Evidence map is unavailable' : 'Loading reviewed evidence'}</h3><p>Automatic filing checks do not approve supplier claims. Planned or unreviewed assertions do not appear as ongoing supply links.</p></div>}
        {!!evidence && graph.nodes.length < evidence.nodes.length && <p className="evidence-note">Some source nodes lack a supported entity kind and are omitted from the map. Their source records remain available below.</p>}
      </section>
      <section className="panel evidence-selection"><div className="panel-heading"><div><h2>{selectedNode?.name || 'Source-backed relationships'}</h2><p>Evidence for the selected company.</p></div></div>
        <div className="evidence-details">{shownEdges.map(edge => <article className="evidence-card" key={edge.observation_id}>
          <div className="entity-chips"><span>{edge.source_name || edge.supplier_name}</span><ArrowRight size={15} /><span>{edge.target_name || edge.customer_name}</span></div>
          <p>{edge.scope}</p>
          <dl><div><dt>Filed</dt><dd>{edge.source_published_on}</dd></div><div><dt>Contract validity</dt><dd>{edge.validity_status === 'current_contract_validity_unknown' ? 'Current contract validity unknown' : `${edge.valid_from} to ${edge.valid_to}`}</dd></div><div><dt>Review</dt><dd>{edge.review.reviewer_kind === 'agent' ? 'Agent review' : 'Human-labeled review'} · caller asserted</dd></div></dl>
          {edge.filer_context_role && <p className="meta-text">The {edge.filer_context_role} role uses the named filing registrant as context.</p>}
          <SourceLink url={edge.source_url} />
          <details className="technical-details"><summary>Supporting source passage</summary><p>{edge.evidence}</p><span>Retrieved {timeLabel(edge.retrieved_at)}</span><span>Reviewed {timeLabel(edge.review.reviewed_at)}</span><code>{edge.observation_id}</code></details>
        </article>)}{!shownEdges.length && <p className="list-empty">No eligible reviewed relationship is available for this selection. Missing evidence does not mean no relationship or no risk.</p>}</div>
      </section>
    </div>
    <section className="panel evidence-filings"><div className="panel-heading"><div><h2>Recent stored SEC filings</h2><p>Automatically imported source documents. A filing is not a verified supplier claim.</p></div><span className="badge neutral">Latest {filings.length}</span></div>
      <div className="evidence-records">{filings.map(filing => <article className="evidence-filing" key={filing.filing_id}><div><span className="badge neutral">{filing.form}</span><h3>{filing.company_name}</h3><p>Filed {filing.filing_date}{filing.report_date ? ` · Reporting date ${filing.report_date}` : ''}</p><span className="meta-text">{!loaded.observations ? 'Review state not loaded' : unreviewedFilings.some(item => item.filing_id === filing.filing_id) ? 'No reviewed assertions in this page' : 'Has reviewed assertions'}</span>{filing.text_truncated && <p className="rss-refresh-warning">Source text was truncated; some claims may be outside this snapshot.</p>}</div><SourceLink url={filing.source_url} /></article>)}{!filings.length && <p className="list-empty">{loaded.filings ? 'No SEC filings have been stored yet.' : errors.filings ? 'Stored filings are unavailable.' : 'Loading stored filings…'}</p>}</div>
    </section>
    {observations.length > 0 && <section className="panel evidence-observations"><details><summary>Other assertion states and review history ({observations.filter(item => item.review_status !== 'approved' || item.relationship_status !== 'reported_ongoing').length})</summary><div className="evidence-records">{observations.filter(item => item.review_status !== 'approved' || item.relationship_status !== 'reported_ongoing').map(item => <article className="evidence-filing" key={item.observation_id}><div><h3>{item.supplier_name} / {item.customer_name}</h3><p>{item.relationship_status.replace(/_/g, ' ')} · {item.review_status}</p><p>{item.scope}</p><span className="meta-text">Filed {item.source_published_on}; {item.reviews.length} review decisions.</span></div><SourceLink url={item.source_url} /></article>)}</div></details></section>}
    {status?.sec.issuers.length ? <section className="panel evidence-watchlist"><div className="panel-heading"><div><h2>SEC company watchlist</h2><p>Latest per-company source check; unchanged filings are expected between disclosures.</p></div></div><div className="evidence-records">{status.sec.issuers.map(issuer => <article className="evidence-filing" key={issuer.cik}><div><h3>{issuer.company_name || `CIK ${issuer.cik}`}</h3><p>{issuer.state} · {issuer.filings_seen} seen · {issuer.filings_imported} imported · {issuer.filings_unchanged} already stored</p><span className="meta-text">{issuer.cached ? 'Cached metadata from' : 'Source checked'} {timeLabel(issuer.fetched_at)}</span>{issuer.errors.map((error, index) => <p className="rss-refresh-warning" key={index}>{error}</p>)}</div></article>)}</div></section> : null}
    <p className="evidence-note">The backend keeps polling while it runs. New documents await explicit relationship review. Dated disclosures do not guarantee current shipments, and this view does not produce risk probabilities or delivery-delay forecasts.</p>
  </div>;
}
