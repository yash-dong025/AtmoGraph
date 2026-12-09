// Actual React/App/client logic with only the HTTP adapter replaced.
// react-test-renderer does not implement browser layout, focus, pointer capture,
// SVG geometry, CSS or accessibility-tree behavior. Those checks need a browser.
import { build } from 'esbuild';
import { mkdir, writeFile, unlink } from 'node:fs/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import React from 'react';
import TestRenderer, { act } from 'react-test-renderer';
import axios from 'axios';
import assert from 'node:assert/strict';

const frontend = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const generated = path.join(frontend, 'tests', `.app-test-${process.pid}.mjs`);
const bundle = await build({
  stdin: {
    contents: `export { default } from ${JSON.stringify(path.join(frontend, 'src/App.tsx'))};
      export { NetworkGraph } from ${JSON.stringify(path.join(frontend, 'src/components/NetworkGraph.tsx'))};`,
    resolveDir: frontend, loader: 'tsx', sourcefile: 'component-test-entry.tsx',
  }, bundle: true,
  platform: 'node', format: 'esm', packages: 'external', jsx: 'automatic',
  write: false, loader: { '.css': 'empty' },
  define: { 'import.meta.env.VITE_API_BASE_URL': '""' },
  plugins: [{
    name: 'test-http-transport-only',
    setup(builder) {
      builder.onResolve({ filter: /^axios$/ }, () => ({ path: 'axios-http-adapter', namespace: 'test-http' }));
      builder.onResolve({ filter: /^actual-axios$/ }, () => ({ path: 'axios', external: true }));
      builder.onLoad({ filter: /.*/, namespace: 'test-http' }, () => ({
        loader: 'js', contents: `
          import realAxios from 'actual-axios';
          export * from 'actual-axios';
          export default {...realAxios, create(options) {
            return realAxios.create({...options, adapter: config => globalThis.__atmographHttp(config)});
          }};
        `,
      }));
    },
  }],
});
await mkdir(path.dirname(generated), { recursive: true });
await writeFile(generated, bundle.outputFiles[0].contents);
let App, NetworkGraph;
try {
  const compiled = await import(pathToFileURL(generated).href);
  App = compiled.default;
  NetworkGraph = compiled.NetworkGraph;
}
finally { await unlink(generated); }

class MemoryStorage {
  values = new Map();
  getItem(key) { return this.values.get(key) ?? null; }
  setItem(key, value) { this.values.set(key, String(value)); }
  removeItem(key) { this.values.delete(key); }
  clear() { this.values.clear(); }
}

export function fakeWindow(hash = '#network') {
  const events = new EventTarget();
  const documentEvents = new EventTarget();
  const localStorage = new MemoryStorage();
  const intervals = new Map();
  let nextTimer = 0;
  let elapsed = 0;
  const document = {
    visibilityState: 'visible',
    get hidden() { return this.visibilityState !== 'visible'; },
    addEventListener: documentEvents.addEventListener.bind(documentEvents),
    removeEventListener: documentEvents.removeEventListener.bind(documentEvents),
  };
  let currentHash = hash;
  const location = {
    get hash() { return currentHash; },
    set hash(value) {
      currentHash = value;
      queueMicrotask(() => events.dispatchEvent(new Event('hashchange')));
    },
    get href() { return `http://localhost:3000/${currentHash}`; },
  };
  const window = {
    location, localStorage, sessionStorage: new MemoryStorage(),
    addEventListener: events.addEventListener.bind(events),
    removeEventListener: events.removeEventListener.bind(events),
    dispatchEvent: events.dispatchEvent.bind(events),
    setTimeout, clearTimeout, scrollTo() {},
    setInterval(callback, delay) { const id = ++nextTimer; intervals.set(id, { callback, delay, due: elapsed + delay }); return id; },
    clearInterval(id) { intervals.delete(id); },
    document,
    async advanceTimers(milliseconds) {
      const until = elapsed + milliseconds;
      for (;;) {
        const due = [...intervals.values()].filter(timer => timer.due <= until).sort((a, b) => a.due - b.due)[0];
        if (!due) break;
        elapsed = due.due;
        due.due += due.delay;
        await due.callback();
      }
      elapsed = until;
    },
    setVisibility(state) { document.visibilityState = state; documentEvents.dispatchEvent(new Event('visibilitychange')); },
    get intervalCount() { return intervals.size; },
    history: {
      replaceState(_state, _title, url) { if (url) currentHash = String(url).includes('#') ? `#${String(url).split('#')[1]}` : ''; },
      pushState(_state, _title, url) { if (url) location.hash = String(url).includes('#') ? `#${String(url).split('#')[1]}` : ''; },
    },
  };
  globalThis.window = window;
  globalThis.document = document;
  globalThis.localStorage = localStorage;
  return window;
}

export function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

export function text(node) {
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (node == null || typeof node === 'boolean') return '';
  return (node.children || []).map(text).join(' ');
}

export function button(renderer, label) {
  const matches = renderer.root.findAll(node => node.type === 'button' &&
    (typeof label === 'string' ? text(node).trim() === label : label.test(text(node))));
  if (matches.length !== 1) throw new Error(`Expected one button '${label}', found ${matches.length}`);
  return matches[0];
}

export function labeled(renderer, label) {
  const direct = renderer.root.findAll(node => typeof node.type === 'string' && node.props['aria-label'] === label);
  if (direct.length === 1) return direct[0];
  const wrappers = renderer.root.findAll(node => node.type === 'label' && text(node).trim().startsWith(label));
  const controls = wrappers.flatMap(node => node.findAll(child => ['input', 'textarea', 'select'].includes(child.type)));
  if (controls.length !== 1) throw new Error(`Expected one control '${label}', found ${controls.length}`);
  return controls[0];
}

export async function change(control, value) {
  await act(async () => { control.props.onChange({ target: { value } }); });
}

export async function click(control) {
  await act(async () => { await actionHandler(control)({ preventDefault() {} }); });
}

export function actionHandler(control) {
  if (typeof control.props.onClick === 'function') return control.props.onClick;
  if (control.type === 'button' && (!control.props.type || control.props.type === 'submit')) {
    let ancestor = control.parent;
    while (ancestor && ancestor.type !== 'form') ancestor = ancestor.parent;
    if (ancestor && typeof ancestor.props.onSubmit === 'function') return ancestor.props.onSubmit;
  }
  throw new Error('No click or enclosing form submission handler found');
}

export async function navigate(window, hash) {
  await act(async () => { window.location.hash = hash; await Promise.resolve(); });
}

export async function flush() {
  await act(async () => { await new Promise(resolve => setImmediate(resolve)); });
}

export async function mountGraphs(propsList) {
  let renderer;
  await act(async () => {
    renderer = TestRenderer.create(React.createElement(React.Fragment, null,
      ...propsList.map((props, index) => React.createElement(NetworkGraph, {
        graph: fixtures.graph, selected: fixtures.graph.nodes[0].id,
        reached: new Set(), mentioned: new Set(), onSelect() {}, key: index, ...props,
      }))));
  });
  return { renderer, async close() { await act(async () => renderer.unmount()); } };
}

export function httpFailure(status, detail) {
  const error = new axios.AxiosError(`HTTP ${status}`);
  error.response = { status, data: { detail } };
  return error;
}

export const fixtures = {
  monitor: {
    enabled: true, leader_active: true, started_at: '2026-12-09T10:00:00Z', updated_at: '2026-12-09T10:01:00Z', running: false, pending_sources: [], warnings: [],
    rss: { state: 'partial', interval_seconds: 300, last_attempt_at: '2026-12-09T10:00:00Z', last_success_at: '2026-12-09T10:00:01Z', next_check_at: '2026-12-09T10:05:01Z', counters: { feeds_successful: 1, feeds_failed: 1, total_fetched: 2, total_saved: 0, analyzed: 1, failed: 0, deferred: 0 }, errors: ['Synthetic unavailable feed'], warnings: [], issuers: [] },
    sec: { state: 'success', interval_seconds: 900, last_attempt_at: '2026-12-09T10:00:00Z', last_success_at: '2026-12-09T10:00:02Z', next_check_at: '2026-12-09T10:15:02Z', counters: { filings_seen: 1, filings_imported: 1, filings_unchanged: 0 }, errors: [], warnings: [], issuers: [{ cik: '0000320193', company_name: 'Synthetic SEC QA Issuer', state: 'success', fetched_at: '2026-12-09T10:00:02Z', cached: false, filings_seen: 1, filings_imported: 1, filings_unchanged: 0, errors: [], warnings: [] }] },
  },
  graph: {
    nodes: [
      { id: 'sampoq:ticker:AAPL', name: 'Apple', kind: 'COMPANY', country: null, source_dataset: 'sampoq', ml_available: true },
      { id: 'sampoq:ticker:TSLA', name: 'Tesla', kind: 'COMPANY', country: null, source_dataset: 'sampoq', ml_available: true },
    ],
    edges: [{ source: 'sampoq:ticker:AAPL', target: 'sampoq:ticker:TSLA', kind: 'SUPPLIES_TO', transit_days: null }],
  },
  rss: { article_id: "rss:company's-update", title: 'Apple announces product update', description: 'Synthetic stored RSS transport fixture.', source: 'Fixture RSS feed', source_type: 'rss', url: 'https://example.org/apple' },
  signal: { id: 'fixture:FIRE', kind: 'FIRE', evidence: 'Synthetic test only', verification_status: 'unverified', detection_method: 'keyword_rule_v1', entity_ids: ['sampoq:ticker:AAPL'], title: 'Synthetic signal', source: 'Fixture', source_type: 'mock' },
};

export function analysis(article) {
  return {
    article_id: article.article_id || 'canonical:article', nlp_status: 'stored', graph_status: 'committed', analysis_revision: 'revision-fixture',
    article: { ...article, article_id: article.article_id || 'canonical:article' },
    annotation: { model_name: 'synthetic-test-model', entity_count: 1, entities: [{ text: 'Apple', normalized_name: 'Apple', entity_type: 'COMPANY', extraction_method: 'rule' }] },
    matches: [{ name: 'Apple', status: 'matched', matched_entity_id: 'sampoq:ticker:AAPL', matched_name: 'Apple', suggestions: [] }],
    matched_entity_ids: ['sampoq:ticker:AAPL'], signals: [], warnings: ['Synthetic transport fixture'],
  };
}

export async function mount({ hash = '#network', overrides = {}, graph = fixtures.graph, news = [fixtures.rss], signals = [], strictMode = false } = {}) {
  const window = fakeWindow(hash);
  const calls = [];
  const unexpectedRequests = [];
  const handlers = { ...overrides };
  globalThis.__atmographHttp = async config => {
    const method = config.method.toUpperCase();
    const url = config.url;
    const body = typeof config.data === 'string' ? JSON.parse(config.data) : config.data;
    calls.push({ method, url, body });
    const exact = handlers[`${method} ${url}`];
    let data;
    if (exact !== undefined) data = typeof exact === 'function' ? await exact({ method, url, body }) : exact;
    else if (method === 'GET' && url === '/health') data = { status: 'healthy', database: 'connected' };
    else if (method === 'GET' && url.startsWith('/api/v1/graph?')) data = graph;
    else if (method === 'GET' && url.startsWith('/api/v1/news/signals')) data = signals;
    else if (method === 'GET' && url === '/api/v1/news/health') data = { status: 'ok', model_available: true };
    else if (method === 'GET' && url === '/api/v1/live-data/status') data = fixtures.monitor;
    else if (method === 'POST' && url.startsWith('/api/v1/live-data/refresh?source=')) data = { status: 'queued', sources: [url.split('source=')[1]], queued_at: '2026-12-09T10:02:00Z' };
    else if (method === 'GET' && url === '/api/v1/supplier-evidence/graph?limit=100') data = { nodes: [], edges: [], generated_at: '2026-12-09T10:00:02Z', view: 'reviewed_sec_disclosures', warnings: ['Synthetic source-bound transport fixture; no risk forecast.'] };
    else if (method === 'GET' && url === '/api/v1/supplier-evidence/filings?limit=20') data = { items: [], limit: 20, offset: 0 };
    else if (method === 'GET' && url === '/api/v1/supplier-evidence/observations?limit=100') data = { items: [], limit: 100, offset: 0 };
    else if (method === 'GET' && url.startsWith('/api/v1/news?')) data = { items: news, total: news.length };
    else if (method === 'POST' && url.startsWith('/api/v1/news/analyze/')) data = analysis(news.find(article => url.endsWith(encodeURIComponent(article.article_id))) || fixtures.rss);
    else if (method === 'POST' && url === '/api/v1/news/analyze') data = analysis(body);
    else if (method === 'POST' && url === '/api/v1/news/ingest') data = { source: 'rss', total_fetched: 2, total_saved: 0, feeds_successful: 1, feeds_failed: 1, status: 'partial', errors: ['Synthetic unavailable feed'], started_at: '2026-12-07T12:00:00Z', finished_at: '2026-12-07T12:00:01Z' };
    else if (method === 'POST' && url.startsWith('/api/v1/news/analyze-recent')) data = { status: 'success', analysis: { requested: 1, analyzed: 1, failed: 0, deferred: 0, signals_detected: 0 }, cached: false, finished_at: '2026-12-07T12:00:02Z', errors: [], warnings: [] };
    else if (method === 'GET' && url.startsWith('/api/v1/graph/downstream/')) data = { source_id: 'sampoq:ticker:AAPL', max_hops: 3, downstream: [{ entity_id: 'sampoq:ticker:TSLA', name: 'Tesla', kind: 'COMPANY', country: null, hops: 1, path: ['sampoq:ticker:AAPL', 'sampoq:ticker:TSLA'] }] };
    else if (method === 'POST' && url === '/api/v1/link-predictions') data = { ...body, task: 'link_prediction', link_score: 0.42, score_type: 'model_score', score_semantics: 'Experimental fixture', probability_calibrated: false, prediction_status: 'experimental', source: { id: body.source_id }, target: { id: body.target_id }, model: { name: 'GraphSAGE', version: 'fixture-version' }, warnings: ['Uncalibrated test fixture'] };
    else {
      unexpectedRequests.push(`${method} ${url}`);
      throw new Error(`Unexpected HTTP request: ${method} ${url}`);
    }
    return { data, status: 200, statusText: 'OK', headers: {}, config };
  };
  let renderer;
  await act(async () => { renderer = TestRenderer.create(strictMode ? React.createElement(React.StrictMode, null, React.createElement(App)) : React.createElement(App)); });
  await flush();
  return { renderer, window, calls, handlers,
    async close() {
      await act(async () => renderer.unmount());
      delete globalThis.window; delete globalThis.document; delete globalThis.localStorage; delete globalThis.__atmographHttp;
      assert.deepEqual(unexpectedRequests, [], 'Every application HTTP request must have an explicit transport fixture');
    },
  };
}
