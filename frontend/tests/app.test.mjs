import assert from 'node:assert/strict';
import { test } from 'node:test';
import { act } from 'react-test-renderer';
import {
  actionHandler, analysis, button, change, click, deferred, fixtures, flush, httpFailure,
  labeled, mount, navigate, text,
} from './component-harness.mjs';

const rendered = renderer => text(renderer.root);
const posts = context => context.calls.filter(call => call.method === 'POST');
const articleButton = renderer => button(renderer, /Apple announces product update/);

async function manualDraft(context, title = 'Synthetic article draft') {
  await navigate(context.window, '#news');
  await click(button(context.renderer, 'Write article'));
  await change(labeled(context.renderer, 'Headline'), title);
  await change(labeled(context.renderer, 'Article text'), 'Synthetic test input only. Apple supplier update.');
}

test('network boot renders real fixture graph and independent service state', async () => {
  const context = await mount();
  try {
    assert.match(rendered(context.renderer), /Apple/);
    assert.match(rendered(context.renderer), /Tesla/);
    assert.equal(context.calls.filter(call => call.url.startsWith('/api/v1/graph?')).length, 1);
    assert.ok(context.calls.some(call => call.url === '/api/v1/news/health'));
    const nav = context.renderer.root.findAll(node => node.type === 'a' && node.props.href === '#network');
    assert.ok(nav.some(node => node.props['aria-current'] === 'page'));
  } finally { await context.close(); }
});

test('hash navigation and legacy aliases select views without dropping article draft', async () => {
  const context = await mount({ hash: '#overview' });
  try {
    await manualDraft(context, 'Draft survives navigation');
    await navigate(context.window, '#inference');
    assert.ok(labeled(context.renderer, 'Source entity'));
    assert.ok(labeled(context.renderer, 'Target entity'));
    const active = context.renderer.root.findAll(node => node.type === 'a' && node.props.href === '#links' && node.props['aria-current'] === 'page');
    assert.equal(active.length, 1);
    await navigate(context.window, '#news');
    assert.equal(labeled(context.renderer, 'Headline').props.value, 'Draft survives navigation');
    await navigate(context.window, '#overview');
    assert.ok(context.renderer.root.findAll(node => node.type === 'a' && node.props.href === '#network' && node.props['aria-current'] === 'page').length);
  } finally { await context.close(); }
});

test('stored RSS analysis dispatches canonical ID only through actual API client', async () => {
  const context = await mount({ hash: '#news' });
  try {
    await click(articleButton(context.renderer));
    const headline = labeled(context.renderer, 'Headline');
    assert.ok(headline.props.readOnly || headline.props.disabled, 'Stored provenance must not be editable');
    await click(button(context.renderer, 'Analyze & save'));
    const call = posts(context).find(call => call.url.startsWith('/api/v1/news/analyze/'));
    assert.equal(call.url, `/api/v1/news/analyze/${encodeURIComponent(fixtures.rss.article_id)}`);
    assert.equal(call.body, undefined);
    assert.match(rendered(context.renderer), /Apple/);
    assert.match(rendered(context.renderer), /saved|committed/i);
  } finally { await context.close(); }
});

test('explicit manual copy clears stored ID and RSS URL, preserving canonical RSS record', async () => {
  const context = await mount({ hash: '#news' });
  try {
    await click(articleButton(context.renderer));
    await click(button(context.renderer, 'Edit as manual copy'));
    assert.equal(labeled(context.renderer, 'Source URL').props.value, '');
    await change(labeled(context.renderer, 'Headline'), 'Edited synthetic manual copy');
    await click(button(context.renderer, 'Analyze & save'));
    const call = posts(context).find(call => call.url === '/api/v1/news/analyze');
    assert.ok(call);
    assert.equal(call.body.source_type, 'manual');
    assert.equal(call.body.article_id, undefined);
    assert.equal(call.body.url, '');
    assert.equal(call.body.title, 'Edited synthetic manual copy');
    assert.equal(fixtures.rss.title, 'Apple announces product update');
  } finally { await context.close(); }
});

test('partial graph failure retains canonical article ID for safe retry', async () => {
  const context = await mount({ hash: '#news', overrides: {
    'POST /api/v1/news/analyze': () => { throw httpFailure(503, { message: 'Graph save failed; canonical article retained', nlp_status: 'stored', graph_status: 'not_committed', article_id: 'canonical:retry' }); },
    'POST /api/v1/news/analyze/canonical%3Aretry': () => analysis({ ...fixtures.rss, article_id: 'canonical:retry', source_type: 'manual' }),
  } });
  try {
    await manualDraft(context);
    await click(button(context.renderer, 'Analyze & save'));
    assert.match(rendered(context.renderer), /Graph save failed/);
    await click(button(context.renderer, 'Analyze & save'));
    assert.equal(posts(context).filter(call => call.url === '/api/v1/news/analyze').length, 1);
    const retry = posts(context).find(call => call.url === '/api/v1/news/analyze/canonical%3Aretry');
    assert.ok(retry);
    assert.equal(retry.body, undefined);
  } finally { await context.close(); }
});

test('same-turn duplicate article invocation cannot dispatch two writes', async () => {
  const request = deferred();
  const context = await mount({ hash: '#news', overrides: { 'POST /api/v1/news/analyze': () => request.promise } });
  try {
    await manualDraft(context);
    const action = actionHandler(button(context.renderer, 'Analyze & save'));
    let first, second;
    await act(async () => {
      first = action({ preventDefault() {} });
      second = action({ preventDefault() {} });
      await Promise.resolve();
    });
    assert.equal(posts(context).filter(call => call.url === '/api/v1/news/analyze').length, 1);
    assert.ok(button(context.renderer, 'Analyze & save').props.disabled);
    await act(async () => { request.resolve(analysis({ ...fixtures.rss, source_type: 'manual' })); await Promise.all([first, second]); });
  } finally { request.resolve(analysis(fixtures.rss)); await context.close(); }
});

test('inference request and displayed pair stay consistent; identical target is blocked', async () => {
  const context = await mount({ hash: '#links' });
  try {
    await change(labeled(context.renderer, 'Source entity'), 'sampoq:ticker:AAPL');
    await change(labeled(context.renderer, 'Target entity'), 'sampoq:ticker:TSLA');
    await click(button(context.renderer, 'Run link inference'));
    const call = posts(context).find(call => call.url === '/api/v1/link-predictions');
    assert.deepEqual(call.body, { source_id: 'sampoq:ticker:AAPL', target_id: 'sampoq:ticker:TSLA' });
    assert.match(rendered(context.renderer), /0\.4200/);
    const pairResult = context.renderer.root.findAll(node =>
      node.type === 'div' && node.props.role === 'status' && /0\.4200/.test(text(node)));
    assert.equal(pairResult.length, 1);
    assert.match(text(pairResult[0]), /Apple/);
    assert.match(text(pairResult[0]), /Tesla/);
    assert.match(rendered(context.renderer), /uncalibrated/i);
    await change(labeled(context.renderer, 'Target entity'), 'sampoq:ticker:AAPL');
    assert.notEqual(labeled(context.renderer, 'Target entity').props.value, labeled(context.renderer, 'Source entity').props.value,
      'An invalid target must be cleared or replaced with a distinct valid entity');
    assert.equal(posts(context).filter(call => call.url === '/api/v1/link-predictions').length, 1,
      'Repairing the selected pair must not dispatch inference automatically');
    assert.doesNotMatch(rendered(context.renderer), /0\.4200/, 'Pair changes invalidate the previous score');
  } finally { await context.close(); }
});

test('single-company graph blocks form submission without inventing another target', async () => {
  const context = await mount({ hash: '#links', graph: { nodes: [fixtures.graph.nodes[0]], edges: [] } });
  try {
    const submit = button(context.renderer, 'Run link inference');
    assert.ok(submit.props.disabled);
    await click(submit);
    assert.equal(posts(context).filter(call => call.url === '/api/v1/link-predictions').length, 0);
    assert.equal(labeled(context.renderer, 'Target entity').props.value, '');
  } finally { await context.close(); }
});

for (const [label, invalid] of [
  ['mismatched pair IDs', { target_id: 'different:pair' }],
  ['NaN', { link_score: Number.NaN }],
  ['positive infinity', { link_score: Number.POSITIVE_INFINITY }],
  ['negative score', { link_score: -0.01 }],
  ['score above one', { link_score: 1.01 }],
]) {
  test(`invalid inference response is shown as error without a fake score: ${label}`, async () => {
    const context = await mount({ hash: '#links', overrides: {
      'POST /api/v1/link-predictions': ({ body }) => ({
        ...body, task: 'link_prediction', link_score: 0.42,
        model: { name: 'GraphSAGE', version: 'fixture' }, warnings: [], ...invalid,
      }),
    } });
    try {
      await click(button(context.renderer, 'Run link inference'));
      assert.match(rendered(context.renderer), /invalid result/i);
      assert.equal(context.renderer.root.findAll(node => node.type === 'div' && node.props.className === 'prediction-result').length, 0);
    } finally { await context.close(); }
  });
}

test('NLP outage disables article submission while graph remains available', async () => {
  const context = await mount({ hash: '#news', overrides: {
    'GET /api/v1/news/health': () => { throw httpFailure(503, 'NLP offline'); },
  } });
  try {
    await manualDraft(context);
    assert.ok(button(context.renderer, 'Analyze & save').props.disabled);
    assert.match(rendered(context.renderer), /extraction is unavailable/i);
    await navigate(context.window, '#network');
    assert.match(rendered(context.renderer), /Apple/);
    assert.match(rendered(context.renderer), /Tesla/);
    assert.equal(posts(context).filter(call => call.url === '/api/v1/news/analyze').length, 0);
  } finally { await context.close(); }
});

test('signal company control navigates to the selected company in network view', async () => {
  const context = await mount({ hash: '#news', signals: [{ ...fixtures.signal, source_type: 'rss' }] });
  try {
    const controls = context.renderer.root.findAll(node => node.type === 'button' && text(node).trim() === 'Apple');
    assert.equal(controls.length, 1);
    await click(controls[0]);
    await flush();
    const active = context.renderer.root.findAll(node => node.type === 'a' && node.props.href === '#network' && node.props['aria-current'] === 'page');
    assert.equal(active.length, 1);
    const company = context.renderer.root.findAll(node => node.type === 'button' && node.props['aria-pressed'] === true && /Apple/.test(text(node)));
    assert.equal(company.length, 1);
  } finally { await context.close(); }
});

test('partial resource failures do not discard a successful graph response', async () => {
  const context = await mount({ overrides: {
    'GET /health': () => { throw httpFailure(503, 'Health check unavailable'); },
    'GET /api/v1/news/signals?source_type=rss': () => { throw httpFailure(503, 'Signals unavailable'); },
  } });
  try {
    assert.match(rendered(context.renderer), /Apple/);
    assert.match(rendered(context.renderer), /Tesla/);
    assert.match(rendered(context.renderer), /unavailable|failed/i);
  } finally { await context.close(); }
});

test('committed analysis stays visible if follow-up refresh fails', async () => {
  const context = await mount({ hash: '#news' });
  try {
    await manualDraft(context, 'Committed despite unavailable refresh');
    context.handlers['GET /api/v1/graph?limit=500'] = () => { throw httpFailure(503, 'Refresh unavailable'); };
    context.handlers['GET /api/v1/news/signals?source_type=rss'] = () => { throw httpFailure(503, 'Signal refresh unavailable'); };
    await click(button(context.renderer, 'Analyze & save'));
    assert.match(rendered(context.renderer), /saved|committed/i);
    assert.match(rendered(context.renderer), /synthetic-test-model/);
    assert.equal(posts(context).filter(call => call.url === '/api/v1/news/analyze').length, 1);
  } finally { await context.close(); }
});

test('empty data and API errors remain explicit without fake inference results', async () => {
  const context = await mount({ hash: '#links', graph: { nodes: [], edges: [] }, news: [], signals: [] });
  try {
    assert.ok(button(context.renderer, 'Run link inference').props.disabled);
    assert.doesNotMatch(rendered(context.renderer), /0\.0000/);
    await navigate(context.window, '#news');
    assert.match(rendered(context.renderer), /no.*article|empty|fetch|write/i);
    await manualDraft(context);
    context.handlers['POST /api/v1/news/analyze'] = () => { throw httpFailure(409, 'Article identity conflict'); };
    await click(button(context.renderer, 'Analyze & save'));
    assert.match(rendered(context.renderer), /Article identity conflict/);
    assert.doesNotMatch(rendered(context.renderer), /synthetic-test-model/);
  } finally { await context.close(); }
});

test('shared RSS queue surfaces server partial-feed counters and refreshes article list', async () => {
  const context = await mount({ hash: '#news' });
  try {
    await click(button(context.renderer, 'Fetch live RSS'));
    assert.equal(posts(context).filter(call => call.url === '/api/v1/live-data/refresh?source=rss').length, 1);
    assert.equal(posts(context).filter(call => call.url === '/api/v1/news/ingest').length, 0);
    assert.ok(context.calls.filter(call => call.url.startsWith('/api/v1/news?')).length >= 2);
    assert.match(rendered(context.renderer), /1.*feed|feed.*1/i);
    assert.match(rendered(context.renderer), /unavailable|failed/i);
  } finally { await context.close(); }
});

test('downstream traversal uses selected entity ID and shows actual returned path', async () => {
  const context = await mount();
  try {
    await click(button(context.renderer, 'Trace downstream'));
    assert.ok(context.calls.some(call => call.url.includes('/api/v1/graph/downstream/sampoq%3Aticker%3AAAPL')));
    assert.match(rendered(context.renderer), /Tesla/);
    assert.match(rendered(context.renderer), /reachable|reachability/i);
  } finally { await context.close(); }
});

test('late initial health cannot replace a newer RSS article list with old results', async () => {
  const health = deferred();
  const fresh = { ...fixtures.rss, article_id: 'rss:fresh-result', title: 'Fresh RSS list after ingestion' };
  const context = await mount({ hash: '#news', overrides: { 'GET /health': () => health.promise } });
  try {
    assert.equal(context.calls.filter(call => call.url.startsWith('/api/v1/news?')).length, 1);
    const fetch = button(context.renderer, 'Fetch live RSS');
    assert.ok(!fetch.props.disabled, 'RSS ingestion is independent of pending initial health');
    context.handlers['GET /api/v1/news?limit=200&source_type=rss&order=published_desc'] = { items: [fresh], total: 1 };
    await click(fetch);
    assert.ok(button(context.renderer, /Fresh RSS list after ingestion/));
    await act(async () => health.resolve({ status: 'healthy', database: 'connected' }));
    await flush();
    assert.ok(button(context.renderer, /Fresh RSS list after ingestion/), 'Old initial refresh cannot overwrite newer articles');
    assert.equal(context.renderer.root.findAll(node => node.type === 'button' && /Apple announces product update/.test(text(node))).length, 0);
    assert.equal(posts(context).filter(call => call.url === '/api/v1/live-data/refresh?source=rss').length, 1);
    assert.equal(posts(context).filter(call => call.url === '/api/v1/news/ingest').length, 0);
  } finally { health.resolve({ status: 'healthy', database: 'connected' }); await context.close(); }
});

test('pending NLP health does not hide the ready graph or backend health', async () => {
  const nlp = deferred();
  const context = await mount({ overrides: { 'GET /api/v1/news/health': () => nlp.promise } });
  try {
    assert.match(rendered(context.renderer), /Connected/);
    assert.equal(context.renderer.root.findAll(node => node.type === 'g' && node.props.role === 'button').length, 2);
    await navigate(context.window, '#news');
    await manualDraft(context, 'Draft while NLP health is pending');
    assert.ok(button(context.renderer, 'Analyze & save').props.disabled);
    await act(async () => nlp.resolve({ status: 'ok', model_available: true }));
    await flush();
    assert.ok(!button(context.renderer, 'Analyze & save').props.disabled);
    assert.equal(labeled(context.renderer, 'Headline').props.value, 'Draft while NLP health is pending');
  } finally { nlp.resolve({ status: 'ok', model_available: true }); await context.close(); }
});

test('late initial article response cannot replace articles fetched after RSS ingestion', async () => {
  const oldArticles = deferred();
  const fresh = { ...fixtures.rss, article_id: 'rss:newer-response', title: 'Newer RSS response must remain visible' };
  let reads = 0;
  const context = await mount({ hash: '#news', overrides: {
    'GET /api/v1/news?limit=200&source_type=rss&order=published_desc': () => ++reads === 1 ? oldArticles.promise : { items: [fresh], total: 1 },
  } });
  try {
    await click(button(context.renderer, 'Fetch live RSS'));
    assert.equal(context.calls.filter(call => call.url.startsWith('/api/v1/news?')).length, 2);
    assert.ok(button(context.renderer, /Newer RSS response must remain visible/));
    await act(async () => oldArticles.resolve({ items: [fixtures.rss], total: 1 }));
    await flush();
    assert.ok(button(context.renderer, /Newer RSS response must remain visible/));
    assert.equal(context.renderer.root.findAll(node => node.type === 'button' && /Apple announces product update/.test(text(node))).length, 0);
    assert.equal(context.calls.filter(call => call.url.startsWith('/api/v1/news?')).length, 2);
  } finally { oldArticles.resolve({ items: [fixtures.rss], total: 1 }); await context.close(); }
});

test('graph traversal can finish while initial NLP health remains pending', async () => {
  const nlp = deferred();
  const context = await mount({ overrides: { 'GET /api/v1/news/health': () => nlp.promise } });
  try {
    const trace = button(context.renderer, 'Trace downstream');
    assert.ok(!trace.props.disabled, 'Graph actions do not depend on NLP health');
    await click(trace);
    assert.ok(context.calls.some(call => call.url.includes('/api/v1/graph/downstream/sampoq%3Aticker%3AAAPL')));
    assert.match(rendered(context.renderer), /Downstream connections/);
    assert.match(rendered(context.renderer), /Tesla/);
  } finally { nlp.resolve({ status: 'ok', model_available: true }); await context.close(); }
});
