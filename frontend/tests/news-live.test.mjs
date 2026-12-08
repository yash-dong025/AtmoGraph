import assert from 'node:assert/strict';
import { test } from 'node:test';
import { act } from 'react-test-renderer';
import { analysis, button, change, click, deferred, fixtures, flush, httpFailure, labeled, mount, navigate, text } from './component-harness.mjs';

const newsURL = '/api/v1/news?limit=200&source_type=rss&order=published_desc';
const signalsURL = '/api/v1/news/signals?source_type=rss';
const batchURL = '/api/v1/news/analyze-recent?limit=10';
const ingestURL = '/api/v1/news/ingest';
const rendered = context => text(context.renderer.root);
const postCalls = (context, url) => context.calls.filter(call => call.method === 'POST' && call.url === url);
const ingestion = { source: 'rss', status: 'success', total_fetched: 3, total_saved: 1, feeds_successful: 2, feeds_failed: 0,
  errors: [], started_at: '2026-12-07T12:00:00Z', finished_at: '2026-12-07T12:00:01Z' };
const batch = { status: 'success', analysis: { requested: 1, analyzed: 1, failed: 0, deferred: 0, signals_detected: 0 },
  cached: false, finished_at: '2026-12-07T12:00:02Z', errors: [], warnings: [] };

test('overview shows actual RSS headline/source independently of keyword signals and excludes manual/mock', async () => {
  const rss = { ...fixtures.rss, title: 'Publisher headline without disruption keyword', published_at: '2026-12-07T10:00:00Z' };
  const context = await mount({ news: [rss, { ...rss, article_id: 'manual', title: 'Manual example must stay hidden', source_type: 'manual' },
    { ...rss, article_id: 'mock', title: 'Mock example must stay hidden', source_type: 'mock' }],
    signals: [fixtures.signal], overrides: { [`POST ${ingestURL}`]: ingestion } });
  try {
    assert.match(rendered(context), /Latest RSS news/);
    assert.match(rendered(context), /Publisher headline without disruption keyword/);
    assert.match(rendered(context), /Fixture RSS feed/);
    assert.doesNotMatch(rendered(context), /Manual example must stay hidden|Mock example must stay hidden|Synthetic signal/);
    assert.ok(context.calls.some(call => call.url === newsURL));
    assert.ok(context.calls.some(call => call.url === signalsURL));
    assert.equal(postCalls(context, ingestURL).length, 1);
    assert.equal(postCalls(context, batchURL).length, 1);
    assert.equal(postCalls(context, batchURL)[0].body, undefined);
  } finally { await context.close(); }
});

test('cached headlines and graph remain usable during pending live publisher fetch', async () => {
  const pending = deferred();
  const context = await mount({ overrides: { [`POST ${ingestURL}`]: () => pending.promise } });
  try {
    assert.match(rendered(context), /Apple announces product update/);
    assert.equal(button(context.renderer, 'Trace downstream').props.disabled, false);
    assert.match(rendered(context), /Updating live RSS/);
    assert.equal(postCalls(context, batchURL).length, 0);
  } finally { pending.resolve(ingestion); await flush(); await context.close(); }
});

test('repeated refresh invocation while initial fetch is pending dispatches one publisher request', async () => {
  const pending = deferred();
  const context = await mount({ hash: '#news', strictMode: true, overrides: { [`POST ${ingestURL}`]: () => pending.promise } });
  try {
    await click(button(context.renderer, 'Fetch live RSS'));
    await click(button(context.renderer, 'Fetch live RSS'));
    assert.equal(postCalls(context, ingestURL).length, 1);
    assert.equal(postCalls(context, batchURL).length, 0);
    await act(async () => pending.resolve(ingestion)); await flush();
    assert.equal(postCalls(context, batchURL).length, 1);
  } finally { pending.resolve(ingestion); await context.close(); }
});

test('fresh headlines publish before slow analysis without losing a manual draft or blocking inference', async () => {
  const analysisPending = deferred();
  const context = await mount({ overrides: { [`POST ${ingestURL}`]: ingestion, [`POST ${batchURL}`]: () => analysisPending.promise } });
  try {
    assert.match(rendered(context), /Apple announces product update/);
    assert.match(rendered(context), /Headlines are ready/);
    await navigate(context.window, '#news');
    await click(button(context.renderer, 'Write article'));
    await change(labeled(context.renderer, 'Headline'), 'Manual draft retained during background RSS analysis');
    assert.equal(labeled(context.renderer, 'Headline').props.disabled, false);
    await navigate(context.window, '#links');
    assert.equal(button(context.renderer, 'Run link inference').props.disabled, false);
    await click(button(context.renderer, 'Run link inference'));
    assert.match(rendered(context), /0\.4200/);
    await act(async () => analysisPending.resolve(batch));
    await flush();
    await navigate(context.window, '#news');
    assert.equal(labeled(context.renderer, 'Headline').props.value, 'Manual draft retained during background RSS analysis');
    assert.equal(postCalls(context, batchURL).length, 1);
  } finally { analysisPending.resolve(batch); await context.close(); }
});

for (const status of ['failed', 'success']) test(`zero successful feeds retain cached headlines without claiming freshness (${status} upstream status)`, async () => {
  const context = await mount({ overrides: { [`POST ${ingestURL}`]: { ...ingestion, status, total_saved: 0, feeds_successful: 0, feeds_failed: 2, errors: ['Synthetic feed outage'] } } });
  try {
    assert.match(rendered(context), /Apple announces product update/);
    assert.match(rendered(context), /Refresh failed/);
    assert.doesNotMatch(rendered(context), /RSS fetched/);
    assert.equal(postCalls(context, batchURL).length, 0);
  } finally { await context.close(); }
});

test('HTTP refresh failure preserves cached RSS and permits explicit retry', async () => {
  const context = await mount({ hash: '#news', overrides: { [`POST ${ingestURL}`]: () => { throw httpFailure(503, 'Synthetic publisher bridge unavailable'); } } });
  try {
    assert.match(rendered(context), /Apple announces product update/);
    assert.match(rendered(context), /Cached articles remain available/);
    assert.equal(button(context.renderer, 'Fetch live RSS').props.disabled, false);
    context.handlers[`POST ${ingestURL}`] = ingestion;
    await click(button(context.renderer, 'Fetch live RSS'));
    assert.equal(postCalls(context, ingestURL).length, 2);
    assert.match(rendered(context), /RSS fetched/);
  } finally { await context.close(); }
});

test('successful fetch with deferred/error analysis displays honest partial counts and keeps headlines', async () => {
  const context = await mount({ overrides: { [`POST ${ingestURL}`]: ingestion,
    [`POST ${batchURL}`]: { ...batch, status: 'partial', analysis: { requested: 3, analyzed: 1, failed: 1, deferred: 1, signals_detected: 0 },
      errors: [{ article_id: 'fixture-id', status_code: 503, message: 'Synthetic analysis failure' }], warnings: ['Remaining articles deferred'] } } });
  try {
    assert.match(rendered(context), /Apple announces product update/);
    assert.match(rendered(context), /1\s+analyzed.*1\s+failed.*1\s+deferred/);
    assert.match(rendered(context), /Remaining articles deferred/);
    assert.doesNotMatch(rendered(context), /Synthetic signal/);
  } finally { await context.close(); }
});

test('polling uses five-minute intervals, pauses while hidden, and cleans up on unmount', async () => {
  const originalNow = Date.now;
  let now = originalNow();
  Date.now = () => now;
  let context;
  try {
    context = await mount({ overrides: { [`POST ${ingestURL}`]: ingestion } });
    assert.equal(postCalls(context, ingestURL).length, 1);
    assert.equal(context.window.intervalCount, 1);
    now += 299999;
    await act(async () => context.window.advanceTimers(299999)); await flush();
    assert.equal(postCalls(context, ingestURL).length, 1);
    now += 1;
    await act(async () => context.window.advanceTimers(1)); await flush();
    assert.equal(postCalls(context, ingestURL).length, 2);
    context.window.setVisibility('hidden'); now += 300000;
    await act(async () => context.window.advanceTimers(300000)); await flush();
    assert.equal(postCalls(context, ingestURL).length, 2);
    await act(async () => { context.window.setVisibility('visible'); context.window.setVisibility('visible'); }); await flush();
    assert.equal(postCalls(context, ingestURL).length, 3);
    await context.close();
    assert.equal(context.window.intervalCount, 0);
    context = null;
  } finally { if (context) await context.close(); Date.now = originalNow; }
});

test('older signal response cannot overwrite signals obtained after recent RSS analysis', async () => {
  const old = deferred();
  let reads = 0;
  const freshSignal = { ...fixtures.signal, source_type: 'rss', title: 'New RSS signal after completed analysis' };
  const context = await mount({ hash: '#news', overrides: { [`POST ${ingestURL}`]: ingestion,
    [`GET ${signalsURL}`]: () => ++reads === 1 ? old.promise : [freshSignal] } });
  try {
    assert.match(rendered(context), /New RSS signal after completed analysis/);
    await act(async () => old.resolve([{ ...freshSignal, title: 'Stale signal must not replace latest result' }])); await flush();
    assert.match(rendered(context), /New RSS signal after completed analysis/);
    assert.doesNotMatch(rendered(context), /Stale signal must not replace latest result/);
  } finally { old.resolve([]); await context.close(); }
});

test('undated publisher article stays undated while refresh timestamp remains separate', async () => {
  const context = await mount({ news: [{ ...fixtures.rss, published_at: null }], overrides: { [`POST ${ingestURL}`]: ingestion } });
  try {
    assert.match(rendered(context), /Publication date not recorded/);
    const times = context.renderer.root.findAll(node => node.type === 'time').map(node => node.props.dateTime);
    assert.ok(times.includes(ingestion.finished_at));
    assert.equal(times.filter(value => value === null).length, 0);
  } finally { await context.close(); }
});

test('explicit manual analysis supplies canonical signal metadata without promoting it to RSS', async () => {
  const context = await mount({ hash: '#news', overrides: {
    'POST /api/v1/news/analyze': ({ body }) => ({ ...analysis(body), signals: [{
      id: 'manual-fixture:FIRE', kind: 'FIRE', evidence: 'Synthetic manual evidence only', entity_ids: ['sampoq:ticker:AAPL'],
      verification_status: 'unverified', detection_method: 'keyword_rule_v1',
    }] }),
  } });
  try {
    await click(button(context.renderer, 'Write article'));
    await change(labeled(context.renderer, 'Headline'), 'Explicit manual result title');
    const source = context.renderer.root.findAll(node => node.type === 'input' && node.parent?.type === 'label' && text(node.parent).trim() === 'Source');
    assert.equal(source.length, 1);
    await change(source[0], 'Canonical manual publisher');
    await click(button(context.renderer, 'Analyze & save'));
    const panel = context.renderer.root.findAll(node => node.type === 'section' && /Signals from this submitted article/.test(text(node)));
    assert.equal(panel.length, 1);
    assert.match(text(panel[0]), /Explicit manual result title/);
    assert.match(text(panel[0]), /Canonical manual publisher/);
    assert.doesNotMatch(text(panel[0]), /Untitled article|Source not recorded|Origin not recorded/);
    assert.match(text(panel[0]), /manual/i);
    await navigate(context.window, '#network');
    assert.doesNotMatch(rendered(context), /Explicit manual result title|Synthetic manual evidence only/);
    const mapMentioned = context.renderer.root.findAll(node => node.type === 'g' && String(node.props.className).includes('canvas-node-mentioned'));
    assert.equal(mapMentioned.length, 0);
  } finally { await context.close(); }
});
