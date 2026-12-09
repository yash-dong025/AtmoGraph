// Read-only browser polling replaces automatic publisher POST requests.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { act } from 'react-test-renderer';
import { analysis, button, change, click, deferred, fixtures, flush, httpFailure, labeled, mount, navigate, text } from './component-harness.mjs';

const newsURL = '/api/v1/news?limit=200&source_type=rss&order=published_desc';
const signalsURL = '/api/v1/news/signals?source_type=rss';
const statusURL = '/api/v1/live-data/status';
const refreshURL = '/api/v1/live-data/refresh?source=rss';
const rendered = context => text(context.renderer.root);
const posts = context => context.calls.filter(call => call.method === 'POST');
const queued = { status: 'queued', sources: ['rss'], queued_at: '2026-12-09T10:02:00Z' };

test('overview shows publisher RSS independently of keyword signals without automatic POSTs', async () => {
  const rss = { ...fixtures.rss, title: 'Publisher headline without disruption keyword', published_at: '2026-12-09T10:00:00Z' };
  const context = await mount({ news: [rss, { ...rss, article_id: 'manual', title: 'Manual example must stay hidden', source_type: 'manual' },
    { ...rss, article_id: 'mock', title: 'Mock example must stay hidden', source_type: 'mock' }], signals: [fixtures.signal] });
  try {
    assert.match(rendered(context), /Latest RSS news/);
    assert.match(rendered(context), /Publisher headline without disruption keyword/);
    assert.match(rendered(context), /Fixture RSS feed/);
    assert.doesNotMatch(rendered(context), /Manual example must stay hidden|Mock example must stay hidden|Synthetic signal/);
    assert.ok(context.calls.some(call => call.url === newsURL));
    assert.ok(context.calls.some(call => call.url === signalsURL));
    assert.ok(context.calls.some(call => call.url === statusURL));
    assert.deepEqual(posts(context), []);
  } finally { await context.close(); }
});

test('cached headlines and graph remain usable while monitor status is pending', async () => {
  const pending = deferred();
  const context = await mount({ overrides: { [`GET ${statusURL}`]: () => pending.promise } });
  try {
    assert.match(rendered(context), /Apple announces product update/);
    assert.equal(button(context.renderer, 'Trace downstream').props.disabled, false);
    assert.deepEqual(posts(context), []);
  } finally { pending.resolve(fixtures.monitor); await flush(); await context.close(); }
});

test('repeated manual RSS refresh while submission is pending dispatches one shared queue request', async () => {
  const pending = deferred();
  const context = await mount({ hash: '#news', strictMode: true, overrides: { [`POST ${refreshURL}`]: () => pending.promise } });
  try {
    assert.equal(posts(context).length, 0);
    await click(button(context.renderer, 'Fetch live RSS'));
    await click(button(context.renderer, 'Fetch live RSS'));
    assert.equal(posts(context).length, 1);
    assert.equal(posts(context)[0].url, refreshURL);
    assert.equal(posts(context)[0].body, undefined);
  } finally { pending.resolve(queued); await flush(); await context.close(); }
});

test('server background work preserves manual draft and leaves link inference usable', async () => {
  const running = { ...fixtures.monitor, running: true, rss: { ...fixtures.monitor.rss, state: 'running' } };
  const context = await mount({ hash: '#news', overrides: { [`GET ${statusURL}`]: running } });
  try {
    await click(button(context.renderer, 'Write article'));
    await change(labeled(context.renderer, 'Headline'), 'Manual draft retained during server RSS analysis');
    assert.equal(labeled(context.renderer, 'Headline').props.disabled, false);
    await navigate(context.window, '#links');
    assert.equal(button(context.renderer, 'Run link inference').props.disabled, false);
    await click(button(context.renderer, 'Run link inference'));
    assert.match(rendered(context), /0\.4200/);
    await navigate(context.window, '#news');
    assert.equal(labeled(context.renderer, 'Headline').props.value, 'Manual draft retained during server RSS analysis');
    assert.equal(posts(context).filter(call => call.url.startsWith('/api/v1/news/ingest')).length, 0);
  } finally { await context.close(); }
});

test('failed source status retains cached headlines without claiming a fresh successful fetch', async () => {
  const status = { ...fixtures.monitor, rss: { ...fixtures.monitor.rss, state: 'failed', last_success_at: null,
    counters: { feeds_successful: 0, feeds_failed: 2 }, errors: ['Synthetic feed outage'] } };
  const context = await mount({ overrides: { [`GET ${statusURL}`]: status } });
  try {
    assert.match(rendered(context), /Apple announces product update/);
    assert.match(rendered(context), /failed|outage/i);
    assert.doesNotMatch(rendered(context), /RSS fetched/);
    assert.equal(posts(context).length, 0);
  } finally { await context.close(); }
});

test('HTTP queue failure preserves cached RSS and permits explicit retry', async () => {
  const context = await mount({ hash: '#news', overrides: { [`POST ${refreshURL}`]: () => { throw httpFailure(503, 'Synthetic monitor unavailable'); } } });
  try {
    await click(button(context.renderer, 'Fetch live RSS'));
    assert.match(rendered(context), /Apple announces product update/);
    assert.match(rendered(context), /Synthetic monitor unavailable/);
    assert.equal(button(context.renderer, 'Fetch live RSS').props.disabled, false);
    context.handlers[`POST ${refreshURL}`] = queued;
    await click(button(context.renderer, 'Fetch live RSS'));
    assert.equal(posts(context).filter(call => call.url === refreshURL).length, 2);
    assert.equal(posts(context).filter(call => call.url === '/api/v1/news/ingest').length, 0);
  } finally { await context.close(); }
});

test('partial monitor result displays feed errors without hiding publisher headlines', async () => {
  const context = await mount();
  try {
    assert.match(rendered(context), /Apple announces product update/);
    assert.match(rendered(context), /partial|1.*failed|1.*feed/i);
    assert.match(rendered(context), /Synthetic unavailable feed/);
    assert.doesNotMatch(rendered(context), /Synthetic signal/);
  } finally { await context.close(); }
});

test('browser polls GETs every thirty seconds, pauses while hidden, and clears timers on unmount', async () => {
  const context = await mount();
  let closed = false;
  try {
    const count = () => context.calls.filter(call => call.url === statusURL).length;
    const initial = count();
    assert.ok(initial >= 1);
    await act(async () => context.window.advanceTimers(29999)); await flush();
    assert.equal(count(), initial);
    await act(async () => context.window.advanceTimers(1)); await flush();
    assert.equal(count(), initial + 1);
    context.window.setVisibility('hidden');
    await act(async () => context.window.advanceTimers(30000)); await flush();
    assert.equal(count(), initial + 1);
    await act(async () => context.window.setVisibility('visible')); await flush();
    assert.ok(count() >= initial + 2);
    assert.equal(posts(context).length, 0);
    await context.close(); closed = true;
    assert.equal(context.window.intervalCount, 0);
  } finally { if (!closed) await context.close(); }
});

test('older signal read cannot overwrite signals obtained after explicit queue refresh', async () => {
  const old = deferred();
  let reads = 0;
  const freshSignal = { ...fixtures.signal, source_type: 'rss', title: 'New RSS signal from monitor analysis' };
  const context = await mount({ hash: '#news', overrides: { [`GET ${signalsURL}`]: () => ++reads === 1 ? old.promise : [freshSignal] } });
  try {
    await click(button(context.renderer, 'Fetch live RSS')); await flush();
    assert.match(rendered(context), /New RSS signal from monitor analysis/);
    await act(async () => old.resolve([{ ...freshSignal, title: 'Stale signal must not replace latest result' }])); await flush();
    assert.match(rendered(context), /New RSS signal from monitor analysis/);
    assert.doesNotMatch(rendered(context), /Stale signal must not replace latest result/);
  } finally { old.resolve([]); await context.close(); }
});

test('undated article stays undated while monitor success timestamp remains separate', async () => {
  const context = await mount({ news: [{ ...fixtures.rss, published_at: null }] });
  try {
    assert.match(rendered(context), /Publication date not recorded/);
    const times = context.renderer.root.findAll(node => node.type === 'time').map(node => node.props.dateTime);
    assert.ok(times.includes(fixtures.monitor.rss.last_success_at));
    assert.equal(times.filter(value => value === null).length, 0);
  } finally { await context.close(); }
});

test('explicit manual analysis retains canonical metadata without promoting signals to RSS', async () => {
  const context = await mount({ hash: '#news', overrides: {
    'POST /api/v1/news/analyze': ({ body }) => ({ ...analysis(body), signals: [{ id: 'manual-fixture:FIRE', kind: 'FIRE', evidence: 'Synthetic manual evidence only', entity_ids: ['sampoq:ticker:AAPL'], verification_status: 'unverified', detection_method: 'keyword_rule_v1' }] }),
  } });
  try {
    await click(button(context.renderer, 'Write article'));
    await change(labeled(context.renderer, 'Headline'), 'Explicit manual result title');
    const source = context.renderer.root.findAll(node => node.type === 'input' && node.parent?.type === 'label' && text(node.parent).trim() === 'Source');
    await change(source[0], 'Canonical manual publisher');
    await click(button(context.renderer, 'Analyze & save'));
    const panel = context.renderer.root.findAll(node => node.type === 'section' && /Signals from this submitted article/.test(text(node)));
    assert.equal(panel.length, 1);
    assert.match(text(panel[0]), /Explicit manual result title/);
    assert.match(text(panel[0]), /Canonical manual publisher/);
    assert.match(text(panel[0]), /manual/i);
    await navigate(context.window, '#network');
    assert.doesNotMatch(rendered(context), /Explicit manual result title|Synthetic manual evidence only/);
    assert.equal(context.renderer.root.findAll(node => node.type === 'g' && String(node.props.className).includes('canvas-node-mentioned')).length, 0);
  } finally { await context.close(); }
});
