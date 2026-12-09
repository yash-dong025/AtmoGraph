// Independent source UI checks; mocked HTTP never contacts publishers.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { act } from 'react-test-renderer';
import { button, click, deferred, fixtures, flush, httpFailure, mount, navigate, text } from './component-harness.mjs';
const graphURL = '/api/v1/supplier-evidence/graph?limit=100';
const filingURL = '/api/v1/supplier-evidence/filings?limit=20';
const observationURL = '/api/v1/supplier-evidence/observations?limit=100';
const statusURL = '/api/v1/live-data/status';
const refreshURL = '/api/v1/live-data/refresh?source=sec';
const rendered = context => text(context.renderer.root);
const sourceURL = 'https://www.sec.gov/Archives/edgar/data/1/000000000126000001/fixture.htm';
function observation(changes = {}) {
  return { observation_id: 'secobs_' + '1'.repeat(64), filing_id: 'secfiling_' + '2'.repeat(64), passage_id: 'secpass_' + '3'.repeat(64), supplier_name: 'SEC Supplier', customer_name: 'SEC Buyer', relationship_status: 'reported_ongoing', scope: 'A source-backed component supply disclosure.', source_url: sourceURL, source_published_on: '2026-10-01', retrieved_at: '2026-12-09T10:00:01Z', content_sha256: '4'.repeat(64), valid_from: null, valid_to: null, filer_context_role: 'customer', evidence: 'SEC Supplier supplies components under the stated agreement.', version: 1, review_status: 'approved', created_at: '2026-12-09T10:01:00Z', reviews: [], ...changes };
}
function reviewed(changes = {}) {
  return { ...observation(), source_id: 'sec:supplier', source_name: 'SEC Supplier', source_kind: 'COMPANY', source_country: null, target_id: 'sec:buyer', target_name: 'SEC Buyer', target_kind: 'COMPANY', target_country: null, validity_status: 'current_contract_validity_unknown', relationship_basis: 'reviewed_sec_disclosure', review: { decision: 'approved', reviewer_kind: 'agent', reviewer: 'Synthetic QA agent', reviewed_at: '2026-12-09T10:02:00Z' }, ...changes };
}
function evidenceFixture(extraEdges = []) {
  const main = reviewed();
  return { graph: { nodes: [{ id: 'sec:supplier', name: 'SEC Supplier', kind: 'COMPANY', country: null }, { id: 'sec:buyer', name: 'SEC Buyer', kind: 'COMPANY', country: null }], edges: [main, ...extraEdges], generated_at: '2026-12-09T10:02:00Z', view: 'reviewed_sec_disclosures', warnings: ['Dated disclosures; current shipment validity unknown.'] }, filings: { items: [{ filing_id: main.filing_id, company_name: 'SEC Issuer', form: '10-Q', filing_date: '2026-10-01', report_date: '2026-09-30', source_url: sourceURL, text_truncated: false }], limit: 20, offset: 0 }, observations: { items: [observation({ review_status: 'pending', version: 0, supplier_name: 'Pending Supplier', observation_id: 'pending', scope: 'Pending assertion excluded from ongoing map.' }), observation({ relationship_status: 'announced_planned', supplier_name: 'Planned Supplier', observation_id: 'planned', scope: 'Planned assertion excluded from ongoing map.' })], limit: 100, offset: 0 } };
}
async function mountEvidence({ overrides = {}, fixture = evidenceFixture() } = {}) {
  return mount({ hash: '#evidence', overrides: { [`GET ${graphURL}`]: fixture.graph, [`GET ${filingURL}`]: fixture.filings, [`GET ${observationURL}`]: fixture.observations, ...overrides } });
}

test('live suppliers reads separate reviewed SEC graph with dates, source, and unknown validity', async () => {
  const context = await mountEvidence();
  try {
    assert.match(rendered(context), /Reviewed SEC relationship map/);
    assert.match(rendered(context), /SEC Supplier/);
    assert.match(rendered(context), /Current contract validity unknown/);
    assert.match(rendered(context), /Agent review/);
    assert.match(rendered(context), /caller asserted/);
    assert.match(rendered(context), /2026-10-01/);
    assert.match(rendered(context), /Reporting date 2026-09-30/);
    assert.ok(context.renderer.root.findAll(node => node.type === 'a' && node.props.href === sourceURL).length > 0);
    assert.equal(context.renderer.root.findAll(node => node.type === 'g' && node.props.role === 'button').length, 2);
    assert.equal(context.calls.filter(call => call.method === 'POST').length, 0);
  } finally { await context.close(); }
});

test('pending and planned assertions stay outside ongoing graph despite malformed extra server edges', async () => {
  const fixture = evidenceFixture([reviewed({ observation_id: 'planned-edge', relationship_status: 'announced_planned', source_id: 'sec:planned', source_name: 'Planned Supplier' }), reviewed({ observation_id: 'pending-edge', review: { decision: 'pending' }, source_id: 'sec:pending', source_name: 'Pending Supplier' })]);
  fixture.graph.nodes.push({ id: 'sec:planned', name: 'Planned Supplier', kind: 'COMPANY', country: null }, { id: 'sec:pending', name: 'Pending Supplier', kind: 'COMPANY', country: null });
  const context = await mountEvidence({ fixture });
  try {
    const nodes = context.renderer.root.findAll(node => node.type === 'g' && node.props.role === 'button');
    assert.equal(nodes.length, 2);
    assert.ok(nodes.every(node => !/Pending Supplier|Planned Supplier/.test(text(node))));
    assert.match(rendered(context), /Pending assertions/);
    assert.match(rendered(context), /Announced \/ planned/);
    assert.match(rendered(context), /Excluded from ongoing links/);
  } finally { await context.close(); }
});

test('SEC node selection stays local and cannot change research inference pair', async () => {
  const context = await mountEvidence();
  try {
    const nodes = context.renderer.root.findAll(node => node.type === 'g' && node.props.role === 'button');
    await click(nodes[1]);
    assert.equal(context.calls.filter(call => call.method === 'POST').length, 0);
    await navigate(context.window, '#links');
    await click(button(context.renderer, 'Run link inference'));
    assert.deepEqual(context.calls.find(call => call.url === '/api/v1/link-predictions').body, { source_id: 'sampoq:ticker:AAPL', target_id: 'sampoq:ticker:TSLA' });
  } finally { await context.close(); }
});

test('SEC manual check uses shared queue and guards duplicate submissions', async () => {
  const pending = deferred();
  const context = await mountEvidence({ overrides: { [`POST ${refreshURL}`]: () => pending.promise } });
  try {
    await click(button(context.renderer, 'Check SEC now'));
    await click(button(context.renderer, 'Check SEC now'));
    const calls = context.calls.filter(call => call.method === 'POST');
    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, refreshURL);
    assert.equal(calls[0].body, undefined);
  } finally { pending.resolve({ status: 'queued', sources: ['sec'], queued_at: '2026-12-09T10:03:00Z' }); await flush(); await context.close(); }
});

test('queue busy response keeps SEC evidence and permits retry', async () => {
  const context = await mountEvidence({ overrides: { [`POST ${refreshURL}`]: () => { throw httpFailure(409, 'A live refresh is already queued or running'); } } });
  try {
    await click(button(context.renderer, 'Check SEC now'));
    assert.match(rendered(context), /already queued or running/);
    assert.match(rendered(context), /SEC Supplier/);
    assert.equal(button(context.renderer, 'Check SEC now').props.disabled, false);
  } finally { await context.close(); }
});

test('status outage retains original check time and evidence without claiming fresh retrieval', async () => {
  const context = await mountEvidence();
  try {
    context.handlers[`GET ${statusURL}`] = () => { throw httpFailure(503, 'Status unavailable'); };
    await act(async () => context.window.advanceTimers(30000)); await flush();
    assert.match(rendered(context), /Update status unavailable/);
    assert.match(rendered(context), /not a new successful fetch/);
    assert.match(rendered(context), /SEC Supplier/);
    assert.ok(context.renderer.root.findAll(node => node.type === 'time' && node.props.dateTime === fixtures.monitor.sec.last_success_at).length > 0);
    assert.equal(context.calls.filter(call => call.method === 'POST').length, 0);
  } finally { await context.close(); }
});

test('evidence read outage preserves loaded graph and retries GET without publisher POST', async () => {
  const context = await mountEvidence();
  try {
    context.handlers[`GET ${graphURL}`] = () => { throw httpFailure(503, 'Graph store unavailable'); };
    await act(async () => context.window.advanceTimers(30000)); await flush();
    assert.match(rendered(context), /Graph store unavailable/);
    assert.match(rendered(context), /Previously loaded evidence is kept/);
    assert.equal(context.renderer.root.findAll(node => node.type === 'g' && node.props.role === 'button').length, 2);
    assert.equal(context.calls.filter(call => call.method === 'POST').length, 0);
  } finally { await context.close(); }
});

test('cached discovery exposes original source time and keeps filing publication separate', async () => {
  const status = structuredClone(fixtures.monitor);
  status.sec.issuers[0].cached = true;
  status.sec.issuers[0].fetched_at = '2026-12-08T09:00:00Z';
  const context = await mountEvidence({ overrides: { [`GET ${statusURL}`]: status } });
  try {
    assert.match(rendered(context), /Cached metadata from/);
    assert.match(rendered(context), /Filed 2026-10-01/);
    assert.match(rendered(context), /not produce risk probabilities or delivery-delay forecasts/);
  } finally { await context.close(); }
});

test('untrusted evidence URLs do not become executable or external publisher links', async () => {
  const fixture = evidenceFixture();
  fixture.graph.edges[0].source_url = 'javascript:alert(1)';
  fixture.filings.items[0].source_url = 'https://evil.com/fake-sec-document';
  fixture.observations.items = [];
  const context = await mountEvidence({ fixture });
  try {
    assert.match(rendered(context), /Source link unavailable/);
    assert.equal(context.renderer.root.findAll(node => node.type === 'a' && /javascript:|evil\.com/.test(node.props.href || '')).length, 0);
  } finally { await context.close(); }
});
