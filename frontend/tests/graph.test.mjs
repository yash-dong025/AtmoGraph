import assert from 'node:assert/strict';
import { test } from 'node:test';
import { act } from 'react-test-renderer';
import { actionHandler, button, change, deferred, fixtures, flush, labeled, mount, mountGraphs, navigate, text } from './component-harness.mjs';

const graphNodes = renderer => renderer.root.findAll(node => node.type === 'g' && node.props.role === 'button');
const nodeNamed = (renderer, name) => {
  const matches = graphNodes(renderer).filter(node => node.props['aria-label'] === `Select ${name}`);
  assert.equal(matches.length, 1);
  return matches[0];
};

test('network has one keyboard node entry point and arrows browse without selecting', async () => {
  const context = await mount();
  try {
    let nodes = graphNodes(context.renderer);
    assert.equal(nodes.length, 2);
    assert.equal(nodes.filter(node => node.props.tabIndex === 0).length, 1);
    const apple = nodeNamed(context.renderer, 'Apple');
    assert.equal(apple.props.tabIndex, 0);
    let prevented = 0;
    await act(async () => apple.props.onKeyDown({ key: 'ArrowRight', preventDefault() { prevented++; } }));
    nodes = graphNodes(context.renderer);
    assert.equal(prevented, 1);
    assert.equal(nodes.filter(node => node.props.tabIndex === 0).length, 1);
    assert.equal(nodeNamed(context.renderer, 'Tesla').props.tabIndex, 0);
    assert.equal(nodeNamed(context.renderer, 'Apple').props['aria-pressed'], true, 'Browsing must not select a company');
    assert.equal(nodeNamed(context.renderer, 'Tesla').props['aria-pressed'], false);
    // This proves React's roving-tab state, not real browser focus movement.
  } finally { await context.close(); }
});

test('Enter and Space select a company through actual graph/App handlers', async () => {
  const context = await mount();
  try {
    let prevented = 0;
    await act(async () => nodeNamed(context.renderer, 'Tesla').props.onKeyDown({ key: 'Enter', preventDefault() { prevented++; } }));
    assert.equal(nodeNamed(context.renderer, 'Tesla').props['aria-pressed'], true);
    assert.equal(nodeNamed(context.renderer, 'Apple').props['aria-pressed'], false);
    await act(async () => nodeNamed(context.renderer, 'Apple').props.onKeyDown({ key: ' ', preventDefault() { prevented++; } }));
    assert.equal(nodeNamed(context.renderer, 'Apple').props['aria-pressed'], true);
    assert.equal(nodeNamed(context.renderer, 'Tesla').props['aria-pressed'], false);
    assert.equal(prevented, 2);
    assert.equal(graphNodes(context.renderer).filter(node => node.props.tabIndex === 0).length, 1);
  } finally { await context.close(); }
});

test('dangling graph edges do not crash or remove valid relationships', async () => {
  const invalidGraph = {
    nodes: fixtures.graph.nodes,
    edges: [
      ...fixtures.graph.edges,
      { source: 'missing:node', target: fixtures.graph.nodes[0].id, kind: 'SUPPLIES_TO' },
      { source: fixtures.graph.nodes[1].id, target: 'missing:target', kind: 'SUPPLIES_TO' },
    ],
  };
  const context = await mountGraphs([{ graph: invalidGraph }]);
  try {
    assert.equal(graphNodes(context.renderer).length, 2);
    const links = context.renderer.root.findAll(node => node.type === 'line' && node.props.markerEnd);
    assert.equal(links.length, 1);
    assert.match(text(context.renderer.root).replace(/\s+/g, ' '), /2 connections hidden because an endpoint is outside this view/);
    for (const key of ['x1', 'x2', 'y1', 'y2']) assert.ok(Number.isFinite(links[0].props[key]));
  } finally { await context.close(); }
});

test('two graph instances use independent SVG marker and hint IDs', async () => {
  const context = await mountGraphs([{}, { selected: fixtures.graph.nodes[1].id }]);
  try {
    const svgs = context.renderer.root.findAll(node => node.type === 'svg' && node.props['aria-label'] === 'Supply chain relationship network');
    assert.equal(svgs.length, 2);
    const markerIds = svgs.flatMap(svg => svg.findAll(node => node.type === 'marker').map(marker => marker.props.id));
    assert.equal(markerIds.length, 4);
    assert.equal(new Set(markerIds).size, 4);
    assert.equal(new Set(svgs.map(svg => svg.props['aria-describedby'])).size, 2);
    for (const svg of svgs) {
      const ownIds = new Set(svg.findAll(node => node.type === 'marker').map(marker => marker.props.id));
      for (const link of svg.findAll(node => node.type === 'line')) {
        const referenced = /^url\(#(.+)\)$/.exec(link.props.markerEnd)?.[1];
        assert.ok(ownIds.has(referenced), 'Each graph edge must reference a marker in its own SVG');
      }
    }
  } finally { await context.close(); }
});

test('delayed inference survives navigation while company mutators remain blocked', async () => {
  const request = deferred();
  const context = await mount({ hash: '#links', overrides: {
    'POST /api/v1/link-predictions': () => request.promise,
  } });
  try {
    await change(labeled(context.renderer, 'Source entity'), fixtures.graph.nodes[0].id);
    await change(labeled(context.renderer, 'Target entity'), fixtures.graph.nodes[1].id);
    const submit = actionHandler(button(context.renderer, 'Run link inference'));
    await act(async () => { submit({ preventDefault() {} }); await Promise.resolve(); });
    assert.equal(context.calls.filter(call => call.method === 'POST' && call.url === '/api/v1/link-predictions').length, 1);
    await navigate(context.window, '#network');
    assert.ok(button(context.renderer, 'Trace downstream').props.disabled);
    assert.ok(graphNodes(context.renderer).every(node => node.props.tabIndex === -1 && node.props['aria-disabled'] === true));
    await act(async () => {
      nodeNamed(context.renderer, 'Tesla').props.onClick();
      nodeNamed(context.renderer, 'Tesla').props.onKeyDown({ key: 'Enter', preventDefault() {} });
    });
    assert.equal(nodeNamed(context.renderer, 'Apple').props['aria-pressed'], true);
    assert.equal(nodeNamed(context.renderer, 'Tesla').props['aria-pressed'], false);
    await navigate(context.window, '#news');
    assert.ok(button(context.renderer, 'Write article').props.disabled);
    assert.equal(button(context.renderer, 'Fetch live RSS').props.disabled, false, 'Background RSS is independent of pair inference');
    await act(async () => request.resolve({
      source_id: fixtures.graph.nodes[0].id, target_id: fixtures.graph.nodes[1].id,
      link_score: 0.37, task: 'link_prediction', score_type: 'model_score',
      probability_calibrated: false, prediction_status: 'experimental',
      model: { name: 'GraphSAGE', version: 'delayed-fixture' }, warnings: [],
    }));
    await flush();
    await navigate(context.window, '#links');
    const result = context.renderer.root.findAll(node => node.type === 'div' && node.props.role === 'status' && /0\.3700/.test(text(node)));
    assert.equal(result.length, 1);
    assert.match(text(result[0]), /Apple/);
    assert.match(text(result[0]), /Tesla/);
    assert.equal(labeled(context.renderer, 'Source entity').props.value, fixtures.graph.nodes[0].id);
    assert.equal(labeled(context.renderer, 'Target entity').props.value, fixtures.graph.nodes[1].id);
    assert.equal(context.calls.filter(call => call.method === 'POST' && call.url === '/api/v1/link-predictions').length, 1);
  } finally { request.resolve({}); await context.close(); }
});
