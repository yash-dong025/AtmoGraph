import { useEffect, useMemo, useRef } from 'react';
import * as d3 from 'd3';
import type { GraphData, GraphNode } from '../types/api';

interface PositionedNode extends GraphNode, d3.SimulationNodeDatum {}
type PositionedLink = d3.SimulationLinkDatum<PositionedNode>;

export function NetworkGraph({graph, selected, reached, mentioned, onSelect}: {
  graph: GraphData; selected: string; reached: Set<string>; mentioned: Set<string>; onSelect: (id: string) => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const layer = useRef<SVGGElement>(null);
  const layout = useMemo(() => {
    const nodes: PositionedNode[] = graph.nodes.map(n => ({...n}));
    const links: PositionedLink[] = graph.edges.map(e => ({source: e.source, target: e.target}));
    const simulation = d3.forceSimulation(nodes).randomSource(d3.randomLcg(42))
      .force('links', d3.forceLink<PositionedNode, PositionedLink>(links).id(n => n.id).distance(60))
      .force('charge', d3.forceManyBody().strength(-85))
      .force('center', d3.forceCenter(420, 240))
      .force('collision', d3.forceCollide(13)).stop();
    simulation.tick(220);
    return {nodes, links};
  }, [graph]);
  useEffect(() => {
    if (!svg.current || !layer.current) return;
    const zoom = d3.zoom<SVGSVGElement, unknown>().scaleExtent([0.3, 5])
      .on('zoom', event => d3.select(layer.current).attr('transform', event.transform.toString()));
    const selection = d3.select(svg.current);
    selection.call(zoom);
    return () => { selection.on('.zoom', null); };
  }, []);
  return <svg ref={svg} className="network-svg" viewBox="0 0 840 480" aria-label="Supply chain relationship network">
    <defs><marker id="edge-arrow" viewBox="0 0 10 10" refX="17" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#52657a" />
    </marker></defs>
    <g ref={layer}>
      {layout.links.map((link, i) => {
        const source = link.source as PositionedNode, target = link.target as PositionedNode;
        const active = source.id === selected || target.id === selected;
        return <line key={i} x1={source.x} y1={source.y} x2={target.x} y2={target.y}
          stroke={active ? '#55c8bb' : '#263b50'} strokeWidth={active ? 1.6 : 0.8} markerEnd="url(#edge-arrow)" />;
      })}
      {layout.nodes.map(node => <g key={node.id} transform={`translate(${node.x},${node.y})`}
        role="button" tabIndex={0} aria-label={`Select ${node.name}`} className="network-node"
        onClick={() => onSelect(node.id)} onKeyDown={e => {if(e.key === 'Enter' || e.key === ' ') {e.preventDefault(); onSelect(node.id);}}}>
        <title>{node.name} · {node.id}</title>
        {node.id === selected && <circle r="12" fill="none" stroke="#7ee7d8" strokeWidth="1.5" />}
        <circle r={node.id === selected ? 7 : 4.5}
          fill={node.id === selected ? '#7ee7d8' : mentioned.has(node.id) ? '#f8bb68' : reached.has(node.id) ? '#a9a5f5' : '#708b9d'} />
        {(node.id === selected || mentioned.has(node.id)) && <text y="-17" textAnchor="middle">{node.name.length > 28 ? node.name.slice(0, 28) + '…' : node.name}</text>}
      </g>)}
    </g>
  </svg>;
}
