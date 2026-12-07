import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { Maximize2, Minus, Plus } from 'lucide-react';
import * as d3 from 'd3';
import type { GraphData, GraphNode } from '../types/api';
import './NetworkGraph.css';

interface PositionedNode extends GraphNode, d3.SimulationNodeDatum {}
type PositionedLink = d3.SimulationLinkDatum<PositionedNode>;

export function NetworkGraph({ graph, selected, reached, mentioned, onSelect, disabled = false }: {
  graph: GraphData;
  selected: string;
  reached: Set<string>;
  mentioned: Set<string>;
  onSelect: (id: string) => void;
  disabled?: boolean;
}) {
  const container = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const layer = useRef<SVGGElement>(null);
  const zoomBehavior = useRef<d3.ZoomBehavior<SVGSVGElement, unknown> | null>(null);
  const disabledRef = useRef(disabled);
  disabledRef.current = disabled;
  const nodeElements = useRef(new Map<string, SVGGElement>());
  const [viewport, setViewport] = useState({ width: 840, height: 460 });
  const [zoomLevel, setZoomLevel] = useState(1);
  const [focusedId, setFocusedId] = useState('');
  const uniqueId = useId().replace(/:/g, '');
  const arrowId = `canvas-arrow-${uniqueId}`;
  const activeArrowId = `canvas-active-arrow-${uniqueId}`;
  const hintId = `canvas-hint-${uniqueId}`;

  const layout = useMemo(() => {
    const ids = new Set<string>();
    const nodes: PositionedNode[] = graph.nodes.filter(node => {
      if (ids.has(node.id)) return false;
      ids.add(node.id);
      return true;
    }).map(node => ({ ...node }));
    const links: PositionedLink[] = graph.edges
      .filter(edge => ids.has(edge.source) && ids.has(edge.target))
      .map(edge => ({ source: edge.source, target: edge.target }));
    const aspect = Math.max(0.65, Math.min(2.5, viewport.width / viewport.height));
    const simulation = d3.forceSimulation(nodes).randomSource(d3.randomLcg(42))
      .force('links', d3.forceLink<PositionedNode, PositionedLink>(links).id(node => node.id).distance(70))
      .force('charge', d3.forceManyBody().strength(-125))
      .force('center', d3.forceCenter(0, 0))
      // Keep disconnected clusters compact and use the available canvas shape.
      .force('x', d3.forceX(0).strength(0.16 / aspect))
      .force('y', d3.forceY(0).strength(0.16 * aspect))
      .force('collision', d3.forceCollide(18)).stop();
    simulation.tick(260);
    const positionedLinks = links.flatMap(link => {
      if (typeof link.source !== 'object' || typeof link.target !== 'object') return [];
      return [{ source: link.source, target: link.target }];
    });
    const left = d3.min(nodes, node => node.x ?? 0) ?? 0;
    const right = d3.max(nodes, node => node.x ?? 0) ?? 0;
    return { nodes, links: positionedLinks, omittedEdges: graph.edges.length - links.length, left, right };
  }, [graph, viewport.width, viewport.height]);

  useEffect(() => {
    if (!container.current) return;
    const observer = new ResizeObserver(entries => {
      const bounds = entries[0]?.contentRect;
      if (bounds?.width && bounds.height) setViewport({ width: bounds.width, height: bounds.height });
    });
    observer.observe(container.current);
    return () => observer.disconnect();
  }, []);

  const fitTransform = useMemo(() => {
    if (!layout.nodes.length) return d3.zoomIdentity;
    // Screen-space padding protects fixed-size dots and inward-facing labels.
    const xs = layout.nodes.map(node => node.x ?? 0);
    const ys = layout.nodes.map(node => node.y ?? 0);
    const left = Math.min(...xs);
    const right = Math.max(...xs);
    const top = Math.min(...ys);
    const bottom = Math.max(...ys);
    const scale = Math.min((viewport.width - 64) / Math.max(80, right - left), (viewport.height - 84) / Math.max(80, bottom - top), 1.65);
    return d3.zoomIdentity.translate(viewport.width / 2, viewport.height / 2)
      .scale(Math.max(0.05, scale)).translate(-(left + right) / 2, -(top + bottom) / 2);
  }, [layout, viewport]);

  useEffect(() => {
    if (!svg.current || !layer.current) return;
    const zoom = d3.zoom<SVGSVGElement, unknown>()
      .extent([[0, 0], [viewport.width, viewport.height]])
      .scaleExtent([Math.min(fitTransform.k, 0.2), 5])
      // Leave touch scrolling to the page; touch users have explicit zoom controls.
      .touchable(false)
      .filter(event => !disabledRef.current && (event.type === 'wheel'
        ? event.ctrlKey || event.metaKey
        : !event.ctrlKey && !event.button))
      .on('zoom', event => {
        d3.select(layer.current).attr('transform', event.transform.toString());
        setZoomLevel(event.transform.k);
      });
    const selection = d3.select(svg.current);
    zoomBehavior.current = zoom;
    selection.call(zoom).call(zoom.transform, fitTransform);
    return () => {
      selection.on('.zoom', null);
      zoomBehavior.current = null;
    };
  }, [viewport, fitTransform]);

  function zoomBy(amount: number) {
    if (!disabled && svg.current && zoomBehavior.current) d3.select(svg.current).call(zoomBehavior.current.scaleBy, amount);
  }

  function fitView() {
    if (!disabled && svg.current && zoomBehavior.current) d3.select(svg.current).call(zoomBehavior.current.transform, fitTransform);
  }

  const tabStopId = layout.nodes.some(node => node.id === focusedId) ? focusedId
    : layout.nodes.some(node => node.id === selected) ? selected : layout.nodes[0]?.id;

  function navigateNode(event: React.KeyboardEvent<SVGGElement>, index: number) {
    if (disabled) return;
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onSelect(layout.nodes[index].id);
      return;
    }
    let next: number;
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = (index + 1) % layout.nodes.length;
    else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') next = (index - 1 + layout.nodes.length) % layout.nodes.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = layout.nodes.length - 1;
    else return;
    event.preventDefault();
    const node = layout.nodes[next];
    setFocusedId(node.id);
    nodeElements.current.get(node.id)?.focus();
  }

  return <div className={`canvas-network${disabled ? ' canvas-network-disabled' : ''}`} aria-busy={disabled}>
    <div className="canvas-toolbar">
      <span className="canvas-count"><span className="canvas-live-dot" />{layout.nodes.length} entities <span>·</span> {layout.links.length} connections</span>
      <div className="canvas-controls" role="group" aria-label="Network view controls">
        <button type="button" onClick={() => zoomBy(1 / 1.25)} disabled={disabled || zoomLevel <= Math.min(fitTransform.k, 0.2) + 0.001} aria-label="Zoom out" title="Zoom out"><Minus size={15} /></button>
        <span className="canvas-zoom" aria-label={`Zoom ${Math.round(zoomLevel * 100)} percent`}>{Math.round(zoomLevel * 100)}%</span>
        <button type="button" onClick={() => zoomBy(1.25)} disabled={disabled || zoomLevel >= 4.99} aria-label="Zoom in" title="Zoom in"><Plus size={15} /></button>
        <span className="canvas-control-divider" />
        <button type="button" onClick={fitView} disabled={disabled} className="canvas-fit" aria-label="Fit network to view" title="Fit network to view"><Maximize2 size={14} /><span>Fit view</span></button>
      </div>
    </div>
    <div className="canvas-stage" ref={container}>
      <svg ref={svg} className="canvas-svg" viewBox={`0 0 ${viewport.width} ${viewport.height}`} role="group" aria-label="Supply chain relationship network" aria-describedby={hintId}>
        <defs>
          <marker id={arrowId} viewBox="0 0 10 10" refX="22" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#65738b" /></marker>
          <marker id={activeArrowId} viewBox="0 0 10 10" refX="16" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#6366f1" /></marker>
        </defs>
        <g ref={layer}>
          {layout.links.map((link, index) => {
            const active = link.source.id === selected || link.target.id === selected;
            return <line key={index} x1={link.source.x} y1={link.source.y} x2={link.target.x} y2={link.target.y}
              className={active ? 'canvas-edge canvas-edge-active' : 'canvas-edge'} markerEnd={`url(#${active ? activeArrowId : arrowId})`} />;
          })}
          {layout.nodes.map((node, index) => {
            const active = node.id === selected;
            const state = active ? 'selected' : mentioned.has(node.id) ? 'mentioned' : reached.has(node.id) ? 'reached' : 'base';
            const label = active || mentioned.has(node.id) || node.id === focusedId;
            const relativeX = ((node.x ?? 0) - layout.left) / Math.max(1, layout.right - layout.left);
            const labelAnchor = relativeX < 0.28 ? 'start' : relativeX > 0.72 ? 'end' : 'middle';
            return <g key={node.id} ref={element => { if (element) nodeElements.current.set(node.id, element); else nodeElements.current.delete(node.id); }}
              transform={`translate(${node.x ?? 0},${node.y ?? 0})`} className={`canvas-node canvas-node-${state}`}
              role="button" tabIndex={!disabled && node.id === tabStopId ? 0 : -1} aria-label={`Select ${node.name}${mentioned.has(node.id) ? ', news mention' : ''}${reached.has(node.id) ? ', downstream reachable' : ''}`}
              aria-pressed={active} aria-disabled={disabled} onFocus={() => setFocusedId(node.id)}
              onClick={() => { if (!disabled) onSelect(node.id); }} onKeyDown={event => navigateNode(event, index)}>
              <title>{node.name} · {node.id}</title>
              <g className="canvas-node-visual" transform={`scale(${1 / zoomLevel})`}>
                <circle r="12" className="canvas-node-hit" />
                {active && <circle r="15" className="canvas-selection-halo" />}
                <circle r={active ? 7 : state === 'base' ? 4.5 : 6} className="canvas-node-dot" />
                {label && <text y="-21" textAnchor={labelAnchor}>{node.name.length > 30 ? `${node.name.slice(0, 30)}…` : node.name}</text>}
              </g>
            </g>;
          })}
        </g>
      </svg>
      {!layout.nodes.length && <div className="canvas-empty">No entities available in this network.</div>}
      {disabled && <div className="canvas-working" role="status">Updating network…</div>}
    </div>
    <div className="canvas-bottom">
      <div className="canvas-legend" aria-label="Network legend">
        <span><i className="canvas-key canvas-key-selected" />Selected</span>
        <span><i className="canvas-key canvas-key-base" />Entity</span>
        <span><i className="canvas-key canvas-key-mentioned" />News mention</span>
        <span><i className="canvas-key canvas-key-reached" />Downstream</span>
      </div>
      <p id={hintId} className="canvas-hint">Mouse drag to pan · Ctrl/⌘ + scroll to zoom · Arrow keys browse; Enter selects</p>
      <p className="canvas-touch-hint">Touch screen: use zoom controls and Fit view; swipe to scroll the page.</p>
      {layout.omittedEdges > 0 && <p className="canvas-edge-note">{layout.omittedEdges} connections hidden because an endpoint is outside this view.</p>}
    </div>
  </div>;
}
