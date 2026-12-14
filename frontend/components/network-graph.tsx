"use client";

import "@xyflow/react/dist/style.css";

import { useMemo } from "react";
import {
  BaseEdge,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
} from "@xyflow/react";

const R = 20; // node radius (px)
const HANDLE = "!pointer-events-none !top-1/2 !left-1/2 !h-0 !w-0 !min-h-0 !min-w-0 !border-0 !opacity-0";

type AgentNodeData = { label: string; color: string; ring: boolean; caption?: string };

function AgentNode({ data }: NodeProps<Node<AgentNodeData>>) {
  return (
    <div className="relative">
      <Handle type="target" position={Position.Top} className={HANDLE} />
      <Handle type="source" position={Position.Top} className={HANDLE} />
      <div
        className="flex items-center justify-center rounded-full border-2 text-[11px] font-semibold text-white shadow-sm transition-colors"
        style={{
          width: R * 2,
          height: R * 2,
          background: data.color,
          borderColor: data.ring ? "var(--foreground)" : "transparent",
          boxShadow: data.ring ? "0 0 0 3px var(--ring)" : undefined,
        }}
      >
        {data.label}
      </div>
      {data.caption && (
        <div className="absolute left-1/2 top-full mt-0.5 -translate-x-1/2 whitespace-nowrap text-[10px] text-muted-foreground">
          {data.caption}
        </div>
      )}
    </div>
  );
}

type LinkData = { directed: boolean; curved: boolean };

function LinkEdge({ sourceX, sourceY, targetX, targetY, markerEnd, data }: EdgeProps<Edge<LinkData>>) {
  const dx = targetX - sourceX;
  const dy = targetY - sourceY;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  const pad = data?.directed ? R + 2 : R - 4;
  const x1 = sourceX + ux * (R - 4);
  const y1 = sourceY + uy * (R - 4);
  const x2 = targetX - ux * pad;
  const y2 = targetY - uy * pad;
  let path = `M ${x1} ${y1} L ${x2} ${y2}`;
  if (data?.curved) {
    const cx = (x1 + x2) / 2 - uy * 14;
    const cy = (y1 + y2) / 2 + ux * 14;
    path = `M ${x1} ${y1} Q ${cx} ${cy} ${x2} ${y2}`;
  }
  return (
    <BaseEdge
      path={path}
      markerEnd={markerEnd}
      style={{ stroke: "var(--muted-foreground)", strokeWidth: 1.25, opacity: 0.7 }}
    />
  );
}

const nodeTypes = { agent: AgentNode };
const edgeTypes = { link: LinkEdge };

export interface GraphAgent {
  id: string;
  family: string;
}

interface Props {
  agents: GraphAgent[];
  adjacency: number[][];
  directed: boolean;
  colorOf: (agentId: string) => string;
  captionOf?: (agentId: string) => string | undefined;
  selected?: string | null;
  onSelect?: (agentId: string) => void;
  height?: number;
}

/** Circular layout. Convention: adjacency[i][j] = 1 means agent i receives from agent j (edge j -> i). */
export function NetworkGraph({
  agents,
  adjacency,
  directed,
  colorOf,
  captionOf,
  selected,
  onSelect,
  height = 340,
}: Props) {
  const n = agents.length;

  const nodes = useMemo<Node<AgentNodeData>[]>(() => {
    const radius = Math.max(70, n * 17);
    return agents.map((a, i) => {
      const ang = (2 * Math.PI * i) / Math.max(n, 1) - Math.PI / 2;
      return {
        id: a.id,
        type: "agent",
        position: { x: radius * Math.cos(ang) - R, y: radius * Math.sin(ang) - R },
        data: {
          label: a.id,
          color: colorOf(a.id),
          ring: selected === a.id,
          caption: captionOf?.(a.id),
        },
        draggable: false,
      };
    });
  }, [agents, n, colorOf, captionOf, selected]);

  const edges = useMemo<Edge<LinkData>[]>(() => {
    const out: Edge<LinkData>[] = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (!adjacency[i]?.[j]) continue;
        if (!directed && j > i) continue; // draw undirected edges once
        out.push({
          id: `${j}->${i}`,
          source: agents[j].id,
          target: agents[i].id,
          type: "link",
          data: { directed, curved: directed && !!adjacency[j]?.[i] },
          markerEnd: directed ? { type: MarkerType.ArrowClosed, width: 14, height: 14 } : undefined,
        });
      }
    }
    return out;
  }, [adjacency, agents, directed, n]);

  return (
    <div style={{ height }} className="w-full overflow-hidden rounded-lg border bg-card">
      <ReactFlow
        key={`${n}-${directed}`}
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        fitView
        fitViewOptions={{ padding: 0.3, maxZoom: 1.1 }}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        minZoom={0.3}
        maxZoom={2}
        onNodeClick={(_, node) => onSelect?.(node.id)}
      />
    </div>
  );
}
