import type { ReactNode } from "react";
import { NBSP, formatCompactNumber, formatNumber } from "@/lib/format";
import type { BlastRadiusFlow, FlagSeverity } from "@/lib/types";
import { DcoPlate, type DcoPlateMetaProps } from "./DcoPlate";
import {
  DCO_PALETTE,
  DCO_SVG_FONT_FAMILY,
  DCO_SVG_NUMERIC_STYLE,
  TONE_TOKENS,
  WatercolourDefs,
  formatAxisTickNumber,
  r1,
  severityToTone,
  solveLabelCollisions,
  truncateLabel,
  useWatercolourIds,
  type WatercolourTone,
} from "./watercolour";

export interface DcoAlluvialFlowEdge {
  readonly id?: string;
  readonly source: string;
  /** Optional middle column label. Omitted/null across all edges yields 2-column layout; present yields 3-column layout. */
  readonly intermediary?: string | null;
  readonly target: string;
  readonly value: number;
  readonly severity?: FlagSeverity;
  readonly tone?: WatercolourTone;
  readonly sample_slugs?: readonly string[];
}

export interface DcoAlluvialNode {
  readonly id: string;
  readonly label: string;
  readonly column: number;
  readonly value?: number;
  readonly tone?: WatercolourTone;
}

export interface DcoAlluvialLink {
  readonly id?: string;
  readonly source: string;
  readonly target: string;
  readonly value: number;
  readonly tone?: WatercolourTone;
  readonly severity?: FlagSeverity;
}

export interface DcoAlluvialFlowProps extends DcoPlateMetaProps {
  /** Flow edge list (directly assignable from `AuditSummaryData['blast_radius_flows']`). */
  readonly flows?: readonly DcoAlluvialFlowEdge[];
  /** Explicit graph nodes for general 2-column or 3-column alluvial diagrams. */
  readonly nodes?: readonly DcoAlluvialNode[];
  /** Explicit directed links pairing with `nodes`. */
  readonly links?: readonly DcoAlluvialLink[];
  /** Column titles for 2-column or 3-column layouts. */
  readonly columnLabels?: readonly string[];
  /** Node ordering within each column. Default: "value" (largest flows top-most). */
  readonly sortNodes?: "value" | "input";
  /** Optional unit suffix appended to node totals (e.g. "papers", "citations"). */
  readonly valueUnit?: string;
  /** Optional explicit singular form of `valueUnit` when count equals 1 (e.g. "flag"). */
  readonly valueUnitSingular?: string;
  /** Compact formatting for large counts (e.g. 12.4k). Default: false */
  readonly compactValues?: boolean;
  readonly decimals?: number;
  readonly defaultTone?: WatercolourTone;
  /** Optional explicit per-node tone overrides keyed by node ID or label. */
  readonly nodeTones?: Readonly<Record<string, WatercolourTone>>;
  readonly seed?: number;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
}

const ALLUVIAL_DRAW_ORDER: readonly WatercolourTone[] = [
  "stone",
  "slate",
  "peach",
  "sage",
  "rose",
] as const;

const SEVERITY_RANK: Record<FlagSeverity, number> = {
  INFO: 1,
  LOW: 2,
  MEDIUM: 3,
  HIGH: 4,
  CRITICAL: 5,
};

function resolveTone(
  tone: WatercolourTone | undefined,
  fallback: WatercolourTone,
): WatercolourTone {
  if (tone && Object.hasOwn(TONE_TOKENS, tone)) {
    return tone;
  }
  return Object.hasOwn(TONE_TOKENS, fallback) ? fallback : "stone";
}

function getSeverityRank(severity: FlagSeverity | undefined): number {
  if (severity && Object.hasOwn(SEVERITY_RANK, severity)) {
    return SEVERITY_RANK[severity];
  }
  return 0;
}

function compileFlowsToGraph(
  flows: readonly DcoAlluvialFlowEdge[],
  defaultTone: WatercolourTone,
  nodeTones?: Readonly<Record<string, WatercolourTone>>,
): {
  nodes: DcoAlluvialNode[];
  links: DcoAlluvialLink[];
  inferredColumnCount: 2 | 3;
} {
  const safeFlows = Array.isArray(flows) ? flows : [];

  // Filter strictly finite positive flows with non-empty source & target.
  const validFlows: {
    source: string;
    intermediary: string | null;
    target: string;
    value: number;
    tone: WatercolourTone;
    severityRank: number;
  }[] = [];

  let hasAnyIntermediary = false;
  for (const flow of safeFlows) {
    if (typeof flow !== "object" || flow === null) continue;
    const src = typeof flow.source === "string" ? flow.source.trim() : "";
    const tgt = typeof flow.target === "string" ? flow.target.trim() : "";
    const rawMid =
      typeof flow.intermediary === "string" ? flow.intermediary.trim() : "";
    const val = flow.value;
    if (
      src.length === 0 ||
      tgt.length === 0 ||
      typeof val !== "number" ||
      !Number.isFinite(val) ||
      val <= 0
    ) {
      continue;
    }
    if (rawMid.length > 0) {
      hasAnyIntermediary = true;
    }
    const tone: WatercolourTone = flow.tone
      ? resolveTone(flow.tone, defaultTone)
      : flow.severity
        ? severityToTone(flow.severity)
        : defaultTone;
    validFlows.push({
      source: src,
      intermediary: rawMid.length > 0 ? rawMid : null,
      target: tgt,
      value: val,
      tone,
      severityRank: getSeverityRank(flow.severity),
    });
  }

  const colCount: 2 | 3 = hasAnyIntermediary ? 3 : 2;
  const nodeMap = new Map<
    string,
    { id: string; label: string; column: number; tone?: WatercolourTone; bestRank: number }
  >();
  const edgeMap = new Map<
    string,
    {
      id: string;
      source: string;
      target: string;
      value: number;
      tone: WatercolourTone;
      bestRank: number;
    }
  >();

  const ensureNode = (
    col: number,
    label: string,
    candidateTone: WatercolourTone,
    rank: number,
  ): string => {
    const id = `col${col}:${label}`;
    const explicitOverride =
      (nodeTones && Object.hasOwn(nodeTones, id) ? nodeTones[id] : undefined) ??
      (nodeTones && Object.hasOwn(nodeTones, label) ? nodeTones[label] : undefined);
    const existing = nodeMap.get(id);
    if (!existing) {
      nodeMap.set(id, {
        id,
        label,
        column: col,
        tone: explicitOverride ?? (col === 2 || (colCount === 2 && col === 1) ? "stone" : candidateTone),
        bestRank: rank,
      });
    } else if (!explicitOverride && col < colCount - 1 && rank > existing.bestRank) {
      existing.tone = candidateTone;
      existing.bestRank = rank;
    }
    return id;
  };

  const addAggregatedEdge = (
    srcId: string,
    tgtId: string,
    value: number,
    tone: WatercolourTone,
    rank: number,
  ) => {
    const key = `${srcId}->${tgtId}`;
    const existing = edgeMap.get(key);
    if (!existing) {
      edgeMap.set(key, {
        id: key,
        source: srcId,
        target: tgtId,
        value,
        tone,
        bestRank: rank,
      });
    } else {
      const summed = existing.value + value;
      existing.value = Number.isFinite(summed) ? summed : Math.max(existing.value, value);
      if (rank > existing.bestRank) {
        existing.tone = tone;
        existing.bestRank = rank;
      }
    }
  };

  for (const flow of validFlows) {
    if (colCount === 3) {
      const midLabel = flow.intermediary ?? "Direct";
      const sId = ensureNode(0, flow.source, flow.tone, flow.severityRank);
      const mId = ensureNode(1, midLabel, flow.tone, flow.severityRank);
      const tId = ensureNode(2, flow.target, "stone", 0);
      addAggregatedEdge(sId, mId, flow.value, flow.tone, flow.severityRank);
      addAggregatedEdge(mId, tId, flow.value, flow.tone, flow.severityRank);
    } else {
      const sId = ensureNode(0, flow.source, flow.tone, flow.severityRank);
      const tId = ensureNode(1, flow.target, "stone", 0);
      addAggregatedEdge(sId, tId, flow.value, flow.tone, flow.severityRank);
    }
  }

  const nodes: DcoAlluvialNode[] = Array.from(nodeMap.values()).map((n) => ({
    id: n.id,
    label: n.label,
    column: n.column,
    tone: n.tone,
  }));
  const links: DcoAlluvialLink[] = Array.from(edgeMap.values()).map((e) => ({
    id: e.id,
    source: e.source,
    target: e.target,
    value: e.value,
    tone: e.tone,
  }));

  return { nodes, links, inferredColumnCount: colCount };
}

/**
 * Pure defensive adapter mapping `AuditSummaryData['blast_radius_flows']` into
 * column-namespaced `DcoAlluvialFlow` nodes, links, and column headings.
 * Column-namespacing (`col0:...`, `col1:...`, `col2:...`) guarantees identical
 * labels across columns never collide into self-loops.
 */
export function blastRadiusFlowsToAlluvialProps(
  flows: readonly BlastRadiusFlow[],
): Pick<DcoAlluvialFlowProps, "nodes" | "links" | "columnLabels"> {
  const compiled = compileFlowsToGraph(flows, "rose");
  const columnLabels: readonly string[] =
    compiled.inferredColumnCount === 3
      ? ["Flag Category", "Landmark Papers", "Affected Fields"]
      : ["Flag Category", "Affected Fields"];
  return {
    nodes: compiled.nodes,
    links: compiled.links,
    columnLabels,
  };
}

function resolveNodeUnit(
  value: number,
  unit: string,
  singularUnit?: string,
): string {
  if (unit.length === 0) {
    return "";
  }
  if (Math.abs(value) === 1) {
    if (singularUnit && singularUnit.trim().length > 0) {
      return singularUnit.trim();
    }
    if (/ies$/i.test(unit) && unit.length > 3) {
      return `${unit.slice(0, -3)}${unit.endsWith("IES") ? "Y" : "y"}`;
    }
    if (/s$/i.test(unit) && !/(ss|us|is)$/i.test(unit) && unit.length > 1) {
      return unit.slice(0, -1);
    }
  }
  return unit;
}

function formatNodeCount(
  value: number,
  compact: boolean,
  decimals: number | undefined,
  unit: string,
  singularUnit?: string,
): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "";
  }
  const safeDec =
    typeof decimals === "number" && Number.isFinite(decimals)
      ? Math.max(0, Math.min(12, Math.trunc(decimals)))
      : 0;
  let numStr: string;
  if (value !== 0 && (Math.abs(value) < 1e-4 || Math.abs(value) >= 1e9)) {
    numStr = formatAxisTickNumber(value, safeDec, true);
  } else if (compact) {
    numStr = formatCompactNumber(value, { maximumFractionDigits: 1 });
  } else {
    numStr = formatNumber(value, { decimals: safeDec });
  }
  const displayUnit = resolveNodeUnit(value, unit, singularUnit);
  return displayUnit.length > 0 ? `${numStr}${NBSP}${displayUnit}` : numStr;
}

interface ActiveNodeState {
  readonly id: string;
  readonly label: string;
  readonly rawColumn: number;
  readonly colIdx: number;
  readonly origIndex: number;
  readonly tone: WatercolourTone;
  readonly explicitRaw: number;
  readonly inTotalNorm: number;
  readonly outTotalNorm: number;
  readonly nodeNormVal: number;
  readonly displayValue: number;
  x: number;
  y0: number;
  y1: number;
  height: number;
}

interface ActiveLinkState {
  readonly id: string;
  readonly source: string;
  readonly target: string;
  readonly rawValue: number;
  readonly normVal: number;
  readonly tone: WatercolourTone;
  readonly origIndex: number;
  y0Top: number;
  y0Bot: number;
  y1Top: number;
  y1Bot: number;
}

/**
 * Watercolour Sankey / Alluvial Flow diagram for citation blast-radius and
 * multi-stage attribution flows (2-column and 3-column). Features overflow-safe
 * weight pre-normalization, conservation-safe node scaling, non-overflowing
 * cubic Bezier ribbons, Safari post-`r1()` zero-area wash guards, grouped
 * watercolour fills + unfiltered 1px `#2B2926` outlines, and PAVA node labels.
 * Universal RSC + Client component.
 */
export function DcoAlluvialFlow({
  flows,
  nodes,
  links,
  columnLabels,
  sortNodes = "value",
  valueUnit = "",
  valueUnitSingular,
  compactValues = false,
  decimals,
  defaultTone = "peach",
  nodeTones,
  seed = 47,
  ariaTitle,
  ariaDescription,
  className,
  kicker,
  headline,
  subtitle,
  provenance,
  note,
  srTable,
  emptyMessage,
  headingAs = "h3",
}: DcoAlluvialFlowProps) {
  const ids = useWatercolourIds();
  const isPlateWrapped = Boolean(headline?.trim() && provenance?.trim());
  const safeDefaultTone = resolveTone(defaultTone, "peach");
  const trimmedUnit = typeof valueUnit === "string" ? valueUnit.trim() : "";
  const trimmedSingularUnit =
    typeof valueUnitSingular === "string" ? valueUnitSingular.trim() : undefined;

  const wrapPlateIfNeeded = (body: ReactNode, explicitEmpty?: string) => {
    if (isPlateWrapped && headline && provenance) {
      return (
        <DcoPlate
          kicker={kicker}
          headline={headline}
          subtitle={subtitle}
          provenance={provenance}
          note={note}
          ariaTitle={ariaTitle}
          ariaDescription={ariaDescription}
          srTable={srTable}
          emptyMessage={explicitEmpty}
          headingAs={headingAs}
          className={className}
        >
          {body}
        </DcoPlate>
      );
    }
    return (
      <div className={className ? `w-full ${className}` : "w-full"}>{body}</div>
    );
  };

  // Resolve graph from explicit (nodes, links) OR flows edge list.
  const useExplicitGraph = Array.isArray(nodes) && Array.isArray(links);
  const compiledGraph = useExplicitGraph
    ? { nodes, links }
    : compileFlowsToGraph(flows ?? [], safeDefaultTone, nodeTones);

  // Step 1: Sanitize & deduplicate nodes (first-seen preserves metadata).
  const sanitizedNodeMap = new Map<
    string,
    {
      id: string;
      label: string;
      column: number;
      explicitRaw: number;
      tone: WatercolourTone;
      origIndex: number;
    }
  >();

  for (let i = 0; i < compiledGraph.nodes.length; i += 1) {
    const rawNode = compiledGraph.nodes[i];
    if (typeof rawNode !== "object" || rawNode === null) continue;
    const id = typeof rawNode.id === "string" ? rawNode.id.trim() : "";
    if (id.length === 0 || sanitizedNodeMap.has(id)) continue;
    if (
      typeof rawNode.column !== "number" ||
      !Number.isFinite(rawNode.column) ||
      !Number.isInteger(rawNode.column) ||
      rawNode.column < 0
    ) {
      continue;
    }
    const label =
      typeof rawNode.label === "string" && rawNode.label.trim().length > 0
        ? rawNode.label.trim()
        : id;
    const explicitRaw =
      typeof rawNode.value === "number" &&
      Number.isFinite(rawNode.value) &&
      rawNode.value > 0
        ? rawNode.value
        : 0;
    const overrideTone =
      (nodeTones && Object.hasOwn(nodeTones, id) ? nodeTones[id] : undefined) ??
      (nodeTones && Object.hasOwn(nodeTones, label)
        ? nodeTones[label]
        : undefined);
    const resolvedNodeTone = overrideTone
      ? resolveTone(overrideTone, safeDefaultTone)
      : rawNode.tone
        ? resolveTone(rawNode.tone, safeDefaultTone)
        : rawNode.column === 0
          ? safeDefaultTone
          : "stone";

    sanitizedNodeMap.set(id, {
      id,
      label,
      column: rawNode.column,
      explicitRaw,
      tone: resolvedNodeTone,
      origIndex: i,
    });
  }

  // Step 2: Strict link filtering (rejects <= 0, non-finite, dangling, self-loop, same-col/backward).
  const validRawLinks: {
    id: string;
    source: string;
    target: string;
    rawValue: number;
    tone: WatercolourTone;
    origIndex: number;
  }[] = [];

  for (let i = 0; i < compiledGraph.links.length; i += 1) {
    const rawLink = compiledGraph.links[i];
    if (typeof rawLink !== "object" || rawLink === null) continue;
    const srcId = typeof rawLink.source === "string" ? rawLink.source.trim() : "";
    const tgtId = typeof rawLink.target === "string" ? rawLink.target.trim() : "";
    const val = rawLink.value;
    if (
      typeof val !== "number" ||
      !Number.isFinite(val) ||
      val <= 0 ||
      srcId.length === 0 ||
      tgtId.length === 0 ||
      srcId === tgtId
    ) {
      continue;
    }
    const srcNode = sanitizedNodeMap.get(srcId);
    const tgtNode = sanitizedNodeMap.get(tgtId);
    if (!srcNode || !tgtNode) continue;
    if (srcNode.column >= tgtNode.column) continue;

    const linkTone: WatercolourTone = rawLink.tone
      ? resolveTone(rawLink.tone, srcNode.tone)
      : rawLink.severity
        ? severityToTone(rawLink.severity)
        : srcNode.tone;

    validRawLinks.push({
      id:
        typeof rawLink.id === "string" && rawLink.id.trim().length > 0
          ? rawLink.id.trim()
          : `link-${i}-${srcId}-${tgtId}`,
      source: srcId,
      target: tgtId,
      rawValue: val,
      tone: linkTone,
      origIndex: i,
    });
  }

  // Step 3: Empty state when zero valid forward flows remain.
  if (validRawLinks.length === 0) {
    const resolvedEmpty =
      emptyMessage ?? "No verified attribution flows available.";
    if (isPlateWrapped) {
      return wrapPlateIfNeeded(null, resolvedEmpty);
    }
    return wrapPlateIfNeeded(
      <div
        role="status"
        data-chart-empty="true"
        className="border-y border-dco-gridline bg-dco-paper px-4 py-8 text-center"
      >
        <p className="font-serif text-base italic text-dco-ink-quiet">
          {resolvedEmpty}
        </p>
      </div>,
    );
  }

  // Collect active nodes & compact column keys.
  const activeNodeIds = new Set<string>();
  for (const link of validRawLinks) {
    activeNodeIds.add(link.source);
    activeNodeIds.add(link.target);
  }

  const distinctColSet = new Set<number>();
  for (const id of activeNodeIds) {
    const node = sanitizedNodeMap.get(id);
    if (node) distinctColSet.add(node.column);
  }
  const sortedCols = Array.from(distinctColSet).toSorted((a, b) => a - b);
  const colIndexMap = new Map<number, number>();
  sortedCols.forEach((rawCol, idx) => {
    colIndexMap.set(rawCol, idx);
  });
  const colCount = sortedCols.length;

  // Step 4: Pre-normalize weights by maxRawWeight (prevents ±Number.MAX_VALUE overflow & underflow).
  let maxRawWeight = 0;
  for (const link of validRawLinks) {
    if (link.rawValue > maxRawWeight) maxRawWeight = link.rawValue;
  }
  for (const id of activeNodeIds) {
    const node = sanitizedNodeMap.get(id);
    if (node && node.explicitRaw > maxRawWeight) {
      maxRawWeight = node.explicitRaw;
    }
  }
  if (!Number.isFinite(maxRawWeight) || maxRawWeight <= 0) {
    maxRawWeight = 1;
  }

  const activeLinks: ActiveLinkState[] = validRawLinks.map((l) => ({
    ...l,
    normVal: l.rawValue / maxRawWeight,
    y0Top: 0,
    y0Bot: 0,
    y1Top: 0,
    y1Bot: 0,
  }));

  // Step 5: Conservation-safe node totals (inTotal !== outTotal safe).
  const inNormSum = new Map<string, number>();
  const outNormSum = new Map<string, number>();
  const inRawSum = new Map<string, number>();
  const outRawSum = new Map<string, number>();

  for (const link of activeLinks) {
    outNormSum.set(link.source, (outNormSum.get(link.source) ?? 0) + link.normVal);
    inNormSum.set(link.target, (inNormSum.get(link.target) ?? 0) + link.normVal);
    outRawSum.set(link.source, (outRawSum.get(link.source) ?? 0) + link.rawValue);
    inRawSum.set(link.target, (inRawSum.get(link.target) ?? 0) + link.rawValue);
  }

  const activeNodeMap = new Map<string, ActiveNodeState>();
  const columns: ActiveNodeState[][] = Array.from({ length: colCount }, () => []);

  for (const id of activeNodeIds) {
    const meta = sanitizedNodeMap.get(id);
    if (!meta) continue;
    const colIdx = colIndexMap.get(meta.column) ?? 0;
    const inN = inNormSum.get(id) ?? 0;
    const outN = outNormSum.get(id) ?? 0;
    const expN = meta.explicitRaw > 0 ? meta.explicitRaw / maxRawWeight : 0;
    const nodeNormVal = Math.max(inN, outN, expN);

    const rawIn = inRawSum.get(id) ?? 0;
    const rawOut = outRawSum.get(id) ?? 0;
    const rawMax = Math.max(rawIn, rawOut, meta.explicitRaw);
    const scaledEst = nodeNormVal * maxRawWeight;
    const displayValue = Number.isFinite(rawMax)
      ? rawMax
      : Number.isFinite(scaledEst)
        ? scaledEst
        : maxRawWeight;

    const state: ActiveNodeState = {
      id: meta.id,
      label: meta.label,
      rawColumn: meta.column,
      colIdx,
      origIndex: meta.origIndex,
      tone: meta.tone,
      explicitRaw: meta.explicitRaw,
      inTotalNorm: inN,
      outTotalNorm: outN,
      nodeNormVal,
      displayValue,
      x: 0,
      y0: 0,
      y1: 0,
      height: 0,
    };
    activeNodeMap.set(id, state);
    columns[colIdx].push(state);
  }

  // Step 6: Deterministic within-column sorting.
  for (let c = 0; c < colCount; c += 1) {
    columns[c] = columns[c].toSorted((a, b) => {
      if (sortNodes === "value" && a.nodeNormVal !== b.nodeNormVal) {
        return b.nodeNormVal - a.nodeNormVal;
      }
      if (a.origIndex !== b.origIndex) {
        return a.origIndex - b.origIndex;
      }
      return a.id.localeCompare(b.id);
    });
  }

  // Step 7: Dynamic height & uniform global scale S across all columns.
  const viewWidth = 960;
  const nodeWidth = colCount === 2 ? 18 : 16;
  const plotLeft = colCount === 2 ? 222 : 206;
  const plotRight = colCount === 2 ? 738 : 754;
  const hasColumnHeaders = Array.isArray(columnLabels) && columnLabels.length > 0;
  const plotTop = hasColumnHeaders ? 50 : 28;
  const bottomPad = 24;
  const baseNodeGap = 14;

  let maxNodesInCol = 1;
  for (const col of columns) {
    if (col.length > maxNodesInCol) maxNodesInCol = col.length;
  }

  const plotH = Math.max(
    320,
    maxNodesInCol * 36 + Math.max(0, maxNodesInCol - 1) * baseNodeGap,
  );
  const plotBottom = plotTop + plotH;
  const viewHeight = r1(plotBottom + bottomPad);

  const colGaps: number[] = [];
  const colTotals: number[] = [];
  let globalScale = Number.POSITIVE_INFINITY;

  for (let c = 0; c < colCount; c += 1) {
    const colNodes = columns[c];
    const gap =
      colNodes.length > 1
        ? Math.min(baseNodeGap, (plotH * 0.35) / (colNodes.length - 1))
        : 0;
    const availH = plotH - (colNodes.length - 1) * gap;
    let totalNorm = 0;
    for (const u of colNodes) {
      totalNorm += u.nodeNormVal;
    }
    colGaps.push(gap);
    colTotals.push(totalNorm);
    if (totalNorm > 0) {
      const colScale = availH / totalNorm;
      if (colScale < globalScale) globalScale = colScale;
    }
  }

  if (!Number.isFinite(globalScale) || globalScale <= 0) {
    globalScale = 1;
  }

  const colXPositions: number[] = [];
  for (let c = 0; c < colCount; c += 1) {
    const cx =
      colCount === 1
        ? plotLeft
        : plotLeft + (c / (colCount - 1)) * (plotRight - plotLeft - nodeWidth);
    colXPositions.push(cx);

    const colNodes = columns[c];
    const gap = colGaps[c];
    const usedH =
      colTotals[c] * globalScale + Math.max(0, colNodes.length - 1) * gap;
    let cursorY = plotTop + Math.max(0, (plotH - usedH) / 2);

    for (const u of colNodes) {
      const h = u.nodeNormVal * globalScale;
      u.x = cx;
      u.y0 = cursorY;
      u.height = h;
      u.y1 = u.y0 + h;
      cursorY = u.y1 + gap;
    }
  }

  // Step 8: Strict non-overflow outgoing & incoming ribbon slot allocation.
  const outgoingByNode = new Map<string, ActiveLinkState[]>();
  const incomingByNode = new Map<string, ActiveLinkState[]>();

  for (const link of activeLinks) {
    const outArr = outgoingByNode.get(link.source);
    if (outArr) outArr.push(link);
    else outgoingByNode.set(link.source, [link]);

    const inArr = incomingByNode.get(link.target);
    if (inArr) inArr.push(link);
    else incomingByNode.set(link.target, [link]);
  }

  for (const [nodeId, outLinks] of outgoingByNode.entries()) {
    const srcNode = activeNodeMap.get(nodeId);
    if (!srcNode) continue;
    const sortedOut = outLinks.toSorted((a, b) => {
      const ta = activeNodeMap.get(a.target)!;
      const tb = activeNodeMap.get(b.target)!;
      if (ta.colIdx !== tb.colIdx) return ta.colIdx - tb.colIdx;
      if (ta.y0 !== tb.y0) return ta.y0 - tb.y0;
      if (a.normVal !== b.normVal) return b.normVal - a.normVal;
      return a.origIndex - b.origIndex;
    });
    let outCursor = srcNode.y0;
    for (const link of sortedOut) {
      link.y0Top = outCursor;
      link.y0Bot = Math.min(srcNode.y1, outCursor + link.normVal * globalScale);
      outCursor = link.y0Bot;
    }
  }

  for (const [nodeId, inLinks] of incomingByNode.entries()) {
    const tgtNode = activeNodeMap.get(nodeId);
    if (!tgtNode) continue;
    const sortedIn = inLinks.toSorted((a, b) => {
      const sa = activeNodeMap.get(a.source)!;
      const sb = activeNodeMap.get(b.source)!;
      if (sa.colIdx !== sb.colIdx) return sa.colIdx - sb.colIdx;
      if (sa.y0 !== sb.y0) return sa.y0 - sb.y0;
      if (a.normVal !== b.normVal) return b.normVal - a.normVal;
      return a.origIndex - b.origIndex;
    });
    let inCursor = tgtNode.y0;
    for (const link of sortedIn) {
      link.y1Top = inCursor;
      link.y1Bot = Math.min(tgtNode.y1, inCursor + link.normVal * globalScale);
      inCursor = link.y1Bot;
    }
  }

  // Step 9: Build cubic Bezier ribbons with post-r1() Safari zero-area guard.
  const ribbonWashesByTone: Record<WatercolourTone, { id: string; d: string }[]> = {
    sage: [],
    rose: [],
    peach: [],
    slate: [],
    stone: [],
  };
  const nodeWashesByTone: Record<
    WatercolourTone,
    { id: string; x: number; y: number; width: number; height: number }[]
  > = {
    sage: [],
    rose: [],
    peach: [],
    slate: [],
    stone: [],
  };

  // Finalize rounded node geometry FIRST so ry0 + rh === ry1 and ribbon endpoints stay strictly inside rendered node bounds.
  const allNodes = columns.flat();
  const nodeRenderMeta = new Map<
    string,
    {
      readonly rx: number;
      readonly rw: number;
      readonly ry0: number;
      readonly ry1: number;
      readonly rh: number;
      readonly washEligible: boolean;
    }
  >();
  const rw = r1(nodeWidth);
  for (const node of allNodes) {
    const rx = r1(node.x);
    const ry0 = r1(node.y0);
    const ry1 = r1(node.y1);
    const rh = r1(Math.max(0, ry1 - ry0));
    const washEligible = rw >= 0.1 && rh >= 0.1;
    nodeRenderMeta.set(node.id, { rx, rw, ry0, ry1, rh, washEligible });
    if (washEligible) {
      nodeWashesByTone[node.tone].push({
        id: node.id,
        x: rx,
        y: ry0,
        width: rw,
        height: rh,
      });
    }
  }

  const clampBound = (val: number, lo: number, hi: number): number =>
    Math.max(lo, Math.min(hi, val));

  const renderedRibbons = activeLinks.map((link) => {
    const srcNode = activeNodeMap.get(link.source)!;
    const tgtNode = activeNodeMap.get(link.target)!;
    const srcMeta = nodeRenderMeta.get(link.source)!;
    const tgtMeta = nodeRenderMeta.get(link.target)!;
    const x0 = srcNode.x + nodeWidth;
    const x1 = tgtNode.x;
    const mx = x0 / 2 + x1 / 2;

    const rx0 = r1(x0);
    const rx1 = r1(x1);
    const rmx = r1(mx);

    const ry0Top = clampBound(r1(link.y0Top), srcMeta.ry0, srcMeta.ry1);
    const ry0Bot = clampBound(
      Math.max(ry0Top, r1(link.y0Bot)),
      srcMeta.ry0,
      srcMeta.ry1,
    );
    const ry1Top = clampBound(r1(link.y1Top), tgtMeta.ry0, tgtMeta.ry1);
    const ry1Bot = clampBound(
      Math.max(ry1Top, r1(link.y1Bot)),
      tgtMeta.ry0,
      tgtMeta.ry1,
    );

    const washEligible =
      srcMeta.washEligible &&
      tgtMeta.washEligible &&
      Math.abs(rx1 - rx0) >= 0.1 &&
      r1(ry0Bot - ry0Top) >= 0.1 &&
      r1(ry1Bot - ry1Top) >= 0.1;

    const closedPathD = `M ${rx0} ${ry0Top} C ${rmx} ${ry0Top} ${rmx} ${ry1Top} ${rx1} ${ry1Top} L ${rx1} ${ry1Bot} C ${rmx} ${ry1Bot} ${rmx} ${ry0Bot} ${rx0} ${ry0Bot} Z`;
    const midY0 = clampBound(r1(ry0Top / 2 + ry0Bot / 2), srcMeta.ry0, srcMeta.ry1);
    const midY1 = clampBound(r1(ry1Top / 2 + ry1Bot / 2), tgtMeta.ry0, tgtMeta.ry1);
    const midlinePathD = `M ${rx0} ${midY0} C ${rmx} ${midY0} ${rmx} ${midY1} ${rx1} ${midY1}`;

    if (washEligible) {
      ribbonWashesByTone[link.tone].push({ id: link.id, d: closedPathD });
    }

    return {
      link,
      washEligible,
      closedPathD,
      midlinePathD,
      ry0Top,
      ry0Bot,
      ry1Top,
      ry1Bot,
    };
  });

  // Per-column PAVA label collision resolution.
  const solvedLabelYByNodeId = new Map<string, number>();
  for (let c = 0; c < colCount; c += 1) {
    const colNodes = columns[c];
    const solved = solveLabelCollisions(
      colNodes.map((n) => ({ id: n.id, y: n.y0 / 2 + n.y1 / 2 })),
      30,
      plotTop + 14,
      plotBottom - 14,
    );
    for (const [nid, ly] of solved.entries()) {
      solvedLabelYByNodeId.set(nid, ly);
    }
  }

  const resolvedAriaTitle =
    ariaTitle ?? headline ?? "Citation blast-radius alluvial flow diagram";
  const resolvedAriaDesc =
    ariaDescription ??
    (typeof subtitle === "string" ? subtitle : undefined) ??
    `Alluvial flow diagram tracing ${activeLinks.length} flows across ${colCount} columns.`;

  const titleId = `${ids.prefix}-title`;
  const descId = `${ids.prefix}-desc`;

  const svgElement = (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      role="img"
      aria-labelledby={`${titleId} ${descId}`}
      viewBox={`0 0 ${viewWidth} ${viewHeight}`}
      preserveAspectRatio="xMidYMid meet"
      data-alluvial-flow="true"
      data-column-count={String(colCount)}
      className="block h-auto w-full bg-dco-canvas"
    >
      <title id={titleId}>{resolvedAriaTitle}</title>
      <desc id={descId}>{resolvedAriaDesc}</desc>

      <WatercolourDefs ids={ids} seed={seed} />

      {/* Column headers */}
      {hasColumnHeaders ? (
        <g data-column-headers="true">
          {colXPositions.map((cx, cIdx) => {
            const label = columnLabels?.[cIdx];
            if (!label) return null;
            const anchor =
              cIdx === 0
                ? "end"
                : cIdx === colCount - 1
                  ? "start"
                  : "middle";
            const tx =
              cIdx === 0
                ? cx + nodeWidth
                : cIdx === colCount - 1
                  ? cx
                  : cx + nodeWidth / 2;
            return (
              <text
                key={`col-hdr-${cIdx}`}
                x={r1(tx)}
                y={24}
                textAnchor={anchor}
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={13}
                fontWeight={600}
                fill={DCO_PALETTE.inkPrimary}
                data-column-header={String(cIdx)}
              >
                {label}
              </text>
            );
          })}
          <line
            x1={16}
            y1={36}
            x2={r1(viewWidth - 16)}
            y2={36}
            stroke={DCO_PALETTE.gridline}
            strokeWidth={0.85}
          />
        </g>
      ) : null}

      {/* Pass 1a: Grouped translucent watercolour ribbon washes (<= 5 filter groups) */}
      <g data-wash-layer="ribbons">
        {ALLUVIAL_DRAW_ORDER.map((tone) => {
          const items = ribbonWashesByTone[tone];
          if (items.length === 0) return null;
          return (
            <g
              key={`ribbon-wash-${tone}`}
              filter={`url(#${ids.filterId(tone)})`}
              data-wash-tone={tone}
            >
              {items.map((item, idx) => (
                <path
                  key={`rw-${item.id}-${idx}`}
                  d={item.d}
                  fill={TONE_TOKENS[tone].wash}
                  fillOpacity={0.36}
                  stroke="none"
                />
              ))}
            </g>
          );
        })}
      </g>

      {/* Pass 1b: Grouped solid watercolour node washes (<= 5 filter groups) */}
      <g data-wash-layer="nodes">
        {ALLUVIAL_DRAW_ORDER.map((tone) => {
          const items = nodeWashesByTone[tone];
          if (items.length === 0) return null;
          return (
            <g
              key={`node-wash-${tone}`}
              filter={`url(#${ids.filterId(tone)})`}
              data-wash-tone={tone}
            >
              {items.map((item) => (
                <rect
                  key={`nw-${item.id}`}
                  x={item.x}
                  y={item.y}
                  width={item.width}
                  height={item.height}
                  fill={TONE_TOKENS[tone].wash}
                  fillOpacity={0.92}
                  stroke="none"
                />
              ))}
            </g>
          );
        })}
      </g>

      {/* Pass 2: Unfiltered crisp #2B2926 contours for ribbons & nodes on top */}
      <g data-contour-layer="true">
        {renderedRibbons.map((item) => (
          <path
            key={`rc-${item.link.id}-${item.link.origIndex}`}
            d={item.washEligible ? item.closedPathD : item.midlinePathD}
            fill="none"
            stroke={DCO_PALETTE.inkContour}
            strokeWidth={item.washEligible ? 1 : 0.85}
            strokeOpacity={0.78}
            data-alluvial-ribbon={item.link.id}
            data-ribbon-source={item.link.source}
            data-ribbon-target={item.link.target}
            data-ribbon-value={String(item.link.rawValue)}
            data-y0-top={String(item.ry0Top)}
            data-y0-bot={String(item.ry0Bot)}
            data-y1-top={String(item.ry1Top)}
            data-y1-bot={String(item.ry1Bot)}
          />
        ))}

        {allNodes.map((node) => {
          const meta = nodeRenderMeta.get(node.id)!;
          if (!meta.washEligible) {
            return (
              <line
                key={`nc-thin-${node.id}`}
                x1={meta.rx}
                y1={meta.ry0}
                x2={r1(meta.rx + meta.rw)}
                y2={meta.ry0}
                stroke={DCO_PALETTE.inkContour}
                strokeWidth={1.1}
                data-alluvial-node={node.id}
                data-node-col={String(node.colIdx)}
                data-node-y0={String(meta.ry0)}
                data-node-y1={String(meta.ry1)}
                data-node-total={String(node.displayValue)}
              />
            );
          }
          return (
            <rect
              key={`nc-${node.id}`}
              x={meta.rx}
              y={meta.ry0}
              width={meta.rw}
              height={meta.rh}
              fill="none"
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={1.1}
              data-alluvial-node={node.id}
              data-node-col={String(node.colIdx)}
              data-node-y0={String(meta.ry0)}
              data-node-y1={String(meta.ry1)}
              data-node-total={String(node.displayValue)}
            />
          );
        })}
      </g>

      {/* Direct PAVA collision-avoided node labels & tabular counts */}
      <g data-alluvial-labels="true">
        {allNodes.map((node) => {
          const cy = node.y0 / 2 + node.y1 / 2;
          const solvedY = solvedLabelYByNodeId.get(node.id) ?? cy;
          const isLeft = node.colIdx === 0;
          const isRight = node.colIdx === colCount - 1;
          const isMiddle = !isLeft && !isRight;

          const anchor: "start" | "middle" | "end" = isLeft
            ? "end"
            : isRight
              ? "start"
              : "middle";
          const labelX = isLeft
            ? node.x - 10
            : isRight
              ? node.x + nodeWidth + 10
              : node.x + nodeWidth / 2;

          const displayTitle = truncateLabel(node.label, isMiddle ? 22 : 26);
          const countText = formatNodeCount(
            node.displayValue,
            compactValues,
            decimals,
            trimmedUnit,
            trimmedSingularUnit,
          );
          const needsLeader = !isMiddle && Math.abs(solvedY - cy) > 2;

          return (
            <g key={`lbl-${node.id}`} data-node-label={node.id}>
              {needsLeader ? (
                <line
                  x1={r1(isLeft ? node.x - 2 : node.x + nodeWidth + 2)}
                  y1={r1(cy)}
                  x2={r1(isLeft ? labelX + 3 : labelX - 3)}
                  y2={r1(solvedY)}
                  stroke={DCO_PALETTE.controlBorder}
                  strokeWidth={0.85}
                />
              ) : null}

              <text
                x={r1(labelX)}
                y={r1(solvedY - 5)}
                textAnchor={anchor}
                dominantBaseline="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12.5}
                fontWeight={600}
                fill={DCO_PALETTE.inkPrimary}
                paintOrder={isMiddle ? "stroke" : undefined}
                stroke={isMiddle ? DCO_PALETTE.canvas : undefined}
                strokeWidth={isMiddle ? 3.5 : undefined}
                strokeLinejoin={isMiddle ? "round" : undefined}
              >
                {displayTitle}
              </text>

              {countText ? (
                <text
                  x={r1(labelX)}
                  y={r1(solvedY + 9)}
                  textAnchor={anchor}
                  dominantBaseline="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={11}
                  fill={isMiddle ? DCO_PALETTE.inkPrimary : DCO_PALETTE.inkQuiet}
                  style={DCO_SVG_NUMERIC_STYLE}
                  paintOrder={isMiddle ? "stroke" : undefined}
                  stroke={isMiddle ? DCO_PALETTE.canvas : undefined}
                  strokeWidth={isMiddle ? 3.5 : undefined}
                  strokeLinejoin={isMiddle ? "round" : undefined}
                >
                  {countText}
                </text>
              ) : null}
            </g>
          );
        })}
      </g>
    </svg>
  );

  return wrapPlateIfNeeded(svgElement);
}
