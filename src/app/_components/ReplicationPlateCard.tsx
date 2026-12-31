import type { ReactNode } from "react";
import {
  DcoLineChart,
  DcoScatterChart,
  TONE_TOKENS,
  normaliseLinearRatio,
  parseTemporalX,
  replicationSpecToLineProps,
  seriesRoleToTone,
  verdictToTone,
  type DcoLineSeries,
  type DcoScatterPoint,
  type DcoScatterTrendLine,
  type DcoSrTable,
  type WatercolourTone,
} from "@/components/charts";
import {
  formatDateUtc,
  formatInteger,
  formatPValue,
  formatWithUnit,
} from "@/lib/format";
import type { ReplicationDetail } from "@/lib/types";

export interface ScatterSeriesLegendItem {
  readonly id: string;
  readonly label: string;
  readonly tone: WatercolourTone;
}

export interface AdaptedScatterChartProps {
  readonly points: DcoScatterPoint[];
  readonly trendLines: DcoScatterTrendLine[];
  readonly referenceDiagonal: boolean;
  readonly xLabel: string;
  readonly yLabel: string;
  readonly yUnit: string;
  readonly focalTone: WatercolourTone;
  readonly seriesLegend: readonly ScatterSeriesLegendItem[];
  readonly calloutNotes: readonly string[];
}

export interface ReplicationPlateCardProps {
  readonly detail: ReplicationDetail;
  readonly className?: string;
}

// Frozen M4 SVG truncateLabel() ceilings for DcoLineChart & DcoScatterChart.
const LINE_SERIES_LABEL_MAX = 23;
const LINE_MARKER_LABEL_MAX = 24;
const LINE_CALLOUT_TITLE_MAX = 34;
const LINE_CALLOUT_SUBTITLE_MAX = 36;
const SCATTER_TREND_LABEL_MAX = 28;
const SCATTER_POINT_LABEL_MAX = 28;
const SCATTER_POINT_SUBTITLE_MAX = 20;
const LINE_PLOT_WIDTH = 960 - 64 - 178; // Matches DcoLineChart viewWidth & margins (718)

const PLAIN_NUMBER_RE = /^-?\d+(?:\.\d+)?$/;
const TRAILING_PUNCT_RE = /^[\s,;:\-\u2013\u2014]+|[\s,;:\-\u2013\u2014]+$/g;
const TRAILING_STOP_WORDS = new Set([
  "of",
  "in",
  "on",
  "at",
  "to",
  "for",
  "by",
  "with",
  "from",
  "and",
  "or",
  "the",
  "a",
  "an",
  "vs",
  "vs.",
  "per",
  "while",
  "when",
  "where",
  "as",
  "than",
  "into",
  "over",
  "under",
  "between",
  "through",
  "across",
  "near",
  "despite",
  "ending",
  "yet",
  "far",
  "closely",
  "deep",
  "above",
  "below",
  "wiped",
  "reached",
  "held",
  "pierced",
  "lifted",
  "sovereign",
  "global",
  "breaches",
  "unemployment",
  "roll",
  "turned",
  "remained",
  "stayed",
  "climbed",
  "slowed",
  "broke",
  "rose",
  "fell",
  "hit",
  "still",
  "just",
  "during",
  "after",
  "before",
  "since",
  "signalled",
  "constrained",
  "decoupled",
  "averaged",
  "stood",
  "drove",
  "preceded",
  "compressed",
  "sharply",
  "briefly",
  "predicted",
  "spiked",
  "home",
  "pre-2008",
  "bis",
  "deepened",
  "supplied",
  "%",
  "&",
  "/",
  "\u2014",
  "\u2013",
  "-",
  "\u2265",
  "\u2264",
  ">",
  "<",
  "=",
  "+",
  "\u2192",
]);

const EDITORIAL_TIGHTENINGS: ReadonlyArray<readonly [RegExp, string]> = [
  [/\bAdvanced economies\b/g, "AE"],
  [/\bUnited States\b/g, "US"],
  [/\bpercentage points\b/g, "pp"],
  [/\bversus\b/g, "vs"],
  [/\b(\d+)-year\b/g, "$1-yr"],
  [/\brolling\s+(\d+-yr)\b/gi, "$1"],
  [/\b(\d+-yr)\s+rolling\b/gi, "$1"],
  [/\bpublished\s+/g, ""],
  [/\bremained\s+/g, ""],
  [/\bfull-window\s+/g, ""],
  [/\bfull-sample\s+/g, ""],
  [/\bSlope\s+(?=[\u2212\-+0-9])/g, ""],
  [/\breal GDP\b/g, "GDP"],
  [/\bannualised\b/g, "annual"],
  [/\bannualized\b/g, "annual"],
  [/\bcurrent-account\b/g, "CA"],
  [/\bcross-section\b/g, "sample"],
  [/\bpooled\s+/g, ""],
  [/\bpublication\b/g, "paper"],
  [/\bsovereign\s+crisis\b/g, "debt crisis"],
  [/\bbreaches\b/g, "<"],
  [/\bSynchronised\s+global\b/g, "Synchronised"],
  [/\bsaving-glut\s+speech\b/g, "saving glut"],
  [/\bGlobal\s+population\b/g, "World"],
  [/\bGlobal\s+vaccine\b/g, "Vaccine"],
  [/\baccurately\s+/g, ""],
  [/\bmechanically\s+/g, ""],
  [/\bAnnual\s+mean\s+peaked\b/g, "Peaked"],
  [/\bdeep\s+downside\b/g, "downside"],
  [/\b5th-percentile\b/g, "5th-pct"],
  [/\bhousehold\s+(?=TDSP\b)/g, ""],
  [/\bFixed-rate\s+mortgages\b/g, "Fixed mortgages"],
  [/\bAUROC\s+reached\b/g, "AUROC ="],
  [/\bfar\s+above\b/g, "above"],
  [/\bdiscounted\s+(?=dividend\b)/g, ""],
  [/\bdomestic\s+(?=saving\b)/g, ""],
  [/\bclosely\s+constrained\b/g, "bound"],
  [/\btrend\s+(?=markets\b)/g, ""],
  [/\bsharply\b/g, ""],
  [/\bGDP-denominator\b/g, "denominator"],
  [/\bdebate\b/g, ""],
  [/\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(?=\d{4}\b)/g, ""],
  [/\bnegative\s+real\s+returns\b/g, "real losses"],
  [/\bFiscal\s+transfers\b/g, "Transfers"],
  [/\breal\s+(?=US\s+home\b)/g, ""],
  [/\brapid\s+/g, ""],
  [/\b([A-Z][a-z]+)\s+and\s+([A-Z][a-z]+)\b/g, "$1 & $2"],
  [/\s+drove\s+(?=pre-\d{4}\b)/g, ": "],
  [/\bJST\s+(?=\d+-country\b)/g, ""],
  [/\bMarginal\s+effect\b/g, "Effect"],
  [/\bturned\s+(?=[\u2212\-+0-9])/g, "= "],
  [/\bh\s*=\s*0\b/g, "h=0"],
  [/\byears\b/g, "yrs"],
  [/\bTFP\s+supplied\b/g, "TFP:"],
];

const GENERIC_PREFIX_TAGS = new Set([
  "all",
  "the",
  "rolling",
  "predicted",
  "size-controlled",
]);

function codePointLength(value: string): number {
  return Array.from(value).length;
}

function trimEdgePunctuation(value: string): string {
  return value.replace(TRAILING_PUNCT_RE, "").trim();
}

function stripUnbalancedParens(value: string): string {
  let depth = 0;
  let lastOpen = -1;
  for (let i = 0; i < value.length; i += 1) {
    const ch = value[i];
    if (ch === "(") {
      if (depth === 0) {
        lastOpen = i;
      }
      depth += 1;
    } else if (ch === ")") {
      depth = Math.max(0, depth - 1);
    }
  }
  const trimmed = depth > 0 && lastOpen >= 0 ? value.slice(0, lastOpen) : value;
  return trimEdgePunctuation(trimmed);
}

function stripOuterMatchingParens(value: string): string {
  let current = value.trim();
  while (current.startsWith("(") && current.endsWith(")")) {
    let depth = 0;
    let balancedOuter = true;
    for (let i = 0; i < current.length; i += 1) {
      if (current[i] === "(") {
        depth += 1;
      } else if (current[i] === ")") {
        depth -= 1;
        if (depth === 0 && i < current.length - 1) {
          balancedOuter = false;
          break;
        }
      }
    }
    if (balancedOuter && depth === 0) {
      current = current.slice(1, -1).trim();
    } else {
      break;
    }
  }
  return current;
}

function stripParentheticals(value: string): string {
  let prev = "";
  let current = value;
  while (prev !== current) {
    prev = current;
    current = current.replace(/\s*\([^()]*\)/g, "");
  }
  return trimEdgePunctuation(current.replace(/\s+/g, " "));
}

function extractParentheticals(value: string): string[] {
  const results: string[] = [];
  const regex = /\(([^()]+)\)/g;
  let match = regex.exec(value);
  while (match !== null) {
    const inner = match[1].trim();
    if (inner.length > 0) {
      results.push(inner);
    }
    match = regex.exec(value);
  }
  return results;
}

function fitAtWordBoundary(value: string, maxChars: number): string {
  const words = value.split(" ").filter((w) => w.length > 0);
  const kept: string[] = [];

  for (const word of words) {
    const trial = kept.length === 0 ? word : `${kept.join(" ")} ${word}`;
    if (codePointLength(trial) <= maxChars) {
      kept.push(word);
    } else {
      break;
    }
  }

  while (kept.length > 1) {
    const tailToken = kept[kept.length - 1]
      .toLowerCase()
      .replace(/[,;:]+$/, "");
    if (TRAILING_STOP_WORDS.has(tailToken) || /^pre-\d{4}$/.test(tailToken)) {
      kept.pop();
    } else {
      break;
    }
  }

  const candidate = stripUnbalancedParens(kept.join(" "));
  if (candidate.length > 0 && codePointLength(candidate) <= maxChars) {
    return candidate;
  }

  if (words.length > 0 && words[0].includes("-")) {
    const parts = words[0].split("-");
    const acc: string[] = [];
    for (const part of parts) {
      const trial = acc.length === 0 ? part : `${acc.join("-")}-${part}`;
      if (codePointLength(trial) <= maxChars) {
        acc.push(part);
      } else {
        break;
      }
    }
    if (acc.length > 0) {
      return stripUnbalancedParens(acc.join("-"));
    }
  }

  return stripUnbalancedParens(Array.from(value).slice(0, maxChars).join(""));
}

/**
 * Deterministically condenses a verbose upstream SVG label at natural phrase
 * and word boundaries to fit strictly within `maxChars` Unicode code points —
 * without mid-word slicing, unbalanced parentheses, or `"…"` ellipses.
 * Full untruncated labels are preserved separately in `srTable`, `subtitle`,
 * and `note`.
 */
export function condenseSvgDisplayLabel(
  raw: string,
  maxChars: number,
): string {
  if (typeof raw !== "string" || maxChars <= 0) {
    return "";
  }
  const clean = raw.replace(/\u2026/g, "").replace(/\s+/g, " ").trim();
  if (clean.length === 0 || codePointLength(clean) <= maxChars) {
    return clean;
  }

  // 1. Strip parenthetical glosses first.
  const withoutParens = stripParentheticals(clean);
  if (
    withoutParens.length > 0 &&
    codePointLength(withoutParens) <= maxChars
  ) {
    return withoutParens;
  }
  let work = withoutParens.length >= 6 ? withoutParens : clean;

  // 2. Keep the primary analytical clause before secondary separators.
  for (const sep of [
    "; ",
    " \u2014 ",
    " while ",
    " despite ",
    " yet ",
    " with ",
    ", ",
  ]) {
    const idx = work.indexOf(sep);
    if (idx > 0) {
      const head = trimEdgePunctuation(work.slice(0, idx));
      if (codePointLength(head) >= 6) {
        work = head;
        if (codePointLength(work) <= maxChars) {
          return stripUnbalancedParens(work);
        }
      }
    }
  }

  // 3. Apply factually exact whole-word editorial tightenings.
  for (const [pattern, replacement] of EDITORIAL_TIGHTENINGS) {
    const tightened = trimEdgePunctuation(
      work.replace(pattern, replacement).replace(/\s+/g, " "),
    );
    if (tightened.length > 0 && tightened !== work) {
      work = tightened;
      if (codePointLength(work) <= maxChars) {
        return stripUnbalancedParens(work);
      }
    }
  }

  // 4. Natural word-boundary fit, stripping dangling stop words & unclosed parens.
  return fitAtWordBoundary(work, maxChars);
}

/**
 * Condenses sibling series labels to fit `maxChars` while preserving uniqueness
 * across series in the same plate by extracting distinguishing tail or
 * parenthetical tokens whenever two series share an identical prefix.
 */
function condenseSeriesGroup(
  labels: readonly string[],
  maxChars: number,
): string[] {
  const base = labels.map((lbl) => condenseSvgDisplayLabel(lbl, maxChars));
  const groups = new Map<string, number[]>();
  base.forEach((lbl, idx) => {
    const list = groups.get(lbl) ?? [];
    list.push(idx);
    groups.set(lbl, list);
  });

  const result = [...base];

  for (const [, idxs] of groups.entries()) {
    if (idxs.length < 2) {
      continue;
    }
    const originals = idxs.map((i) => labels[i].replace(/\s+/g, " ").trim());
    const wordLists = originals.map((o) => o.split(" "));
    let prefixLen = 0;
    const minLen = Math.min(...wordLists.map((wl) => wl.length));
    while (
      prefixLen < minLen &&
      new Set(wordLists.map((wl) => wl[prefixLen])).size === 1
    ) {
      prefixLen += 1;
    }

    let candidates = originals.map((orig, pos) => {
      const wl = wordLists[pos];
      let tail = stripOuterMatchingParens(
        trimEdgePunctuation(wl.slice(prefixLen).join(" ")),
      );
      if (tail.length === 0) {
        const parens = extractParentheticals(orig);
        tail = parens[0] ?? orig;
      }
      const condensedTail = condenseSvgDisplayLabel(tail, maxChars);
      const prefixTag = prefixLen > 0 ? wl[0] : "";
      const tagged = `${prefixTag}: ${condensedTail}`;
      if (
        prefixTag.length > 0 &&
        codePointLength(prefixTag) <= 8 &&
        !GENERIC_PREFIX_TAGS.has(prefixTag.toLowerCase()) &&
        codePointLength(tagged) <= maxChars
      ) {
        return tagged;
      }
      return condensedTail;
    });

    if (new Set(candidates).size < candidates.length) {
      const parenCandidates = originals.map((orig) => {
        const parens = extractParentheticals(orig);
        if (parens.length > 0) {
          const firstSeg = parens[0].split(",")[0].trim();
          return condenseSvgDisplayLabel(firstSeg, maxChars);
        }
        return condenseSvgDisplayLabel(orig, maxChars);
      });
      if (new Set(parenCandidates).size === parenCandidates.length) {
        candidates = parenCandidates;
      } else {
        const tokenSets = originals.map(
          (o) => new Set(o.match(/[A-Za-z0-9%\u2212\-.≥≤]+/g) ?? []),
        );
        const common = new Set<string>();
        for (const token of tokenSets[0]) {
          if (tokenSets.every((set) => set.has(token))) {
            common.add(token);
          }
        }
        const diffCandidates = originals.map((orig) => {
          const uniqueWords = orig
            .split(" ")
            .filter(
              (w) => !common.has(w.replace(/^[(\[]|[)\],;:.]+$/g, "")),
            );
          return condenseSvgDisplayLabel(
            stripOuterMatchingParens(trimEdgePunctuation(uniqueWords.join(" "))),
            maxChars,
          );
        });
        if (new Set(diffCandidates).size === diffCandidates.length) {
          candidates = diffCandidates;
        }
      }
    }

    idxs.forEach((origIdx, pos) => {
      result[origIdx] = stripUnbalancedParens(candidates[pos]);
    });
  }

  return result;
}

function parseContinuousXValue(raw: string): number | null {
  const temporal = parseTemporalX(raw);
  if (temporal !== null) {
    return temporal;
  }
  const trimmed = raw.trim();
  if (PLAIN_NUMBER_RE.test(trimmed)) {
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

/**
 * Selects the fullest natural `originalWindowLabel` that fits inside
 * `DcoLineChart`'s shaded original-sample band without triggering `truncateLabel`.
 */
function chooseOriginalWindowLabel(
  detail: ReplicationDetail,
  series: readonly DcoLineSeries[],
  band: readonly [string, string] | null,
): string {
  const fallbackShort = "Original";
  const cleanWindow =
    stripParentheticals(detail.original_window) || detail.original_window.trim();
  if (!band || band.length < 2) {
    return `Original sample (${cleanWindow})`;
  }

  const rawKeys: string[] = [];
  const seen = new Set<string>();
  for (const s of series) {
    for (const pt of s.points) {
      if (!seen.has(pt.x)) {
        seen.add(pt.x);
        rawKeys.push(pt.x);
      }
    }
  }
  if (rawKeys.length < 2) {
    return fallbackShort;
  }

  let bandWidth = 0;
  const parsedVals = rawKeys.map((k) => parseContinuousXValue(k));
  const isContinuous = parsedVals.every((v): v is number => v !== null);

  if (isContinuous) {
    const minX = Math.min(...parsedVals);
    const maxX = Math.max(...parsedVals);
    const b0 = parseContinuousXValue(band[0]);
    const b1 = parseContinuousXValue(band[1]);
    if (b0 !== null && b1 !== null) {
      const p0 = Math.min(
        1,
        Math.max(0, normaliseLinearRatio(b0, minX, maxX)),
      );
      const p1 = Math.min(
        1,
        Math.max(0, normaliseLinearRatio(b1, minX, maxX)),
      );
      bandWidth = Math.abs(p1 - p0) * LINE_PLOT_WIDTH;
    }
  } else {
    const i0 = rawKeys.indexOf(band[0]);
    const i1 = rawKeys.indexOf(band[1]);
    if (i0 >= 0 && i1 >= 0) {
      bandWidth =
        (Math.abs(i1 - i0) / Math.max(1, rawKeys.length - 1)) * LINE_PLOT_WIDTH;
    }
  }

  // Matches DcoLineChart's `Math.max(8, Math.floor((bandWidth - 14) / 6.2))` with a 1-char safety margin.
  const rawBudget = Math.max(8, Math.floor((bandWidth - 14) / 6.2));
  const safeBudget = rawBudget > 8 ? rawBudget - 1 : 8;

  const candidates = [
    `Original sample (${cleanWindow})`,
    `Original (${cleanWindow})`,
    "Original sample",
    fallbackShort,
  ];
  for (const candidate of candidates) {
    if (codePointLength(candidate) <= safeBudget) {
      return candidate;
    }
  }
  return fallbackShort;
}

function parseFiniteNumeric(
  raw: string | number | null | undefined,
): number | null {
  if (typeof raw === "number") {
    return Number.isFinite(raw) ? raw : null;
  }
  if (typeof raw !== "string") {
    return null;
  }
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return null;
  }
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
}

/**
 * Losslessly adapts a scatter-archetype `ReplicationDetail` (`REP-30` Dollar &
 * Kraay, `REP-31` Alesina & Rodrik) to `<DcoScatterChart>` props without
 * spawning overlapping labels on dense observation clouds.
 */
export function replicationSpecToScatterProps(
  detail: ReplicationDetail,
): AdaptedScatterChartProps {
  const spec = detail.chart_spec;
  const focalTone: WatercolourTone = verdictToTone(detail.verdict);
  const rawSeries = Array.isArray(spec?.series) ? spec.series : [];
  const rawCallouts = Array.isArray(spec?.callouts) ? spec.callouts : [];

  const points: DcoScatterPoint[] = [];
  const trendLines: DcoScatterTrendLine[] = [];
  const seriesLegend: ScatterSeriesLegendItem[] = [];
  let referenceDiagonal = false;

  let minDataX = Number.POSITIVE_INFINITY;
  let maxDataX = Number.NEGATIVE_INFINITY;
  let minDataY = Number.POSITIVE_INFINITY;
  let maxDataY = Number.NEGATIVE_INFINITY;

  for (const s of rawSeries) {
    if (!s || !Array.isArray(s.points)) {
      continue;
    }

    const validCoords: { x: number; y: number }[] = [];
    for (const pt of s.points) {
      if (!pt) {
        continue;
      }
      const x = parseFiniteNumeric(pt.x);
      const y = parseFiniteNumeric(pt.y);
      if (x === null || y === null) {
        continue;
      }
      validCoords.push({ x, y });
    }

    const seriesLabel = typeof s.label === "string" ? s.label.trim() : "";

    if (s.role === "baseline" || s.role === "threshold") {
      if (validCoords.length < 2) {
        continue;
      }
      const sorted = validCoords.toSorted((a, b) => a.x - b.x);
      const first = sorted[0];
      const last = sorted[sorted.length - 1];
      const span = Math.max(
        Math.abs(last.x - first.x),
        Math.abs(last.y - first.y),
        1,
      );
      const isParityDiagonal =
        s.role === "threshold" &&
        sorted.every(
          (p) => Math.abs(p.y - p.x) <= Math.max(0.05, span * 0.01),
        );

      if (isParityDiagonal) {
        if (seriesLabel.length > 0) {
          trendLines.push({
            id: s.id,
            label: seriesLabel,
            x1: first.x,
            y1: first.y,
            x2: last.x,
            y2: last.y,
            tone: "slate",
            dashed: true,
          });
        } else {
          referenceDiagonal = true;
        }
      } else {
        trendLines.push({
          id: s.id,
          label: seriesLabel,
          x1: first.x,
          y1: first.y,
          x2: last.x,
          y2: last.y,
          tone: s.role === "threshold" ? "rose" : "slate",
          dashed: s.role === "threshold",
        });
      }
      continue;
    }

    // Raw observation clouds (`focal` / `context`) must stay unlabeled to avoid
    // spawning hundreds of colliding SVG labels on dense cross-country panels.
    const tone: WatercolourTone = s.role === "focal" ? focalTone : "stone";
    if (seriesLabel.length > 0) {
      seriesLegend.push({ id: s.id, label: seriesLabel, tone });
    }

    for (let idx = 0; idx < validCoords.length; idx += 1) {
      const { x, y } = validCoords[idx];
      if (x < minDataX) minDataX = x;
      if (x > maxDataX) maxDataX = x;
      if (y < minDataY) minDataY = y;
      if (y > maxDataY) maxDataY = y;
      points.push({
        id: `${s.id}-${idx}`,
        label: seriesLabel,
        x,
        y,
        tone,
        focal: false,
        labeled: false,
      });
    }
  }

  const calloutNotes: string[] = [];
  for (let idx = 0; idx < rawCallouts.length; idx += 1) {
    const callout = rawCallouts[idx];
    if (!callout || typeof callout !== "object") {
      continue;
    }
    const rawTitle =
      typeof callout.title === "string"
        ? callout.title.trim().replace(/\.+$/, "").trim()
        : "";
    const rawSubtitle =
      typeof callout.subtitle === "string"
        ? callout.subtitle.trim().replace(/\.+$/, "").trim()
        : "";
    const fullNote =
      rawTitle && rawSubtitle
        ? `${rawTitle} — ${rawSubtitle}`
        : rawTitle || rawSubtitle;
    if (fullNote.length > 0) {
      calloutNotes.push(fullNote);
    }

    const cx = parseFiniteNumeric(callout.x);
    const cy = parseFiniteNumeric(callout.y);
    if (
      cx !== null &&
      cy !== null &&
      Number.isFinite(minDataX) &&
      cx >= minDataX &&
      cx <= maxDataX &&
      cy >= minDataY &&
      cy <= maxDataY
    ) {
      const pointLabel = rawTitle || rawSubtitle;
      points.push({
        id: `callout-${idx}`,
        label: pointLabel,
        x: cx,
        y: cy,
        tone: focalTone,
        focal: true,
        labeled: pointLabel.length > 0,
      });
    }
  }

  return {
    points,
    trendLines,
    referenceDiagonal,
    xLabel: typeof spec?.x_label === "string" ? spec.x_label : "",
    yLabel: typeof spec?.y_label === "string" ? spec.y_label : "",
    yUnit: typeof spec?.y_unit === "string" ? spec.y_unit : "",
    focalTone,
    seriesLegend,
    calloutNotes,
  };
}

function buildPlateProvenance(detail: ReplicationDetail): string {
  const providerList =
    detail.providers.length > 0
      ? detail.providers.join(", ")
      : "Public macroeconomic repositories";
  const seriesPreview =
    detail.series_ids.length > 0
      ? ` (${detail.series_ids.slice(0, 4).join(", ")}${detail.series_ids.length > 4 ? "…" : ""})`
      : "";
  const pulledIso = formatDateUtc(detail.data_as_of, { style: "iso" });
  return `Data: ${providerList}${seriesPreview}, pulled ${pulledIso}.`;
}

function buildPlateSrTable(detail: ReplicationDetail): DcoSrTable {
  const orig = detail.statistics.original;
  const mod = detail.statistics.modern;
  const rawSeries = Array.isArray(detail.chart_spec?.series)
    ? detail.chart_spec.series
    : [];
  const fullSeriesLabels = rawSeries
    .map((s) => (typeof s?.label === "string" ? s.label.trim() : ""))
    .filter((lbl) => lbl.length > 0);
  const seriesCaptionSuffix =
    fullSeriesLabels.length > 0 ? ` — Series: ${fullSeriesLabels.join("; ")}` : "";

  return {
    caption: `${detail.id}: ${detail.title} — Original versus modern estimates${seriesCaptionSuffix}`,
    headers: ["Sample window", "Observations", "Estimate", "p-value"],
    rows: [
      [
        `Original (${orig.window})`,
        formatInteger(orig.n_obs),
        formatWithUnit(orig.estimate, detail.metric_unit),
        formatPValue(orig.p_value),
      ],
      [
        `Modern (${mod.window})`,
        formatInteger(mod.n_obs),
        formatWithUnit(mod.estimate, detail.metric_unit),
        formatPValue(mod.p_value),
      ],
    ],
  };
}

function buildPlateNote(
  calloutNotes: readonly string[],
  scopeCaveat: string | null,
): string | undefined {
  const parts: string[] = [];
  if (calloutNotes.length > 0) {
    const cleanedCallouts = calloutNotes
      .map((note) => note.trim().replace(/\.+$/, ""))
      .filter((note) => note.length > 0);
    if (cleanedCallouts.length > 0) {
      parts.push(cleanedCallouts.join("; "));
    }
  }
  if (typeof scopeCaveat === "string") {
    const cleanedCaveat = scopeCaveat.trim().replace(/\.+$/, "");
    if (cleanedCaveat.length > 0) {
      parts.push(cleanedCaveat);
    }
  }
  if (parts.length === 0) {
    return undefined;
  }
  return `Note – ${parts.map((p) => p.replace(/\.+$/, "")).join(". ")}.`;
}

/**
 * Universal RSC + Client replication plate dispatcher.
 * Dispatches `"scatter"` replications (`REP-30`, `REP-31`) to `<DcoScatterChart>`
 * with zero client JS and all 68 `"line"` replications to `<DcoLineChart>`.
 */
export function ReplicationPlateCard({
  detail,
  className,
}: ReplicationPlateCardProps) {
  const kicker = `${detail.id} · ${detail.theme}`;
  const provenance = buildPlateProvenance(detail);
  const srTable = buildPlateSrTable(detail);

  if (detail.chart_spec.archetype === "scatter") {
    const scatter = replicationSpecToScatterProps(detail);
    const scatterNote = buildPlateNote(
      scatter.calloutNotes,
      detail.scope_caveat,
    );
    const condensedTrendLegend = scatter.trendLines
      .filter(
        (tl) =>
          typeof tl.label === "string" &&
          tl.label.trim().length > 0 &&
          condenseSvgDisplayLabel(tl.label.trim(), SCATTER_TREND_LABEL_MAX) !==
            tl.label.trim(),
      )
      .map((tl) => ({
        id: tl.id,
        label: tl.label!.trim(),
        tone: tl.tone ?? "slate",
        dashed: Boolean(tl.dashed),
      }));

    const svgPoints: DcoScatterPoint[] = scatter.points.map((pt) =>
      pt.labeled || pt.focal
        ? {
            ...pt,
            label: condenseSvgDisplayLabel(pt.label, SCATTER_POINT_LABEL_MAX),
            subtitle: pt.subtitle
              ? condenseSvgDisplayLabel(pt.subtitle, SCATTER_POINT_SUBTITLE_MAX)
              : undefined,
          }
        : pt,
    );

    const svgTrendLines: DcoScatterTrendLine[] = scatter.trendLines.map(
      (tl) => ({
        ...tl,
        label: tl.label
          ? condenseSvgDisplayLabel(tl.label, SCATTER_TREND_LABEL_MAX)
          : undefined,
      }),
    );

    const scatterSummaryLine = `${detail.metric_name} (${scatter.yUnit || detail.metric_unit}) — ${detail.original_window} versus ${detail.modern_window}`;

    const scatterSubtitle: ReactNode = (
      <div className="space-y-1.5">
        <p>{scatterSummaryLine}</p>
        {scatter.seriesLegend.length > 0 || condensedTrendLegend.length > 0 ? (
          <div
            data-scatter-inline-key="true"
            className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[0.9375rem] text-dco-ink-quiet"
          >
            {scatter.seriesLegend.map((item) => (
              <span key={item.id} className="inline-flex items-center gap-1.5">
                <span
                  aria-hidden="true"
                  className="inline-block h-2.5 w-2.5 shrink-0 rounded-full border border-dco-ink-contour"
                  style={{ backgroundColor: TONE_TOKENS[item.tone].wash }}
                />
                <span>{item.label}</span>
              </span>
            ))}
            {condensedTrendLegend.map((item) => (
              <span key={item.id} className="inline-flex items-center gap-1.5">
                <span
                  aria-hidden="true"
                  className={`inline-block w-4 shrink-0 border-t-2 ${item.dashed ? "border-dashed" : "border-solid"}`}
                  style={{ borderColor: TONE_TOKENS[item.tone].ink }}
                />
                <span>{item.label}</span>
              </span>
            ))}
          </div>
        ) : null}
      </div>
    );

    return (
      <DcoScatterChart
        points={svgPoints}
        trendLines={svgTrendLines}
        referenceDiagonal={scatter.referenceDiagonal}
        xLabel={scatter.xLabel}
        yLabel={scatter.yLabel}
        yUnit={scatter.yUnit}
        xIsYear={false}
        kicker={kicker}
        headline={detail.headline_takeaway}
        subtitle={scatterSubtitle}
        ariaDescription={scatterSummaryLine}
        provenance={provenance}
        note={scatterNote}
        srTable={srTable}
        headingAs="h2"
        className={className}
      />
    );
  }

  const adapted = replicationSpecToLineProps(detail.chart_spec, detail.verdict);
  const unitLabel = detail.chart_spec.y_unit || detail.metric_unit;
  const lineSummaryLine = `${detail.metric_name} (${unitLabel}) — ${detail.original_window} versus ${detail.modern_window}`;

  const originalSeriesLabels = adapted.series.map((s) => s.label);
  const condensedSeriesLabels = condenseSeriesGroup(
    originalSeriesLabels,
    LINE_SERIES_LABEL_MAX,
  );
  const anySeriesCondensed = originalSeriesLabels.some(
    (orig, idx) => orig !== condensedSeriesLabels[idx],
  );

  const svgSeries: DcoLineSeries[] = adapted.series.map((s, idx) => ({
    ...s,
    label: condensedSeriesLabels[idx],
  }));

  const svgMarkers = adapted.regimeMarkers.map((m) => ({
    ...m,
    label: condenseSvgDisplayLabel(m.label, LINE_MARKER_LABEL_MAX),
  }));

  const fullCalloutNotes: string[] = [];
  const svgCallouts = adapted.callouts.map((c) => {
    const condensedTitle = condenseSvgDisplayLabel(
      c.title,
      LINE_CALLOUT_TITLE_MAX,
    );
    const condensedSubtitle = c.subtitle
      ? condenseSvgDisplayLabel(c.subtitle, LINE_CALLOUT_SUBTITLE_MAX)
      : undefined;
    if (
      condensedTitle !== c.title ||
      (c.subtitle !== undefined && condensedSubtitle !== c.subtitle)
    ) {
      const cleanTitle = c.title.trim().replace(/\.+$/, "").trim();
      const cleanSubtitle = (c.subtitle ?? "").trim().replace(/\.+$/, "").trim();
      const joined =
        cleanTitle && cleanSubtitle
          ? `${cleanTitle} — ${cleanSubtitle}`
          : cleanTitle || cleanSubtitle;
      if (joined.length > 0) {
        fullCalloutNotes.push(joined);
      }
    }
    return {
      ...c,
      title: condensedTitle,
      subtitle: condensedSubtitle,
    };
  });

  const originalWindowLabel = chooseOriginalWindowLabel(
    detail,
    adapted.series,
    adapted.originalWindowBand,
  );

  const lineNote = buildPlateNote(fullCalloutNotes, detail.scope_caveat);

  const lineSubtitle: ReactNode = anySeriesCondensed ? (
    <div className="space-y-1.5">
      <p>{lineSummaryLine}</p>
      <div
        data-line-inline-key="true"
        className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[0.9375rem] text-dco-ink-quiet"
      >
        {adapted.series.map((s) => {
          const tone = s.tone ?? seriesRoleToTone(s.role, adapted.focalTone);
          return (
            <span key={s.id} className="inline-flex items-center gap-1.5">
              <span
                aria-hidden="true"
                className="inline-block h-2.5 w-2.5 shrink-0 rounded-full border border-dco-ink-contour"
                style={{ backgroundColor: TONE_TOKENS[tone].wash }}
              />
              <span>{s.label}</span>
            </span>
          );
        })}
      </div>
    </div>
  ) : (
    lineSummaryLine
  );

  return (
    <DcoLineChart
      {...adapted}
      series={svgSeries}
      regimeMarkers={svgMarkers}
      callouts={svgCallouts}
      kicker={kicker}
      headline={detail.headline_takeaway}
      subtitle={lineSubtitle}
      ariaDescription={lineSummaryLine}
      provenance={provenance}
      note={lineNote}
      srTable={srTable}
      headingAs="h2"
      originalWindowLabel={originalWindowLabel}
      showAreaWash={false}
      interactive
      showReadout
      className={className}
    />
  );
}
