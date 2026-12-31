// Explicit named barrel exports for the Decentralised.co Oct 2026 SVG Chart &
// Diagram Engine. Intentionally omits a client directive and avoids `export *`
// so all 13 universal RSC + Client modules remain zero-client-JS in Server
// Components while `DcoLineChart` preserves its own file-level boundary.

// 1. Frozen M4.3 Shared Watercolour Primitives & Domain Adapters
export {
  DCO_PALETTE,
  DCO_SVG_FONT_FAMILY,
  DCO_SVG_NUMERIC_STYLE,
  TONE_TOKENS,
  WATERCOLOUR_TONES,
  WatercolourDefs,
  auditStatusToTone,
  computeLogTicks,
  computeNiceTicks,
  extractIsolatedPoints,
  formatAxisTickNumber,
  getTickDecimals,
  normaliseLinearRatio,
  parseTemporalX,
  r1,
  replicationSpecToLineProps,
  seriesRoleToTone,
  severityToTone,
  solveLabelCollisions,
  splitAreaPathsByNulls,
  splitPathByNulls,
  truncateLabel,
  useWatercolourIds,
  verdictToTone,
} from "./watercolour";
export type {
  AdaptedLineChartProps,
  DcoLineCallout,
  DcoLinePoint,
  DcoLineSeries,
  DcoPalette,
  DcoRegimeMarker,
  IsolatedPoint,
  LabelCollisionItem,
  WatercolourDefsProps,
  WatercolourIds,
  WatercolourTone,
  WatercolourToneToken,
} from "./watercolour";

// 2. Frozen M4.3 Monogram & Museum-Placard Plate Wrapper
export { DcoMonogram } from "./DcoMonogram";
export type { DcoMonogramProps } from "./DcoMonogram";

export { DcoPlate } from "./DcoPlate";
export type {
  DcoPlateMetaProps,
  DcoPlateProps,
  DcoSrTable,
} from "./DcoPlate";

// 3. Frozen M4.3 Primary Data Archetypes
// Note: The 4 shared line types are exported from "./watercolour" above to
// prevent TS2308 duplicate re-export collisions.
export { DcoLineChart } from "./DcoLineChart";
export type { DcoLineChartProps } from "./DcoLineChart";

export { DcoBarChart } from "./DcoBarChart";
export type {
  DcoBarChartProps,
  DcoBarDatum,
  DcoBarVariant,
  DcoStackedBarDatum,
  DcoStackedBarSegment,
} from "./DcoBarChart";

export { DcoSlopegraph } from "./DcoSlopegraph";
export type {
  DcoSlopegraphItem,
  DcoSlopegraphProps,
} from "./DcoSlopegraph";

export { DcoLollipopChart } from "./DcoLollipopChart";
export type {
  DcoLollipopChartProps,
  DcoLollipopItem,
} from "./DcoLollipopChart";

export { DcoScatterChart } from "./DcoScatterChart";
export type {
  DcoScatterChartProps,
  DcoScatterPoint,
  DcoScatterTrendLine,
} from "./DcoScatterChart";

// 4. M4.4 Multi-Regime, Flow & Editorial Diagram Archetypes (Universal RSC + Client)
export {
  DcoParallelBands,
  evolutionToParallelBandsProps,
} from "./DcoParallelBands";
export type {
  DcoParallelBandCallout,
  DcoParallelBandItem,
  DcoParallelBandPoint,
  DcoParallelBandsProps,
  DcoParallelRegime,
  DcoParallelRegimeMarker,
} from "./DcoParallelBands";

export {
  DcoSmallMultiples,
  evolutionGroupToSmallMultiplesProps,
} from "./DcoSmallMultiples";
export type {
  DcoSmallMultiplePanel,
  DcoSmallMultiplePoint,
  DcoSmallMultipleRegimeMarker,
  DcoSmallMultiplesProps,
} from "./DcoSmallMultiples";

export {
  DcoAlluvialFlow,
  blastRadiusFlowsToAlluvialProps,
} from "./DcoAlluvialFlow";
export type {
  DcoAlluvialFlowEdge,
  DcoAlluvialFlowProps,
  DcoAlluvialLink,
  DcoAlluvialNode,
} from "./DcoAlluvialFlow";

export {
  DcoCardStrip,
  regimesToCardStripStages,
} from "./DcoCardStrip";
export type {
  DcoCardStripDetail,
  DcoCardStripMetric,
  DcoCardStripProps,
  DcoCardStripStage,
} from "./DcoCardStrip";

export { DcoMatrix2x2 } from "./DcoMatrix2x2";
export type {
  DcoMatrix2x2Props,
  DcoMatrixItem,
  DcoMatrixQuadrantKey,
  DcoMatrixQuadrantMeta,
} from "./DcoMatrix2x2";

export { DcoEditorialTable } from "./DcoEditorialTable";
export type {
  DcoEditorialColumn,
  DcoEditorialColumnAlign,
  DcoEditorialColumnFormat,
  DcoEditorialColumnKind,
  DcoEditorialHighlightTone,
  DcoEditorialTableProps,
} from "./DcoEditorialTable";
