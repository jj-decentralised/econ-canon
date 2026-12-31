import fs from "node:fs/promises";
import path from "node:path";
import { cache } from "react";
import type {
  AuditSummaryData,
  DownloadManifest,
  EvolutionData,
  GeneratedManifest,
  ReplicationDetail,
  ReplicationSummary,
  StudyDossier,
  StudyIndexItem,
  StudyShardMap,
  SummaryData,
} from "./types";

export const STUDY_SLUG_REGEX = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
export const MAX_STUDY_SLUG_LENGTH = 72;

export const REPLICATION_SLUG_REGEX = /^rep-\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*$/;
export const MAX_REPLICATION_SLUG_LENGTH = 96;

export const SHARD_FILES = {
  0: "shard-0.json",
  1: "shard-1.json",
  2: "shard-2.json",
  3: "shard-3.json",
  4: "shard-4.json",
  5: "shard-5.json",
  6: "shard-6.json",
  7: "shard-7.json",
  8: "shard-8.json",
  9: "shard-9.json",
} as const;

export type ShardId = keyof typeof SHARD_FILES;

export function isValidStudySlug(slug: string): boolean {
  return (
    typeof slug === "string" &&
    slug.length > 0 &&
    slug.length <= MAX_STUDY_SLUG_LENGTH &&
    STUDY_SLUG_REGEX.test(slug)
  );
}

export function isValidReplicationSlug(slug: string): boolean {
  return (
    typeof slug === "string" &&
    slug.length > 0 &&
    slug.length <= MAX_REPLICATION_SLUG_LENGTH &&
    REPLICATION_SLUG_REGEX.test(slug)
  );
}

export function isValidShardId(value: number): value is ShardId {
  return Number.isInteger(value) && value >= 0 && value <= 9;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((entry) => typeof entry === "string");
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isNullableString(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}

function isNullableFiniteNumber(value: unknown): value is number | null {
  return value === null || isFiniteNumber(value);
}

function isValidSparkline(value: unknown): boolean {
  return (
    Array.isArray(value) &&
    value.every(
      (pt) =>
        isPlainObject(pt) &&
        typeof pt.x === "string" &&
        isFiniteNumber(pt.y),
    )
  );
}

function isValidStudyIndexItem(item: unknown): item is StudyIndexItem {
  if (!isPlainObject(item)) {
    return false;
  }
  return (
    isFiniteNumber(item.rank) &&
    typeof item.shard === "number" &&
    isValidShardId(item.shard) &&
    typeof item.slug === "string" &&
    isValidStudySlug(item.slug) &&
    typeof item.doi === "string" &&
    typeof item.title === "string" &&
    typeof item.authors_short === "string" &&
    isFiniteNumber(item.year) &&
    typeof item.decade === "string" &&
    typeof item.journal === "string" &&
    typeof item.field === "string" &&
    isFiniteNumber(item.citations_openalex) &&
    isFiniteNumber(item.citation_velocity) &&
    typeof item.study_type === "string" &&
    typeof item.core_claim_short === "string" &&
    typeof item.audit_status === "string" &&
    isFiniteNumber(item.flag_count) &&
    isNullableString(item.highest_severity) &&
    isStringArray(item.flag_codes) &&
    typeof item.has_retraction === "boolean" &&
    isFiniteNumber(item.cites_retracted_count) &&
    isFiniteNumber(item.critique_count) &&
    isNullableString(item.replication_slug) &&
    isNullableString(item.replication_verdict)
  );
}

function isValidReplicationSummary(item: unknown): item is ReplicationSummary {
  if (!isPlainObject(item)) {
    return false;
  }
  return (
    typeof item.id === "string" &&
    typeof item.slug === "string" &&
    isValidReplicationSlug(item.slug) &&
    typeof item.title === "string" &&
    typeof item.paper_title === "string" &&
    typeof item.paper_authors === "string" &&
    isFiniteNumber(item.paper_year) &&
    typeof item.paper_doi === "string" &&
    isNullableString(item.paper_slug) &&
    typeof item.theme === "string" &&
    typeof item.replication_scope === "string" &&
    isStringArray(item.providers) &&
    isStringArray(item.series_ids) &&
    typeof item.original_window === "string" &&
    typeof item.modern_window === "string" &&
    typeof item.metric_name === "string" &&
    typeof item.metric_unit === "string" &&
    isFiniteNumber(item.original_estimate) &&
    isFiniteNumber(item.modern_estimate) &&
    isFiniteNumber(item.delta_abs) &&
    isNullableFiniteNumber(item.delta_pct) &&
    isNullableFiniteNumber(item.p_value_modern) &&
    typeof item.verdict === "string" &&
    typeof item.verdict_rationale === "string" &&
    typeof item.headline_takeaway === "string" &&
    isValidSparkline(item.sparkline) &&
    typeof item.data_as_of === "string"
  );
}

function isPathWithin(baseDir: string, targetPath: string): boolean {
  const prefix = baseDir.endsWith(path.sep) ? baseDir : `${baseDir}${path.sep}`;
  return targetPath.startsWith(prefix);
}

async function verifyPathWithin(
  baseDir: string,
  filePath: string,
  parentRootDir?: string,
): Promise<string | null> {
  const resolvedBase = path.resolve(baseDir);
  const resolvedFile = path.resolve(filePath);
  if (!isPathWithin(resolvedBase, resolvedFile)) {
    return null;
  }

  const resolvedRoot =
    parentRootDir !== undefined ? path.resolve(parentRootDir) : null;
  if (resolvedRoot !== null && !isPathWithin(resolvedRoot, resolvedBase)) {
    return null;
  }

  try {
    if (resolvedRoot !== null) {
      const [realRoot, realBase, realFile] = await Promise.all([
        fs.realpath(resolvedRoot),
        fs.realpath(resolvedBase),
        fs.realpath(resolvedFile),
      ]);
      if (
        !isPathWithin(realRoot, realBase) ||
        !isPathWithin(realBase, realFile) ||
        !isPathWithin(realRoot, realFile)
      ) {
        return null;
      }
      return resolvedFile;
    }

    const [realBase, realFile] = await Promise.all([
      fs.realpath(resolvedBase),
      fs.realpath(resolvedFile),
    ]);
    if (!isPathWithin(realBase, realFile)) {
      return null;
    }
    return resolvedFile;
  } catch {
    return null;
  }
}

async function readJsonFile<T>(filePath: string): Promise<T | null> {
  try {
    const raw = await fs.readFile(filePath, "utf8");
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}

async function readJsonObject<T>(filePath: string): Promise<T | null> {
  const parsed = await readJsonFile<unknown>(filePath);
  return isPlainObject(parsed) ? (parsed as T) : null;
}

async function readJsonFileWithin<T>(
  baseDir: string,
  filePath: string,
  parentRootDir?: string,
): Promise<T | null> {
  const safeFile = await verifyPathWithin(baseDir, filePath, parentRootDir);
  if (!safeFile) {
    return null;
  }
  return readJsonFile<T>(safeFile);
}

async function readJsonObjectWithin<T>(
  baseDir: string,
  filePath: string,
  parentRootDir?: string,
): Promise<T | null> {
  const safeFile = await verifyPathWithin(baseDir, filePath, parentRootDir);
  if (!safeFile) {
    return null;
  }
  return readJsonObject<T>(safeFile);
}

function resolveShardPath(shard: ShardId, dataDir?: string): string {
  if (dataDir) {
    return path.join(dataDir, "studies-shards", SHARD_FILES[shard]);
  }
  switch (shard) {
    case 0:
      return path.join(
        process.cwd(),
        "data",
        "generated",
        "studies-shards",
        "shard-0.json",
      );
    case 1:
      return path.join(
        process.cwd(),
        "data",
        "generated",
        "studies-shards",
        "shard-1.json",
      );
    case 2:
      return path.join(
        process.cwd(),
        "data",
        "generated",
        "studies-shards",
        "shard-2.json",
      );
    case 3:
      return path.join(
        process.cwd(),
        "data",
        "generated",
        "studies-shards",
        "shard-3.json",
      );
    case 4:
      return path.join(
        process.cwd(),
        "data",
        "generated",
        "studies-shards",
        "shard-4.json",
      );
    case 5:
      return path.join(
        process.cwd(),
        "data",
        "generated",
        "studies-shards",
        "shard-5.json",
      );
    case 6:
      return path.join(
        process.cwd(),
        "data",
        "generated",
        "studies-shards",
        "shard-6.json",
      );
    case 7:
      return path.join(
        process.cwd(),
        "data",
        "generated",
        "studies-shards",
        "shard-7.json",
      );
    case 8:
      return path.join(
        process.cwd(),
        "data",
        "generated",
        "studies-shards",
        "shard-8.json",
      );
    case 9:
      return path.join(
        process.cwd(),
        "data",
        "generated",
        "studies-shards",
        "shard-9.json",
      );
  }
}

export const getSummary = cache(
  async (dataDir?: string): Promise<SummaryData | null> => {
    const rootDir = dataDir
      ? path.resolve(dataDir)
      : path.resolve(process.cwd(), "data", "generated");
    const filePath = dataDir
      ? path.join(dataDir, "summary.json")
      : path.join(process.cwd(), "data", "generated", "summary.json");
    return readJsonObjectWithin<SummaryData>(rootDir, filePath);
  },
);

export const getStudiesIndex = cache(
  async (dataDir?: string): Promise<StudyIndexItem[]> => {
    const rootDir = dataDir
      ? path.resolve(dataDir)
      : path.resolve(process.cwd(), "data", "generated");
    const filePath = dataDir
      ? path.join(dataDir, "studies-index.json")
      : path.join(process.cwd(), "data", "generated", "studies-index.json");
    const parsed = await readJsonFileWithin<unknown>(rootDir, filePath);
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed.filter(isValidStudyIndexItem);
  },
);

const getStudyIndexMap = cache(
  async (dataDir?: string): Promise<Map<string, StudyIndexItem>> => {
    const index = await getStudiesIndex(dataDir);
    const map = new Map<string, StudyIndexItem>();
    for (const item of index) {
      map.set(item.slug, item);
    }
    return map;
  },
);

const getStudyShard = cache(
  async (shard: ShardId, dataDir?: string): Promise<StudyShardMap | null> => {
    const rootDir = dataDir
      ? path.resolve(dataDir)
      : path.resolve(process.cwd(), "data", "generated");
    const shardsDir = dataDir
      ? path.resolve(dataDir, "studies-shards")
      : path.resolve(process.cwd(), "data", "generated", "studies-shards");
    const filePath = resolveShardPath(shard, dataDir);
    return readJsonObjectWithin<StudyShardMap>(shardsDir, filePath, rootDir);
  },
);

export const getStudyBySlug = cache(
  async (slug: string, dataDir?: string): Promise<StudyDossier | null> => {
    if (!isValidStudySlug(slug)) {
      return null;
    }
    const indexMap = await getStudyIndexMap(dataDir);
    const entry = indexMap.get(slug);
    if (!entry || !isValidShardId(entry.shard)) {
      return null;
    }
    const shardData = await getStudyShard(entry.shard, dataDir);
    if (!shardData || !Object.hasOwn(shardData, slug)) {
      return null;
    }
    const dossier = shardData[slug];
    return isPlainObject(dossier) ? dossier : null;
  },
);

export async function getStudiesBySlugs(
  slugs: readonly string[],
  dataDir?: string,
): Promise<StudyDossier[]> {
  if (slugs.length === 0) {
    return [];
  }

  const orderedUniqueSlugs: string[] = [];
  const seen = new Set<string>();
  for (const slug of slugs) {
    if (isValidStudySlug(slug) && !seen.has(slug)) {
      seen.add(slug);
      orderedUniqueSlugs.push(slug);
    }
  }
  if (orderedUniqueSlugs.length === 0) {
    return [];
  }

  const indexMap = await getStudyIndexMap(dataDir);
  const neededShards = new Set<ShardId>();
  const slugToShard = new Map<string, ShardId>();

  for (const slug of orderedUniqueSlugs) {
    const entry = indexMap.get(slug);
    if (entry && isValidShardId(entry.shard)) {
      neededShards.add(entry.shard);
      slugToShard.set(slug, entry.shard);
    }
  }
  if (neededShards.size === 0) {
    return [];
  }

  const shardIds = Array.from(neededShards);
  const loadedShards = await Promise.all(
    shardIds.map((shardId) => getStudyShard(shardId, dataDir)),
  );
  const shardLookup = new Map<ShardId, StudyShardMap>();
  for (let i = 0; i < shardIds.length; i += 1) {
    const shardData = loadedShards[i];
    if (shardData) {
      shardLookup.set(shardIds[i], shardData);
    }
  }

  const results: StudyDossier[] = [];
  for (const slug of orderedUniqueSlugs) {
    const shardId = slugToShard.get(slug);
    if (shardId === undefined) continue;
    const shardData = shardLookup.get(shardId);
    if (shardData && Object.hasOwn(shardData, slug)) {
      const dossier = shardData[slug];
      if (isPlainObject(dossier)) {
        results.push(dossier);
      }
    }
  }
  return results;
}

export const getAuditSummary = cache(
  async (dataDir?: string): Promise<AuditSummaryData | null> => {
    const rootDir = dataDir
      ? path.resolve(dataDir)
      : path.resolve(process.cwd(), "data", "generated");
    const filePath = dataDir
      ? path.join(dataDir, "audit-summary.json")
      : path.join(process.cwd(), "data", "generated", "audit-summary.json");
    return readJsonObjectWithin<AuditSummaryData>(rootDir, filePath);
  },
);

export const getReplicationsIndex = cache(
  async (dataDir?: string): Promise<ReplicationSummary[]> => {
    const rootDir = dataDir
      ? path.resolve(dataDir)
      : path.resolve(process.cwd(), "data", "generated");
    const filePath = dataDir
      ? path.join(dataDir, "replications-index.json")
      : path.join(
          process.cwd(),
          "data",
          "generated",
          "replications-index.json",
        );
    const parsed = await readJsonFileWithin<unknown>(rootDir, filePath);
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed.filter(isValidReplicationSummary);
  },
);

const getReplicationSlugSet = cache(
  async (dataDir?: string): Promise<Set<string>> => {
    const index = await getReplicationsIndex(dataDir);
    const set = new Set<string>();
    for (const item of index) {
      set.add(item.slug);
    }
    return set;
  },
);

export const getReplicationBySlug = cache(
  async (slug: string, dataDir?: string): Promise<ReplicationDetail | null> => {
    if (!isValidReplicationSlug(slug)) {
      return null;
    }
    const allowlist = await getReplicationSlugSet(dataDir);
    if (!allowlist.has(slug)) {
      return null;
    }
    const rootDir = dataDir
      ? path.resolve(dataDir)
      : path.resolve(process.cwd(), "data", "generated");
    const baseDir = dataDir
      ? path.resolve(dataDir, "replications")
      : path.resolve(process.cwd(), "data", "generated", "replications");
    const filePath = dataDir
      ? path.resolve(dataDir, "replications", `${slug}.json`)
      : path.resolve(
          process.cwd(),
          "data",
          "generated",
          "replications",
          `${slug}.json`,
        );
    return readJsonObjectWithin<ReplicationDetail>(baseDir, filePath, rootDir);
  },
);

export const getEvolutionData = cache(
  async (dataDir?: string): Promise<EvolutionData | null> => {
    const rootDir = dataDir
      ? path.resolve(dataDir)
      : path.resolve(process.cwd(), "data", "generated");
    const filePath = dataDir
      ? path.join(dataDir, "evolution.json")
      : path.join(process.cwd(), "data", "generated", "evolution.json");
    return readJsonObjectWithin<EvolutionData>(rootDir, filePath);
  },
);

export const getDownloadManifest = cache(
  async (publicDir?: string): Promise<DownloadManifest | null> => {
    const rootDir = publicDir
      ? path.resolve(publicDir)
      : path.resolve(process.cwd(), "public");
    const downloadsDir = publicDir
      ? path.resolve(publicDir, "data", "downloads")
      : path.resolve(process.cwd(), "public", "data", "downloads");
    const filePath = publicDir
      ? path.join(publicDir, "data", "downloads", "manifest.json")
      : path.join(process.cwd(), "public", "data", "downloads", "manifest.json");
    return readJsonObjectWithin<DownloadManifest>(
      downloadsDir,
      filePath,
      rootDir,
    );
  },
);

export const getGeneratedManifest = cache(
  async (dataDir?: string): Promise<GeneratedManifest | null> => {
    const rootDir = dataDir
      ? path.resolve(dataDir)
      : path.resolve(process.cwd(), "data", "generated");
    const filePath = dataDir
      ? path.join(dataDir, "manifest.json")
      : path.join(process.cwd(), "data", "generated", "manifest.json");
    return readJsonObjectWithin<GeneratedManifest>(rootDir, filePath);
  },
);
