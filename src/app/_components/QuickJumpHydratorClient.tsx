"use client";

import { useContext, useEffect, useState } from "react";
import {
  QuickJumpStoreContext,
  useQuickJumpData,
  type QuickJumpDataStore,
} from "@/components/layout";
import type { StudySearchIndex } from "@/lib/search";
import type { ReplicationSummary, StudyIndexItem } from "@/lib/types";

export interface QuickJumpHydratorProps {
  studies?: readonly StudyIndexItem[];
  replications?: readonly ReplicationSummary[];
}

const STUDIES_DOWNLOAD_URL = "/data/downloads/corpus-1000.json";
const REPLICATIONS_DOWNLOAD_URL = "/data/downloads/replications-70.json";

let cachedStudies: readonly StudyIndexItem[] | null = null;
let cachedReplications: readonly ReplicationSummary[] | null = null;
let studiesPromise: Promise<readonly StudyIndexItem[] | null> | null = null;
let replicationsPromise: Promise<readonly ReplicationSummary[] | null> | null = null;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isValidStudiesPayload(payload: unknown): payload is StudyIndexItem[] {
  return (
    Array.isArray(payload) &&
    payload.length > 0 &&
    payload.every(
      (item) =>
        isRecord(item) &&
        typeof item.slug === "string" &&
        typeof item.title === "string" &&
        typeof item.rank === "number",
    )
  );
}

function isValidReplicationsPayload(
  payload: unknown,
): payload is ReplicationSummary[] {
  return (
    Array.isArray(payload) &&
    payload.length > 0 &&
    payload.every(
      (item) =>
        isRecord(item) &&
        typeof item.id === "string" &&
        typeof item.slug === "string" &&
        typeof item.verdict === "string",
    )
  );
}

function hasPopulatedStudies(
  value: readonly StudyIndexItem[] | StudySearchIndex | undefined,
): boolean {
  if (!value) {
    return false;
  }
  if (Array.isArray(value)) {
    return value.length > 0;
  }
  return (
    "entries" in value &&
    Array.isArray(value.entries) &&
    value.entries.length > 0
  );
}

function seedCachedStudies(items: readonly StudyIndexItem[]): void {
  if (items.length > 0 && cachedStudies === null) {
    cachedStudies = items;
  }
}

function seedCachedReplications(items: readonly ReplicationSummary[]): void {
  if (items.length > 0 && cachedReplications === null) {
    cachedReplications = items;
  }
}

function persistToStoreBase(
  store: QuickJumpDataStore | null,
  patch: {
    readonly studies?: readonly StudyIndexItem[];
    readonly replications?: readonly ReplicationSummary[];
  },
): void {
  if (!store) {
    return;
  }
  const current = store.getSnapshot();
  const nextStudies = patch.studies ?? cachedStudies ?? current.studies;
  const nextReplications =
    patch.replications ?? cachedReplications ?? current.replications;
  store.setBaseData({
    studies: nextStudies,
    replications: nextReplications,
  });
}

function loadStudiesSingleton(): Promise<readonly StudyIndexItem[] | null> {
  if (cachedStudies !== null) {
    return Promise.resolve(cachedStudies);
  }
  if (studiesPromise !== null) {
    return studiesPromise;
  }
  if (typeof fetch !== "function") {
    return Promise.resolve(null);
  }

  // Intentionally omit a component-scoped AbortSignal from the shared singleton
  // fetch so rapid route navigation does not abort the browser download mid-flight
  // (avoiding Chromium net::ERR_ABORTED noise) while populating the session cache.
  studiesPromise = fetch(STUDIES_DOWNLOAD_URL, {
    headers: { Accept: "application/json" },
  })
    .then(async (response) => {
      if (!response.ok) {
        studiesPromise = null;
        return null;
      }
      const parsed: unknown = await response.json();
      if (!isValidStudiesPayload(parsed)) {
        studiesPromise = null;
        return null;
      }
      cachedStudies = parsed;
      return parsed;
    })
    .catch(() => {
      studiesPromise = null;
      return null;
    });

  return studiesPromise;
}

function loadReplicationsSingleton(): Promise<readonly ReplicationSummary[] | null> {
  if (cachedReplications !== null) {
    return Promise.resolve(cachedReplications);
  }
  if (replicationsPromise !== null) {
    return replicationsPromise;
  }
  if (typeof fetch !== "function") {
    return Promise.resolve(null);
  }

  replicationsPromise = fetch(REPLICATIONS_DOWNLOAD_URL, {
    headers: { Accept: "application/json" },
  })
    .then(async (response) => {
      if (!response.ok) {
        replicationsPromise = null;
        return null;
      }
      const parsed: unknown = await response.json();
      if (!isValidReplicationsPayload(parsed)) {
        replicationsPromise = null;
        return null;
      }
      cachedReplications = parsed;
      return parsed;
    })
    .catch(() => {
      replicationsPromise = null;
      return null;
    });

  return replicationsPromise;
}

/**
 * Resets module-level QuickJump hydration caches and in-flight promises.
 * Intended for test isolation across Vitest cases.
 */
export function resetQuickJumpHydratorCache(): void {
  cachedStudies = null;
  cachedReplications = null;
  studiesPromise = null;
  replicationsPromise = null;
}

/**
 * Registers any SSR-provided studies/replications immediately into the shared
 * QuickJump store, persists resolved datasets across SPA route unmounts via
 * `store.setBaseData(...)`, and lazily hydrates any missing dataset at most
 * once per browser tab session from `/data/downloads/*.json`.
 */
export function QuickJumpHydratorClient({
  studies,
  replications,
}: QuickJumpHydratorProps): null {
  const store = useContext(QuickJumpStoreContext);
  const [hydratedStudies, setHydratedStudies] = useState<
    readonly StudyIndexItem[] | undefined
  >(() => cachedStudies ?? undefined);
  const [hydratedReplications, setHydratedReplications] = useState<
    readonly ReplicationSummary[] | undefined
  >(() => cachedReplications ?? undefined);

  const hasPropStudies = Boolean(studies && studies.length > 0);
  const hasPropReplications = Boolean(replications && replications.length > 0);

  const effectiveStudies = hasPropStudies ? studies : hydratedStudies;
  const effectiveReplications = hasPropReplications
    ? replications
    : hydratedReplications;

  // Register both datasets in a single hook call so the same registrationId
  // never overwrites one dataset with undefined when updating the other.
  useQuickJumpData({
    studies: effectiveStudies,
    replications: effectiveReplications,
  });

  useEffect(() => {
    const controller = new AbortController();

    if (studies && studies.length > 0) {
      seedCachedStudies(studies);
      persistToStoreBase(store, { studies });
    } else if (cachedStudies !== null) {
      persistToStoreBase(store, { studies: cachedStudies });
    } else if (!hasPopulatedStudies(store?.getSnapshot().studies)) {
      void loadStudiesSingleton().then((loaded) => {
        if (loaded && loaded.length > 0) {
          persistToStoreBase(store, { studies: loaded });
          if (!controller.signal.aborted) {
            setHydratedStudies(loaded);
          }
        }
      });
    }

    if (replications && replications.length > 0) {
      seedCachedReplications(replications);
      persistToStoreBase(store, { replications });
    } else if (cachedReplications !== null) {
      persistToStoreBase(store, { replications: cachedReplications });
    } else {
      const storeReps = store?.getSnapshot().replications;
      const storeHasReps = Array.isArray(storeReps) && storeReps.length > 0;
      if (!storeHasReps) {
        void loadReplicationsSingleton().then((loaded) => {
          if (loaded && loaded.length > 0) {
            persistToStoreBase(store, { replications: loaded });
            if (!controller.signal.aborted) {
              setHydratedReplications(loaded);
            }
          }
        });
      }
    }

    return () => {
      controller.abort();
    };
  }, [studies, replications, store]);

  return null;
}
