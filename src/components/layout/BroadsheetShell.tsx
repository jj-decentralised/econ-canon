"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import type { JSX, ReactNode, RefObject } from "react";
import { CANONICAL_ROUTES, type StudySearchIndex } from "@/lib/search";
import type { ReplicationSummary, StudyIndexItem } from "@/lib/types";
import { Masthead } from "./Masthead";
import { MobileNav } from "./MobileNav";
import type { QuickJumpProps } from "./QuickJump";

export interface QuickJumpCloseOptions {
  /** Default: true. Set false when closing due to result navigation. */
  restoreFocus?: boolean;
}

export interface QuickJumpDataInput {
  studies?: readonly StudyIndexItem[] | StudySearchIndex;
  replications?: readonly ReplicationSummary[];
}

export interface QuickJumpDataSnapshot {
  readonly studies?: readonly StudyIndexItem[] | StudySearchIndex;
  readonly replications?: readonly ReplicationSummary[];
}

export interface QuickJumpDataStore {
  subscribe: (listener: () => void) => () => void;
  getSnapshot: () => QuickJumpDataSnapshot;
  getServerSnapshot: () => QuickJumpDataSnapshot;
  setBaseData: (data: QuickJumpDataInput) => void;
  setEntry: (id: string, data: QuickJumpDataInput) => void;
  removeEntry: (id: string) => void;
}

export type FocusableElement = HTMLElement | SVGElement;

export interface QuickJumpContextValue {
  readonly isOpen: boolean;
  readonly hasOpenedQuickJump: boolean;
  readonly open: (explicitTrigger?: FocusableElement | null) => void;
  readonly close: (options?: QuickJumpCloseOptions) => void;
  readonly toggle: (explicitTrigger?: FocusableElement | null) => void;
  readonly preload: () => void;
  readonly triggerRef: RefObject<HTMLButtonElement | null>;
  readonly store: QuickJumpDataStore;
}

function createQuickJumpStore(
  initial: QuickJumpDataInput = {},
): QuickJumpDataStore {
  let base: QuickJumpDataInput = {
    studies: initial.studies,
    replications: initial.replications,
  };
  const entries = new Map<string, QuickJumpDataInput>();
  const listeners = new Set<() => void>();

  function computeSnapshot(): QuickJumpDataSnapshot {
    let studies = base.studies;
    let replications = base.replications;
    for (const entry of entries.values()) {
      if (entry.studies !== undefined) {
        studies = entry.studies;
      }
      if (entry.replications !== undefined) {
        replications = entry.replications;
      }
    }
    return Object.freeze({ studies, replications });
  }

  let snapshot: QuickJumpDataSnapshot = computeSnapshot();
  const initialServerSnapshot: QuickJumpDataSnapshot = snapshot;

  function emitIfChanged(): void {
    const next = computeSnapshot();
    if (
      Object.is(next.studies, snapshot.studies) &&
      Object.is(next.replications, snapshot.replications)
    ) {
      return;
    }
    snapshot = next;
    for (const listener of listeners) {
      listener();
    }
  }

  return {
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    getSnapshot() {
      return snapshot;
    },
    getServerSnapshot() {
      return initialServerSnapshot;
    },
    setBaseData(data) {
      if (
        Object.is(base.studies, data.studies) &&
        Object.is(base.replications, data.replications)
      ) {
        return;
      }
      base = { studies: data.studies, replications: data.replications };
      emitIfChanged();
    },
    setEntry(id, data) {
      const existing = entries.get(id);
      if (
        existing &&
        Object.is(existing.studies, data.studies) &&
        Object.is(existing.replications, data.replications)
      ) {
        return;
      }
      entries.set(id, { studies: data.studies, replications: data.replications });
      emitIfChanged();
    },
    removeEntry(id) {
      if (!entries.delete(id)) {
        return;
      }
      emitIfChanged();
    },
  };
}

let quickJumpModulePromise: Promise<typeof import("./QuickJump")> | null = null;

export function preloadQuickJump(): Promise<typeof import("./QuickJump")> {
  if (!quickJumpModulePromise) {
    quickJumpModulePromise = import("./QuickJump").catch((error: unknown) => {
      quickJumpModulePromise = null;
      throw error;
    });
  }
  return quickJumpModulePromise;
}

const LazyQuickJump = dynamic<QuickJumpProps>(preloadQuickJump, {
  ssr: false,
  loading: () => null,
});

const FALLBACK_STORE = createQuickJumpStore();
const FALLBACK_TRIGGER_REF: RefObject<HTMLButtonElement | null> = {
  current: null,
};
const FALLBACK_QUICK_JUMP_CONTEXT: QuickJumpContextValue = Object.freeze({
  isOpen: false,
  hasOpenedQuickJump: false,
  open: () => undefined,
  close: () => undefined,
  toggle: () => undefined,
  preload: () => undefined,
  triggerRef: FALLBACK_TRIGGER_REF,
  store: FALLBACK_STORE,
});

export const QuickJumpStoreContext = createContext<QuickJumpDataStore | null>(
  null,
);

export const QuickJumpContext = createContext<QuickJumpContextValue | null>(
  null,
);

export interface QuickJumpProviderProps {
  children: ReactNode;
  initialStudies?: readonly StudyIndexItem[] | StudySearchIndex;
  initialReplications?: readonly ReplicationSummary[];
  /** Optional custom preloader override (defaults to preloadQuickJump). */
  onPreload?: () => void;
}

export function isFocusableElement(
  el: Element | null | undefined,
): el is FocusableElement {
  if (!el) {
    return false;
  }
  const isHtml =
    typeof HTMLElement !== "undefined" && el instanceof HTMLElement;
  const isSvg = typeof SVGElement !== "undefined" && el instanceof SVGElement;
  if (!isHtml && !isSvg) {
    return false;
  }
  if (
    typeof document !== "undefined" &&
    (el === document.body || el === document.documentElement)
  ) {
    return false;
  }
  return true;
}

function isDisabledOrHiddenElement(el: FocusableElement): boolean {
  if (!el.isConnected) {
    return true;
  }

  if (
    el.hasAttribute("disabled") ||
    (el as { disabled?: unknown }).disabled === true
  ) {
    return true;
  }

  try {
    if (typeof el.matches === "function" && el.matches(":disabled")) {
      return true;
    }
  } catch {
    // Ignore environments where :disabled selector throws on SVG elements.
  }

  if (el.closest("[hidden], [inert]") !== null) {
    return true;
  }

  let node: Element | null = el;
  while (node) {
    if ((node as { inert?: unknown }).inert === true) {
      return true;
    }
    if (
      typeof window !== "undefined" &&
      typeof window.getComputedStyle === "function"
    ) {
      const style = window.getComputedStyle(node);
      if (style.display === "none") {
        return true;
      }
      if (
        node === el &&
        (style.visibility === "hidden" || style.visibility === "collapse")
      ) {
        return true;
      }
    }
    node = node.parentElement;
  }

  return false;
}

export function tryRestoreFocus(
  candidate: FocusableElement | null | undefined,
): boolean {
  if (!candidate || isDisabledOrHiddenElement(candidate)) {
    return false;
  }
  try {
    candidate.focus();
  } catch {
    return false;
  }
  if (typeof document !== "undefined") {
    return document.activeElement === candidate;
  }
  return true;
}

function captureActiveElement(
  explicitTrigger?: FocusableElement | null,
): FocusableElement | null {
  if (isFocusableElement(explicitTrigger)) {
    return explicitTrigger;
  }
  if (typeof document === "undefined") {
    return null;
  }
  const active = document.activeElement;
  if (isFocusableElement(active)) {
    return active;
  }
  return null;
}

export function QuickJumpProvider({
  children,
  initialStudies,
  initialReplications,
  onPreload,
}: QuickJumpProviderProps): JSX.Element {
  const [store] = useState<QuickJumpDataStore>(() =>
    createQuickJumpStore({
      studies: initialStudies,
      replications: initialReplications,
    }),
  );
  const [isOpen, setIsOpen] = useState(false);
  const [hasOpenedQuickJump, setHasOpenedQuickJump] = useState(false);

  const isOpenRef = useRef(false);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<FocusableElement | null>(null);
  const prevInitialDataRef = useRef<{
    studies: QuickJumpDataInput["studies"];
    replications: QuickJumpDataInput["replications"];
  }>({ studies: initialStudies, replications: initialReplications });

  useEffect(() => {
    if (
      Object.is(prevInitialDataRef.current.studies, initialStudies) &&
      Object.is(prevInitialDataRef.current.replications, initialReplications)
    ) {
      return;
    }
    prevInitialDataRef.current = {
      studies: initialStudies,
      replications: initialReplications,
    };
    store.setBaseData({
      studies: initialStudies,
      replications: initialReplications,
    });
  }, [store, initialStudies, initialReplications]);

  const preload = useCallback(() => {
    if (onPreload) {
      onPreload();
      return;
    }
    void preloadQuickJump().catch(() => undefined);
  }, [onPreload]);

  const open = useCallback(
    (explicitTrigger?: FocusableElement | null) => {
      if (!isOpenRef.current) {
        previousFocusRef.current = captureActiveElement(explicitTrigger);
      }
      isOpenRef.current = true;
      preload();
      setHasOpenedQuickJump(true);
      setIsOpen(true);
    },
    [preload],
  );

  const close = useCallback((options?: QuickJumpCloseOptions) => {
    if (!isOpenRef.current) {
      return;
    }
    const shouldRestore = options?.restoreFocus !== false;
    const saved = previousFocusRef.current;
    previousFocusRef.current = null;
    isOpenRef.current = false;
    setIsOpen(false);

    if (shouldRestore) {
      if (!tryRestoreFocus(saved)) {
        tryRestoreFocus(triggerRef.current);
      }
    }
  }, []);

  const toggle = useCallback(
    (explicitTrigger?: FocusableElement | null) => {
      if (isOpenRef.current) {
        close({ restoreFocus: true });
      } else {
        open(explicitTrigger);
      }
    },
    [close, open],
  );

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.isComposing) {
        return;
      }

      if (
        !event.repeat &&
        (event.metaKey || event.ctrlKey) &&
        !event.altKey &&
        !event.shiftKey &&
        event.key.toLowerCase() === "k"
      ) {
        event.preventDefault();
        toggle();
        return;
      }

      if (event.key === "Escape" && isOpenRef.current) {
        event.preventDefault();
        close({ restoreFocus: true });
      }
    }

    function handlePopState(): void {
      if (isOpenRef.current) {
        close({ restoreFocus: false });
      }
    }

    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("popstate", handlePopState);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("popstate", handlePopState);
    };
  }, [close, toggle]);

  const value = useMemo<QuickJumpContextValue>(
    () => ({
      isOpen,
      hasOpenedQuickJump,
      open,
      close,
      toggle,
      preload,
      triggerRef,
      store,
    }),
    [isOpen, hasOpenedQuickJump, open, close, toggle, preload, store],
  );

  return (
    <QuickJumpStoreContext.Provider value={store}>
      <QuickJumpContext.Provider value={value}>
        {children}
      </QuickJumpContext.Provider>
    </QuickJumpStoreContext.Provider>
  );
}

export function useQuickJump(): QuickJumpContextValue {
  const ctx = useContext(QuickJumpContext);
  return ctx ?? FALLBACK_QUICK_JUMP_CONTEXT;
}

export function useQuickJumpData(data: QuickJumpDataInput): void {
  const { studies, replications } = data;
  const registrationId = useId();
  const store = useContext(QuickJumpStoreContext);

  useEffect(() => {
    if (!store) {
      return;
    }
    store.setEntry(registrationId, { studies, replications });
  }, [store, registrationId, studies, replications]);

  useEffect(() => {
    if (!store) {
      return;
    }
    return () => {
      store.removeEntry(registrationId);
    };
  }, [store, registrationId]);
}

export type QuickJumpDataRegistrarProps = QuickJumpDataInput;

export function QuickJumpDataRegistrar({
  studies,
  replications,
}: QuickJumpDataRegistrarProps): null {
  useQuickJumpData({ studies, replications });
  return null;
}

function ColophonMonogram(): JSX.Element {
  return (
    <svg
      width={56}
      height={24}
      viewBox="0 0 64 28"
      fill="none"
      aria-hidden="true"
      focusable="false"
      className="shrink-0"
    >
      <rect
        x="0.8"
        y="0.8"
        width="62.4"
        height="26.4"
        rx="1"
        stroke="#55524D"
        strokeWidth="0.9"
      />
      <path
        d="M9 6.5V21.5H15C19.6 21.5 22.8 18.4 22.8 14C22.8 9.6 19.6 6.5 15 6.5H9Z"
        stroke="#16130E"
        strokeWidth="1.6"
        strokeLinejoin="miter"
      />
      <path
        d="M38.8 9.2C37.5 7.4 35.5 6.5 33.2 6.5C29 6.5 26 9.6 26 14C26 18.4 29 21.5 33.2 21.5C35.5 21.5 37.5 20.6 38.8 18.8"
        stroke="#16130E"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <circle cx="46.8" cy="16.2" r="4.8" stroke="#55524D" strokeWidth="1.5" />
      <circle cx="55.2" cy="20.4" r="1.1" fill="#16130E" />
    </svg>
  );
}

interface BroadsheetChromeProps {
  children: ReactNode;
  mainClassName?: string;
}

function BroadsheetChrome({
  children,
  mainClassName,
}: BroadsheetChromeProps): JSX.Element {
  const { isOpen, hasOpenedQuickJump, close } = useQuickJump();

  const mainClasses = [
    "mx-auto w-full max-w-[1240px] flex-1 px-[clamp(20px,5vw,72px)] py-8 lg:py-12",
    mainClassName,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className="flex min-h-dvh flex-col bg-dco-canvas text-dco-ink-contour">
      <a href="#main-content" className="skip-to-content">
        Skip to main content
      </a>

      <Masthead />

      <main id="main-content" tabIndex={-1} className={mainClasses}>
        {children}
      </main>

      <footer className="border-t border-dco-gridline bg-dco-paper pb-[calc(4.5rem+env(safe-area-inset-bottom,0px))] lg:pb-0">
        <div className="mx-auto w-full max-w-[1240px] px-[clamp(20px,5vw,72px)] py-10 lg:py-12">
          <div className="grid gap-8 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] lg:items-start">
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-3">
                <ColophonMonogram />
                <div className="flex flex-wrap items-baseline gap-x-2">
                  <span
                    translate="no"
                    className="text-[1.0625rem] font-semibold text-dco-ink-primary"
                  >
                    Decentralised.co
                  </span>
                  <span className="text-[0.9375rem] text-dco-ink-quiet">
                    Economic Canon Observatory
                  </span>
                </div>
              </div>
              <p className="max-w-[54ch] text-[0.9375rem] leading-[1.55] text-dco-ink-quiet">
                An independent archival audit of the 1,000 most-cited economics
                and finance papers, paired with live empirical replications
                against public FRED, World Bank, IMF, BIS and Our World in Data
                series {"\u2014"} analysed with transparent provenance and zero
                fabricated estimates.
              </p>
            </div>

            <nav aria-label="Footer navigation">
              <p className="dco-kicker mb-3">Observatory sections</p>
              <ul className="grid grid-cols-2 gap-x-6 gap-y-1">
                {CANONICAL_ROUTES.map((route) => (
                  <li key={route.href}>
                    <Link
                      href={route.href}
                      className="inline-flex min-h-[44px] items-center text-[0.9375rem] text-dco-ink-contour underline-offset-4 transition-colors duration-150 hover:text-dco-sage-ink hover:underline lg:min-h-[32px]"
                    >
                      {route.label}
                    </Link>
                  </li>
                ))}
              </ul>
            </nav>
          </div>

          <div className="mt-8 flex flex-col gap-1 border-t border-dco-gridline pt-4 text-[0.875rem] text-dco-ink-subtitle sm:flex-row sm:items-center sm:justify-between">
            <p>
              Sources: Crossref {"\u00B7"} OpenAlex {"\u00B7"} IDEAS/RePEc{" "}
              {"\u00B7"} Retraction Watch {"\u00B7"} FRED {"\u00B7"} World Bank{" "}
              {"\u00B7"} IMF {"\u00B7"} BIS {"\u00B7"} OWID
            </p>
            <p className="dco-num whitespace-nowrap">
              Archival Broadsheet Edition {"\u2014"} 1950{"\u2013"}2026
            </p>
          </div>
        </div>
      </footer>

      <MobileNav />

      {hasOpenedQuickJump || isOpen ? (
        <LazyQuickJump open={isOpen} onClose={close} externalFocusManaged />
      ) : null}
    </div>
  );
}

export interface BroadsheetShellProps {
  children: ReactNode;
  initialStudies?: readonly StudyIndexItem[] | StudySearchIndex;
  initialReplications?: readonly ReplicationSummary[];
  mainClassName?: string;
}

export function BroadsheetShell({
  children,
  initialStudies,
  initialReplications,
  mainClassName,
}: BroadsheetShellProps): JSX.Element {
  return (
    <QuickJumpProvider
      initialStudies={initialStudies}
      initialReplications={initialReplications}
    >
      <BroadsheetChrome mainClassName={mainClassName}>
        {children}
      </BroadsheetChrome>
    </QuickJumpProvider>
  );
}
