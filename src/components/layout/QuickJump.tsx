"use client";

import { useRouter } from "next/navigation";
import {
  useContext,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import type {
  ChangeEvent,
  JSX,
  KeyboardEvent as ReactKeyboardEvent,
  MouseEvent as ReactMouseEvent,
  RefObject,
} from "react";
import {
  AUDIT_STATUSES,
  REPLICATION_VERDICTS,
  buildStudySearchIndex,
  searchQuickJump,
  type CanonicalRoute,
  type QuickJumpItem,
  type QuickJumpKind,
  type StudySearchIndex,
} from "@/lib/search";
import type {
  AuditStatus,
  ReplicationSummary,
  ReplicationVerdict,
  StudyIndexItem,
} from "@/lib/types";
import {
  QuickJumpContext,
  QuickJumpStoreContext,
  isFocusableElement,
  tryRestoreFocus,
  type FocusableElement,
  type QuickJumpCloseOptions,
  type QuickJumpDataSnapshot,
} from "./BroadsheetShell";
import { StatusBadge } from "./StatusBadge";

export {
  QuickJumpContext,
  QuickJumpDataRegistrar,
  QuickJumpProvider,
  QuickJumpStoreContext,
  useQuickJump,
  useQuickJumpData,
  type FocusableElement,
  type QuickJumpCloseOptions,
  type QuickJumpContextValue,
  type QuickJumpDataInput,
  type QuickJumpDataRegistrarProps,
  type QuickJumpDataSnapshot,
  type QuickJumpDataStore,
  type QuickJumpProviderProps,
} from "./BroadsheetShell";

export interface QuickJumpProps {
  /** Controlled open flag. If omitted, reads from QuickJumpProvider context. */
  open?: boolean;
  /** Controlled close handler. If omitted, calls QuickJumpProvider close. */
  onClose?: (options?: QuickJumpCloseOptions) => void;
  /** Optional studies override (falls back to QuickJumpProvider store). */
  studies?: readonly StudyIndexItem[] | StudySearchIndex;
  /** Optional replications override (falls back to QuickJumpProvider store). */
  replications?: readonly ReplicationSummary[];
  /** Optional canonical routes override. */
  routes?: readonly CanonicalRoute[];
  /** Optional callback invoked on item selection alongside router.push. */
  onSelect?: (item: QuickJumpItem) => void;
  /** Maximum results returned by searchQuickJump (default: 16). */
  limit?: number;
  /** Optional trigger fallback ref for standalone Escape focus restoration. */
  triggerRef?: RefObject<FocusableElement | null>;
  /** Internal flag set when QuickJumpProvider manages focus restoration. */
  externalFocusManaged?: boolean;
}

const useIsomorphicLayoutEffect =
  typeof window !== "undefined" ? useLayoutEffect : useEffect;

const EMPTY_STORE_SNAPSHOT: QuickJumpDataSnapshot = Object.freeze({
  studies: undefined,
  replications: undefined,
});

function noopSubscribe(): () => void {
  return () => undefined;
}

function getEmptySnapshot(): QuickJumpDataSnapshot {
  return EMPTY_STORE_SNAPSHOT;
}

const AUDIT_STATUS_SET = new Set<string>(AUDIT_STATUSES);
const REPLICATION_VERDICT_SET = new Set<string>(REPLICATION_VERDICTS);

const KIND_LABELS: Readonly<Record<QuickJumpKind, string>> = Object.freeze({
  route: "Section",
  study: "Study",
  replication: "Replication",
  series: "Series",
});

function isStudySearchIndex(
  value: readonly StudyIndexItem[] | StudySearchIndex,
): value is StudySearchIndex {
  return (
    !Array.isArray(value) &&
    typeof value === "object" &&
    value !== null &&
    "entries" in value &&
    "bySlug" in value
  );
}

function isSafeInternalHref(href: string): boolean {
  if (typeof href !== "string" || href.length === 0) {
    return false;
  }
  if (!href.startsWith("/") || href.startsWith("//")) {
    return false;
  }
  for (let i = 0; i < href.length; i += 1) {
    const code = href.charCodeAt(i);
    if (code <= 0x1f || (code >= 0x7f && code <= 0x9f) || code === 0x5c) {
      return false;
    }
  }
  try {
    const resolved = new URL(href, "https://dco.invalid");
    return (
      resolved.origin === "https://dco.invalid" &&
      resolved.pathname.startsWith("/") &&
      !resolved.pathname.startsWith("//")
    );
  } catch {
    return false;
  }
}

function getFocusableElements(container: HTMLElement): HTMLElement[] {
  const selector = [
    "button:not([disabled])",
    "[href]",
    "input:not([disabled])",
    "select:not([disabled])",
    "textarea:not([disabled])",
    '[tabindex]:not([tabindex="-1"])',
  ].join(", ");

  return Array.from(container.querySelectorAll<HTMLElement>(selector)).filter(
    (el) =>
      !el.hasAttribute("hidden") &&
      el.closest("[hidden], [inert]") === null &&
      el.tabIndex >= 0,
  );
}

function QuickJumpResultBadge({ item }: { item: QuickJumpItem }): JSX.Element {
  if (item.badge && AUDIT_STATUS_SET.has(item.badge)) {
    return <StatusBadge auditStatus={item.badge as AuditStatus} size="sm" />;
  }
  if (item.badge && REPLICATION_VERDICT_SET.has(item.badge)) {
    return <StatusBadge verdict={item.badge as ReplicationVerdict} size="sm" />;
  }

  const label =
    item.kind === "series" && item.badge ? item.badge : KIND_LABELS[item.kind];

  return (
    <span className="inline-flex shrink-0 items-center rounded-[2px] border border-dco-stone bg-dco-stone-soft px-2 py-0.5 text-[0.75rem] leading-[1.3] text-dco-ink-quiet dco-mono-stat">
      {label}
    </span>
  );
}

interface QuickJumpDialogProps {
  studyIndex?: StudySearchIndex;
  replications?: readonly ReplicationSummary[];
  routes?: readonly CanonicalRoute[];
  limit: number;
  onClose?: (options?: QuickJumpCloseOptions) => void;
  onSelect?: (item: QuickJumpItem) => void;
  triggerRef?: RefObject<FocusableElement | null>;
  externalFocusManaged: boolean;
}

function QuickJumpDialog({
  studyIndex,
  replications,
  routes,
  limit,
  onClose,
  onSelect,
  triggerRef,
  externalFocusManaged,
}: QuickJumpDialogProps): JSX.Element {
  const router = useRouter();
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const hintId = `${baseId}-hint`;
  const inputId = `${baseId}-input`;
  const listboxId = `${baseId}-listbox`;

  const [query, setQuery] = useState("");
  const [rawActiveIndex, setRawActiveIndex] = useState(0);

  const dialogRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const optionRefs = useRef<Array<HTMLLIElement | null>>([]);
  const didSelectRef = useRef(false);
  const standalonePrevFocusRef = useRef<FocusableElement | null>(null);
  const backdropClickAllowedRef = useRef(true);

  const results = useMemo(
    () =>
      searchQuickJump(
        query,
        {
          studies: studyIndex,
          replications,
          routes,
        },
        { limit },
      ),
    [query, studyIndex, replications, routes, limit],
  );

  const activeIndex =
    results.length === 0
      ? -1
      : Math.min(Math.max(0, rawActiveIndex), results.length - 1);
  const activeOptionId =
    activeIndex >= 0 ? `${baseId}-opt-${activeIndex}` : undefined;

  useIsomorphicLayoutEffect(() => {
    if (!externalFocusManaged && typeof document !== "undefined") {
      const active = document.activeElement;
      if (
        isFocusableElement(active) &&
        !dialogRef.current?.contains(active)
      ) {
        standalonePrevFocusRef.current = active;
      }
    }

    inputRef.current?.focus({ preventScroll: true });

    return () => {
      if (!externalFocusManaged && !didSelectRef.current) {
        const saved = standalonePrevFocusRef.current;
        standalonePrevFocusRef.current = null;
        if (!tryRestoreFocus(saved)) {
          tryRestoreFocus(triggerRef?.current ?? null);
        }
      }
    };
  }, [externalFocusManaged, triggerRef]);

  useEffect(() => {
    if (typeof document === "undefined") {
      return;
    }
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = previousOverflow;
    };
  }, []);

  useEffect(() => {
    if (typeof document === "undefined") {
      return;
    }

    function handleDocumentKeyDown(event: KeyboardEvent): void {
      if (event.isComposing) {
        return;
      }

      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        onClose?.({ restoreFocus: true });
        return;
      }

      if (event.key === "Tab" && dialogRef.current) {
        const dialog = dialogRef.current;
        const focusables = getFocusableElements(dialog);
        if (focusables.length === 0) {
          event.preventDefault();
          (inputRef.current ?? dialog).focus();
          return;
        }

        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        const current = document.activeElement;
        const currentIndex =
          current instanceof HTMLElement ? focusables.indexOf(current) : -1;

        if (currentIndex === -1) {
          event.preventDefault();
          if (event.shiftKey) {
            last.focus();
          } else {
            first.focus();
          }
          return;
        }

        if (event.shiftKey) {
          if (currentIndex === 0) {
            event.preventDefault();
            last.focus();
          }
        } else if (currentIndex === focusables.length - 1) {
          event.preventDefault();
          first.focus();
        }
      }
    }

    document.addEventListener("keydown", handleDocumentKeyDown);
    return () => {
      document.removeEventListener("keydown", handleDocumentKeyDown);
    };
  }, [onClose]);

  useEffect(() => {
    if (activeIndex < 0) {
      return;
    }
    const activeEl = optionRefs.current[activeIndex];
    if (activeEl && typeof activeEl.scrollIntoView === "function") {
      activeEl.scrollIntoView({ block: "nearest" });
    }
  }, [activeIndex]);

  function requestClose(restoreFocus: boolean): void {
    onClose?.({ restoreFocus });
  }

  function handleSelect(item: QuickJumpItem): void {
    if (!isSafeInternalHref(item.href)) {
      return;
    }
    didSelectRef.current = true;
    onSelect?.(item);
    requestClose(false);
    if (typeof window !== "undefined") {
      window.dispatchEvent(
        new CustomEvent("dco:route-navigate", { detail: { href: item.href } }),
      );
    }
    router.push(item.href);
  }

  function handleInputChange(event: ChangeEvent<HTMLInputElement>): void {
    setQuery(event.target.value);
    setRawActiveIndex(0);
  }

  function handleClear(): void {
    setQuery("");
    setRawActiveIndex(0);
    inputRef.current?.focus({ preventScroll: true });
  }

  function handleInputKeyDown(
    event: ReactKeyboardEvent<HTMLInputElement>,
  ): void {
    if (event.nativeEvent.isComposing) {
      return;
    }

    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (results.length > 0) {
        setRawActiveIndex((prev) => {
          const clamped = Math.min(Math.max(0, prev), results.length - 1);
          return (clamped + 1) % results.length;
        });
      }
      return;
    }

    if (event.key === "ArrowUp") {
      event.preventDefault();
      if (results.length > 0) {
        setRawActiveIndex((prev) => {
          const clamped = Math.min(Math.max(0, prev), results.length - 1);
          return (clamped - 1 + results.length) % results.length;
        });
      }
      return;
    }

    if (event.key === "Home" && !event.shiftKey) {
      if (results.length > 0) {
        event.preventDefault();
        setRawActiveIndex(0);
      }
      return;
    }

    if (event.key === "End" && !event.shiftKey) {
      if (results.length > 0) {
        event.preventDefault();
        setRawActiveIndex(results.length - 1);
      }
      return;
    }

    if (event.key === "Enter") {
      event.preventDefault();
      if (activeIndex >= 0 && results[activeIndex]) {
        handleSelect(results[activeIndex]);
      }
    }
  }

  function handleBackdropMouseDown(
    event: ReactMouseEvent<HTMLDivElement>,
  ): void {
    backdropClickAllowedRef.current = event.target === event.currentTarget;
  }

  function handleBackdropClick(event: ReactMouseEvent<HTMLDivElement>): void {
    const allowed = backdropClickAllowedRef.current;
    backdropClickAllowedRef.current = true;
    if (event.target === event.currentTarget && allowed) {
      requestClose(true);
    }
  }

  const trimmedQuery = query.trim();
  const countText =
    results.length === 0
      ? "0 results"
      : `${results.length} ${results.length === 1 ? "result" : "results"}`;

  return (
    <div
      data-testid="quick-jump-backdrop"
      data-print-hide="true"
      onMouseDown={handleBackdropMouseDown}
      onClick={handleBackdropClick}
      className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-[#16130E]/35 px-4 pt-[min(12vh,6rem)] pb-6"
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={hintId}
        tabIndex={-1}
        className="w-full min-w-0 max-w-[640px] overflow-hidden rounded-[2px] border border-dco-ink-contour bg-dco-canvas text-dco-ink-contour dco-modal-surface"
      >
        <h2 id={titleId} className="sr-only">
          Quick jump search
        </h2>

        <div className="flex min-w-0 items-center gap-2 border-b border-dco-gridline p-3 sm:p-4">
          <label htmlFor={inputId} className="sr-only">
            Search routes, studies, replications and series IDs
          </label>
          <input
            ref={inputRef}
            id={inputId}
            type="text"
            name="quick-jump-query"
            role="combobox"
            aria-autocomplete="list"
            aria-expanded={results.length > 0}
            aria-controls={listboxId}
            aria-activedescendant={activeOptionId}
            autoComplete="off"
            spellCheck={false}
            value={query}
            onChange={handleInputChange}
            onKeyDown={handleInputKeyDown}
            placeholder="Search 1,000 studies, DOIs, replications or FRED:UNRATE…"
            className="min-h-[44px] w-full min-w-0 rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] leading-snug text-dco-ink-primary placeholder:text-dco-ink-subtitle"
          />
          <button
            type="button"
            onClick={() => requestClose(true)}
            aria-label="Close quick jump (Esc)"
            aria-keyshortcuts="Escape"
            className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-[2px] border border-dco-control-border bg-dco-canvas px-2 text-[0.8125rem] text-dco-ink-quiet dco-mono-stat hover:border-dco-ink-contour hover:bg-dco-paper lg:min-h-[36px] lg:min-w-[36px]"
          >
            Esc
          </button>
        </div>

        <ul
          id={listboxId}
          role="listbox"
          aria-label="Quick jump results"
          className="max-h-[min(60vh,28rem)] overflow-y-auto divide-y divide-dco-gridline"
        >
          {results.map((item, index) => {
            const isActive = index === activeIndex;
            return (
              <li
                key={item.id}
                id={`${baseId}-opt-${index}`}
                ref={(el) => {
                  optionRefs.current[index] = el;
                }}
                role="option"
                aria-selected={isActive}
                tabIndex={-1}
                onMouseDown={(event) => event.preventDefault()}
                onMouseEnter={() => setRawActiveIndex(index)}
                onClick={() => handleSelect(item)}
                className={
                  isActive
                    ? "flex cursor-pointer items-start justify-between gap-3 border-l-2 border-dco-sage-ink bg-dco-sage-tint px-4 py-3"
                    : "flex cursor-pointer items-start justify-between gap-3 border-l-2 border-transparent bg-dco-canvas px-4 py-3 hover:bg-dco-paper"
                }
              >
                <div className="min-w-0 flex-1">
                  <p
                    translate={item.kind === "series" ? "no" : undefined}
                    className={
                      item.kind === "series"
                        ? "truncate text-[0.9375rem] font-semibold leading-snug text-dco-ink-primary dco-mono-stat"
                        : "truncate text-[0.9375rem] font-semibold leading-snug text-dco-ink-primary"
                    }
                  >
                    {item.title}
                  </p>
                  <p className="mt-0.5 truncate text-[0.875rem] leading-snug text-dco-ink-quiet">
                    {item.subtitle}
                  </p>
                </div>
                <QuickJumpResultBadge item={item} />
              </li>
            );
          })}
        </ul>

        {results.length === 0 ? (
          <div className="min-w-0 max-h-[min(60vh,28rem)] overflow-x-hidden overflow-y-auto space-y-3 px-4 py-8 text-center">
            <p className="mx-auto w-fit max-w-full line-clamp-3 break-words [overflow-wrap:anywhere] text-left text-[1rem] text-dco-ink-contour">
              {trimmedQuery.length > 0 ? (
                <>
                  No matches found for {"\u201C"}
                  {trimmedQuery}
                  {"\u201D"}.
                </>
              ) : (
                "No results available."
              )}
            </p>
            {trimmedQuery.length > 0 ? (
              <div className="flex items-center justify-center gap-3">
                <button
                  type="button"
                  onClick={handleClear}
                  className="inline-flex min-h-[44px] items-center justify-center rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-1.5 text-[0.9375rem] font-medium text-dco-ink-primary hover:border-dco-ink-contour hover:bg-dco-paper lg:min-h-[36px]"
                >
                  Clear search
                </button>
              </div>
            ) : null}
          </div>
        ) : null}

        <div className="flex min-w-0 flex-wrap items-center justify-between gap-x-3 gap-y-1 border-t border-dco-gridline bg-dco-paper px-4 py-2 text-[0.8125rem] text-dco-ink-quiet">
          <p id={hintId}>
            {"\u2191"} {"\u2193"} Navigate {"\u00B7"} {"\u21B5"} Open {"\u00B7"}{" "}
            Esc Close
          </p>
          <p
            role="status"
            aria-live="polite"
            aria-atomic="true"
            className="dco-num whitespace-nowrap"
          >
            {countText}
          </p>
        </div>
      </div>
    </div>
  );
}

export function QuickJump({
  open,
  onClose,
  studies,
  replications,
  routes,
  onSelect,
  limit = 16,
  triggerRef,
  externalFocusManaged,
}: QuickJumpProps = {}): JSX.Element | null {
  const storeFromContext = useContext(QuickJumpStoreContext);
  const ctx = useContext(QuickJumpContext);
  const store = storeFromContext ?? ctx?.store ?? null;

  const storeSnapshot = useSyncExternalStore(
    store ? store.subscribe : noopSubscribe,
    store ? store.getSnapshot : getEmptySnapshot,
    store ? store.getServerSnapshot : getEmptySnapshot,
  );

  const effectiveStudies = studies ?? storeSnapshot.studies;
  const effectiveReplications = replications ?? storeSnapshot.replications;
  const effectiveOpen = open ?? ctx?.isOpen ?? false;
  const effectiveOnClose = onClose ?? ctx?.close;
  const focusManagedByProvider =
    externalFocusManaged ??
    (open === undefined && onClose === undefined && ctx !== null);

  const studyIndex = useMemo<StudySearchIndex | undefined>(() => {
    if (!effectiveStudies) {
      return undefined;
    }
    return isStudySearchIndex(effectiveStudies)
      ? effectiveStudies
      : buildStudySearchIndex(effectiveStudies);
  }, [effectiveStudies]);

  if (!effectiveOpen) {
    return null;
  }

  return (
    <QuickJumpDialog
      studyIndex={studyIndex}
      replications={effectiveReplications}
      routes={routes}
      limit={limit}
      onClose={effectiveOnClose}
      onSelect={onSelect}
      triggerRef={triggerRef}
      externalFocusManaged={focusManagedByProvider}
    />
  );
}

export default QuickJump;
