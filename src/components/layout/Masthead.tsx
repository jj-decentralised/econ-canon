"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useContext } from "react";
import type { JSX, RefObject } from "react";
import { NBSP } from "@/lib/format";
import { CANONICAL_ROUTES } from "@/lib/search";
import { QuickJumpContext } from "./BroadsheetShell";

export function normalizeRoutePath(path: string | null | undefined): string {
  if (typeof path !== "string") {
    return "";
  }
  const trimmed = path.trim();
  if (trimmed.length === 0) {
    return "";
  }

  const queryIdx = trimmed.indexOf("?");
  const hashIdx = trimmed.indexOf("#");
  let cutIdx = trimmed.length;
  if (queryIdx !== -1 && queryIdx < cutIdx) {
    cutIdx = queryIdx;
  }
  if (hashIdx !== -1 && hashIdx < cutIdx) {
    cutIdx = hashIdx;
  }

  const base = trimmed.slice(0, cutIdx).trim().replace(/\/{2,}/g, "/");
  if (base.length === 0) {
    return "";
  }
  if (base === "/") {
    return "/";
  }
  return base.replace(/\/+$/, "") || "/";
}

export function isRouteActive(
  pathname: string | null | undefined,
  href: string,
): boolean {
  const current = normalizeRoutePath(pathname);
  const target = normalizeRoutePath(href);
  if (current.length === 0 || target.length === 0) {
    return false;
  }
  if (target === "/") {
    return current === "/";
  }
  return current === target || current.startsWith(`${target}/`);
}

export interface MastheadProps {
  onOpenQuickJump?: () => void;
  onPreloadQuickJump?: () => void;
  isQuickJumpOpen?: boolean;
  quickJumpTriggerRef?: RefObject<HTMLButtonElement | null>;
  className?: string;
}

function SearchGlyph(): JSX.Element {
  return (
    <svg
      width={16}
      height={16}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.25}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      className="shrink-0 text-dco-ink-contour"
    >
      <circle cx="7" cy="7" r="4.5" />
      <path d="M10.4 10.4L13.6 13.6" />
    </svg>
  );
}

export function Masthead({
  onOpenQuickJump,
  onPreloadQuickJump,
  isQuickJumpOpen,
  quickJumpTriggerRef,
  className,
}: MastheadProps = {}): JSX.Element {
  const pathname = usePathname();
  const ctx = useContext(QuickJumpContext);

  const effectiveOpen = isQuickJumpOpen ?? ctx?.isOpen ?? false;
  const effectiveTriggerRef = quickJumpTriggerRef ?? ctx?.triggerRef;

  function handleOpen(): void {
    if (onOpenQuickJump) {
      onOpenQuickJump();
      return;
    }
    ctx?.open(effectiveTriggerRef?.current ?? undefined);
  }

  function handlePreload(): void {
    if (onPreloadQuickJump) {
      onPreloadQuickJump();
      return;
    }
    ctx?.preload();
  }

  const headerClasses = [
    "sticky top-0 z-40 border-b border-dco-gridline bg-dco-paper",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  const methodologyActive = isRouteActive(pathname, "/methodology");

  return (
    <header className={headerClasses}>
      <div className="mx-auto flex min-h-[4rem] w-full max-w-[1240px] items-center justify-between gap-1.5 px-[clamp(20px,5vw,72px)] sm:gap-3 lg:min-h-[4.5rem]">
        <Link
          href="/"
          className="inline-flex min-h-[44px] shrink-0 flex-col justify-center lg:min-h-[36px]"
        >
          <span
            translate="no"
            className="text-[0.6875rem] font-medium uppercase leading-none tracking-[0.14em] text-dco-ink-quiet"
          >
            Decentralised.co
          </span>
          <span className="mt-0.5 whitespace-nowrap text-[1.0625rem] font-semibold leading-tight tracking-[-0.015em] text-dco-ink-primary sm:text-[1.125rem] xl:text-[1.25rem]">
            Economic Canon
          </span>
        </Link>

        <nav
          aria-label="Primary"
          className="hidden items-center gap-3.5 lg:flex xl:gap-6"
        >
          {CANONICAL_ROUTES.map((route) => {
            const active = isRouteActive(pathname, route.href);
            return (
              <Link
                key={route.href}
                href={route.href}
                aria-current={active ? "page" : undefined}
                className={
                  active
                    ? "inline-flex min-h-[36px] items-center whitespace-nowrap border-b-2 border-dco-sage-ink py-1 text-[0.9375rem] font-semibold text-dco-sage-ink transition-colors duration-150 xl:text-[1rem]"
                    : "inline-flex min-h-[36px] items-center whitespace-nowrap border-b-2 border-transparent py-1 text-[0.9375rem] font-normal text-dco-ink-contour transition-colors duration-150 hover:border-dco-control-border hover:text-dco-ink-primary xl:text-[1rem]"
                }
              >
                {route.label}
              </Link>
            );
          })}
        </nav>

        <div className="flex shrink-0 items-center gap-1 sm:gap-2">
          <Link
            href="/methodology"
            aria-current={methodologyActive ? "page" : undefined}
            className={
              methodologyActive
                ? "inline-flex min-h-[44px] min-w-[44px] items-center whitespace-nowrap border-b-2 border-dco-sage-ink px-1 text-[0.875rem] font-semibold text-dco-sage-ink transition-colors duration-150 sm:px-1.5 sm:text-[0.9375rem] lg:hidden"
                : "inline-flex min-h-[44px] min-w-[44px] items-center whitespace-nowrap border-b-2 border-transparent px-1 text-[0.875rem] font-normal text-dco-ink-contour transition-colors duration-150 hover:text-dco-ink-primary sm:px-1.5 sm:text-[0.9375rem] lg:hidden"
            }
          >
            Methodology
          </Link>

          <button
            type="button"
            ref={effectiveTriggerRef}
            data-print-hide="true"
            onClick={handleOpen}
            onMouseEnter={handlePreload}
            onFocus={handlePreload}
            aria-haspopup="dialog"
            aria-expanded={effectiveOpen}
            aria-keyshortcuts="Meta+K Control+K"
            aria-label="Search studies, replications and series"
            className="inline-flex min-h-[44px] min-w-[44px] items-center gap-1.5 rounded-[2px] border border-dco-control-border bg-dco-canvas px-2 text-[0.875rem] font-medium text-dco-ink-primary transition-colors duration-150 hover:border-dco-ink-contour hover:bg-dco-paper sm:gap-2 sm:px-2.5 sm:text-[0.9375rem] lg:min-h-[36px]"
          >
            <SearchGlyph />
            <span>Search</span>
            <kbd
              aria-hidden="true"
              className="hidden items-center rounded-[2px] border border-dco-gridline bg-dco-paper px-1.5 py-0.5 text-[0.75rem] leading-none text-dco-ink-quiet dco-mono-stat sm:inline-flex"
            >
              {`\u2318${NBSP}K`}
            </kbd>
          </button>
        </div>
      </div>
    </header>
  );
}
