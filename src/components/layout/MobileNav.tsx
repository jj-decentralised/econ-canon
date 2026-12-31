"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { JSX } from "react";
import { CANONICAL_ROUTES, type CanonicalRoute } from "@/lib/search";
import { isRouteActive } from "./Masthead";

export interface MobileNavProps {
  className?: string;
}

type PrimaryMobileHref =
  | "/"
  | "/studies"
  | "/audit"
  | "/replications"
  | "/evolution";

interface MobileTabSpec {
  readonly href: PrimaryMobileHref;
  readonly visibleLabel: string;
  readonly ariaLabel: string;
}

const MOBILE_LABEL_BY_HREF: Readonly<Record<PrimaryMobileHref, string>> =
  Object.freeze({
    "/": "Overview",
    "/studies": "Studies",
    "/audit": "Changes",
    "/replications": "Replications",
    "/evolution": "Evolved",
  });

function isPrimaryMobileHref(
  href: CanonicalRoute["href"],
): href is PrimaryMobileHref {
  return Object.hasOwn(MOBILE_LABEL_BY_HREF, href);
}

const MOBILE_TABS: readonly MobileTabSpec[] = CANONICAL_ROUTES.filter(
  (route): route is CanonicalRoute & { href: PrimaryMobileHref } =>
    isPrimaryMobileHref(route.href),
).map((route) => ({
  href: route.href,
  visibleLabel: MOBILE_LABEL_BY_HREF[route.href],
  ariaLabel: route.label,
}));

function MobileTabIcon({ href }: { href: PrimaryMobileHref }): JSX.Element {
  const sharedProps = {
    width: 20,
    height: 20,
    viewBox: "0 0 20 20",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.25,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
    focusable: false as const,
    className: "shrink-0",
  };

  switch (href) {
    case "/":
      return (
        <svg {...sharedProps}>
          <rect x="3" y="3" width="14" height="14" />
          <path d="M3 7H17" />
          <path d="M10 7V17" />
          <path d="M5.5 10.5H8" />
          <path d="M5.5 13.5H8" />
          <path d="M12 10.5H14.5" />
        </svg>
      );
    case "/studies":
      return (
        <svg {...sharedProps}>
          <path d="M4 4.5H16" />
          <path d="M4 8.2H16" />
          <path d="M4 11.9H16" />
          <path d="M4 15.6H11.5" />
        </svg>
      );
    case "/audit":
      return (
        <svg {...sharedProps}>
          <path d="M10 3.2L17.2 16H2.8L10 3.2Z" />
          <path d="M10 8V11.6" />
          <circle cx="10" cy="14" r="0.7" fill="currentColor" stroke="none" />
        </svg>
      );
    case "/replications":
      return (
        <svg {...sharedProps}>
          <path d="M3 16.5H17" />
          <path d="M3 3.5V16.5" />
          <path d="M5 13L8.5 9.5L12 11.5L16.5 5.5" />
          <path d="M10 4.5V16" strokeDasharray="1.5 2" />
        </svg>
      );
    case "/evolution":
      return (
        <svg {...sharedProps}>
          <path d="M3 6.5C5.5 4.5 8 8.5 10.5 6.5C13 4.5 15 7.5 17 5.5" />
          <path d="M3 11.5C5.5 9.5 8 13.5 10.5 11.5C13 9.5 15 12.5 17 10.5" />
          <path d="M3 16H17" />
        </svg>
      );
  }
}

export function MobileNav({ className }: MobileNavProps = {}): JSX.Element {
  const pathname = usePathname();

  const navClasses = [
    "fixed inset-x-0 bottom-0 z-40 border-t border-dco-gridline bg-dco-paper lg:hidden dco-safe-bottom",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <nav
      aria-label="Mobile navigation"
      data-print-hide="true"
      className={navClasses}
    >
      <ul className="grid grid-cols-5">
        {MOBILE_TABS.map((tab) => {
          const active = isRouteActive(pathname, tab.href);
          return (
            <li key={tab.href}>
              <Link
                href={tab.href}
                aria-label={tab.ariaLabel}
                aria-current={active ? "page" : undefined}
                className={
                  active
                    ? "-mt-px flex min-h-12 min-w-12 flex-col items-center justify-center gap-0.5 whitespace-nowrap border-t-2 border-dco-sage-ink px-1 py-1.5 text-center text-[0.75rem] font-semibold leading-tight text-dco-sage-ink transition-colors duration-150"
                    : "-mt-px flex min-h-12 min-w-12 flex-col items-center justify-center gap-0.5 whitespace-nowrap border-t-2 border-transparent px-1 py-1.5 text-center text-[0.75rem] font-normal leading-tight text-dco-ink-contour transition-colors duration-150 hover:text-dco-ink-primary"
                }
              >
                <MobileTabIcon href={tab.href} />
                <span>{tab.visibleLabel}</span>
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
