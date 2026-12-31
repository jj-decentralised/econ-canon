import { DCO_PALETTE, r1 } from "./watercolour";

export interface DcoMonogramProps {
  readonly className?: string;
  readonly height?: number;
  readonly decorative?: boolean;
}

/**
 * Quiet inline vector Decentralised.co ("DCo") colophon monogram (~6.4% plate
 * height) rendered purely with deterministic vector paths so zero external
 * raster requests or font-swap shifts occur.
 */
export function DcoMonogram({
  className,
  height = 24,
  decorative = true,
}: DcoMonogramProps) {
  const safeHeight =
    typeof height === "number" && Number.isFinite(height)
      ? Math.max(12, Math.min(120, height))
      : 24;
  const computedHeight = r1(safeHeight);
  const computedWidth = r1(safeHeight * (60 / 28));
  const mergedClassName = className
    ? `block shrink-0 select-none ${className}`
    : "block shrink-0 select-none";

  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 60 28"
      width={computedWidth}
      height={computedHeight}
      className={mergedClassName}
      data-dco-monogram="true"
      aria-hidden={decorative ? "true" : undefined}
      focusable={decorative ? "false" : undefined}
      role={decorative ? undefined : "img"}
      aria-label={decorative ? undefined : "Decentralised.co"}
    >
      {decorative ? null : <title>Decentralised.co</title>}
      {/* Classical geometric D */}
      <path
        d="M 4.5 4.2 L 11.8 4.2 C 18.0 4.2 21.4 8.2 21.4 14.0 C 21.4 19.8 18.0 23.8 11.8 23.8 L 4.5 23.8 Z"
        fill="none"
        stroke={DCO_PALETTE.inkPrimary}
        strokeWidth={1.7}
        strokeLinejoin="miter"
      />
      {/* Quiet classical serif ticks */}
      <path
        d="M 2.0 4.2 L 5.8 4.2 M 2.0 23.8 L 5.8 23.8"
        fill="none"
        stroke={DCO_PALETTE.inkQuiet}
        strokeWidth={1}
        strokeLinecap="square"
      />
      {/* Classical open C */}
      <path
        d="M 40.2 8.2 C 38.4 5.4 35.8 4.2 32.8 4.2 C 27.9 4.2 24.8 8.3 24.8 14.0 C 24.8 19.7 27.9 23.8 32.8 23.8 C 35.8 23.8 38.4 22.6 40.2 19.8"
        fill="none"
        stroke={DCO_PALETTE.inkPrimary}
        strokeWidth={1.7}
        strokeLinecap="round"
      />
      {/* Quiet lowercase archival o */}
      <ellipse
        cx={50.6}
        cy={17.3}
        rx={6.2}
        ry={6.5}
        fill="none"
        stroke={DCO_PALETTE.inkQuiet}
        strokeWidth={1.5}
      />
    </svg>
  );
}
