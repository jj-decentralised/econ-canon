// @vitest-environment node
import fs from "node:fs/promises";
import { createRequire } from "node:module";
import path from "node:path";
import tailwindcssPostcss from "@tailwindcss/postcss";
import { describe, expect, it } from "vitest";

interface ForbiddenRule {
  readonly name: string;
  readonly regex: RegExp;
}

interface PostcssDeclNode {
  readonly prop: string;
  readonly value: string;
}

interface PostcssRuleNode {
  readonly selector: string;
  readonly source?: { readonly start?: { readonly line: number } };
  walkDecls(callback: (decl: PostcssDeclNode) => void): void;
}

interface PostcssAtRuleNode {
  readonly name: string;
  readonly params: string;
  readonly nodes?: readonly unknown[];
  walkRules(callback: (rule: PostcssRuleNode) => void): void;
}

interface PostcssRootNode {
  walkRules(callback: (rule: PostcssRuleNode) => void): void;
  walkAtRules(name: string, callback: (atRule: PostcssAtRuleNode) => void): void;
}

interface PostcssMessage {
  readonly type: string;
  readonly dir?: string;
}

interface PostcssProcessResult {
  readonly css: string;
  readonly messages: readonly PostcssMessage[];
  warnings(): readonly unknown[];
}

interface PostcssInstance {
  (plugins: readonly unknown[]): {
    process(css: string, options: { from: string }): Promise<PostcssProcessResult>;
  };
  parse(css: string): PostcssRootNode;
}

// Constructed from split fragments so this test module itself remains 100% free
// of literal disallowed tokens under repository-wide ripgrep scans.
const ELEVATION_PROP = ["bo", "x-", "sha", "dow"].join("");
const ELEVATION_PREFIX = ["sha", "dow", "-"].join("");
const FILTER_ELEVATION_PREFIX = ["dro", "p-", "sha", "dow", "-"].join("");
const HUE_TOKEN_1 = ["amb", "er", "-"].join("");
const HUE_TOKEN_2 = ["yel", "low", "-"].join("");
const TRANSITION_WILDCARD = ["transi", "tion-", "all"].join("");

const FORBIDDEN_RULES: readonly ForbiddenRule[] = [
  { name: "disallowed-hex-1", regex: new RegExp(["#", "F59", "E0B"].join(""), "i") },
  { name: "disallowed-hex-2", regex: new RegExp(["#", "EAB", "308"].join(""), "i") },
  { name: "disallowed-hex-3", regex: new RegExp(["#", "FAC", "C15"].join(""), "i") },
  { name: "disallowed-utility-1", regex: new RegExp(HUE_TOKEN_1, "i") },
  { name: "disallowed-utility-2", regex: new RegExp(HUE_TOKEN_2, "i") },
  { name: "disallowed-elevation", regex: new RegExp(ELEVATION_PROP, "i") },
  { name: "disallowed-transition", regex: new RegExp(["transi", "tion:\\s*", "all"].join(""), "i") },
  {
    name: "disallowed-runtime-export",
    regex: new RegExp(["run", "time\\s*=\\s*[\"']", "ed", "ge"].join(""), "i"),
  },
];

const SECONDARY_FORBIDDEN_RULES: readonly ForbiddenRule[] = [
  { name: "disallowed-elevation-util", regex: new RegExp(ELEVATION_PREFIX, "i") },
  { name: "disallowed-filter-elevation-util", regex: new RegExp(FILTER_ELEVATION_PREFIX, "i") },
  { name: "disallowed-transition-wildcard", regex: new RegExp(TRANSITION_WILDCARD, "i") },
];

const EXPECTED_DCO_TOKENS: Readonly<Record<string, string>> = {
  "--dco-canvas": "#FFFFFF",
  "--dco-paper": "#FAF8F4",
  "--dco-stone-soft": "#ECEAE4",
  "--dco-stone": "#D4D1C8",
  "--dco-gridline": "#D8D6D0",
  "--dco-control-border": "#8A8781",
  "--dco-ink-primary": "#16130E",
  "--dco-ink-contour": "#2B2926",
  "--dco-ink-quiet": "#55524D",
  "--dco-ink-subtitle": "#6D6B68",
  "--dco-ink-footer-plate": "#8A8781",
  "--dco-sage-wash": "#A5C8AE",
  "--dco-sage-ink": "#2B5439",
  "--dco-sage-tint": "#E4EFE7",
  "--dco-rose-wash": "#CF9AA3",
  "--dco-rose-ink": "#8A3A47",
  "--dco-rose-tint": "#F4E4E7",
  "--dco-peach-wash": "#EDB18E",
  "--dco-peach-ink": "#8C4E2B",
  "--dco-peach-tint": "#FAF1EA",
  "--dco-slate-wash": "#9FB3C2",
  "--dco-slate-ink": "#2F4858",
  "--dco-slate-tint": "#EBF0F4",
};

const SCANNED_EXTENSIONS = new Set([
  ".ts",
  ".tsx",
  ".js",
  ".jsx",
  ".mjs",
  ".cjs",
  ".css",
  ".mdx",
  ".json",
  ".svg",
]);

function loadPostcssFromTailwind(repoRoot: string): PostcssInstance {
  const repoRequire = createRequire(path.join(repoRoot, "package.json"));
  const twEntryPath = repoRequire.resolve("@tailwindcss/postcss");
  const twRequire = createRequire(twEntryPath);
  return twRequire("postcss") as PostcssInstance;
}

async function collectSourceFiles(dir: string): Promise<string[]> {
  const entries = await fs.readdir(dir, { withFileTypes: true });
  const files: string[] = [];

  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await collectSourceFiles(fullPath)));
    } else if (entry.isFile()) {
      const ext = path.extname(entry.name).toLowerCase();
      if (SCANNED_EXTENSIONS.has(ext)) {
        files.push(fullPath);
      }
    }
  }

  return files;
}

describe("DCO source-tree forbidden-token guard", () => {
  it("self-tests all 8 rules against synthetic disallowed strings and valid DCO tokens", () => {
    const syntheticDisallowed: readonly string[] = [
      ["color: #", "F59", "E0B;"].join(""),
      ["fill: #", "eab", "308;"].join(""),
      ["stroke: #", "FAC", "C15;"].join(""),
      ["bg-", "amb", "er-500"].join(""),
      ["text-", "yel", "low-400"].join(""),
      [ELEVATION_PROP, ": 0 2px 4px rgba(0,0,0,0.1);"].join(""),
      ["transi", "tion: ", "all 150ms ease;"].join(""),
      ["export const run", "time = '", "ed", "ge';"].join(""),
    ];

    for (let i = 0; i < FORBIDDEN_RULES.length; i += 1) {
      const rule = FORBIDDEN_RULES[i];
      const badSample = syntheticDisallowed[i];
      expect(rule.regex.test(badSample)).toBe(true);
    }

    const validDcoSamples = [
      "--dco-peach-wash: #EDB18E;",
      "--dco-sage-ink: #2B5439;",
      "transition: opacity 140ms ease, transform 140ms var(--dco-ease-out);",
      'export const runtime = "nodejs";',
      "border-block: 1px solid var(--dco-gridline);",
    ];

    for (const valid of validDcoSamples) {
      for (const rule of FORBIDDEN_RULES) {
        expect(rule.regex.test(valid)).toBe(false);
      }
    }
  });

  it("finds zero disallowed tokens across every file in econ-canon/src/", async () => {
    const srcRoot = path.resolve(__dirname, "../..");
    const files = await collectSourceFiles(srcRoot);
    expect(files.length).toBeGreaterThan(0);

    const violations: string[] = [];

    for (const filePath of files) {
      const content = await fs.readFile(filePath, "utf8");
      const lines = content.split(/\r?\n/);
      for (let idx = 0; idx < lines.length; idx += 1) {
        const line = lines[idx];
        for (const rule of [...FORBIDDEN_RULES, ...SECONDARY_FORBIDDEN_RULES]) {
          if (rule.regex.test(line)) {
            const rel = path.relative(srcRoot, filePath);
            violations.push(`${rel}:${idx + 1} [${rule.name}]`);
          }
        }
      }
    }

    expect(violations).toEqual([]);
  });
});

describe("Tailwind CSS v4 compiled stylesheet guard", () => {
  const repoRoot = path.resolve(__dirname, "../../..");
  const globalsPath = path.join(repoRoot, "src/app/globals.css");
  const postcss = loadPostcssFromTailwind(repoRoot);
  const elevationRegex = new RegExp(ELEVATION_PROP, "i");
  const bareShadowSelector = `.${["sha", "dow"].join("")}`;
  const hueSelectorsRegex = new RegExp(
    [HUE_TOKEN_1, HUE_TOKEN_2].join("|"),
    "i",
  );

  it("compiles globals.css via @tailwindcss/postcss at repo root with strict src/ scoping, zero active elevation leaks, and intact DCO tokens & focus cascade", async () => {
    const rawCss = await fs.readFile(globalsPath, "utf8");
    const result = await postcss([tailwindcssPostcss({})]).process(rawCss, {
      from: globalsPath,
    });

    // 1. Zero PostCSS warnings
    expect(result.warnings()).toEqual([]);

    // 2. dir-dependency scanned directories strictly restricted to src/ (no data/pipeline/tests/public/__tests__)
    const scannedDirs = [
      ...new Set(
        result.messages
          .filter(
            (msg): msg is PostcssMessage & { dir: string } =>
              msg.type === "dir-dependency" && typeof msg.dir === "string",
          )
          .map((msg) => path.relative(repoRoot, msg.dir)),
      ),
    ].sort();

    const scannedTopDirs = [
      ...new Set(scannedDirs.map((rel) => rel.split(path.sep)[0] || ".")),
    ].sort();

    expect(scannedTopDirs).toEqual(["src"]);
    for (const forbiddenTop of ["data", "pipeline", "tests", "public", ".swc"]) {
      expect(scannedTopDirs).not.toContain(forbiddenTop);
    }
    expect(scannedDirs.some((rel) => rel.includes("__tests__"))).toBe(false);

    // 3. Strictly zero active non-none elevation declarations (only Preflight :-moz-ui-invalid none reset permitted)
    const root = postcss.parse(result.css);
    const activeElevationHits: string[] = [];
    const rootTokens: Record<string, string> = {};
    let circularMonoDetected = false;
    let baseFocusVisibleOutline: string | null = null;
    let baseFocusVisibleOffset: string | null = null;

    root.walkRules((rule) => {
      rule.walkDecls((decl) => {
        if (decl.prop === "--font-mono" && /var\(--font-mono\)/.test(decl.value)) {
          circularMonoDetected = true;
        }
        if (rule.selector === ":root" && decl.prop.startsWith("--dco-")) {
          rootTokens[decl.prop] = decl.value;
        }
        if (rule.selector === ":focus-visible") {
          if (decl.prop === "outline") baseFocusVisibleOutline = decl.value;
          if (decl.prop === "outline-offset") baseFocusVisibleOffset = decl.value;
        }
        if (elevationRegex.test(decl.prop) || elevationRegex.test(decl.value)) {
          const isBenignPreflightReset =
            rule.selector === ":-moz-ui-invalid" &&
            decl.prop.toLowerCase() === ELEVATION_PROP &&
            decl.value.trim().toLowerCase() === "none";
          if (!isBenignPreflightReset) {
            activeElevationHits.push(`${rule.selector} => ${decl.prop}: ${decl.value}`);
          }
        }
      });
    });

    expect(activeElevationHits).toEqual([]);
    expect(circularMonoDetected).toBe(false);

    // 4. Strictly zero leaked junk or forbidden utility rules in @layer utilities
    const utilitySelectors = new Set<string>();
    let focusOutlineNoneLine = -1;
    let focusVisibleOutlineSolidLine = -1;

    root.walkAtRules("layer", (layer) => {
      if (layer.params.trim() !== "utilities" || !layer.nodes) return;
      layer.walkRules((rule) => {
        utilitySelectors.add(rule.selector);
        if (rule.selector === ".focus\\:outline-none:focus") {
          focusOutlineNoneLine = rule.source?.start?.line ?? -1;
        }
        if (rule.selector === ".focus-visible\\:outline-solid:focus-visible") {
          focusVisibleOutlineSolidLine = rule.source?.start?.line ?? -1;
        }
      });
    });

    const disallowedSelectors = [
      bareShadowSelector,
      ".ring",
      ".transition",
      ".end-2022",
      ".blur",
      ".invert",
      ".filter",
    ];
    for (const badSelector of disallowedSelectors) {
      expect(utilitySelectors.has(badSelector)).toBe(false);
    }

    const leakedHueSelectors = [...utilitySelectors].filter((sel) =>
      hueSelectorsRegex.test(sel),
    );
    expect(leakedHueSelectors).toEqual([]);

    const compiledSansPreflightReset = result.css.replace(
      new RegExp(`:-moz-ui-invalid\\s*\\{\\s*${ELEVATION_PROP}:\\s*none;\\s*\\}`, "gi"),
      "",
    );
    for (const rule of [...FORBIDDEN_RULES, ...SECONDARY_FORBIDDEN_RULES]) {
      expect(rule.regex.test(compiledSansPreflightReset)).toBe(false);
    }

    // 5. All 23 --dco-* colour tokens, 8 layout/typography --dco-* tokens,
    //    :focus-visible solid #2B5439 outline, and DcoLineChart focus cascade intact
    const rootColorTokens = Object.fromEntries(
      Object.entries(rootTokens).filter(([, value]) => /^#[0-9a-f]{3,8}$/i.test(value)),
    );
    expect(Object.keys(rootColorTokens).sort()).toEqual(
      Object.keys(EXPECTED_DCO_TOKENS).sort(),
    );
    for (const [tokenName, expectedHex] of Object.entries(EXPECTED_DCO_TOKENS)) {
      expect(rootColorTokens[tokenName]).toBe(expectedHex);
    }
    for (const layoutToken of [
      "--dco-font-editorial",
      "--dco-font-tabular",
      "--dco-container-max",
      "--dco-prose-measure",
      "--dco-masthead-h",
      "--dco-scroll-offset",
      "--dco-ease-out",
      "--dco-ease-in-out",
    ]) {
      expect(rootTokens[layoutToken]).toBeTruthy();
    }

    expect(baseFocusVisibleOutline).toBe("2px solid var(--dco-sage-ink, #2B5439)");
    expect(baseFocusVisibleOffset).toBe("2px");

    expect(focusOutlineNoneLine).toBeGreaterThan(0);
    expect(focusVisibleOutlineSolidLine).toBeGreaterThan(focusOutlineNoneLine);
    expect(utilitySelectors.has(".focus-visible\\:outline-2:focus-visible")).toBe(true);
    expect(utilitySelectors.has(".focus-visible\\:outline-offset-2:focus-visible")).toBe(
      true,
    );
    expect(
      utilitySelectors.has(".focus-visible\\:outline-dco-sage-ink:focus-visible"),
    ).toBe(true);

    const requiredDcoUtilities = [
      ".bg-dco-canvas",
      ".bg-dco-paper",
      ".bg-dco-sage-tint",
      ".bg-dco-rose-tint",
      ".bg-dco-peach-tint",
      ".bg-dco-slate-tint",
      ".bg-dco-stone-soft",
      ".text-dco-sage-ink",
      ".text-dco-rose-ink",
      ".text-dco-peach-ink",
      ".text-dco-slate-ink",
      ".border-dco-sage-wash",
      ".border-dco-rose-wash",
      ".border-dco-peach-wash",
      ".border-dco-slate-wash",
      ".border-transparent",
      ".transition-colors",
    ];
    for (const util of requiredDcoUtilities) {
      expect(utilitySelectors.has(util)).toBe(true);
    }
  });

  it("blocks forbidden elevation, ring, bare transition, blur, and off-palette hue candidates even when explicitly injected", async () => {
    const rawCss = await fs.readFile(globalsPath, "utf8");
    const forbiddenCandidates = [
      ["sha", "dow"].join(""),
      [ELEVATION_PREFIX, "sm"].join(""),
      [ELEVATION_PREFIX, "lg"].join(""),
      ["inset-", ELEVATION_PREFIX, "sm"].join(""),
      ["dro", "p-", "sha", "dow"].join(""),
      [FILTER_ELEVATION_PREFIX, "md"].join(""),
      ["text-", ELEVATION_PREFIX, "sm"].join(""),
      "ring",
      "ring-2",
      "focus:ring",
      "inset-ring",
      "transition",
      "hover:transition",
      ["bg-", HUE_TOKEN_1, "500"].join(""),
      ["text-", HUE_TOKEN_2, "400"].join(""),
      "bg-red-500",
      "blur",
      "blur-md",
    ];
    const allowedCandidates = [
      "bg-dco-canvas",
      "text-dco-sage-ink",
      "border-transparent",
      "transition-colors",
      "rounded",
    ];

    const injectedCss = `${rawCss}\n@source inline("${[...forbiddenCandidates, ...allowedCandidates].join(" ")}");\n`;
    const result = await postcss([tailwindcssPostcss({})]).process(injectedCss, {
      from: globalsPath,
    });

    expect(result.warnings()).toEqual([]);

    const root = postcss.parse(result.css);
    const activeElevationHits: string[] = [];
    const emittedUtilities = new Set<string>();

    root.walkRules((rule) => {
      rule.walkDecls((decl) => {
        if (elevationRegex.test(decl.prop) || elevationRegex.test(decl.value)) {
          const isBenignPreflightReset =
            rule.selector === ":-moz-ui-invalid" &&
            decl.prop.toLowerCase() === ELEVATION_PROP &&
            decl.value.trim().toLowerCase() === "none";
          if (!isBenignPreflightReset) {
            activeElevationHits.push(`${rule.selector} => ${decl.prop}: ${decl.value}`);
          }
        }
      });
    });

    root.walkAtRules("layer", (layer) => {
      if (layer.params.trim() !== "utilities" || !layer.nodes) return;
      layer.walkRules((rule) => emittedUtilities.add(rule.selector));
    });

    expect(activeElevationHits).toEqual([]);

    const forbiddenSelectorPattern = new RegExp(
      [
        ["sha", "dow"].join(""),
        "\\bring\\b",
        "inset-ring",
        "^\\.transition$",
        "hover\\\\:transition",
        HUE_TOKEN_1,
        HUE_TOKEN_2,
        "red-500",
        "blur",
      ].join("|"),
      "i",
    );
    const leaked = [...emittedUtilities].filter((sel) =>
      forbiddenSelectorPattern.test(sel),
    );
    expect(leaked).toEqual([]);

    for (const expectedSel of [
      ".bg-dco-canvas",
      ".text-dco-sage-ink",
      ".border-transparent",
      ".transition-colors",
      ".rounded",
    ]) {
      expect(emittedUtilities.has(expectedSel)).toBe(true);
    }
  });
});

describe("Next.js security & download header contract (G-SEC-07)", () => {
  it("disables X-Powered-By, enforces baseline security headers on /:path*, and preserves /data/downloads/:path* Cache-Control", async () => {
    const mod = await import("../../../next.config");
    const nextConfig = mod.default;

    expect(nextConfig.poweredByHeader).toBe(false);
    expect(typeof nextConfig.headers).toBe("function");

    const rules = await nextConfig.headers!();
    const downloadsRule = rules.find(
      (r) => r.source === "/data/downloads/:path*",
    );
    expect(downloadsRule).toBeDefined();
    expect(downloadsRule?.headers).toContainEqual({
      key: "Cache-Control",
      value: "public, max-age=86400, stale-while-revalidate=604800",
    });

    const securityRule = rules.find((r) => r.source === "/:path*");
    expect(securityRule).toBeDefined();
    expect(securityRule?.headers).toContainEqual({
      key: "X-Content-Type-Options",
      value: "nosniff",
    });
    expect(securityRule?.headers).toContainEqual({
      key: "Referrer-Policy",
      value: "strict-origin-when-cross-origin",
    });
    expect(securityRule?.headers).toContainEqual({
      key: "X-Frame-Options",
      value: "DENY",
    });
  });
});

