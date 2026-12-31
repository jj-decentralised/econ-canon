# DCo Economic Canon — 1,000-Study Audit & Live Empirical Replication Observatory

An open-access empirical observatory built in Decentralised.co’s October 2026 `textured` editorial visual language. It audits the **top 1,000 most-cited economics and finance studies**, tracks verified errata, reference integrity, published critiques, and econometric risk across six pillars, re-estimates **70 flagship empirical findings** on live public series through **2026**, and traces how the post-war economy evolved across four structural regimes (**1950–2026**).

---

## Verified Observatory Metrics

All figures below are compiled deterministically from keyless open repositories (`data/generated/` and `public/data/downloads/`, snapshot generated `2026-12-31T00:11:57Z`):

| Dimension | Verified Live Count | Notes |
|---|---:|---|
| **Audited corpus** | **1,000** papers | Ranked across 12 economics & finance disciplines (OpenAlex, Crossref, IDEAS/RePEc) |
| **Papers carrying ≥ 1 flag** | **583** papers | **865** total evidence-backed flags across 6 pillars & 5 epistemic provenance tiers |
| **Retraction Watch screen** | **75,037** records | Cross-checked against all 1,000 papers and their Crossref reference DOI graphs |
| **Critical / changes-needed studies** | **49** papers | **2** `Retracted / Major Data Error` · **47** `Changes Needed / Contested` |
| **Other composite audit tiers** | **951** papers | **23** `Regime Shifted / Method Flags` · **928** `Verified / Low Risk` |
| **Flagship live replications** | **70** studies | **59** Direct Macro/Financial · **11** Aggregate Macro Structural (with inline caveats) |
| **Live open data providers** | **8** repositories | `FRED` (43), `World Bank` (28), `OWID` (21), `IMF` (13), `JST Macrohistory` (11), `BIS` (10), `Ken French` (4), `Shiller` (3) |
| **Four-regime monograph** | **4** regimes | `1950–2026` · **6** synchronised parallel bands · **18** locked-scale small multiples |
| **Bulk open downloads** | **6** bundles | UTF-8 CSV & JSON (`corpus-1000`, `audit-flags`, `replications-70`) + SHA-256 `manifest.json` |

### 70 Flagship Replication Verdict Breakdown

| Empirical Verdict | Studies | Share |
|---|---:|---:|
| **Confirmed** | 29 | 41.4% |
| **Regime Shifted / Evolved** | 22 | 31.4% |
| **Refuted / Reversed** | 10 | 14.3% |
| **Partially Confirmed / Attenuated** | 8 | 11.4% |
| **Data Revised / Method Contested** | 1 | 1.4% |

---

## Visual Language — Decentralised.co Oct 2026 (`textured`)

- **Gallery stillness:** Pure white `#FFFFFF` primary broadsheet canvas paired with warm archival paper `#FAF8F4` bands and `1px #D8D6D0` hairline separation — strictly zero drop shadows, zero boxed KPI cages, zero nested card borders, zero dark mode, and zero yellow/amber/gold hues.
- **Typography:** **EB Garamond** (normal and italic) for all editorial headings, `60ch` running prose, italic marginalia, and 100% of SVG chart text; **JetBrains Mono** (`tabular-nums lining-nums slashed-zero`) scoped strictly to statistical cells, DOIs, series identifiers, and SHA-256 checksums. British English and true Unicode typography (`’`, `“`, `”`, `–`, `—`, `−`) throughout.
- **Procedural watercolour charts:** Custom deterministic React SVG engine (`src/components/charts/`) clipping soft washes — **Sage** (`#A5C8AE` / `#2B5439`), **Dusty Rose** (`#CF9AA3` / `#8A3A47`), **Muted Peach** (`#EDB18E` / `#8C4E2B`), **Muted Slate** (`#9FB3C2` / `#2F4858`), and **Warm Stone** (`#D4D1C8`) — inside crisp `1.1px #2B2926` dark ink contours with `useId()`-scoped filters and zero third-party charting libraries.

---

## Local Web Application (Next.js 16)

Requires **Node.js `>= 22.0.0`** and **`pnpm`**. All compiled artefacts under `data/generated/` and `public/data/downloads/` are committed to the repository, so the web app builds and runs immediately without re-fetching external APIs.

```bash
pnpm install
pnpm run dev        # Local development server at http://localhost:3000
pnpm run typecheck  # Strict TypeScript verification (tsc --noEmit)
pnpm run lint       # ESLint 9 + Next.js 16 / React 19 Compiler checks
pnpm run test       # Vitest unit, chart, layout, route & forbidden-token suites
pnpm run build      # Production static + Node.js Fluid Compute build
pnpm run start      # Serve production build locally
```

### Primary Routes

- `/` — Broadsheet Overview (zero-click editorial synthesis, headline counters, macro evolution bands, and curated shelves)
- `/studies` & `/studies/[slug]` — Searchable 1,000-study ledger and complete per-paper bibliographic & audit dossiers
- `/audit` — Forensic integrity hub, six-pillar flag distribution, citation blast-radius alluvial flow, and epistemic tier filters
- `/replications` & `/replications/[slug]` — Gallery of all 70 live replications (68 interactive line plates + 2 cross-country scatter plates), side-by-side original-vs-modern statistical ledgers, and one-click CSV/JSON exports
- `/evolution` — Four-regime macroeconomic monograph (`1950–2026`) with numbered era cards, six parallel bands, eighteen locked-scale small multiples, inline `[1]` study dossier citations, and nine-theme scorecard
- `/methodology` — Five-stage pipeline overview, Citation Influence × Empirical Robustness quadrant map, six-pillar audit rubric, five epistemic tiers, deterministic verdict thresholds, keyless data provenance, and SHA-256 bulk download centre (`#downloads`)

---

## Reproducible Python Data Pipelines

All four data pipelines run under **Python `>= 3.12`** managed via **`uv`** and operate in **Keyless Mode A** (zero paid API keys required).

```bash
# Stage 1 — Top 1,000 Economics & Finance Corpus Harvest
cd pipeline/corpus && uv sync && uv run econ-corpus
cd pipeline/corpus && uv run pytest

# Stage 2 — Six-Pillar Audit Engine (live or offline cache replay)
cd pipeline/audit && uv sync && uv run econ-audit
cd pipeline/audit && uv run econ-audit --offline
cd pipeline/audit && uv run pytest

# Stage 3 — 70 Flagship Live Replications & Four-Regime Evolution Synthesis
cd pipeline/replications && uv sync && uv run python -m replications.prefetch
cd pipeline/replications && uv run python -m replications.run_replications
cd pipeline/replications && ECON_CANON_OFFLINE=1 uv run pytest -W error

# Stage 4 — Cross-Link, Pillar 6 & Schema-Verified JSON/CSV Export (100% offline)
cd pipeline/export && uv sync && uv run econ-export
cd pipeline/export && uv run econ-export --verify-only
cd pipeline/export && uv run pytest -W error
```

### End-to-End Verification Gate (`tests/e2e/`)

```bash
# Data integrity verification (offline)
tests/e2e/.venv/bin/python tests/e2e/run_e2e.py --tier all --mode data

# Full production browser + data gate against `pnpm run start`
tests/e2e/.venv/bin/python tests/e2e/run_e2e.py --tier all --mode all --base-url http://127.0.0.1:3000
```

---

## Epistemic Integrity & Keyless Mode A Pledge

1. **No unsubstantiated fraud allegations:** Automated bibliographic warnings, methodological risk markers, and post-publication regime shifts are explicitly separated from formal publisher notices and peer-reviewed coding-error disclosures via five epistemic provenance tiers.
2. **Zero fabrication:** Missing upstream metadata (such as pre-digital abstracts or non-OLS R² figures) remain explicit `null` values rendered as `—`; missing time-series intervals break cleanly rather than interpolating phantom points.
3. **Full open reproducibility:** Every bulk bundle in `public/data/downloads/` carries a verifiable SHA-256 checksum in `public/data/downloads/manifest.json`, and every replication links directly to its live source endpoints.
