# `econ-canon` Opaque-Box 4-Tier E2E Test Suite

Independent, requirement-driven, zero-silent-skip end-to-end test suite verifying all 23 features (`F01`–`F23`) of the **Decentralised.co Economic Canon Audit & Live Replication Observatory** against `PROJECT.md` Interface Contracts and DCO Oct 2026 visual language rules.

## Isolated Python 3.12 Environment

- Uses an isolated `uv` environment at `econ-canon/tests/e2e/.venv` pinning `playwright==1.65.2` to match the pre-cached `/opt/ms-playwright/chromium-1255` browser binary (zero browser downloads).
- Bootstrap / sync:
  ```bash
  uv sync --project /home/antigravity/econ-canon/tests/e2e --python /opt/pyenv/versions/3.12.16/bin/python3
  ```

## Suite Layout

- `run_e2e.py` — Unified CLI runner with preflight validation, zero-silent-skip gate, and `--json-report`.
- `conftest.py` — Session-scoped headless Chromium (`--no-sandbox --disable-dev-shm-usage --disable-gpu`), monitored desktop (`1440×900`) & mobile (`375×812`) pages, `DataContext`, and `SiteCatalog`.
- `helpers.py` — Strict RFC-8259 JSON/CSV loaders (`parse_constant=reject`), canonical `PROJECT.md` contracts/enums/regexes, SHA-256 manifest verifier, HSL forbidden-yellow detector, static `src/` scanner, WAI-ARIA locators, and SVG evaluators.
- `test_tier1_data.py` — Tier 1 Feature Coverage: Corpus (1,000 papers / 10 shards), All-1,000 Audit, 70 Live Replications & 4-Regime Evolution, Bulk Downloads.
- `test_tier1_web.py` — Tier 1 Feature Coverage: 8 Website Routes, DCO Oct 2026 Visual Language / SVG `<DcoPlate>` / Static `src/` Scan, HTTP Bulk Downloads.
- `test_tier2_boundaries.py` — Tier 2 Boundary, Corner & Negative Cases across Corpus, Audit, Replications/Evolution, Downloads, and Web/UI/Mobile/A11y/SVG/404/XSS.
- `test_tier3_interactions.py` — Tier 3 Pairwise Cross-Artifact Reconciliation & all 5 Browser Cross-Feature Interactions.
- `test_tier4_scenarios.py` — Tier 4 Real-World Landmark Data Cross-Checks & all 8 End-User / Live Vercel Production Scenarios (`S1`–`S8`).
- `selftest/` — Excluded from normal pytest collection; runs Positive Full-Suite (`--mode all` + `--mode live`) and 25 Negative Mutation checks strictly inside `tempfile.TemporaryDirectory()`.

## Runner Usage

```bash
PY=/home/antigravity/econ-canon/tests/e2e/.venv/bin/python
RUNNER=/home/antigravity/econ-canon/tests/e2e/run_e2e.py

# 1. Isolated self-test (Positive all + live + 25 Negative Mutations)
"$PY" "$RUNNER" --selftest

# 2. Data-layer gate only (no web server required)
"$PY" "$RUNNER" --tier all --mode data --json-report /tmp/e2e-data.json

# 3. Full local production gate (`next start`)
"$PY" "$RUNNER" --tier all --mode all --base-url http://127.0.0.1:3000 --json-report /tmp/e2e-local.json

# 4. Full live Vercel production gate (local checkout + live HTTPS & x-vercel-cache)
"$PY" "$RUNNER" --tier all --mode all --base-url https://<live-url> --require-live-vercel --json-report /tmp/e2e-vercel.json

# 5. Remote-only live Vercel gate (no local data/ or src/ required)
"$PY" "$RUNNER" --tier all --mode live --base-url https://<live-url> --require-live-vercel --json-report /tmp/e2e-live.json
```

## Exit Code Contract

| Exit Code | Meaning |
|---:|---|
| `0` | All selected tests ran (`total > 0`), `passed == total`, `failed == 0`, `errors == 0`, `skipped == 0`. |
| `1` | One or more test failures, runtime errors, OR unexpected `skipped > 0` (zero silent skips permitted). |
| `2` | Preflight / CLI contract error (missing/unreachable `--base-url`, missing directory, `--require-live-vercel` on localhost/HTTP, or 0 tests collected). |
| `3` | `--selftest` mutation escape (a deliberate corruption was not caught). |
