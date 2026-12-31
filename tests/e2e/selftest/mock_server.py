"""Self-contained threaded DCO broadsheet HTTP server for isolated E2E positive & negative self-tests."""

from __future__ import annotations

import html
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from selftest.fixture_generator import SyntheticWorkspace

SERIF_TTF_PATH = Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf")
MONO_TTF_PATH = Path("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf")


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _dco_plate_svg(
    plate_id: str,
    title: str,
    subtitle: str,
    provenance: str,
    *,
    duplicate_id: bool = False,
    inject_nan: bool = False,
    nested_g_nonwhite: bool = False,
    missing_monogram_with_dco_div: bool = False,
    use_div_footer: bool = False,
) -> str:
    flt_id = "wc-dup-shared" if duplicate_id else f"wc-{plate_id}"
    clip_id = f"clip-{plate_id}"
    path_d = (
        "M 90 NaN L 280 180 L 470 140 L 660 110 L 820 95"
        if inject_nan
        else "M 90 210 L 280 175 L 470 140 L 660 112 L 820 96"
    )
    bg_rect_svg = (
        '<g class="chart-canvas-bg"><rect x="0" y="0" width="900" height="320" fill="#ECEAE4"/></g>'
        if nested_g_nonwhite
        else '<rect x="0" y="0" width="900" height="320" fill="#FFFFFF"/>'
    )
    svg_title = f"Decentralised.co {title}" if missing_monogram_with_dco_div else title
    svg_block = f"""  <svg role="img" aria-label="{_esc(title)}" viewBox="0 0 900 320" width="900" height="320" style="width:100%;max-width:900px;height:auto;display:block;background:#FFFFFF;">
    <title>{_esc(svg_title)}</title>
    <desc>{_esc(subtitle)}</desc>
    <defs>
      <filter id="{flt_id}" x="-5%" y="-5%" width="110%" height="110%">
        <feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="3" result="noise"/>
        <feComposite in="SourceGraphic" in2="noise" operator="in"/>
      </filter>
      <clipPath id="{clip_id}">
        <rect x="80" y="30" width="760" height="230"/>
      </clipPath>
    </defs>
    {bg_rect_svg}
    <rect x="80" y="40" width="210" height="215" fill="#ECEAE4" opacity="0.55"/>
    <rect x="80" y="130" width="740" height="120" fill="#A5C8AE" opacity="0.28" filter="url(#{flt_id})" clip-path="url(#{clip_id})"/>
    <line x1="80" y1="255" x2="840" y2="255" stroke="#2B2926" stroke-width="1.2"/>
    <line x1="80" y1="40" x2="80" y2="255" stroke="#2B2926" stroke-width="1.2"/>
    <path d="{path_d}" fill="none" stroke="#2B5439" stroke-width="2.2"/>
    <circle cx="90" cy="210" r="4" fill="#2B5439"/>
    <circle cx="470" cy="140" r="4" fill="#8C4E2B"/>
    <circle cx="820" cy="96" r="4" fill="#8A3A47"/>
    <text x="90" y="285" font-size="13" fill="#55524D" font-family="EB Garamond, Georgia, serif">1960</text>
    <text x="455" y="285" font-size="13" fill="#55524D" font-family="EB Garamond, Georgia, serif">1995</text>
    <text x="795" y="285" font-size="13" fill="#55524D" font-family="EB Garamond, Georgia, serif">2026</text>
    <text x="16" y="60" font-size="13" fill="#55524D" font-family="EB Garamond, Georgia, serif">High</text>
    <text x="16" y="250" font-size="13" fill="#55524D" font-family="EB Garamond, Georgia, serif">Low</text>
  </svg>"""
    if missing_monogram_with_dco_div:
        chart_body = f'  <div class="dco-chart-wrap">\n{svg_block}\n  </div>'
        footer_html = (
            '  <figcaption class="dco-provenance" style="margin-top:10px;border-top:1px solid #ECEAE4;padding-top:8px;">\n'
            f'    <span class="dco-provenance-text" style="font-size:13px;color:#55524D;">Data: {_esc(provenance)}</span>\n'
            "  </figcaption>"
        )
    elif use_div_footer:
        chart_body = svg_block
        footer_html = f"""  <div class="dco-plate-footer" style="display:flex;justify-content:space-between;align-items:center;gap:16px;margin-top:10px;border-top:1px solid #ECEAE4;padding-top:8px;">
    <span class="dco-provenance" style="font-size:13px;color:#55524D;">Sources: {_esc(provenance)}</span>
    <svg aria-label="DCo Monogram" width="44" height="22" viewBox="0 0 44 22" style="flex-shrink:0;">
      <title>DCo Monogram</title>
      <rect x="1" y="1" width="42" height="20" fill="#FFFFFF" stroke="#2B2926" stroke-width="1"/>
      <text x="22" y="15" text-anchor="middle" font-size="11" fill="#16130E" font-family="EB Garamond, Georgia, serif">DCo</text>
    </svg>
  </div>"""
    else:
        chart_body = svg_block
        footer_html = f"""  <figcaption style="display:flex;justify-content:space-between;align-items:center;gap:16px;margin-top:10px;border-top:1px solid #ECEAE4;padding-top:8px;">
    <span class="provenance" style="font-size:13px;color:#55524D;">Data: {_esc(provenance)}</span>
    <svg aria-label="DCo Monogram" width="44" height="22" viewBox="0 0 44 22" style="flex-shrink:0;">
      <title>DCo Monogram</title>
      <rect x="1" y="1" width="42" height="20" fill="#FFFFFF" stroke="#2B2926" stroke-width="1"/>
      <text x="22" y="15" text-anchor="middle" font-size="11" fill="#16130E" font-family="EB Garamond, Georgia, serif">DCo</text>
    </svg>
  </figcaption>"""
    return f"""
<figure class="dco-plate" style="background:#FFFFFF;border:1px solid #D4D1C8;padding:16px;margin:20px 0;">
  <div class="dco-plate-header" style="margin-bottom:8px;">
    <h2 style="font-size:20px;margin:0 0 4px 0;color:#16130E;">{_esc(title)}</h2>
    <p style="margin:0;color:#55524D;font-size:15px;">{_esc(subtitle)}</p>
  </div>
{chart_body}
{footer_html}
</figure>
"""


class MockBroadsheetServer:
    """Context-managed ThreadingHTTPServer serving the synthetic workspace on an ephemeral 127.0.0.1 port."""

    def __init__(self, workspace: SyntheticWorkspace, faults: dict[str, bool] | None = None) -> None:
        self.workspace = workspace
        self.faults: dict[str, bool] = dict(faults or {})
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

        # Preload data from temporary workspace once
        self.summary = json.loads((workspace.data_dir / "summary.json").read_text(encoding="utf-8"))
        self.studies_index = json.loads((workspace.data_dir / "studies-index.json").read_text(encoding="utf-8"))
        self.audit_summary = json.loads((workspace.data_dir / "audit-summary.json").read_text(encoding="utf-8"))
        self.reps_index = json.loads((workspace.data_dir / "replications-index.json").read_text(encoding="utf-8"))
        self.evolution = json.loads((workspace.data_dir / "evolution.json").read_text(encoding="utf-8"))

        self.dossiers: dict[str, dict[str, Any]] = {}
        for idx in range(10):
            shard_path = workspace.data_dir / "studies-shards" / f"shard-{idx}.json"
            if shard_path.is_file():
                self.dossiers.update(json.loads(shard_path.read_text(encoding="utf-8")))

        self.rep_details: dict[str, dict[str, Any]] = {}
        for p in (workspace.data_dir / "replications").glob("*.json"):
            self.rep_details[p.stem] = json.loads(p.read_text(encoding="utf-8"))

        self.quick_jump_items = [
            {"kind": "study", "label": f"{s['authors_short']} ({s['year']}) — {s['title']}", "href": f"/studies/{s['slug']}"}
            for s in self.studies_index[:120]
        ] + [
            {"kind": "replication", "label": f"{r['id']}: {r['title']} ({r['paper_authors']})", "href": f"/replications/{r['slug']}"}
            for r in self.reps_index
        ]

        self.serif_bytes = SERIF_TTF_PATH.read_bytes() if SERIF_TTF_PATH.is_file() else b""
        self.mono_bytes = MONO_TTF_PATH.read_bytes() if MONO_TTF_PATH.is_file() else b""

    def __enter__(self) -> MockBroadsheetServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, code: int, body: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/") or "/"

                # Offline fonts
                if path == "/fonts/eb-garamond.ttf":
                    self._send(200, parent.serif_bytes, "font/ttf", {"Cache-Control": "public, max-age=86400"})
                    return
                if path == "/fonts/jetbrains-mono.ttf":
                    self._send(200, parent.mono_bytes, "font/ttf", {"Cache-Control": "public, max-age=86400"})
                    return

                # Public bulk downloads
                if path.startswith("/data/downloads/"):
                    fname = path.removeprefix("/data/downloads/")
                    target = parent.workspace.downloads_dir / fname
                    if "/" in fname or ".." in fname or not target.is_file():
                        self._send(404, b'{"error":"not found"}', "application/json; charset=utf-8")
                        return
                    ctype = "application/json; charset=utf-8" if fname.endswith(".json") else "text/csv; charset=utf-8"
                    self._send(
                        200,
                        target.read_bytes(),
                        ctype,
                        {
                            "Cache-Control": "public, max-age=86400, stale-while-revalidate=604800",
                            "X-Vercel-Cache": "PRERENDER",
                        },
                    )
                    return

                # HTML Routes
                status, html_text = parent.render_route(path)
                self._send(
                    status,
                    html_text.encode("utf-8"),
                    "text/html; charset=utf-8",
                    {
                        "Cache-Control": "public, max-age=60",
                        "X-Vercel-Cache": "PRERENDER",
                    },
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _layout(self, title: str, description: str, body_html: str, extra_script: str = "") -> str:
        qj_json = json.dumps(self.quick_jump_items).replace("</", "<\\/")
        break_cmdk = "true" if self.faults.get("break_cmdk_escape") else "false"
        extra_css = ""
        if self.faults.get("forbidden_yellow_runtime"):
            extra_css += ".fault-badge { background: #F59E0B !important; color: #16130E; padding: 4px 8px; display: inline-block; }\n"
        if self.faults.get("box_shadow_runtime"):
            extra_css += ".dco-plate { box-shadow: 0 4px 12px rgba(0, 0, 0, 0.14) !important; }\n"
        if self.faults.get("mobile_overflow"):
            extra_css += ".fault-wide { width: 920px !important; height: 24px; background: #ECEAE4; }\n"

        fault_banner = ""
        if self.faults.get("forbidden_yellow_runtime"):
            fault_banner += '<span class="fault-badge">Injected amber violation</span>'
        if self.faults.get("mobile_overflow"):
            fault_banner += '<div class="fault-wide">Wide overflowing block</div>'

        return f"""<!DOCTYPE html>
<html lang="en-GB">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{_esc(title)} — Decentralised.co Economic Canon</title>
  <meta name="description" content="{_esc(description)}"/>
  <style>
    @font-face {{
      font-family: "EB Garamond";
      src: url("/fonts/eb-garamond.ttf") format("truetype");
      font-weight: 400 700;
      font-display: swap;
    }}
    @font-face {{
      font-family: "JetBrains Mono";
      src: url("/fonts/jetbrains-mono.ttf") format("truetype");
      font-weight: 400 600;
      font-display: swap;
    }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: #FFFFFF;
      color: #16130E;
      font-family: "EB Garamond", Georgia, serif;
      font-size: 18px;
      line-height: 1.55;
    }}
    .skip-link {{
      position: absolute;
      left: 8px;
      top: -60px;
      background: #FFFFFF;
      color: #16130E;
      border: 1px solid #2B2926;
      padding: 8px 12px;
      z-index: 100;
    }}
    .skip-link:focus {{ top: 8px; }}
    a {{ color: #2F4858; text-decoration: underline; text-underline-offset: 3px; }}
    a:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible {{
      outline: 2px solid #2B5439;
      outline-offset: 2px;
    }}
    header {{
      border-bottom: 1px solid #2B2926;
      background: #FFFFFF;
      padding: 12px 24px;
    }}
    .nav-desktop {{
      display: flex;
      gap: 18px;
      flex-wrap: wrap;
      align-items: center;
      max-width: 1180px;
      margin: 0 auto;
    }}
    .nav-desktop a {{
      text-decoration: none;
      color: #16130E;
      padding: 6px 8px;
      font-size: 17px;
    }}
    .nav-mobile {{
      display: none;
    }}
    main {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 24px 20px 88px 20px;
      background: #FFFFFF;
    }}
    h1 {{
      font-size: 34px;
      line-height: 1.2;
      margin: 0 0 12px 0;
      color: #16130E;
      font-weight: 600;
    }}
    h2 {{
      font-size: 24px;
      margin: 24px 0 10px 0;
      color: #16130E;
    }}
    p {{ max-width: 65ch; }}
    .mono, code, td.num, th.num {{
      font-family: "JetBrains Mono", monospace;
      font-variant-numeric: tabular-nums lining-nums slashed-zero;
      font-size: 14px;
    }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 12px 0;
    }}
    th, td {{
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid #ECEAE4;
      font-variant-numeric: tabular-nums;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin: 14px 0;
      align-items: center;
    }}
    input, select, button {{
      font-family: "EB Garamond", Georgia, serif;
      font-size: 16px;
      padding: 8px 10px;
      border: 1px solid #2B2926;
      background: #FFFFFF;
      color: #16130E;
    }}
    button {{ cursor: pointer; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px;
      margin: 18px 0;
      border-top: 1px solid #2B2926;
      border-bottom: 1px solid #D4D1C8;
      padding: 14px 0;
    }}
    .kpi-num {{ font-size: 32px; font-weight: 600; color: #16130E; font-variant-numeric: tabular-nums; }}
    .badge-sage {{ background: #E4EFE7; color: #2B5439; padding: 2px 8px; border: 1px solid #A5C8AE; font-size: 14px; }}
    .badge-rose {{ background: #F4E4E7; color: #8A3A47; padding: 2px 8px; border: 1px solid #CF9AA3; font-size: 14px; }}
    .badge-peach {{ background: #FAF1EA; color: #8C4E2B; padding: 2px 8px; border: 1px solid #EDB18E; font-size: 14px; }}
    .badge-slate {{ background: #EBF0F4; color: #2F4858; padding: 2px 8px; border: 1px solid #9FB3C2; font-size: 14px; }}
    footer {{
      border-top: 1px solid #D4D1C8;
      padding: 16px 24px 80px 24px;
      color: #55524D;
      font-size: 15px;
      max-width: 1180px;
      margin: 0 auto;
    }}
    #qj-backdrop {{
      position: fixed;
      inset: 0;
      background: rgba(22, 19, 14, 0.35);
      display: none;
      align-items: flex-start;
      justify-content: center;
      padding-top: 80px;
      z-index: 200;
    }}
    #qj-backdrop.open {{ display: flex; }}
    #qj-dialog {{
      background: #FFFFFF;
      border: 1px solid #2B2926;
      width: min(600px, 92vw);
      padding: 16px;
      max-height: 70vh;
      overflow-y: auto;
    }}
    @media (max-width: 640px) {{
      header {{ padding: 10px 12px; }}
      .nav-desktop {{ display: none; }}
      .nav-mobile {{
        display: flex;
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        background: #FFFFFF;
        border-top: 1px solid #2B2926;
        justify-content: space-around;
        z-index: 150;
      }}
      .nav-mobile a {{
        display: flex;
        align-items: center;
        justify-content: center;
        min-width: 48px;
        min-height: 48px;
        padding: 4px 6px;
        font-size: 13px;
        text-decoration: none;
        color: #16130E;
      }}
      h1 {{ font-size: 26px; overflow-wrap: anywhere; }}
      main {{ padding: 16px 14px 84px 14px; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
      * {{ animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; }}
    }}
    {extra_css}
  </style>
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>
  <header>
    <nav class="nav-desktop" aria-label="Primary navigation">
      <a href="/">Overview</a>
      <a href="/studies">Studies</a>
      <a href="/audit">Audit</a>
      <a href="/replications">Replications</a>
      <a href="/evolution">Evolution</a>
      <a href="/methodology">Methodology</a>
    </nav>
    <nav class="nav-mobile" aria-label="Mobile navigation">
      <a href="/">Home</a>
      <a href="/studies">Studies</a>
      <a href="/audit">Audit</a>
      <a href="/replications">Reps</a>
      <a href="/evolution">Evo</a>
      <a href="/methodology">Data</a>
    </nav>
  </header>
  <main id="main-content">
    {fault_banner}
    {body_html}
  </main>
  <footer>
    <p>Decentralised.co Economic Canon Audit &amp; Live Replication Observatory — 1,000 audited economics and finance studies, 70 live macro replications.</p>
  </footer>

  <div id="qj-backdrop">
    <div id="qj-dialog" role="dialog" aria-modal="true" aria-label="Quick Jump">
      <label for="qj-input" style="display:block;margin-bottom:6px;">Quick Jump across studies &amp; replications</label>
      <input id="qj-input" type="search" placeholder="Search author, study, or REP-ID..." style="width:100%;margin-bottom:10px;"/>
      <div id="qj-results"></div>
    </div>
  </div>

  <script>
    (function() {{
      const QJ_ITEMS = {qj_json};
      const BREAK_CMDK = {break_cmdk};
      const backdrop = document.getElementById('qj-backdrop');
      const input = document.getElementById('qj-input');
      const results = document.getElementById('qj-results');
      let lastFocus = null;

      function renderQJ(q) {{
        const needle = (q || '').trim().toLowerCase();
        const matches = QJ_ITEMS.filter((item) => !needle || item.label.toLowerCase().includes(needle)).slice(0, 10);
        results.innerHTML = '';
        for (const m of matches) {{
          const row = document.createElement('div');
          row.style.padding = '4px 0';
          const a = document.createElement('a');
          a.href = m.href;
          a.textContent = m.label;
          row.appendChild(a);
          results.appendChild(row);
        }}
      }}
      function openQJ() {{
        lastFocus = document.activeElement;
        backdrop.classList.add('open');
        input.value = '';
        renderQJ('');
        input.focus();
      }}
      function closeQJ() {{
        if (BREAK_CMDK) return;
        backdrop.classList.remove('open');
        if (lastFocus && typeof lastFocus.focus === 'function') lastFocus.focus();
      }}
      document.addEventListener('keydown', (e) => {{
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {{
          e.preventDefault();
          openQJ();
        }} else if (e.key === 'Escape' && backdrop.classList.contains('open')) {{
          e.preventDefault();
          closeQJ();
        }}
      }});
      input.addEventListener('input', () => renderQJ(input.value));
    }})();
  </script>
  {extra_script}
</body>
</html>
"""

    def render_route(self, path: str) -> tuple[int, str]:
        if path == "/":
            return 200, self._render_home()
        if path == "/studies":
            return 200, self._render_studies()
        if path.startswith("/studies/"):
            slug = path.removeprefix("/studies/")
            if slug in self.dossiers:
                return 200, self._render_study_detail(self.dossiers[slug])
            return self._render_404(f"Study '{slug}' was not found in the 1,000-paper economic canon.")
        if path == "/audit":
            return 200, self._render_audit()
        if path == "/replications":
            return 200, self._render_replications()
        if path.startswith("/replications/"):
            slug = path.removeprefix("/replications/")
            if slug in self.rep_details:
                return 200, self._render_replication_detail(self.rep_details[slug])
            return self._render_404(f"Replication '{slug}' was not found in the 70 flagship replications.")
        if path == "/evolution":
            return 200, self._render_evolution()
        if path == "/methodology":
            return 200, self._render_methodology()
        return self._render_404("The requested observatory page could not be found.")

    def _render_404(self, msg: str) -> tuple[int, str]:
        if self.faults.get("error_500_on_404"):
            return 500, "<html><body><h1>Internal Server Error</h1><pre>TypeError: Cannot read properties of undefined at Object.render</pre></body></html>"
        body = f"""
<h1>Page not found in the economic canon</h1>
<p>404 — {_esc(msg)} Use the ledger or return to the front page to explore all 1,000 audited papers and 70 live replications.</p>
<p><a href="/">Return to Overview</a> &middot; <a href="/studies">Browse 1,000 Studies</a> &middot; <a href="/replications">Browse 70 Replications</a></p>
"""
        return 404, self._layout("Not Found", "Requested study or replication was not found in the economic canon archive.", body)

    def _render_home(self) -> str:
        spot_studies = [self.dossiers[s] for s in self.summary["spotlight_audit_slugs"] if s in self.dossiers]
        spot_reps = [self.rep_details[s] for s in self.summary["spotlight_replication_slugs"] if s in self.rep_details]
        study_items = "".join(
            f'<li><a href="/studies/{_esc(d["slug"])}">{_esc(d["title"])}</a> — '
            f'<span class="badge-rose">{_esc(d["audit_status"])}</span> '
            f'<span class="mono">{_esc(d["doi"])}</span></li>'
            for d in spot_studies
        )
        rep_items = "".join(
            f'<li><a href="/replications/{_esc(r["slug"])}">{_esc(r["id"])}: {_esc(r["title"])}</a> — '
            f'<span class="badge-slate">{_esc(r["verdict"])}</span></li>'
            for r in spot_reps
        )
        plate = _dco_plate_svg(
            "home-hero",
            "How four macroeconomic regimes reshaped canonical findings",
            "Composite trajectory from Pre-1980 through Post-COVID 2026 across 70 live replications",
            "FRED, World Bank, IMF, BIS, OWID & OpenAlex (2026)",
            duplicate_id=self.faults.get("duplicate_filter_id", False),
            inject_nan=self.faults.get("svg_nan", False),
            nested_g_nonwhite=self.faults.get("nested_g_nonwhite_svg_plate", False),
            missing_monogram_with_dco_div=self.faults.get("missing_monogram_with_dco_div", False),
        )
        body = f"""
<h1>Tracking how economics evolved across 1,000 landmark studies</h1>
<p>An open empirical observatory auditing the top 1,000 most-cited economics and finance papers for retractions, reference integrity, documented coding errors, and live macroeconomic replication across 70 flagship empirical works.</p>
<section class="kpi-grid" aria-label="Observatory summary">
  <div><div class="kpi-num">1,000</div><div>Audited landmark papers</div></div>
  <div><div class="kpi-num">{self.summary["flagged_changes_needed_count"]}</div><div>Papers needing changes or contested</div></div>
  <div><div class="kpi-num">70</div><div>Live public-data replications</div></div>
  <div><div class="kpi-num">4</div><div>Macroeconomic regimes tracked</div></div>
</section>
{plate}
<section>
  <h2>Curated papers needing changes</h2>
  <ul>{study_items}</ul>
</section>
<section>
  <h2>Flagship live empirical replications</h2>
  <ul>{rep_items}</ul>
</section>
"""
        return self._layout(
            "Economic Canon Audit & Live Replication Observatory",
            "Empirical audit of the top 1,000 economics and finance papers with 70 live public-data replications.",
            body,
        )

    def _render_studies(self) -> str:
        fields = sorted({s["field"] for s in self.studies_index})
        field_opts = '<option value="">All fields</option>' + "".join(
            f'<option value="{_esc(f)}">{_esc(f)}</option>' for f in fields
        )
        break_filter = "true" if self.faults.get("break_url_filter_and_export") else "false"
        body = f"""
<h1>The 1,000-study economic canon ledger</h1>
<p>Search and filter all 1,000 audited economics and finance studies by discipline, audit status, and live replication verdict. Every filter synchronises with the URL and exports cleanly to CSV or JSON.</p>
<div class="controls">
  <input id="st-search" name="q" type="search" role="searchbox" aria-label="Search studies" placeholder="Search title, author, DOI..."/>
  <select id="st-audit" name="audit" aria-label="Audit status filter">
    <option value="">All audit statuses</option>
    <option value="Retracted / Major Data Error">Retracted / Major Data Error</option>
    <option value="Changes Needed / Contested">Changes Needed / Contested</option>
    <option value="Regime Shifted / Method Flags">Regime Shifted / Method Flags</option>
    <option value="Verified / Low Risk">Verified / Low Risk</option>
  </select>
  <select id="st-field" name="field" aria-label="Field filter">{field_opts}</select>
  <select id="st-sort" name="sort" aria-label="Sort order">
    <option value="rank">Sort by rank</option>
    <option value="year">Sort by year (newest)</option>
    <option value="citations">Sort by citations</option>
  </select>
  <button id="st-export-csv" type="button">Export CSV</button>
  <button id="st-export-json" type="button">Export JSON</button>
  <button id="st-reset" type="button">Reset filters</button>
</div>
<div id="st-status" role="status" aria-live="polite" style="margin:8px 0;font-weight:600;">Showing 1–50 of 1,000 studies</div>
<div id="st-empty" style="display:none;padding:18px;border:1px solid #D4D1C8;background:#FAF8F4;">
  <p>No matching studies found for the current search and filter criteria.</p>
  <button id="st-empty-reset" type="button">Clear all filters</button>
</div>
<div class="table-wrap">
  <table>
    <thead>
      <tr>
        <th class="num">Rank</th>
        <th>Study</th>
        <th>Authors</th>
        <th class="num">Year</th>
        <th>Journal</th>
        <th class="num">Citations</th>
        <th>Audit status</th>
      </tr>
    </thead>
    <tbody id="st-tbody"></tbody>
  </table>
</div>
<div class="controls" aria-label="Pagination">
  <button id="st-prev" type="button">Previous page</button>
  <span id="st-page-info" class="mono">Page 1 of 20</span>
  <button id="st-next" type="button">Next page</button>
</div>
"""
        studies_json = json.dumps(self.studies_index).replace("</", "<\\/")
        script = f"""
<script>
(function() {{
  const ALL = {studies_json};
  const BREAK_FILTER = {break_filter};
  const PAGE_SIZE = 50;
  const VALID_AUDITS = new Set([
    "Retracted / Major Data Error",
    "Changes Needed / Contested",
    "Regime Shifted / Method Flags",
    "Verified / Low Risk"
  ]);
  const VALID_FIELDS = new Set(ALL.map((s) => s.field));
  const VALID_SORTS = new Set(["rank", "year", "citations"]);

  const qEl = document.getElementById('st-search');
  const auditEl = document.getElementById('st-audit');
  const fieldEl = document.getElementById('st-field');
  const sortEl = document.getElementById('st-sort');
  const statusEl = document.getElementById('st-status');
  const emptyEl = document.getElementById('st-empty');
  const tbody = document.getElementById('st-tbody');
  const pageInfo = document.getElementById('st-page-info');
  let curPage = 1;
  let curFiltered = ALL.slice();

  function loadFromUrl() {{
    const p = new URLSearchParams(window.location.search);
    if (!BREAK_FILTER) {{
      qEl.value = p.get('q') || '';
      const rawAudit = p.get('audit') || p.get('status') || '';
      auditEl.value = VALID_AUDITS.has(rawAudit) ? rawAudit : '';
      const rawField = p.get('field') || '';
      fieldEl.value = VALID_FIELDS.has(rawField) ? rawField : '';
      const rawSort = p.get('sort') || 'rank';
      sortEl.value = VALID_SORTS.has(rawSort) ? rawSort : 'rank';
      const rawPage = parseInt(p.get('page') || '1', 10);
      curPage = Number.isFinite(rawPage) && rawPage >= 1 ? rawPage : 1;
    }}
  }}

  function syncUrl() {{
    if (BREAK_FILTER) return;
    const p = new URLSearchParams();
    if (qEl.value.trim()) p.set('q', qEl.value.trim());
    if (auditEl.value) p.set('audit', auditEl.value);
    if (fieldEl.value) p.set('field', fieldEl.value);
    if (sortEl.value && sortEl.value !== 'rank') p.set('sort', sortEl.value);
    if (curPage > 1) p.set('page', String(curPage));
    const qs = p.toString();
    window.history.replaceState(null, '', qs ? ('/studies?' + qs) : '/studies');
  }}

  function apply() {{
    const q = qEl.value.trim().toLowerCase();
    const audit = auditEl.value;
    const field = fieldEl.value;
    const sort = sortEl.value;

    curFiltered = ALL.filter((s) => {{
      if (audit && s.audit_status !== audit) return false;
      if (field && s.field !== field) return false;
      if (q) {{
        const hay = (s.title + ' ' + s.authors_short + ' ' + s.doi + ' ' + s.journal + ' ' + s.slug).toLowerCase();
        if (!hay.includes(q)) return false;
      }}
      return true;
    }});

    if (sort === 'year') {{
      curFiltered.sort((a, b) => (b.year - a.year) || (a.rank - b.rank));
    }} else if (sort === 'citations') {{
      curFiltered.sort((a, b) => b.citations_openalex - a.citations_openalex);
    }} else {{
      curFiltered.sort((a, b) => a.rank - b.rank);
    }}

    const total = curFiltered.length;
    const maxPage = Math.max(1, Math.ceil(total / PAGE_SIZE));
    if (curPage > maxPage) curPage = 1;
    const start = (curPage - 1) * PAGE_SIZE;
    const slice = curFiltered.slice(start, start + PAGE_SIZE);

    tbody.innerHTML = '';
    if (total === 0) {{
      statusEl.textContent = '0 matching studies';
      emptyEl.style.display = 'block';
      pageInfo.textContent = 'Page 1 of 1';
    }} else {{
      emptyEl.style.display = 'none';
      const end = Math.min(total, start + slice.length);
      statusEl.textContent = 'Showing ' + (start + 1) + '–' + end + ' of ' + total.toLocaleString('en-GB') + ' studies';
      pageInfo.textContent = 'Page ' + curPage + ' of ' + maxPage;
      for (const s of slice) {{
        const tr = document.createElement('tr');
        const tdRank = document.createElement('td');
        tdRank.className = 'num';
        tdRank.textContent = String(s.rank);
        const tdTitle = document.createElement('td');
        const a = document.createElement('a');
        a.href = '/studies/' + s.slug;
        a.textContent = s.title;
        tdTitle.appendChild(a);
        const tdAuth = document.createElement('td');
        tdAuth.textContent = s.authors_short;
        const tdYear = document.createElement('td');
        tdYear.className = 'num';
        tdYear.textContent = String(s.year);
        const tdJ = document.createElement('td');
        tdJ.textContent = s.journal;
        const tdCit = document.createElement('td');
        tdCit.className = 'num';
        tdCit.textContent = s.citations_openalex.toLocaleString('en-GB');
        const tdSt = document.createElement('td');
        tdSt.textContent = s.audit_status;
        tr.append(tdRank, tdTitle, tdAuth, tdYear, tdJ, tdCit, tdSt);
        tbody.appendChild(tr);
      }}
    }}
    syncUrl();
  }}

  function downloadFile(content, filename, mime) {{
    const blob = new Blob([content], {{ type: mime }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }}

  document.getElementById('st-export-csv').addEventListener('click', () => {{
    const rows = BREAK_FILTER ? curFiltered.slice(1) : curFiltered;
    const cols = ['rank', 'slug', 'doi', 'title', 'authors_short', 'year', 'journal', 'field', 'citations_openalex', 'audit_status'];
    const lines = [cols.join(',')];
    for (const r of rows) {{
      lines.push(cols.map((c) => '"' + String(r[c] ?? '').replace(/"/g, '""') + '"').join(','));
    }}
    downloadFile(lines.join('\\n'), 'filtered-studies.csv', 'text/csv;charset=utf-8');
  }});
  document.getElementById('st-export-json').addEventListener('click', () => {{
    const rows = BREAK_FILTER ? curFiltered.slice(1) : curFiltered;
    downloadFile(JSON.stringify(rows, null, 2), 'filtered-studies.json', 'application/json;charset=utf-8');
  }});
  function resetAll() {{
    qEl.value = '';
    auditEl.value = '';
    fieldEl.value = '';
    sortEl.value = 'rank';
    curPage = 1;
    apply();
  }}
  document.getElementById('st-reset').addEventListener('click', resetAll);
  document.getElementById('st-empty-reset').addEventListener('click', resetAll);
  document.getElementById('st-prev').addEventListener('click', () => {{ if (curPage > 1) {{ curPage--; apply(); }} }});
  document.getElementById('st-next').addEventListener('click', () => {{ curPage++; apply(); }});

  qEl.addEventListener('input', () => {{ curPage = 1; apply(); }});
  auditEl.addEventListener('change', () => {{ curPage = 1; apply(); }});
  fieldEl.addEventListener('change', () => {{ curPage = 1; apply(); }});
  sortEl.addEventListener('change', () => {{ curPage = 1; apply(); }});

  loadFromUrl();
  apply();
}})();
</script>
"""
        return self._layout("1,000 Studies Ledger", "Searchable and URL-synced ledger of all 1,000 audited economics and finance papers.", body, script)

    def _render_study_detail(self, d: dict[str, Any]) -> str:
        flags_html = ""
        if d["flags"]:
            rows = []
            for fl in d["flags"]:
                links = " ".join(
                    f'<a href="{_esc(u)}" target="_blank" rel="noopener noreferrer">Primary source</a>'
                    for u in fl["source_urls"]
                )
                rows.append(
                    f"<tr>"
                    f'<td class="mono">{_esc(fl["code"])}</td>'
                    f"<td>{_esc(fl['severity'])}</td>"
                    f"<td>{_esc(fl['epistemic_tier'])}</td>"
                    f"<td><strong>{_esc(fl['title'])}</strong><br/>{_esc(fl['summary'])}<br/><em>Recommended change:</em> {_esc(fl['recommended_change'])}</td>"
                    f"<td>{links}</td>"
                    f"</tr>"
                )
            flags_html = (
                '<div class="table-wrap"><table><thead><tr><th>Code</th><th>Severity</th>'
                '<th>Epistemic tier</th><th>Evidence &amp; change</th><th>Provenance</th></tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div>'
            )
        else:
            flags_html = "<p>No integrity, reference, or methodological audit flags were triggered for this study.</p>"

        rep_section = ""
        if d.get("replication_slug"):
            rep = self.rep_details.get(d["replication_slug"])
            if rep:
                rep_section = f"""
<section style="border-left:3px solid #2B5439;padding-left:14px;margin:18px 0;">
  <h2>Linked live empirical replication</h2>
  <p><strong>{_esc(rep["id"])}</strong>: {_esc(rep["title"])} — Verdict: <span class="badge-slate">{_esc(rep["verdict"])}</span></p>
  <p><a href="/replications/{_esc(rep["slug"])}">Inspect full live replication plate ({_esc(rep["id"])})</a></p>
</section>
"""
        ra = d["reference_audit"]
        bd = d["breakdown"]
        title_clean = str(d["title"]).rstrip(".")
        body = f"""
<h1>{_esc(title_clean)}</h1>
<p><strong>{_esc(d["authors_short"])}</strong> ({d["year"]}) &middot; {_esc(d["journal"])} &middot;
   DOI: <code class="mono">{_esc(d["doi"])}</code> &middot;
   OpenAlex citations: <span class="mono">{d["citations_openalex"]:,}</span> &middot;
   Status: <span class="badge-peach">{_esc(d["audit_status"])}</span></p>
<p><a href="https://doi.org/{_esc(d["doi"])}" target="_blank" rel="noopener noreferrer">Official DOI Record</a></p>
<section>
  <h2>What the study says — structured breakdown</h2>
  <p><strong>Study type:</strong> {_esc(bd["study_type"])} &middot; <strong>Identification strategy:</strong> {_esc(bd["identification_strategy"])} &middot; <strong>Data era:</strong> {_esc(bd["data_era"])}</p>
  <p>{_esc(bd["core_claim"])}</p>
</section>
{rep_section}
<section>
  <h2>Reference integrity &amp; audit evidence</h2>
  <p>Crossref references: <span class="mono">{ra["crossref_reference_count"]}</span> &middot; OpenAlex references: <span class="mono">{ra["openalex_reference_count"]}</span> &middot; Age-adjusted exempt: <span class="mono">{str(ra["age_adjusted_exempt"]).lower()}</span></p>
  {flags_html}
</section>
<section>
  <h2>Citation export</h2>
  <button type="button" id="copy-bib">Export BibTeX</button>
  <pre class="mono" style="background:#FAF8F4;padding:12px;overflow-x:auto;">{_esc(d["bibtex"])}</pre>
</section>
"""
        return self._layout(
            title_clean,
            f"Study breakdown, reference audit, and empirical provenance for {d['authors_short']} ({d['year']}).",
            body,
        )

    def _render_audit(self) -> str:
        flagged = [self.dossiers[s] for s in self.audit_summary["top_flagged_slugs"] if s in self.dossiers]
        n_flagged_total = sum(1 for d in self.dossiers.values() if d["flag_count"] > 0)
        n_crit = self.summary["critical_count"]
        n_changes = self.summary["audit_status_counts"].get("Changes Needed / Contested", 0)

        p1 = _dco_plate_svg(
            "audit-dist",
            "Distribution of evidence-grounded audit flags across 1,000 papers",
            "Counts grouped by canonical 6-pillar taxonomy",
            "Retraction Watch, Crossref, OpenCitations & Live Replications",
            duplicate_id=self.faults.get("duplicate_filter_id", False),
            inject_nan=self.faults.get("svg_nan", False),
        )
        p2 = _dco_plate_svg(
            "audit-blast",
            "Citation blast radius from retracted works and coding errors",
            "Flow from primary notices into citing landmark studies and disciplines",
            "Crossref reference graph & Retraction Watch registry",
            duplicate_id=self.faults.get("duplicate_filter_id", False),
            use_div_footer=True,
        )

        rows_html = ""
        for d in flagged:
            fl = d["flags"][0]
            rows_html += (
                f'<tr data-sev="{_esc(d["highest_severity"])}">'
                f'<td><a href="/studies/{_esc(d["slug"])}">{_esc(d["title"])}</a></td>'
                f'<td class="mono">{_esc(fl["code"])}</td>'
                f'<td>{_esc(fl["severity"])}</td>'
                f'<td>{_esc(fl["epistemic_tier"])}</td>'
                f'<td><a href="{_esc(fl["source_urls"][0])}" target="_blank" rel="noopener noreferrer">Source</a></td>'
                f"</tr>"
            )

        body = f"""
<h1>Papers needing changes and forensic integrity hub</h1>
<p>Every audit flag across all 1,000 studies carries an explicit epistemic confidence tier and primary-source verification link. Zero unverified claims are emitted.</p>
<section class="kpi-grid">
  <div><div class="kpi-num">{n_flagged_total}</div><div>Total flagged studies</div></div>
  <div><div class="kpi-num">{n_crit}</div><div>Retracted / Major Data Error</div></div>
  <div><div class="kpi-num">{n_changes}</div><div>Changes Needed / Contested</div></div>
</section>
{p1}
{p2}
<div class="controls">
  <select id="aud-sev" name="severity" aria-label="Filter by severity">
    <option value="">All severities</option>
    <option value="CRITICAL">CRITICAL</option>
    <option value="HIGH">HIGH</option>
    <option value="MEDIUM">MEDIUM</option>
    <option value="LOW">LOW</option>
  </select>
</div>
<div class="table-wrap">
  <table>
    <thead><tr><th>Paper</th><th>Flag code</th><th>Severity</th><th>Epistemic tier</th><th>Provenance</th></tr></thead>
    <tbody id="aud-tbody">{rows_html}</tbody>
  </table>
</div>
"""
        script = """
<script>
(function() {
  const sel = document.getElementById('aud-sev');
  sel.addEventListener('change', () => {
    const v = sel.value;
    for (const tr of document.querySelectorAll('#aud-tbody tr')) {
      tr.style.display = (!v || tr.getAttribute('data-sev') === v) ? '' : 'none';
    }
  });
})();
</script>
"""
        return self._layout("Forensic Integrity Hub", "Evidence-grounded audit hub tracking retractions, coding errors, reference integrity, and citation blast radius.", body, script)

    def _render_replications(self) -> str:
        cards = []
        for r in self.reps_index:
            provs = ", ".join(r["providers"])
            cards.append(
                f'<article class="rep-card" data-verdict="{_esc(r["verdict"])}" data-theme="{_esc(r["theme"])}" data-providers="{_esc(provs)}" style="border-bottom:1px solid #ECEAE4;padding:12px 0;">'
                f'<h2 style="font-size:20px;margin:0 0 4px 0;"><a href="/replications/{_esc(r["slug"])}">{_esc(r["id"])}: {_esc(r["title"])}</a></h2>'
                f'<p style="margin:0;color:#55524D;">{_esc(r["paper_authors"])} ({r["paper_year"]}) &middot; {_esc(r["theme"])} &middot; '
                f'<span class="badge-slate">{_esc(r["verdict"])}</span> &middot; Providers: <span class="mono">{_esc(provs)}</span></p>'
                f"</article>"
            )
        body = f"""
<h1>70 flagship live empirical replications</h1>
<p>Re-estimating 70 canonical economics and finance findings directly on live public datasets from FRED, World Bank, IMF, BIS, OWID, Ken French, Shiller, and JST Macrohistory.</p>
<div class="controls">
  <select id="rep-verdict" name="verdict" aria-label="Filter by verdict">
    <option value="">All verdicts (70)</option>
    <option value="Confirmed">Confirmed</option>
    <option value="Partially Confirmed / Attenuated">Partially Confirmed / Attenuated</option>
    <option value="Regime Shifted / Evolved">Regime Shifted / Evolved</option>
    <option value="Refuted / Reversed">Refuted / Reversed</option>
    <option value="Data Revised / Method Contested">Data Revised / Method Contested</option>
  </select>
  <select id="rep-provider" name="provider" aria-label="Filter by provider">
    <option value="">All providers</option>
    <option value="FRED">FRED</option>
    <option value="World Bank">World Bank</option>
    <option value="IMF">IMF</option>
    <option value="BIS">BIS</option>
    <option value="OWID">OWID</option>
    <option value="Ken French">Ken French</option>
    <option value="Shiller">Shiller</option>
    <option value="JST Macrohistory">JST Macrohistory</option>
  </select>
</div>
<div role="status" aria-live="polite" id="rep-count">Showing 70 replications</div>
<section>{"".join(cards)}</section>
"""
        script = """
<script>
(function() {
  const vSel = document.getElementById('rep-verdict');
  const pSel = document.getElementById('rep-provider');
  const cnt = document.getElementById('rep-count');
  function filter() {
    let visible = 0;
    for (const el of document.querySelectorAll('.rep-card')) {
      const okV = !vSel.value || el.dataset.verdict === vSel.value;
      const okP = !pSel.value || (el.dataset.providers || '').includes(pSel.value);
      el.style.display = (okV && okP) ? '' : 'none';
      if (okV && okP) visible++;
    }
    cnt.textContent = 'Showing ' + visible + ' replications';
  }
  vSel.addEventListener('change', filter);
  pSel.addEventListener('change', filter);
})();
</script>
"""
        return self._layout("70 Flagship Live Replications", "Live empirical replications across FRED, World Bank, IMF, BIS, OWID, and open academic datasets.", body, script)

    def _render_replication_detail(self, r: dict[str, Any]) -> str:
        rendered_doi = "10.9999/wrong.injected.doi" if self.faults.get("mismatch_doi_on_replication") else r["paper_doi"]
        plate = _dco_plate_svg(
            r["slug"],
            r["headline_takeaway"],
            f"{r['metric_name']} ({r['metric_unit']}), {r['original_window']} vs {r['modern_window']}",
            ", ".join(r["providers"]) + f" (as of {r['data_as_of']})",
            duplicate_id=self.faults.get("duplicate_filter_id", False),
            inject_nan=self.faults.get("svg_nan", False),
        )
        src_rows = "".join(
            f'<tr><td class="mono">{_esc(s["provider"])}</td><td class="mono">{_esc(s["series_id"])}</td>'
            f'<td><a href="{_esc(s["url"])}" target="_blank" rel="noopener noreferrer">{_esc(s["label"])}</a></td>'
            f'<td class="num">{s["observation_count"]}</td></tr>'
            for s in r["data_sources"]
        )
        paragraphs = "".join(f"<p>{_esc(p.strip())}</p>" for p in r["evolution_narrative"].split("\n\n") if p.strip())
        title_clean = f"{r['id']}: {r['title']}".rstrip(".")
        series_json = json.dumps(r["chart_spec"]["series"][0]["points"]).replace("</", "<\\/")
        body = f"""
<h1>{_esc(title_clean)}</h1>
<p>Anchor study: <a href="/studies/{_esc(r["paper_slug"])}">{_esc(r["paper_title"])}</a> — {_esc(r["paper_authors"])} ({r["paper_year"]}) &middot;
   DOI: <code class="mono">{_esc(rendered_doi)}</code> &middot;
   Verdict: <span class="badge-slate">{_esc(r["verdict"])}</span></p>
<div class="table-wrap">
  <table>
    <thead><tr><th>Sample window</th><th class="num">Estimate ({_esc(r["metric_unit"])})</th><th class="num">Delta</th><th>Providers</th><th>Series IDs</th></tr></thead>
    <tbody>
      <tr>
        <td>Original ({_esc(r["original_window"])}) vs Modern ({_esc(r["modern_window"])})</td>
        <td class="num">{r["original_estimate"]:.2f} &rarr; {r["modern_estimate"]:.2f}</td>
        <td class="num">{r["delta_abs"]:+.2f}</td>
        <td>{_esc(", ".join(r["providers"]))}</td>
        <td class="mono">{_esc(", ".join(r["series_ids"]))}</td>
      </tr>
    </tbody>
  </table>
</div>
{plate}
<section>
  <h2>How the empirical relationship evolved</h2>
  <p>{_esc(r["verdict_rationale"])}</p>
  {paragraphs}
</section>
<section>
  <h2>Live data provenance</h2>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Provider</th><th>Series ID</th><th>Direct URL</th><th class="num">Observations</th></tr></thead>
      <tbody>{src_rows}</tbody>
    </table>
  </div>
  <button id="rep-export-csv" type="button">Export series CSV</button>
</section>
"""
        script = f"""
<script>
(function() {{
  const PTS = {series_json};
  document.getElementById('rep-export-csv').addEventListener('click', () => {{
    const lines = ['x,y'].concat(PTS.map((p) => p.x + ',' + (p.y === null ? '' : p.y)));
    const blob = new Blob([lines.join('\\n')], {{ type: 'text/csv;charset=utf-8' }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = '{_esc(r["slug"])}.csv';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }});
}})();
</script>
"""
        return self._layout(
            title_clean,
            f"Live empirical replication plate for {r['paper_authors']} ({r['paper_year']}) using {', '.join(r['providers'])}.",
            body,
            script,
        )

    def _render_evolution(self) -> str:
        p1 = _dco_plate_svg(
            "evo-parallel",
            "Parallel macroeconomic trajectories across four structural regimes",
            "Inflation, policy rates, sovereign debt, and top income share (1960–2026)",
            "FRED, IMF, BIS & OWID",
            duplicate_id=self.faults.get("duplicate_filter_id", False),
            inject_nan=self.faults.get("svg_nan", False),
        )
        p2 = _dco_plate_svg(
            "evo-multiples",
            "Small multiples of canonical parameter drift across regimes",
            "Locked-scale comparison for Phillips Curve, Taylor Rule, and Sovereign Debt",
            "Live 70-study replication archive",
            duplicate_id=self.faults.get("duplicate_filter_id", False),
        )
        regime_sections = []
        cite_idx = 1
        for reg in self.evolution["regimes"]:
            cites = " ".join(
                f'<a href="/studies/{_esc(ps)}">[{cite_idx + idx}]</a>'
                for idx, ps in enumerate(reg["featured_paper_slugs"])
            )
            cite_idx += len(reg["featured_paper_slugs"])
            rep_links = " &middot; ".join(
                f'<a href="/replications/{_esc(rs)}">{_esc(rs)}</a>'
                for rs in reg["featured_replication_slugs"]
            )
            regime_sections.append(
                f"<section>"
                f"<h2>{_esc(reg['label'])} ({_esc(reg['years'])})</h2>"
                f"<p>{_esc(reg['editorial_thesis'])} {cites}</p>"
                f"<p>Linked replications: {rep_links}</p>"
                f"</section>"
            )

        body = f"""
<h1>How the global economy evolved across four macro regimes</h1>
<p>A synthesis tracing how post-war inflation, monetary rules, sovereign debt dynamics, and inequality evolved from Pre-1980 through the Great Moderation, GFC / ZLB, and the Post-COVID 2020s.</p>
{p1}
{p2}
{"".join(regime_sections)}
"""
        return self._layout("How the Economy Evolved", "Four-regime macroeconomic monograph linking canonical studies and live replications.", body)

    def _render_methodology(self) -> str:
        plate = _dco_plate_svg(
            "meth-pipeline",
            "Four-stage reproducible audit and live replication pipeline",
            "Discovery, integrity audit, live public-data recomputation, and static compilation",
            "Framework: Decentralised.co Economic Canon Rubric",
            duplicate_id=self.faults.get("duplicate_filter_id", False),
            inject_nan=self.faults.get("svg_nan", False),
        )
        body = f"""
<h1>Methodology, audit rubric and bulk data downloads</h1>
<p>Every study dossier and live replication is compiled reproducibly with verifiable primary-source provenance, strict non-fabrication epistemic limitations, and SHA-256 download manifests.</p>
{plate}
<section>
  <h2>Live public data providers</h2>
  <p>The 70 flagship replications pull live public macroeconomic and financial series from <strong>FRED</strong>, <strong>World Bank</strong>, <strong>IMF</strong>, <strong>BIS</strong>, and <strong>OWID</strong>, supplemented by Kenneth French, Robert Shiller, and Jordà-Schularick-Taylor Macrohistory datasets.</p>
</section>
<section>
  <h2>Audit rubric, verdict thresholds &amp; epistemic limitations</h2>
  <p>Audit flags distinguish official publisher retractions and peer-reviewed coding errors from automated bibliographic checks and methodological risks. Pre-1995 classics are exempt from DOI resolution penalties.</p>
</section>
<section>
  <h2>Bulk CSV &amp; JSON downloads</h2>
  <ul>
    <li><a href="/data/downloads/corpus-1000.csv">corpus-1000.csv</a> &middot; <a href="/data/downloads/corpus-1000.json">corpus-1000.json</a></li>
    <li><a href="/data/downloads/audit-flags.csv">audit-flags.csv</a> &middot; <a href="/data/downloads/audit-flags.json">audit-flags.json</a></li>
    <li><a href="/data/downloads/replications-70.csv">replications-70.csv</a> &middot; <a href="/data/downloads/replications-70.json">replications-70.json</a></li>
    <li><a href="/data/downloads/manifest.json">manifest.json (SHA-256 checksums)</a></li>
  </ul>
</section>
"""
        return self._layout("Methodology & Bulk Downloads", "Audit rubric, verdict thresholds, live public data providers, and bulk CSV/JSON download center.", body)
