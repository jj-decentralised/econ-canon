"""End-to-end M1 Top 1,000 Economics & Finance Corpus Acquisition Pipeline CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from anchor_papers import (
    COMPANION_AND_CLASSIC_SEED_DOIS,
    FLAGSHIP_ANCHORS,
    FlagshipAnchor,
    check_m3_config_alignment,
)
from config import (
    CORE_43_ISSNS,
    CORPUS_OUTPUT_PATH,
    CROSSREF_BIB_CONCURRENCY,
    CROSSREF_JOURNAL_CONCURRENCY,
    DEFAULT_REFERENCE_YEAR,
    HTTP_CACHE_PATH,
    MANIFEST_OUTPUT_PATH,
    OPENALEX_CONCURRENCY,
    PIPELINE_VERSION,
    REPO_ROOT,
    SCHEMA_VERSION,
    TOP_44_ISSNS_ORDERED,
)
from dedup import (
    deduplicate_candidates,
    filter_eligible_candidates,
    select_and_build_corpus,
)
from enrich_openalex import enrich_candidates_openalex
from fetch_crossref import (
    fetch_crossref_work,
    fetch_nber_working_papers,
    fetch_top_journals,
    resolve_repec_batch,
)
from fetch_repec import (
    RepecClusterItem,
    fetch_repec_journal_if,
    fetch_repec_top_items,
)
from http_cache import PoliteHttpClient, SQLiteHttpCache
from models import (
    CandidatePaper,
    CorpusManifest,
    FlagshipAnchorSummary,
    FunnelCounts,
    QualityMetrics,
    RawCorpusPaper,
)
from normalize import (
    SLUG_STOPWORDS,
    clean_title,
    extract_ascii_surname,
    fold_ascii,
    normalize_doi,
)

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _title_tokens(title: str) -> set[str]:
    folded = fold_ascii(clean_title(title)).lower().replace("'", "")
    return {tok for tok in re.findall(r"[a-z0-9]+", folded) if tok not in SLUG_STOPWORDS}


def _repec_first_surname(authors_raw: str) -> str:
    s = (authors_raw or "").strip()
    if not s:
        return ""
    first_seg = re.split(r"\s*&\s*|\s+and\s+|;\s*", s, maxsplit=1)[0].strip()
    if "," in first_seg:
        left = first_seg.split(",", 1)[0].strip()
        if " " not in left and left:
            return re.sub(r"[^a-z0-9-]", "", fold_ascii(left).lower())
        first_seg = left
    return extract_ascii_surname(first_seg)


def _match_repec_locally(
    repec_items: list[RepecClusterItem],
    candidates_by_doi: dict[str, CandidatePaper],
) -> tuple[set[str], list[dict[str, Any]]]:
    """Attach IDEAS/RePEc metadata locally to Stage A1/A2 candidates; return unmatched items."""
    by_nber: dict[str, list[str]] = {}
    by_surname: dict[str, list[tuple[str, set[str]]]] = {}

    for doi in sorted(candidates_by_doi):
        cand = candidates_by_doi[doi]
        if cand.nber_wp_id:
            by_nber.setdefault(cand.nber_wp_id.lower(), []).append(doi)
        if cand.authors:
            toks = _title_tokens(cand.title)
            if len(toks) >= 2:
                seen_snames: set[str] = set()
                for author in cand.authors[:5]:
                    sname = extract_ascii_surname(author.name)
                    if sname and sname not in seen_snames:
                        seen_snames.add(sname)
                        by_surname.setdefault(sname, []).append((doi, toks))

    matched_dois: set[str] = set()
    unmatched_for_bib: list[dict[str, Any]] = []

    for item in repec_items:
        q_toks = _title_tokens(item.title)
        matched_doi: str | None = None

        # Strategy 1: Embedded NBER WP ID match
        if item.nber_wp_id and item.nber_wp_id.lower() in by_nber:
            for cand_doi in by_nber[item.nber_wp_id.lower()]:
                c_toks = _title_tokens(candidates_by_doi[cand_doi].title)
                if not q_toks or not c_toks:
                    matched_doi = cand_doi
                    break
                jacc = len(q_toks & c_toks) / len(q_toks | c_toks)
                if jacc >= 0.50:
                    matched_doi = cand_doi
                    break

        # Strategy 2: First author surname + title Jaccard >= 0.85
        if matched_doi is None and len(q_toks) >= 3:
            sname = _repec_first_surname(item.authors_raw)
            best_jacc = 0.0
            for cand_doi, c_toks in by_surname.get(sname, ()):
                inter = len(q_toks & c_toks)
                if inter == 0:
                    continue
                jacc = inter / len(q_toks | c_toks)
                if jacc >= 0.85 and jacc > best_jacc:
                    best_jacc = jacc
                    matched_doi = cand_doi

        if matched_doi is not None:
            matched_dois.add(matched_doi)
            existing = candidates_by_doi[matched_doi]
            candidates_by_doi[matched_doi] = existing.model_copy(
                update={
                    "repec_handle": existing.repec_handle or item.repec_handle,
                    "repec_series": existing.repec_series or item.series_key,
                    "repec_prefix": existing.repec_prefix or item.prefix,
                    "repec_title": existing.repec_title or item.title,
                    "repec_authors_raw": existing.repec_authors_raw or item.authors_raw,
                    "journal_repec": existing.journal_repec or (item.series_name or None),
                    "year_repec": existing.year_repec or item.year,
                    "citations_repec": max(existing.citations_repec or 0, item.repec_citations),
                    "nber_wp_id": existing.nber_wp_id or item.nber_wp_id,
                    "sources_matched": sorted({*existing.sources_matched, "repec"}),
                }
            )
        else:
            unmatched_for_bib.append(
                {
                    "rank": item.rank,
                    "title": item.title,
                    "authors_raw": item.authors_raw,
                    "series_name": item.series_name,
                    "series_key": item.series_key,
                    "prefix": item.prefix,
                    "year": item.year,
                    "repec_handle": item.repec_handle,
                    "repec_citations": item.repec_citations,
                    "nber_wp_id": item.nber_wp_id,
                }
            )

    return matched_dois, unmatched_for_bib


def _merge_same_doi(existing: CandidatePaper, incoming: CandidatePaper) -> CandidatePaper:
    """Fast deterministic pre-OpenAlex merge when two stages discover the exact same DOI."""
    merged, _ = deduplicate_candidates([existing, incoming])
    return merged[0]


def _prioritize_for_openalex(
    candidates_by_doi: dict[str, CandidatePaper],
    *,
    anchor_dois: set[str],
    seed_dois: set[str],
    repec_priority_dois: set[str],
    journal_results_by_issn: dict[str, list[CandidatePaper]],
    max_openalex: int,
) -> list[CandidatePaper]:
    """Select prioritized unique DOIs for Stage A4 OpenAlex 0-credit enrichment."""
    chosen_order: list[str] = []
    chosen_set: set[str] = set()

    def _add(doi: str) -> None:
        if doi in candidates_by_doi and doi not in chosen_set:
            chosen_set.add(doi)
            chosen_order.append(doi)

    # Priority 0: All flagship anchors + companion/classic seeds
    for doi in sorted(anchor_dois):
        _add(doi)
    for doi in sorted(seed_dois):
        _add(doi)

    # Priority 1: All IDEAS/RePEc matched & resolved DOIs (descending RePEc citations)
    repec_sorted = sorted(
        (d for d in repec_priority_dois if d in candidates_by_doi),
        key=lambda d: (-(candidates_by_doi[d].citations_repec or 0), d),
    )
    for doi in repec_sorted:
        _add(doi)

    # Priority 2: Top 25 Crossref-cited works from each Core-43 journal
    for issn in sorted(CORE_43_ISSNS):
        j_cands = journal_results_by_issn.get(issn, [])
        j_sorted = sorted(
            j_cands,
            key=lambda c: (-(c.citations_crossref or 0), c.doi),
        )
        for c in j_sorted[:25]:
            if len(chosen_order) >= max_openalex:
                break
            _add(c.doi)

    # Priority 3: Remaining candidates sorted descending by Crossref citations
    remaining = sorted(
        (d for d in candidates_by_doi if d not in chosen_set),
        key=lambda d: (
            -(candidates_by_doi[d].citations_crossref or 0),
            -(candidates_by_doi[d].citations_repec or 0),
            d,
        ),
    )
    for doi in remaining:
        if len(chosen_order) >= max_openalex:
            break
        _add(doi)

    return [candidates_by_doi[d] for d in chosen_order]


def run_pipeline(
    *,
    output_path: Path = CORPUS_OUTPUT_PATH,
    manifest_path: Path = MANIFEST_OUTPUT_PATH,
    cache_path: Path = HTTP_CACHE_PATH,
    target_size: int = 1000,
    reference_year: int = DEFAULT_REFERENCE_YEAR,
    issns: tuple[str, ...] = TOP_44_ISSNS_ORDERED,
    journal_rows: int = 100,
    nber_pages: int = 3,
    nber_rows: int = 200,
    max_repec_rank: int = 1500,
    max_repec_bib_calls: int = 600,
    max_openalex: int = 2200,
    anchors: tuple[FlagshipAnchor, ...] = FLAGSHIP_ANCHORS,
    companion_seed_dois: tuple[str, ...] = COMPANION_AND_CLASSIC_SEED_DOIS,
    enable_mode_b: bool = False,
    httpx_client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    disable_rate_limit: bool = False,
    stage_callback: Callable[[str], None] | None = None,
    stop_after: str = "all",
) -> tuple[list[RawCorpusPaper], CorpusManifest | None]:
    """Execute Stages A0->A5 and atomically write corpus_1000.json + corpus_manifest.json."""

    def _log_stage(msg: str) -> None:
        logger.info(msg)
        if stage_callback:
            stage_callback(msg)

    t_start = time.monotonic()
    run_started_at = _utc_now_iso()

    m3_check = check_m3_config_alignment()
    _log_stage(f"Stage A0 start: M3 config alignment check = {m3_check}")

    cache = SQLiteHttpCache(cache_path)
    client = PoliteHttpClient(
        cache=cache,
        httpx_client=httpx_client,
        sleep_fn=sleep_fn,
        disable_rate_limit=disable_rate_limit,
    )

    try:
        # ------------------------------------------------------------------
        # Stage A1: Crossref Top-44 Journals
        # ------------------------------------------------------------------
        _log_stage(f"Stage A1 start: Fetching top {journal_rows} Crossref works across {len(issns)} Print ISSNs")
        journal_results_by_issn, crossref_journals_raw = fetch_top_journals(
            client,
            issns=issns,
            rows=journal_rows,
            max_workers=CROSSREF_JOURNAL_CONCURRENCY,
        )
        candidates_by_doi: dict[str, CandidatePaper] = {}
        for issn in issns:
            for cand in journal_results_by_issn.get(issn, []):
                if cand.doi in candidates_by_doi:
                    candidates_by_doi[cand.doi] = _merge_same_doi(candidates_by_doi[cand.doi], cand)
                else:
                    candidates_by_doi[cand.doi] = cand
        _log_stage(
            f"Stage A1 complete: {crossref_journals_raw} raw Crossref journal items -> "
            f"{len(candidates_by_doi)} unique DOIs"
        )

        # ------------------------------------------------------------------
        # Stage A2: Crossref NBER Working Papers (10.3386)
        # ------------------------------------------------------------------
        _log_stage(f"Stage A2 start: Fetching top {nber_pages * nber_rows} Crossref NBER working papers")
        nber_cands, crossref_nber_raw = fetch_nber_working_papers(
            client, pages=nber_pages, rows=nber_rows
        )
        for cand in nber_cands:
            if cand.doi in candidates_by_doi:
                candidates_by_doi[cand.doi] = _merge_same_doi(candidates_by_doi[cand.doi], cand)
            else:
                candidates_by_doi[cand.doi] = cand
        _log_stage(
            f"Stage A2 complete: {crossref_nber_raw} raw NBER items -> "
            f"{len(candidates_by_doi)} cumulative unique DOIs"
        )

        # ------------------------------------------------------------------
        # Stage A3a: IDEAS/RePEc Journal IFs & Top Items (Cluster Unwrapped)
        # ------------------------------------------------------------------
        _log_stage("Stage A3a start: Fetching IDEAS/RePEc top.journals.simple.html & top.item.nbcites.html")
        repec_if_maps = fetch_repec_journal_if(client)
        repec_items, repec_items_raw, repec_items_after_filter = fetch_repec_top_items(
            client, max_rank=max_repec_rank
        )
        repec_local_matched_dois, unmatched_repec = _match_repec_locally(
            repec_items, candidates_by_doi
        )
        _log_stage(
            f"Stage A3a complete: {repec_if_maps.rows_parsed} RePEc journals, "
            f"{repec_items_raw} raw items ({repec_items_after_filter} /a/+/p/ unwrapped), "
            f"{len(repec_items)} in top-{max_repec_rank}, {len(repec_local_matched_dois)} locally matched, "
            f"{len(unmatched_repec)} queued for Stage A3b bib resolution"
        )

        # ------------------------------------------------------------------
        # Stage A3b: Crossref Bibliographic DOI Resolution for Unmatched RePEc
        # ------------------------------------------------------------------
        _log_stage(
            f"Stage A3b start: Resolving up to {min(len(unmatched_repec), max_repec_bib_calls)} "
            f"unmatched IDEAS/RePEc items via Crossref bibliographic search"
        )
        def _bib_progress(done: int, total: int) -> None:
            _log_stage(f"Stage A3b progress: {done}/{total} Crossref bib queries checked")

        resolved_repec_cands = resolve_repec_batch(
            client,
            unmatched_repec,
            max_calls=max_repec_bib_calls,
            max_workers=CROSSREF_BIB_CONCURRENCY,
            progress_callback=_bib_progress,
            progress_every=100,
        )
        resolved_repec_cands.sort(key=lambda c: (c.doi, c.repec_handle or ""))
        repec_priority_dois: set[str] = set(repec_local_matched_dois)
        for cand in resolved_repec_cands:
            repec_priority_dois.add(cand.doi)
            if cand.doi in candidates_by_doi:
                candidates_by_doi[cand.doi] = _merge_same_doi(candidates_by_doi[cand.doi], cand)
            else:
                candidates_by_doi[cand.doi] = cand
        _log_stage(
            f"Stage A3b complete: {len(resolved_repec_cands)} RePEc classics resolved with high-precision DOIs"
        )

        # ------------------------------------------------------------------
        # Stage A0b: Seed 70 Flagship Anchors + Companion/Classic DOIs
        # ------------------------------------------------------------------
        anchor_dois = {a.doi.lower() for a in anchors}
        seed_dois = {d.lower() for d in companion_seed_dois if d.lower() not in anchor_dois}
        missing_cr_dois = sorted((anchor_dois | seed_dois) - set(candidates_by_doi.keys()))
        _log_stage(
            f"Stage A0b start: Backfilling Crossref single-DOI metadata for "
            f"{len(missing_cr_dois)} anchor/classic DOIs not yet in A1/A2/A3"
        )

        def _fetch_seed_cr(doi: str) -> tuple[str, CandidatePaper | None]:
            is_anchor = doi in anchor_dois
            return doi, fetch_crossref_work(
                client,
                doi,
                source_labels=["crossref", "anchor"] if is_anchor else ["crossref"],
                bypass_noise_filter=is_anchor,
            )

        with ThreadPoolExecutor(max_workers=CROSSREF_BIB_CONCURRENCY) as pool:
            futs = [pool.submit(_fetch_seed_cr, doi) for doi in missing_cr_dois]
            backfilled: list[tuple[str, CandidatePaper | None]] = [fut.result() for fut in as_completed(futs)]
        backfilled.sort(key=lambda pair: pair[0])

        for doi, cand in backfilled:
            if cand is not None:
                if doi in candidates_by_doi:
                    candidates_by_doi[doi] = _merge_same_doi(candidates_by_doi[doi], cand)
                else:
                    candidates_by_doi[doi] = cand

        # Ensure EVERY flagship anchor exists in candidates_by_doi with explicit metadata
        for anchor in anchors:
            d = anchor.doi.lower()
            existing = candidates_by_doi.get(d)
            alt_list = [anchor.oa_doi_alias] if anchor.oa_doi_alias else []
            if existing is None:
                candidates_by_doi[d] = CandidatePaper(
                    doi=d,
                    alt_dois=alt_list,
                    openalex_id=anchor.openalex_id,
                    year_anchor_expected=anchor.expected_year,
                    nber_wp_id=anchor.nber_wp_id,
                    flagship_replication_ids=[anchor.rep_id],
                    anchor_canonical_doi=d,
                    sources_matched=["anchor"],
                )
            else:
                candidates_by_doi[d] = existing.model_copy(
                    update={
                        "alt_dois": list(dict.fromkeys([*existing.alt_dois, *alt_list])),
                        "openalex_id": existing.openalex_id or anchor.openalex_id,
                        "year_anchor_expected": existing.year_anchor_expected or anchor.expected_year,
                        "nber_wp_id": existing.nber_wp_id or anchor.nber_wp_id,
                        "flagship_replication_ids": sorted(
                            {*existing.flagship_replication_ids, anchor.rep_id}
                        ),
                        "anchor_canonical_doi": d,
                        "sources_matched": sorted({*existing.sources_matched, "anchor"}),
                    }
                )

        # Ensure any companion seed whose Crossref returned 404 still doesn't crash; skip missing
        for d in sorted(seed_dois):
            if d not in candidates_by_doi:
                norm = normalize_doi(d)
                if norm:
                    candidates_by_doi[norm] = CandidatePaper(doi=norm, sources_matched=["crossref"])

        if stop_after == "discovery":
            _log_stage(
                f"Discovery warm-up complete ({len(candidates_by_doi)} unique DOIs cached; stopping before Stage A4 as requested)"
            )
            return [], None

        # ------------------------------------------------------------------
        # Stage A4: OpenAlex 0-Credit Single-DOI Enrichment
        # ------------------------------------------------------------------
        to_enrich = _prioritize_for_openalex(
            candidates_by_doi,
            anchor_dois=anchor_dois,
            seed_dois=seed_dois,
            repec_priority_dois=repec_priority_dois,
            journal_results_by_issn=journal_results_by_issn,
            max_openalex=max_openalex,
        )
        _log_stage(
            f"Stage A4 start: Enriching {len(to_enrich)} prioritized unique DOIs via "
            f"OpenAlex 0-credit single-entity endpoint (conc={OPENALEX_CONCURRENCY})"
        )

        def _oa_progress(done: int, total: int) -> None:
            _log_stage(f"Stage A4 progress: {done}/{total} OpenAlex works enriched")

        enriched_candidates = enrich_candidates_openalex(
            client,
            to_enrich,
            max_workers=OPENALEX_CONCURRENCY,
            progress_callback=_oa_progress,
            progress_every=250,
            enable_mode_b=enable_mode_b,
        )
        _log_stage(f"Stage A4 complete: {len(enriched_candidates)} enriched candidates ready for Stage A5")

        # ------------------------------------------------------------------
        # Stage A5: 3-Pass Dedup, Exclusion Filter, Exact Top-N & Export
        # ------------------------------------------------------------------
        _log_stage("Stage A5 start: Running 3-pass deduplication, filtering, ranking & strict Pydantic validation")
        deduped, dedup_stats = deduplicate_candidates(enriched_candidates)
        eligible, filter_stats = filter_eligible_candidates(deduped)

        corpus = select_and_build_corpus(
            eligible,
            target_size=target_size,
            reference_year=reference_year,
            issn_to_if=repec_if_maps.issn_to_if,
            series_to_if=repec_if_maps.series_to_if,
            name_to_if=repec_if_maps.name_to_if,
        )

        # Verify critical invariants before writing
        expected_rep_ids = {a.rep_id for a in anchors}
        covered_rep_ids = {rid for paper in corpus for rid in paper.flagship_replication_ids}
        missing_rep_ids = sorted(expected_rep_ids - covered_rep_ids)
        unique_anchor_papers = sum(1 for p in corpus if p.flagship_replication_ids)

        if len(corpus) != target_size:
            raise AssertionError(f"Expected {target_size} records, got {len(corpus)}")
        if len({p.slug for p in corpus}) != target_size:
            raise AssertionError("Duplicate slugs detected in final corpus")
        if len({p.doi for p in corpus}) != target_size:
            raise AssertionError("Duplicate DOIs detected in final corpus")
        if len({p.paper_id for p in corpus}) != target_size:
            raise AssertionError("Duplicate paper_ids detected in final corpus")
        if missing_rep_ids:
            raise AssertionError(f"Missing flagship anchor replication IDs: {missing_rep_ids}")

        # Atomic write of corpus_1000.json
        corpus_dicts = [paper.model_dump(mode="json") for paper in corpus]
        corpus_bytes = (
            json.dumps(corpus_dicts, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        _atomic_write_bytes(output_path, corpus_bytes)

        output_sha256 = hashlib.sha256(corpus_bytes).hexdigest()
        output_bytes = len(corpus_bytes)

        # Compute quality metrics
        oa_cites_list = [p.citations.openalex for p in corpus]
        field_counts = dict(sorted(Counter(p.field for p in corpus).items()))
        decade_counts = dict(sorted(Counter(p.decade for p in corpus).items()))
        with_oa_id = sum(1 for p in corpus if p.paper_id.startswith("W"))
        with_cr_fallback = sum(1 for p in corpus if p.paper_id.startswith("CR-"))

        quality = QualityMetrics(
            with_openalex_id=with_oa_id,
            with_crossref_fallback_id=with_cr_fallback,
            with_abstract=sum(1 for p in corpus if p.abstract is not None),
            with_nber_wp_id=sum(1 for p in corpus if p.nber_wp_id is not None),
            with_repec_handle=sum(1 for p in corpus if p.repec_handle is not None),
            retracted_oa_count=sum(1 for p in corpus if p.is_retracted_oa),
            pulled_oa_count=sum(1 for p in corpus if p.is_pulled_oa),
            citations_openalex_min=min(oa_cites_list) if oa_cites_list else 0,
            citations_openalex_median=round(float(statistics.median(oa_cites_list)), 2) if oa_cites_list else 0.0,
            citations_openalex_max=max(oa_cites_list) if oa_cites_list else 0,
            field_counts=field_counts,
            decade_counts=decade_counts,
        )

        funnel = FunnelCounts(
            anchors_seeded=len(anchors),
            companion_classics_seeded=len(seed_dois),
            crossref_journals_raw=crossref_journals_raw,
            crossref_nber_raw=crossref_nber_raw,
            repec_items_raw=repec_items_raw,
            repec_items_after_handle_filter=repec_items_after_filter,
            repec_classics_resolved=len(resolved_repec_cands),
            pre_dedup_candidates=dedup_stats.pre_dedup_candidates,
            pass1_doi_merges=dedup_stats.pass1_doi_merges,
            pass2_openalex_wid_merges=dedup_stats.pass2_openalex_wid_merges,
            pass3_fuzzy_merges=dedup_stats.pass3_fuzzy_merges,
            post_dedup_unique=dedup_stats.post_dedup_unique,
            excluded_total=filter_stats.excluded_total,
            excluded_by_reason=dict(sorted(filter_stats.excluded_by_reason.items())),
            eligible_pool=filter_stats.eligible_pool,
            final_corpus_count=len(corpus),
        )

        run_completed_at = _utc_now_iso()
        duration_seconds = round(time.monotonic() - t_start, 2)
        mode = "mode_b_openalex_key" if (enable_mode_b and os.environ.get("OPENALEX_API_KEY")) else "mode_a_keyless"

        try:
            output_file_str = output_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            output_file_str = str(output_path)

        manifest = CorpusManifest(
            pipeline_version=PIPELINE_VERSION,
            schema_version=SCHEMA_VERSION,
            mode=mode,
            reference_year=reference_year,
            run_started_at=run_started_at,
            run_completed_at=run_completed_at,
            duration_seconds=duration_seconds,
            output_file=output_file_str,
            output_sha256=output_sha256,
            output_bytes=output_bytes,
            corpus_count=len(corpus),
            flagship_anchors=FlagshipAnchorSummary(
                expected=len(expected_rep_ids),
                covered=len(covered_rep_ids),
                unique_anchor_papers=unique_anchor_papers,
                missing_ids=missing_rep_ids,
            ),
            providers=client.get_provider_stats(),
            funnel_counts=funnel,
            quality_metrics=quality,
        )

        manifest_bytes = (
            json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        _atomic_write_bytes(manifest_path, manifest_bytes)

        _log_stage(
            f"Stage A5 complete in {duration_seconds:.2f}s: wrote {len(corpus)} records "
            f"({output_bytes:,} B, sha256={output_sha256[:16]}...), "
            f"anchors={len(covered_rep_ids)}/{len(expected_rep_ids)}"
        )
        return corpus, manifest
    finally:
        client.close()
        cache.close()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run M1 Top 1,000 Economics & Finance Corpus Acquisition Pipeline."
    )
    parser.add_argument("--output", type=Path, default=CORPUS_OUTPUT_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_OUTPUT_PATH)
    parser.add_argument("--cache", type=Path, default=HTTP_CACHE_PATH)
    parser.add_argument("--target-size", type=int, default=1000)
    parser.add_argument("--reference-year", type=int, default=DEFAULT_REFERENCE_YEAR)
    parser.add_argument("--journal-rows", type=int, default=100)
    parser.add_argument("--nber-pages", type=int, default=3)
    parser.add_argument("--max-repec-rank", type=int, default=1500)
    parser.add_argument("--max-repec-bib", type=int, default=600)
    parser.add_argument("--max-openalex", type=int, default=2200)
    parser.add_argument("--enable-mode-b", action="store_true")
    parser.add_argument("--progress-log", type=Path, default=None)
    parser.add_argument("--stop-after", choices=("discovery", "all"), default="all")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    logging.Formatter.converter = time.gmtime
    args = _build_arg_parser().parse_args(argv)

    def _cb(msg: str) -> None:
        if args.progress_log is not None:
            ts = _utc_now_iso()
            with args.progress_log.open("a", encoding="utf-8") as fh:
                fh.write(f"- `{ts}`: {msg}\n")

    _, manifest = run_pipeline(
        output_path=args.output,
        manifest_path=args.manifest,
        cache_path=args.cache,
        target_size=args.target_size,
        reference_year=args.reference_year,
        journal_rows=args.journal_rows,
        nber_pages=args.nber_pages,
        max_repec_rank=args.max_repec_rank,
        max_repec_bib_calls=args.max_repec_bib,
        max_openalex=args.max_openalex,
        enable_mode_b=args.enable_mode_b,
        stage_callback=_cb if args.progress_log is not None else None,
        stop_after=args.stop_after,
    )
    if manifest is None:
        print("M1 DISCOVERY WARM-UP COMPLETE (cached in SQLite).")
        return 0
    print(
        f"M1 COMPLETE: {manifest.corpus_count} papers | "
        f"anchors {manifest.flagship_anchors.covered}/{manifest.flagship_anchors.expected} | "
        f"sha256={manifest.output_sha256} | duration={manifest.duration_seconds}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
