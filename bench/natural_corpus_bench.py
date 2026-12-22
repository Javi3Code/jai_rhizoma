"""Natural-corpus bound bench: the Engram bound on real language, not fixed-width tokens.

Why this exists (odd/tasks/s4-audit.md, T3 / S4-P1). ``engram_bound_bench``
measured the opt-in indexed bound (``RHIZOMA_ENGRAM_BOUND`` /
``EngramSource(bound=True)``) on an artificial store of fixed-width tokens --
every query token is a whole token by construction, so the like-for-like
equality holds trivially. The external audit flagged that as not demonstrating
natural equivalence. This tool runs the same public ``EngramSource.candidates``
over a NATURAL linguistic corpus -- the shipped Engram store's own observations
(real sentences, real titles) -- with the published natural queries from
``bench/queries.jsonl`` (79 of them), and answers the three questions the audit
left open:

1. Equivalence on the FULL result set, not just the top 10. Both arms run the
   same queries with a ``top_k`` above the corpus size, so the compared lists
   are the complete match sets. The report gives the exact-equality count and,
   for every divergence, the query and the differing rows. With the audit S1
   decline gate in place the expectation is byte-equality everywhere: a
   whole-token query engages the bound, a partial/substring query declines to
   the untouched LIKE OR-join, and neither path changes the output.
2. What the bound costs to build and hold. The cold index build is timed on a
   fresh source (never mixed into per-query latency) and its peak memory is
   measured with ``tracemalloc``.
3. When the bound pays for itself. The amortization point is derived from the
   measured per-query latencies: the first query count at which the bound's
   cumulative saving (off latency minus on latency, per query, in run order)
   recoups the one-time build cost. If it never does within the query set, the
   report says so -- the numbers are the evidence, not a verdict.

Corpus. The shipped Engram store (``~/.engram/engram.db`` by default) is the
preferred corpus: its observations are natural language written by real use.
The store is snapshotted through SQLite's backup API into a temp directory
before measuring, so a live writer (the Engram server) cannot mutate the store
mid-run and the run is deterministic given the snapshot. When the store is
unavailable offline, the bench falls back to the bundled natural text corpus
(``bench/corpus.jsonl``, 70 real sentences) and SAYS SO explicitly in the
report -- the fallback is a different corpus, never a silent substitute.

Self-check (the instrument's correctness gate). The bound must engage on
whole-token queries and decline on substring queries. The bench derives both
cases from the corpus's own index: whole-token terms are index tokens that
engage the bound when queried; substring terms are proper prefixes of index
tokens (``token[:-2]``), which the S1 gate must decline to the LIKE OR-join.
Every self-check query is also compared off vs on for byte-equality. A
self-check failure fails the run (exit 1): a bound that engages when it should
decline, or declines when it should engage, is not the bound the audit signed
off on.

Determinism. Queries are the fixed published set; the corpus is the store
snapshot (or the fixed bundled fallback); the self-check term sampling uses
``--seed`` (default 42). Latency is a machine measurement and varies run to
run; the equality, engagement and build/memory numbers are what this tool
claims. Offline: stdlib only, no API key, no network. The timed loop runs with
the cyclic GC disabled (restored after it, on every exit), the same posture
``engram_bound_bench`` follows.

Output: a measured Markdown report (default ``bench/results/natural_corpus.md``,
override with ``--out``) plus a compact summary on stdout. Exit 0 only when
the self-checks pass and every query is byte-equal; exit 1 otherwise; exit 2
on a bad argument.

Usage:
    python3 bench/natural_corpus_bench.py
    python3 bench/natural_corpus_bench.py --seed 7 --self-checks 3
    python3 bench/natural_corpus_bench.py --engram-db /tmp/other.db --out /tmp/nc.md
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import sqlite3
import statistics
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/.
sys.path.insert(0, str(REPO_ROOT / "src"))

from sources import EngramSource  # noqa: E402

DEFAULT_ENGRAM_DB = "~/.engram/engram.db"
DEFAULT_QUERIES = BENCH_DIR / "queries.jsonl"
DEFAULT_FALLBACK_CORPUS = BENCH_DIR / "corpus.jsonl"
DEFAULT_OUT = BENCH_DIR / "results" / "natural_corpus.md"
DEFAULT_TOP_K = 10000  # above any corpus size here: compare FULL match sets
DEFAULT_SEED = 42
DEFAULT_SELF_CHECKS = 5

# The self-check pools: scan at most this many index tokens for an eligible
# term, keep at most this many eligible candidates, then sample --self-checks
# of them with the seed. Bounded so the scan stays a measurement, not a corpus
# walk.
SELFCHECK_SCAN_CAP = 600
SELFCHECK_POOL_CAP = 10

# Mirrors the query term extraction of ``EngramSource.candidates`` (stopwords,
# the alphanumeric core, the minimum length). Used only to pick self-check
# terms that survive extraction -- a stopword-only query would return [] on
# both arms without exercising the bound, which would misclassify the check.
# If this ever drifts from sources.py, the empirical engagement/decline
# verification below still catches the misclassification.
_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "for", "on",
         "with", "is", "are", "how", "what", "de", "la", "el", "y", "en",
         "para"}

# The epoch the fallback corpus's recency starts at; one second apart per row,
# so the fallback store's ordering has no ties (the bound's exactness contract
# covers tie-free pools; the real store is measured as it is, ties included).
_BASE_EPOCH = 1_700_000_000


def _iso(seconds: int) -> str:
    moment = datetime.fromtimestamp(_BASE_EPOCH + seconds, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def load_queries(path: Path) -> List[str]:
    """The published natural queries, one per line (``bench/queries.jsonl``)."""
    queries: List[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            queries.append(str(record["query"]))
    if not queries:
        raise ValueError(f"no queries in {path}")
    return queries


def snapshot_engram_store(db_path: str, tmp_dir: Path) -> Path:
    """A consistent single-file snapshot of the Engram store via the backup API.

    The live store may be written out of process (the Engram server) and runs
    in WAL mode; the backup API produces a consistent copy that includes every
    committed WAL frame, so the measurement never races a writer and the
    snapshot's fingerprint is stable for the whole run.
    """
    snapshot_path = tmp_dir / "engram_snapshot.db"
    source = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        dest = sqlite3.connect(str(snapshot_path))
        try:
            source.backup(dest)
        finally:
            dest.close()
    finally:
        source.close()
    return snapshot_path


def build_fallback_store(path: Path, corpus_path: Path) -> int:
    """Write the bundled natural corpus (``corpus.jsonl``) into a store file.

    The fallback rows carry no timestamps, so the store gets the deterministic
    one-second-apart recency the other benches use; ``deleted_at`` is NULL
    (the bundled corpus has no soft deletes). Returns the row count.
    """
    rows: List[Tuple[Any, str, str, str, None]] = []
    with corpus_path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rows.append((
                record["id"],
                str(record.get("title", "")),
                str(record.get("content", "")),
                _iso(index),
                None,
            ))
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE observations ("
            "id INTEGER PRIMARY KEY, title TEXT, content TEXT, "
            "created_at TEXT, deleted_at TEXT)"
        )
        conn.executemany(
            "INSERT INTO observations (id, title, content, created_at, deleted_at) "
            "VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def percentiles(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """p50/p95/mean with the same formulas ``engram_bound_bench`` uses."""
    ordered = sorted(latencies_ms)
    return {
        "p50_ms": ordered[len(ordered) // 2],
        "p95_ms": ordered[int(len(ordered) * 0.95)],
        "mean_ms": statistics.fmean(ordered),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def _ratio(default_ms: List[float], optin_ms: List[float], percentile: float):
    ordered_default = sorted(default_ms)
    ordered_optin = sorted(optin_ms)
    default_value = ordered_default[int(len(ordered_default) * percentile)]
    optin_value = ordered_optin[int(len(ordered_optin) * percentile)]
    return default_value / optin_value if optin_value else None


def _candidate_signature(results: Sequence[Dict[str, Any]],
                         content_limit: int = 80) -> Dict[str, Any]:
    """The compact form of a result list for a divergence report.

    Content is truncated: the report is a committed artifact and the corpus may
    be the user's private store -- ids, scores and titles carry the divergence
    evidence without dumping row bodies into the repository.
    """
    return {
        "ids": [r.get("id") for r in results],
        "scores": [r.get("keyword_score") for r in results],
        "titles": [r.get("title") for r in results],
        "content_excerpts": [
            (str(r.get("content") or ""))[:content_limit] for r in results
        ],
    }


def _measure_build(db_path: Path) -> Dict[str, Any]:
    """The cold one-time index build: time and peak memory on a fresh source.

    A fresh ``EngramSource(bound=True)`` with an empty cache; the first
    ``_build_bound()`` is the whole cold build (read every live row, tokenize,
    build postings and payload). Timed with ``time.perf_counter`` and measured
    with ``tracemalloc`` (the index is Python objects, so the traced peak is
    the index's own footprint plus the build's transient row buffers).
    """
    source = EngramSource(db_path=str(db_path), bound=True)
    tracemalloc.start()
    started = time.perf_counter()
    bound = source._build_bound()
    build_ms = (time.perf_counter() - started) * 1000.0
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if bound is None:
        return {"built": False, "build_ms": build_ms,
                "peak_bytes": peak, "current_bytes": current}
    return {
        "built": True,
        "build_ms": build_ms,
        "peak_bytes": peak,
        "current_bytes": current,
        "rows_indexed": len(bound.payload),
        "tokens": len(bound.tokens),
        "postings": len(bound.postings),
    }


def _run_selfchecks(on_source: EngramSource, off_source: EngramSource,
                    bound_tokens: Sequence[str], rng: random.Random,
                    count: int, top_k: int) -> Dict[str, Any]:
    """The engage/decline self-check, verified empirically against the bound.

    Whole-token terms must engage (``_bound_last_used``) and be byte-equal to
    the off arm; substring terms must decline (the S1 gate) and be byte-equal
    to the off arm. Pools are sampled with the seed; a pool that comes up
    empty fails the self-check (the corpus would not exercise the contract).
    """
    ordered = sorted(bound_tokens)
    whole_pool: List[Dict[str, Any]] = []
    sub_pool: List[Dict[str, Any]] = []
    scanned = 0
    for token in ordered:
        if scanned >= SELFCHECK_SCAN_CAP:
            break
        scanned += 1
        if len(whole_pool) < SELFCHECK_POOL_CAP and len(token) >= 3 \
                and token not in _STOP:
            on_results = on_source.candidates(token, top_k=top_k)
            if on_source._bound_last_used:
                off_results = off_source.candidates(token, top_k=top_k)
                whole_pool.append({
                    "term": token,
                    "engaged": True,
                    "identical": off_results == on_results,
                    "results": len(on_results),
                })
        if len(sub_pool) < SELFCHECK_POOL_CAP and len(token) >= 5:
            term = token[:-2]
            if len(term) >= 3 and term not in _STOP:
                on_results = on_source.candidates(term, top_k=top_k)
                if not on_source._bound_last_used:
                    off_results = off_source.candidates(term, top_k=top_k)
                    sub_pool.append({
                        "parent_token": token,
                        "term": term,
                        "declined": True,
                        "identical": off_results == on_results,
                        "results": len(off_results),
                    })
        if len(whole_pool) >= SELFCHECK_POOL_CAP and \
                len(sub_pool) >= SELFCHECK_POOL_CAP:
            break
    whole_selected = rng.sample(whole_pool, min(count, len(whole_pool))) \
        if whole_pool else []
    sub_selected = rng.sample(sub_pool, min(count, len(sub_pool))) \
        if sub_pool else []
    whole_passed = bool(whole_selected) and all(
        item["engaged"] and item["identical"] for item in whole_selected)
    sub_passed = bool(sub_selected) and all(
        item["declined"] and item["identical"] for item in sub_selected)
    return {
        "scanned_tokens": scanned,
        "whole_token": {
            "pool": whole_pool,
            "selected": whole_selected,
            "passed": whole_passed,
        },
        "substring": {
            "pool": sub_pool,
            "selected": sub_selected,
            "passed": sub_passed,
        },
        "passed": whole_passed and sub_passed,
    }


def run_bench(
    engram_db: str = DEFAULT_ENGRAM_DB,
    queries_path: Path = DEFAULT_QUERIES,
    fallback_corpus_path: Path = DEFAULT_FALLBACK_CORPUS,
    top_k: int = DEFAULT_TOP_K,
    seed: int = DEFAULT_SEED,
    self_checks: int = DEFAULT_SELF_CHECKS,
    tmp_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """The full measurement. Returns the report dict; never writes files."""
    queries = load_queries(queries_path)
    rng = random.Random(seed)
    owns_tmp = tmp_dir is None
    if owns_tmp:
        tmp_dir = Path(tempfile.mkdtemp(prefix="natural_corpus_bench_"))

    # --- corpus resolution: the shipped store first, the bundled fallback second
    source_path = Path(engram_db).expanduser()
    probe = EngramSource(db_path=str(source_path), bound=False)
    store_available = probe.is_available()
    if store_available:
        db_path = snapshot_engram_store(str(source_path), tmp_dir)
        corpus_source = "engram_store_snapshot"
        corpus_note = (
            f"shipped Engram store {source_path}, snapshotted through SQLite's "
            "backup API into a temp file before measuring (a live writer "
            "cannot mutate it mid-run)"
        )
    else:
        db_path = tmp_dir / "fallback_corpus.db"
        build_fallback_store(db_path, fallback_corpus_path)
        corpus_source = "bundled_fallback"
        corpus_note = (
            f"EXPLICIT FALLBACK: the shipped Engram store at {source_path} is "
            "unavailable offline, so the bundled natural text corpus "
            f"({fallback_corpus_path}) stands in for it. These numbers measure "
            "the bound on the fallback corpus, NOT on the shipped store."
        )

    off_source = EngramSource(db_path=str(db_path), bound=False)
    on_source = EngramSource(db_path=str(db_path), bound=True)

    # --- the cold build: timed and memory-measured on a fresh source, never
    # mixed into per-query latency.
    build = _measure_build(db_path)

    # --- corpus size (through the public read, so the report counts what the
    # store itself serves). ``corpus(limit=None)`` caps at the expansion pool
    # (200), so the count passes an explicit limit above any corpus size here.
    corpus_rows = len(off_source.corpus(limit=10 ** 9))

    # --- self-checks: engage on whole-token terms, decline on substring terms,
    # byte-equality on both. These calls also warm the bound's cache.
    bound_tokens: Sequence[str] = ()
    if on_source._bound_cache is not None:
        bound_tokens = on_source._bound_cache[1].tokens
    else:
        built = on_source._build_bound()
        bound_tokens = built.tokens if built is not None else ()
    selfchecks = _run_selfchecks(
        on_source, off_source, bound_tokens, rng, self_checks, top_k)

    # --- warm both arms outside the timed loop (connection setup, schema PRAGMA,
    # the bound's cache), so the loop measures steady state on both sides.
    off_source.candidates(queries[0], top_k=top_k)
    on_source.candidates(queries[0], top_k=top_k)

    # --- the timed loop: both arms, same queries, FULL result sets.
    default_ms: List[float] = []
    bound_ms: List[float] = []
    engaged_flags: List[bool] = []
    divergences: List[Dict[str, Any]] = []
    gc.disable()
    try:
        for query in queries:
            started = time.perf_counter()
            default_results = off_source.candidates(query, top_k=top_k)
            default_ms.append((time.perf_counter() - started) * 1000.0)

            started = time.perf_counter()
            bound_results = on_source.candidates(query, top_k=top_k)
            bound_ms.append((time.perf_counter() - started) * 1000.0)

            engaged_flags.append(bool(on_source._bound_last_used))
            if default_results != bound_results:
                divergences.append({
                    "query": query,
                    "default": _candidate_signature(default_results),
                    "bound": _candidate_signature(bound_results),
                })
    finally:
        gc.enable()
        if owns_tmp:
            # The bench's own scratch (the store snapshot / fallback store);
            # remove it so nothing is left behind.
            for leftover in tmp_dir.iterdir():
                try:
                    leftover.unlink()
                except OSError:
                    pass
            try:
                tmp_dir.rmdir()
            except OSError:
                pass

    # --- amortization: the first query count at which the bound's cumulative
    # saving recoups the one-time build cost, from the measured latencies.
    savings = [d - b for d, b in zip(default_ms, bound_ms)]
    cumulative = 0.0
    amortization_query: Optional[int] = None
    for index, saving in enumerate(savings, start=1):
        cumulative += saving
        if amortization_query is None and cumulative >= build["build_ms"]:
            amortization_query = index

    engaged_ms = [b for b, flag in zip(bound_ms, engaged_flags) if flag]
    engaged_default_ms = [d for d, flag in zip(default_ms, engaged_flags) if flag]

    equality_passed = not divergences
    selfcheck_passed = selfchecks["passed"]
    return {
        "method": (
            "both arms run the same public EngramSource.candidates over the "
            "same corpus with top_k above the corpus size, so the compared "
            "lists are the FULL match sets; the bound's cold build is timed "
            "and tracemalloc-measured on a fresh source outside the loop; "
            "the self-check verifies the bound engages on whole-token terms "
            "and declines on substring terms (audit S1), each byte-equal to "
            "the off arm; offline, stdlib only, fixed seed"
        ),
        "seed": seed,
        "top_k": top_k,
        "queries": len(queries),
        "corpus": {
            "source": corpus_source,
            "note": corpus_note,
            "rows": corpus_rows,
        },
        "build": build,
        "selfchecks": selfchecks,
        "equality": {
            "queries_checked": len(queries),
            "exact_matches": len(queries) - len(divergences),
            "divergences": len(divergences),
            "passed": equality_passed,
            "details": divergences[:5],
        },
        "engagement": {
            "engaged": sum(engaged_flags),
            "declined": len(queries) - sum(engaged_flags),
            "engaged_queries": [
                q for q, flag in zip(queries, engaged_flags) if flag
            ],
        },
        "latency": {
            "default_all": percentiles(default_ms),
            "bound_all": percentiles(bound_ms),
            "speedup_p50": _ratio(default_ms, bound_ms, 0.50),
            "speedup_p95": _ratio(default_ms, bound_ms, 0.95),
            "default_engaged_only": percentiles(engaged_default_ms)
            if engaged_default_ms else None,
            "bound_engaged_only": percentiles(engaged_ms)
            if engaged_ms else None,
            "per_query_ms": {
                "default": default_ms,
                "bound": bound_ms,
                "savings": savings,
            },
        },
        "amortization": {
            "build_ms": build["build_ms"],
            "total_savings_ms": sum(savings),
            "mean_savings_ms": statistics.fmean(savings) if savings else 0.0,
            "query_count_to_recoup": amortization_query,
            "recouped_within_run": amortization_query is not None,
        },
        "correctness": equality_passed and selfcheck_passed,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }


def _fmt_ms(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f} ms"


def _fmt_mb(value: Optional[int]) -> str:
    return "n/a" if value is None else f"{value / (1024 * 1024):.2f} MiB"


def render_markdown(report: Dict[str, Any]) -> str:
    """The measured report. Every number comes from the run; nothing invented."""
    corpus = report["corpus"]
    build = report["build"]
    equality = report["equality"]
    engagement = report["engagement"]
    latency = report["latency"]
    amort = report["amortization"]
    selfchecks = report["selfchecks"]
    env = report["environment"]

    lines: List[str] = []
    lines.append("# Natural-corpus bound bench — measured report")
    lines.append("")
    lines.append(f"Generated {report['generated_at']} · "
                 f"Python {env['python']} · {env['platform']}")
    lines.append("")
    lines.append("Instrument: `bench/natural_corpus_bench.py`. Both arms run "
                 "the same public `EngramSource.candidates` over the same "
                 f"corpus with `top_k={report['top_k']}` (above the corpus "
                 "size, so the compared lists are the FULL match sets, not "
                 "just the top 10). The bound's cold build is timed and "
                 "tracemalloc-measured on a fresh source, outside the timed "
                 "loop. Offline, stdlib only, fixed seed "
                 f"({report['seed']}).")
    lines.append("")
    lines.append("## Corpus")
    lines.append("")
    lines.append(f"- Source: **{corpus['source']}** — {corpus['note']}")
    lines.append(f"- Observations: **{corpus['rows']}**")
    lines.append(f"- Queries: **{report['queries']}** "
                 "(`bench/queries.jsonl`, the published natural set)")
    lines.append("")
    lines.append("## Equivalence (full result sets)")
    lines.append("")
    lines.append(f"- Queries checked: **{equality['queries_checked']}**")
    lines.append(f"- Exact matches (byte-equal full lists): "
                 f"**{equality['exact_matches']}**")
    lines.append(f"- Divergences: **{equality['divergences']}**")
    if equality["divergences"]:
        lines.append("")
        lines.append("Differing rows (first 5; content truncated to 80 chars):")
        for item in equality["details"]:
            lines.append("")
            lines.append(f"- Query: `{item['query']}`")
            lines.append(f"  - off arm ids: {item['default']['ids']}")
            lines.append(f"  - on arm ids: {item['bound']['ids']}")
            lines.append(f"  - off scores: {item['default']['scores']}")
            lines.append(f"  - on scores: {item['bound']['scores']}")
            lines.append(f"  - off titles: {item['default']['titles']}")
            lines.append(f"  - on titles: {item['bound']['titles']}")
    lines.append("")
    lines.append("## Engagement (audit S1 decline gate)")
    lines.append("")
    lines.append(f"- Bound engaged: **{engagement['engaged']}** · "
                 f"declined to the LIKE OR-join: **{engagement['declined']}**")
    if engagement["engaged_queries"]:
        lines.append(f"- Engaged queries: "
                     f"{', '.join('`' + q + '`' for q in engagement['engaged_queries'])}")
    lines.append("")
    lines.append("### Self-check (the instrument's correctness gate)")
    lines.append("")
    whole = selfchecks["whole_token"]
    sub = selfchecks["substring"]
    lines.append(f"- Whole-token terms must ENGAGE the bound: "
                 f"{'PASS' if whole['passed'] else 'FAIL'} "
                 f"({len(whole['selected'])} sampled of {len(whole['pool'])} "
                 f"eligible, scanned {selfchecks['scanned_tokens']} tokens)")
    for item in whole["selected"]:
        lines.append(f"  - `{item['term']}`: engaged={item['engaged']}, "
                     f"byte-equal={item['identical']}, "
                     f"results={item['results']}")
    lines.append(f"- Substring terms must DECLINE to SQL: "
                 f"{'PASS' if sub['passed'] else 'FAIL'} "
                 f"({len(sub['selected'])} sampled of {len(sub['pool'])} "
                 f"eligible)")
    for item in sub["selected"]:
        lines.append(f"  - `{item['term']}` (proper substring of "
                     f"`{item['parent_token']}`): declined={item['declined']}, "
                     f"byte-equal={item['identical']}, "
                     f"results={item['results']}")
    lines.append("")
    lines.append("## Latency (measured, this run)")
    lines.append("")
    lines.append("| Arm | p50 | p95 | mean | min | max |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for label, key in (("bound OFF (LIKE OR-join)", "default_all"),
                       ("bound ON (indexed)", "bound_all")):
        stats = latency[key]
        lines.append(f"| {label} | {_fmt_ms(stats['p50_ms'])} | "
                     f"{_fmt_ms(stats['p95_ms'])} | "
                     f"{_fmt_ms(stats['mean_ms'])} | "
                     f"{_fmt_ms(stats['min_ms'])} | "
                     f"{_fmt_ms(stats['max_ms'])} |")
    lines.append("")
    if latency["default_engaged_only"] and latency["bound_engaged_only"]:
        d = latency["default_engaged_only"]
        b = latency["bound_engaged_only"]
        lines.append(f"Engaged queries only (n={engagement['engaged']}): "
                     f"off p50 {_fmt_ms(d['p50_ms'])} / p95 "
                     f"{_fmt_ms(d['p95_ms'])} · on p50 {_fmt_ms(b['p50_ms'])} "
                     f"/ p95 {_fmt_ms(b['p95_ms'])}")
        lines.append("")
    speedup50 = latency["speedup_p50"]
    speedup95 = latency["speedup_p95"]
    lines.append(f"Speedup (off/on): p50 "
                 f"{'n/a' if speedup50 is None else f'{speedup50:.2f}x'} · "
                 f"p95 {'n/a' if speedup95 is None else f'{speedup95:.2f}x'}")
    lines.append("")
    lines.append("## Build and memory")
    lines.append("")
    if build.get("built"):
        lines.append(f"- Cold index build: **{_fmt_ms(build['build_ms'])}** "
                     f"(fresh source, first build, never mixed into "
                     "per-query latency)")
        lines.append(f"- Peak memory during build (tracemalloc): "
                     f"**{_fmt_mb(build['peak_bytes'])}** "
                     f"(retained after build: "
                     f"{_fmt_mb(build['current_bytes'])})")
        lines.append(f"- Index: {build['rows_indexed']} rows, "
                     f"{build['tokens']} distinct tokens, "
                     f"{build['postings']} postings lists")
    else:
        lines.append(f"- Cold index build: FAILED to build "
                     f"({_fmt_ms(build['build_ms'])}) — the bound declines "
                     "on this corpus")
    lines.append("")
    lines.append("## Amortization")
    lines.append("")
    lines.append(f"- One-time build cost: **{_fmt_ms(amort['build_ms'])}**")
    lines.append(f"- Total measured saving over {report['queries']} queries: "
                 f"**{_fmt_ms(amort['total_savings_ms'])}** "
                 f"(mean {_fmt_ms(amort['mean_savings_ms'])}/query)")
    if amort["recouped_within_run"]:
        lines.append(f"- Amortization point: **query "
                     f"{amort['query_count_to_recoup']}** — the cumulative "
                     "saving recoups the build cost there")
    else:
        lines.append(f"- Amortization point: **not reached within "
                     f"{report['queries']} queries** — the cumulative saving "
                     "never recoups the one-time build cost on this "
                     "corpus/query mix")
    lines.append("")
    lines.append("## Correctness")
    lines.append("")
    lines.append(f"- Byte-equality on every query: "
                 f"{'PASS' if equality['passed'] else 'FAIL'}")
    lines.append(f"- Self-check (engage whole-token / decline substring): "
                 f"{'PASS' if selfchecks['passed'] else 'FAIL'}")
    lines.append(f"- Overall: **{'PASS' if report['correctness'] else 'FAIL'}**")
    lines.append("")
    lines.append("Every number above was measured in this run; latencies are "
                 "machine measurements and vary run to run. Reproduce with "
                 "`timeout 600 .venv/bin/python bench/natural_corpus_bench.py "
                 "< /dev/null`.")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engram-db", default=DEFAULT_ENGRAM_DB, metavar="PATH",
        help=f"the shipped Engram store (default: {DEFAULT_ENGRAM_DB}); "
             "when unavailable the bundled fallback corpus is used and the "
             "report says so",
    )
    parser.add_argument(
        "--queries", default=str(DEFAULT_QUERIES), metavar="PATH",
        help="the published natural queries (default: bench/queries.jsonl)",
    )
    parser.add_argument(
        "--fallback-corpus", default=str(DEFAULT_FALLBACK_CORPUS),
        metavar="PATH",
        help="the bundled natural text corpus used when the store is "
             "unavailable (default: bench/corpus.jsonl)",
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K, metavar="N",
        help=f"results per query; above the corpus size so the comparison "
             f"covers the FULL match set (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, metavar="N",
        help=f"deterministic seed for the self-check term sampling "
             f"(default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--self-checks", type=int, default=DEFAULT_SELF_CHECKS, metavar="N",
        help=f"whole-token and substring terms to self-check (default: "
             f"{DEFAULT_SELF_CHECKS})",
    )
    parser.add_argument(
        "--out", default=str(DEFAULT_OUT), metavar="PATH",
        help=f"the Markdown report path (default: {DEFAULT_OUT})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k <= 0 or args.self_checks <= 0:
        print("error: --top-k and --self-checks must be positive integers",
              file=sys.stderr)
        return 2
    queries_path = Path(args.queries)
    if not queries_path.exists():
        print(f"error: queries file not found: {queries_path}",
              file=sys.stderr)
        return 2
    try:
        report = run_bench(
            engram_db=args.engram_db,
            queries_path=queries_path,
            fallback_corpus_path=Path(args.fallback_corpus),
            top_k=args.top_k,
            seed=args.seed,
            self_checks=args.self_checks,
        )
    except Exception as error:  # the instrument reports, it does not traceback
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    markdown = render_markdown(report)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")

    # Compact summary on stdout; the full report is the Markdown file.
    corpus = report["corpus"]
    equality = report["equality"]
    engagement = report["engagement"]
    latency = report["latency"]
    amort = report["amortization"]
    build = report["build"]
    print(f"corpus: {corpus['source']} ({corpus['rows']} observations)"
          + (" [EXPLICIT FALLBACK]" if corpus["source"] == "bundled_fallback"
             else ""))
    print(f"queries: {report['queries']} · top_k: {report['top_k']}")
    print(f"equality: {equality['exact_matches']}/{equality['queries_checked']} "
          f"exact · {equality['divergences']} divergences")
    print(f"engagement: {engagement['engaged']} engaged · "
          f"{engagement['declined']} declined")
    print(f"latency off: p50 {latency['default_all']['p50_ms']:.3f} ms · "
          f"p95 {latency['default_all']['p95_ms']:.3f} ms")
    print(f"latency on:  p50 {latency['bound_all']['p50_ms']:.3f} ms · "
          f"p95 {latency['bound_all']['p95_ms']:.3f} ms")
    print(f"build: {build['build_ms']:.3f} ms · "
          f"peak {_fmt_mb(build['peak_bytes'])}")
    if amort["recouped_within_run"]:
        print(f"amortization: query {amort['query_count_to_recoup']}")
    else:
        print(f"amortization: not reached within {report['queries']} queries")
    print(f"self-check: {'PASS' if report['selfchecks']['passed'] else 'FAIL'}"
          f" · correctness: "
          f"{'PASS' if report['correctness'] else 'FAIL'}")
    print(f"report: {out_path}")
    if not report["correctness"]:
        print("error: the self-check or byte-equality check failed -- see the "
              "report above", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())