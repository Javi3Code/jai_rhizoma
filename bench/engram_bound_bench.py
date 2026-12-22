"""Engram bound bench: the LIKE OR-join vs the opt-in indexed bound.

Why this exists (odd/tasks/s3-followups.md, T3 / S3): ``EngramSource.candidates``
answers every query with a LIKE OR-join -- one ``LIKE`` per (term, column) over
the whole ``observations`` table, no FTS. The opt-in bound (``RHIZOMA_ENGRAM_BOUND``
or ``EngramSource(bound=True)``, the ``candidate_store._indexed_selection``
pattern) replaces that scan with the postings union of a prebuilt inverted
index (local to ``sources.py``: the shipped index's import hygiene pins it to
the sanctioned opt-in hosts): only the rows a query term actually names are
scored, with the SQL's own arithmetic and the SQL's own
``ORDER BY keyword_score DESC, created_at DESC`` reading, and the index is
invalidated by the store file's O(1) stat fingerprint. This tool measures
whether the bound is actually faster than the LIKE OR-join it replaces.

The falsification criterion (the reason the numbers are the point). The bound
is kept only if it is faster than the default at the measured percentiles
(``speedup_p50 > 1.0``). If it is <= 1.0x, the bound does not pay for itself
and the feature is descoped rather than shipped knowingly slower. The
``verdict`` section states the ratio and the derived keep/descope decision;
the ratios, not the verdict, are the evidence.

What is timed, and why the arms are symmetric. Both arms run the same public
``candidates`` over the same store file; the only difference is the ``bound``
flag -- so the ratio is the end-to-end one a caller feels. The bound arm's
one-time index build is a warm-up search outside the measured loop, reported
as ``warmup_ms`` and never mixed into per-query latency -- the same principle
``candidate_bound_bench`` follows. On a warm cache the bound's per-query work
is the O(1) fingerprint check, the postings union, and scoring the hits; the
default's is the full-table LIKE scan.

Engagement is part of correctness. The bound declines queries it cannot
represent exactly (an index stopword, a non-ASCII term, a non-positive
``top_k``); a declined query silently runs the LIKE OR-join, which would make
the ratio meaningless. Every timed query therefore asserts the bound engaged
(``bound_last_used``), and any decline fails the run.

Fair like-for-like corpus. Every word is a fixed-width token, so a query token
is never a proper substring of another word: the bound's token-exact postings
and the LIKE OR-join's substring scan name exactly the same rows (whole-token
queries), and the output is byte-identical -- the equality check verifies it
on every query. Each query token names exactly ``--matches`` rows, so the hit
set is the same size on both arms. Every ``created_at`` is distinct, so the
ordering has no ties (SQLite's own tie order is unspecified; the bound's
exactness contract covers tie-free pools). A handful of soft-deleted rows
carry query tokens: both arms must exclude them.

Determinism. Corpus and queries come from ``--seed``; the inputs are
repeatable, the clock is not. Latency is a machine measurement and varies run
to run. The timed loop runs with the cyclic GC disabled (restored after it, on
every exit): gen2 collections in a long-running process shift both arms alike,
and the ratio reported is the algorithmic one.

Output: JSON on stdout (or ``--out``). Exit 0 only when the byte-equality and
engagement checks pass; exit 1 otherwise; exit 2 on a bad argument. Offline:
stdlib only, no API key, no network.

Usage:
    python3 bench/engram_bound_bench.py
    python3 bench/engram_bound_bench.py --n 20000 --queries 20 --matches 100
    python3 bench/engram_bound_bench.py --seed 7 --top-k 10 --out /tmp/eb.json
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sqlite3
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/.
sys.path.insert(0, str(REPO_ROOT / "src"))

from sources import EngramSource  # noqa: E402

# The fair like-for-like point the bound was measured at: a 20 000-row store,
# whole-token queries naming 100 rows each. The default scans all 20 000 with
# two LIKEs per row; the bound scores the 100 the postings name.
DEFAULT_N = 20000
DEFAULT_QUERIES = 20
DEFAULT_MATCHES = 100
DEFAULT_TOP_K = 10
DEFAULT_SEED = 42

# Fixed-width tokens: a query token is never a proper substring of another word,
# so the token-exact bound and the LIKE OR-join agree (whole-token queries).
_TOKEN_WIDTH = 6

# The epoch the synthetic recency starts at; every row is one second apart, so
# the ordering has no ties and the ISO text form is the one Engram stores.
_BASE_EPOCH = 1_700_000_000


def iso(seconds: int) -> str:
    """The ISO-8601 text form Engram stores, one second apart per call."""
    moment = datetime.fromtimestamp(_BASE_EPOCH + seconds, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_corpus(
    n_rows: int, seed: int, query_tokens: Sequence[str], matches_per_query: int
) -> List[Dict[str, Any]]:
    """A deterministic store where each query token names exactly *matches_per_query* rows.

    Every word is a fixed-width token drawn from a filler vocabulary, and each
    query token heads a disjoint block of ``matches_per_query`` rows, so the
    default's substring scan and the bound's token-exact postings name the same
    rows for every query. Half the match rows also carry the token in the
    content (a two-point score), the rest title-only (one point), so the
    ranking exercises both scorer columns. A handful of soft-deleted rows carry
    query tokens: both arms must exclude them.
    """
    rng = random.Random(seed)
    filler_vocab = [f"ftok{i:03d}" for i in range(50)]
    match_rows = len(query_tokens) * matches_per_query
    rows: List[Dict[str, Any]] = []
    for i in range(n_rows):
        if i < match_rows:
            token = query_tokens[i // matches_per_query]
            title = " ".join([token] + rng.choices(filler_vocab, k=3))
            if i % 2 == 0:
                content = " ".join([token] + rng.choices(filler_vocab, k=4))
            else:
                content = " ".join(rng.choices(filler_vocab, k=5))
        else:
            title = " ".join(rng.choices(filler_vocab, k=4))
            content = " ".join(rng.choices(filler_vocab, k=6))
        rows.append({
            "id": i + 1,
            "title": title,
            "content": content,
            "created_at": iso(i),
            "deleted_at": None,
        })
    # Soft-deleted rows carrying query tokens: excluded by both arms.
    for j in range(10):
        token = query_tokens[j % len(query_tokens)]
        rows.append({
            "id": n_rows + j + 1,
            "title": f"{token} deleted",
            "content": f"{token} gone",
            "created_at": iso(n_rows + j),
            "deleted_at": iso(n_rows + 100 + j),
        })
    return rows


def build_store(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Write the synthetic ``observations`` table the Engram schema declares."""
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
            [(r["id"], r["title"], r["content"], r["created_at"], r["deleted_at"])
             for r in rows],
        )
        conn.commit()
    finally:
        conn.close()


def build_queries(query_tokens: Sequence[str]) -> List[str]:
    """One whole-token query per query token (each names its own block of rows)."""
    return list(query_tokens)


def percentiles(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """p50/p95/mean with the same formulas ``candidate_bound_bench`` uses."""
    ordered = sorted(latencies_ms)
    return {
        "p50_ms": ordered[len(ordered) // 2],
        "p95_ms": ordered[int(len(ordered) * 0.95)],
        "mean_ms": statistics.fmean(ordered),
    }


def _ratio(default_ms: List[float], optin_ms: List[float], percentile: float):
    """The default/optin ratio at one percentile: > 1.0 means the opt-in is faster."""
    ordered_default = sorted(default_ms)
    ordered_optin = sorted(optin_ms)
    default_value = ordered_default[int(len(ordered_default) * percentile)]
    optin_value = ordered_optin[int(len(ordered_optin) * percentile)]
    return default_value / optin_value if optin_value else None


def _candidate_signature(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The compact form of a result list for a mismatch report: ids, scores, titles."""
    return {
        "ids": [r.get("id") for r in results],
        "scores": [r.get("keyword_score") for r in results],
        "titles": [r.get("title") for r in results],
    }


def run_bench(
    n_rows: int,
    query_count: int,
    matches_per_query: int,
    top_k: int,
    seed: int = DEFAULT_SEED,
    tmp_dir: Path | None = None,
) -> Dict[str, Any]:
    """The full measurement: both arms over one store, one deterministic query set."""
    query_tokens = [f"q{i:04d}" for i in range(query_count)]
    queries = build_queries(query_tokens)
    rows = build_corpus(n_rows, seed, query_tokens, matches_per_query)
    owns_tmp = tmp_dir is None
    if owns_tmp:
        tmp_dir = Path(tempfile.mkdtemp(prefix="engram_bound_bench_"))
    db_path = tmp_dir / "engram_bound_bench.db"
    build_store(db_path, rows)

    default_source = EngramSource(db_path=str(db_path), bound=False)
    bound_source = EngramSource(db_path=str(db_path), bound=True)
    gc.disable()
    try:
        # The one-time index build, measured separately and never mixed into
        # the per-query latency.
        started = time.perf_counter()
        bound_source.candidates(queries[0], top_k=top_k)
        warmup_ms = (time.perf_counter() - started) * 1000.0
        warmup_engaged = bound_source._bound_last_used
        warmup_cached = bound_source._bound_cache is not None

        default_ms: List[float] = []
        bound_ms: List[float] = []
        mismatches: List[Dict[str, Any]] = []
        declines: List[str] = []
        for query in queries:
            started = time.perf_counter()
            default_results = default_source.candidates(query, top_k=top_k)
            default_ms.append((time.perf_counter() - started) * 1000.0)

            started = time.perf_counter()
            bound_results = bound_source.candidates(query, top_k=top_k)
            bound_ms.append((time.perf_counter() - started) * 1000.0)

            # Engagement is part of correctness: a declined query silently runs
            # the LIKE OR-join, which would make the ratio meaningless.
            if not bound_source._bound_last_used:
                declines.append(query)
            # Byte-equality on every query: the flag must be invisible.
            if default_results != bound_results:
                mismatches.append({
                    "query": query,
                    "default": _candidate_signature(default_results),
                    "bound": _candidate_signature(bound_results),
                })
    finally:
        gc.enable()
        if owns_tmp:
            # The bench's own scratch store; remove it so nothing is left behind.
            for leftover in tmp_dir.iterdir():
                try:
                    leftover.unlink()
                except OSError:
                    pass
            try:
                tmp_dir.rmdir()
            except OSError:
                pass

    speedup_p50 = _ratio(default_ms, bound_ms, 0.50)
    speedup_p95 = _ratio(default_ms, bound_ms, 0.95)
    faster = speedup_p50 is not None and speedup_p50 > 1.0
    equality_passed = not mismatches
    engagement_passed = warmup_engaged and not declines
    return {
        "method": (
            "both arms run the same public candidates over the same store; the "
            "only difference is the bound flag, so the ratio is end-to-end; the "
            "bound's one-time index build is a warm-up reported separately; the "
            "corpus is fixed-width whole-token queries (the token-exact bound "
            "and the LIKE OR-join name the same rows), each query naming "
            "--matches rows, distinct created_at (no ties); byte-equality and "
            "engagement of the bound are checked on every query; offline, "
            "stdlib only"
        ),
        "seed": seed,
        "n_rows": n_rows,
        "queries": len(queries),
        "matches_per_query": matches_per_query,
        "top_k": top_k,
        "warmup_ms": warmup_ms,
        "warmup_engaged": warmup_engaged,
        "warmup_cached": warmup_cached,
        "default": percentiles(default_ms),
        "bound": percentiles(bound_ms),
        "speedup_p50": speedup_p50,
        "speedup_p95": speedup_p95,
        "equality": {
            "queries_checked": len(queries),
            "passed": equality_passed,
            "mismatches": mismatches,
        },
        "engagement": {
            "queries_checked": len(queries),
            "declines": declines,
            "passed": engagement_passed,
        },
        "verdict": {
            "faster": faster,
            "decision": "keep" if faster else "descope",
            "criterion": (
                "keep only if the bound is faster than the default "
                "(speedup_p50 > 1.0); <= 1.0x descopes the feature"
            ),
        },
        "correctness": equality_passed and engagement_passed,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n", type=int, default=DEFAULT_N, metavar="N",
        help=f"store size in rows (default: {DEFAULT_N})",
    )
    parser.add_argument(
        "--queries", type=int, default=DEFAULT_QUERIES, metavar="N",
        help=f"whole-token queries, one per query token (default: {DEFAULT_QUERIES})",
    )
    parser.add_argument(
        "--matches", type=int, default=DEFAULT_MATCHES, metavar="N",
        help=f"rows each query token names (default: {DEFAULT_MATCHES})",
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K, metavar="N",
        help=f"results per query (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, metavar="N",
        help=f"deterministic seed for the corpus (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--out", metavar="PATH",
        help="write the JSON report to this path (it is also printed to stdout)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.n <= 0 or args.queries <= 0 or args.matches <= 0 or args.top_k <= 0:
        print(
            "error: --n, --queries, --matches and --top-k must be positive integers",
            file=sys.stderr,
        )
        return 2
    if args.queries * args.matches > args.n:
        print(
            "error: --queries * --matches must not exceed --n (the query blocks "
            "must fit in the store)",
            file=sys.stderr,
        )
        return 2
    report = run_bench(
        args.n, args.queries, args.matches, args.top_k, seed=args.seed
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if not report["correctness"]:
        print(
            "error: the byte-equality or engagement check failed -- the bound "
            "changed the output or declined a query; see the report above",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())