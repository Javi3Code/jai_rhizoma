"""Candidate-bound bench: the default per-row scan vs the opt-in indexed bound.

Why this exists (ontological-perf T1b, S1): the store-level candidate build
(``candidate_store._ScoredMixin._search_list`` and
``rhizoma_mcp.LocalStoreCandidateStore.search``) enumerated every stored row per
query and scored each with ``keyword_score`` -- a linear scan whose cost grows
with the pool. The opt-in ``keyword_index=True`` bound replaces that scan with
the postings union of ``keyword_index.KeywordIndex``: only the rows a query term
actually names are scored. T1 shipped that bound behind a per-query O(N)
posting-content key, which measured *slower* than the scan it replaced (the key
cost more in Python than the substring scoring). T1b makes the invalidation O(1)
-- a write-time mutation counter for the in-memory adapters, a single-row write
counter (``LocalStore.content_fingerprint``) for the standalone store -- so a
search over an unchanged pool costs the postings union plus scoring the hits,
never a pass over the whole pool. This tool measures whether the reworked bound
is actually faster than the default it replaces.

The falsification criterion (the reason the numbers are the point). The reworked
opt-in is kept only if it is faster than the default on BOTH arms -- the
in-memory adapter and the standalone ``LocalStore`` -- at the measured
percentiles. If it is <= 1.0x on either arm, the bound does not pay for itself
and the feature is descoped rather than shipped knowingly slower. The ``verdict``
section states the ratio per arm and the derived keep/descope decision; the
ratios, not the verdict, are the evidence.

What is timed, and why the arms are symmetric here. Unlike the index bench (which
times a scan against a search that skips the scan), both arms here run the same
public ``search`` over the same pool and the only difference is the
``keyword_index`` flag -- so the ratio is the end-to-end one a caller feels, with
no shared-build dilution and no asymmetric timed region. The opt-in arm's one-time
index build is a warm-up search outside the measured loop, reported as
``warmup_ms`` and never mixed into per-query latency -- the same principle
``keyword_index_bench`` follows with ``build_ms``. On a warm cache the opt-in's
per-query work is the O(1) validity-key check, the postings union, and scoring
the hits; the default's is the full-pool scan.

Fair like-for-like corpus. Every word is a fixed-width token, so a query token
is never a proper substring of another word: the index's token-exact bound and
the default's substring scorer name exactly the same rows (whole-token queries),
and the output is byte-identical -- the equality check verifies it on every
query. Each query token names exactly ``--matches`` rows, so the hit set is the
same size on both arms and the ratio is not an artifact of one arm matching more.

Determinism. Corpus and queries come from ``--seed``; the inputs are repeatable,
the clock is not. Latency is a machine measurement and varies run to run. The
timed loop runs with the cyclic GC disabled (restored after it, on every exit):
gen2 collections in a long-running process shift both arms alike, and the ratio
reported is the algorithmic one.

Output: JSON on stdout (or ``--out``). Exit 0 only when the byte-equality check
passes on both arms; exit 1 otherwise; exit 2 on a bad argument. Offline:
stdlib only, no API key, no network.

Usage:
    python3 bench/candidate_bound_bench.py
    python3 bench/candidate_bound_bench.py --n 20000 --queries 20 --matches 100
    python3 bench/candidate_bound_bench.py --seed 7 --top-k 10 --out /tmp/cb.json
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The modules under test live flat in src/ and tools/mcp/.
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "mcp"))

import candidate_store  # noqa: E402
import rhizoma_mcp as mcp  # noqa: E402  (importing it puts src/ on sys.path)
from local_store import LocalStore  # noqa: E402

# The fair like-for-like point the T1b rework was measured at: a 20 000-row pool,
# whole-token queries naming 100 rows each. The default scans all 20 000; the
# opt-in scores the 100 the postings name.
DEFAULT_N = 20000
DEFAULT_QUERIES = 20
DEFAULT_MATCHES = 100
DEFAULT_TOP_K = 10
DEFAULT_SEED = 42

# Fixed-width tokens: a query token is never a proper substring of another word,
# so the token-exact bound and the substring scorer agree (whole-token queries).
_TOKEN_WIDTH = 6


def build_corpus(
    n_rows: int, seed: int, query_tokens: Sequence[str], matches_per_query: int
) -> List[Dict[str, Any]]:
    """A deterministic pool where each query token names exactly *matches_per_query* rows.

    Every word is a fixed-width token drawn from a filler vocabulary, and each
    query token heads a disjoint block of ``matches_per_query`` rows, so the
    default's substring scan and the index's token-exact postings name the same
    rows for every query. Half the match rows also carry the token in the content
    (a two-point score), the rest title-only (one point), so the ranking exercises
    both scorer columns and the tie-break.
    """
    rng = random.Random(seed)
    filler_vocab = [f"ftok{i:03d}" for i in range(50)]
    match_rows = len(query_tokens) * matches_per_query
    rows: List[Dict[str, Any]] = []
    for i in range(n_rows):
        row_id = f"row-{i:06d}"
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
        rows.append({"id": row_id, "title": title, "content": content})
    return rows


def build_queries(query_tokens: Sequence[str]) -> List[str]:
    """One whole-token query per query token (each names its own block of rows)."""
    return list(query_tokens)


def percentiles(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """p50/p95/mean with the same formulas ``keyword_index_bench`` uses."""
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


def _candidate_signature(results: Sequence[Any]) -> Dict[str, Any]:
    """The compact form of a result list for a mismatch report: ids, scores, titles."""
    return {
        "ids": [r.id for r in results],
        "scores": [r.score for r in results],
        "titles": [r.title for r in results],
    }


def measure_in_memory(
    rows: Sequence[Dict[str, Any]], queries: Sequence[str], top_k: int
) -> Dict[str, Any]:
    """The in-memory adapter: default scan vs opt-in bound, per query.

    Both arms run the same public ``search`` over the same pool; the only
    difference is the ``keyword_index`` flag. The opt-in arm's one-time index
    build is a warm-up search outside the measured loop (``warmup_ms``). Result
    equality is checked on every query: the flag must be invisible in the output.
    """
    default_store = candidate_store.InMemoryCandidateStore(rows)
    optin_store = candidate_store.InMemoryCandidateStore(rows, keyword_index=True)
    started = time.perf_counter()
    optin_store.search(queries[0], top_k=top_k)
    warmup_ms = (time.perf_counter() - started) * 1000.0
    default_ms: List[float] = []
    optin_ms: List[float] = []
    mismatches: List[Dict[str, Any]] = []
    for query in queries:
        started = time.perf_counter()
        default_results = default_store.search(query, top_k=top_k)
        default_ms.append((time.perf_counter() - started) * 1000.0)

        started = time.perf_counter()
        optin_results = optin_store.search(query, top_k=top_k)
        optin_ms.append((time.perf_counter() - started) * 1000.0)

        if default_results != optin_results:
            mismatches.append({
                "query": query,
                "default": _candidate_signature(default_results),
                "optin": _candidate_signature(optin_results),
            })
    return {
        "queries": len(queries),
        "warmup_ms": warmup_ms,
        "default": percentiles(default_ms),
        "optin": percentiles(optin_ms),
        "speedup_p50": _ratio(default_ms, optin_ms, 0.50),
        "speedup_p95": _ratio(default_ms, optin_ms, 0.95),
        "equality": {
            "queries_checked": len(queries),
            "passed": not mismatches,
            "mismatches": mismatches,
        },
    }


def measure_local_store(
    rows: Sequence[Dict[str, Any]], queries: Sequence[str], top_k: int, tmp_dir: Path
) -> Dict[str, Any]:
    """The standalone store: default scan vs opt-in bound, per query.

    Same symmetry as the in-memory arm, over a real ``LocalStore`` file: the
    default arm reads the whole store and scans every row per query; the opt-in
    arm answers from its cached index on a fingerprint hit and never re-reads the
    store. The opt-in's one-time build (the first read plus the index) is the
    warm-up, reported as ``warmup_ms``.
    """
    path = str(tmp_dir / "candidate_bound_bench.db")
    store = LocalStore(path)
    try:
        store.write_batch(rows)
        default_store = mcp.LocalStoreCandidateStore(store, path)
        optin_store = mcp.LocalStoreCandidateStore(store, path, keyword_index=True)
        started = time.perf_counter()
        optin_store.search(queries[0], top_k=top_k)
        warmup_ms = (time.perf_counter() - started) * 1000.0
        default_ms: List[float] = []
        optin_ms: List[float] = []
        mismatches: List[Dict[str, Any]] = []
        for query in queries:
            started = time.perf_counter()
            default_results = default_store.search(query, top_k=top_k)
            default_ms.append((time.perf_counter() - started) * 1000.0)

            started = time.perf_counter()
            optin_results = optin_store.search(query, top_k=top_k)
            optin_ms.append((time.perf_counter() - started) * 1000.0)

            if default_results != optin_results:
                mismatches.append({
                    "query": query,
                    "default": _candidate_signature(default_results),
                    "optin": _candidate_signature(optin_results),
                })
        return {
            "queries": len(queries),
            "warmup_ms": warmup_ms,
            "default": percentiles(default_ms),
            "optin": percentiles(optin_ms),
            "speedup_p50": _ratio(default_ms, optin_ms, 0.50),
            "speedup_p95": _ratio(default_ms, optin_ms, 0.95),
            "equality": {
                "queries_checked": len(queries),
                "passed": not mismatches,
                "mismatches": mismatches,
            },
        }
    finally:
        store.close()


def run_bench(
    n_rows: int,
    query_count: int,
    matches_per_query: int,
    top_k: int,
    seed: int = DEFAULT_SEED,
    tmp_dir: Path | None = None,
) -> Dict[str, Any]:
    """The full measurement: both arms, one deterministic query set."""
    query_tokens = [f"q{i:04d}" for i in range(query_count)]
    queries = build_queries(query_tokens)
    rows = build_corpus(n_rows, seed, query_tokens, matches_per_query)
    owns_tmp = tmp_dir is None
    if owns_tmp:
        tmp_dir = Path(tempfile.mkdtemp(prefix="candidate_bound_bench_"))
    gc.disable()
    try:
        in_memory = measure_in_memory(rows, queries, top_k)
        local_store = measure_local_store(rows, queries, top_k, tmp_dir)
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

    def faster(arm: Dict[str, Any]) -> bool:
        ratio = arm["speedup_p50"]
        return ratio is not None and ratio > 1.0

    in_memory_faster = faster(in_memory)
    local_store_faster = faster(local_store)
    both_faster = in_memory_faster and local_store_faster
    return {
        "method": (
            "both arms run the same public search over the same pool; the only "
            "difference is the keyword_index flag, so the ratio is end-to-end; "
            "the opt-in's one-time index build is a warm-up reported separately; "
            "the corpus is fixed-width whole-token queries (the token-exact bound "
            "and the substring scorer name the same rows), each query naming "
            "--matches rows; byte-equality of the two arms' output is checked on "
            "every query; offline, stdlib only"
        ),
        "seed": seed,
        "n_rows": n_rows,
        "queries": len(queries),
        "matches_per_query": matches_per_query,
        "top_k": top_k,
        "arms": {
            "in_memory": in_memory,
            "local_store": local_store,
        },
        "verdict": {
            "in_memory_faster": in_memory_faster,
            "local_store_faster": local_store_faster,
            "both_faster": both_faster,
            "decision": "keep" if both_faster else "descope",
            "criterion": (
                "keep only if the opt-in is faster than the default on both arms "
                "(speedup_p50 > 1.0); <= 1.0x on either arm descopes the feature"
            ),
        },
        "correctness": (
            in_memory["equality"]["passed"] and local_store["equality"]["passed"]
        ),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n", type=int, default=DEFAULT_N, metavar="N",
        help=f"pool size in rows (default: {DEFAULT_N})",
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
            "must fit in the pool)",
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
            "error: the byte-equality check failed -- the opt-in bound changed the "
            "output; see the mismatches above",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())