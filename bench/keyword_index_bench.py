"""Keyword index bench: exhaustive scan vs the exact inverted index, per size.

Why this exists (P3b): ``bench/scaling_bench.py`` measured the shipped keyword
fallback's full-corpus linear scan crossing 200 ms p95 between 16k and 32k
documents and 500 ms between 32k and 64k. This tool measures whether
``src/keyword_index.py`` holds the same scoring semantics at product scale --
exact p50/p95 for both arms per corpus size, the speedup ratio, and a
correctness check that the indexed top-k ids equal an exhaustive reference on
sampled queries.

What is timed, and why the two arms are not symmetric. The exhaustive arm times
the whole per-query retrieval exactly as ``scaling_bench.py`` does: the
full-corpus candidate build (``build_candidates``, the linear part whose cost
grows with corpus size) plus the ranking over that pool. The index arm times
``KeywordIndex.search`` only: the index replaces the scan, so the candidate
build it eliminates is not part of its per-query work. Comparing search-only to
scan-plus-rank is the point -- the index's win is precisely the scan it never
runs. Index *build* time is reported separately per size (``build_ms``) and is
never mixed into the per-query latency; an index amortises its build over every
query in the process.

Correctness. The reference is exhaustive -- ``keyword_score`` over the whole
corpus per query -- and ranks with the index's own ``ranking_key`` tie-break, so
the check compares the scoring and posting-traversal part of the index against
the shipped scorer with identical ordering semantics. The measured baseline arm
(SmartRetrieval ranking) may order undated ties differently -- the keyword
branch keeps arrival order, the index breaks ties by stringified id -- which is
a documented divergence, not a correctness failure; the correctness arm is the
reference, not the baseline.

Determinism. Corpus and queries come from ``--seed`` (default 42) via
``scaling_bench``'s generators; the sampled correctness queries are drawn from
the same seeded stream. Latency is a machine measurement and varies run to run;
the seed makes the inputs repeatable, not the clock.

Output: JSON on stdout (or ``--out``). Exit 0 only when every size's correctness
check passes; exit 1 otherwise. Offline: stdlib only, no API key, no network.

Usage:
    python3 bench/keyword_index_bench.py
    python3 bench/keyword_index_bench.py --sizes 500,2000,8000 --queries 10
    python3 bench/keyword_index_bench.py --seed 7 --top-k 10 --out /tmp/ki.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/; the bench helpers live in bench/.
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from keyword_index import KeywordIndex, doc_instant, ranking_key  # noqa: E402
from run_benchmark import build_candidates, keyword_score  # noqa: E402
from scaling_bench import (  # noqa: E402
    DEFAULT_QUERIES,
    DEFAULT_SEED,
    DEFAULT_TOP_K,
    build_retriever,
    build_scaling_queries,
    build_synthetic_corpus,
)

# The sizes the shipped fallback was measured at (scaling_bench baseline): the
# index has to hold semantics across the same curve, not just at one point.
DEFAULT_SIZES = "500,2000,8000,16000,32000,64000"

# How many of the query set the correctness check samples. The check is exact
# (reference vs index), so a sample is enough to catch a scoring or traversal
# bug while keeping the exhaustive reference cost off the 64k size's budget.
DEFAULT_CORRECTNESS_QUERIES = 5


def reference_rank(query: str, corpus: Sequence[Dict[str, Any]], top_k: int) -> List[Tuple[Any, float]]:
    """Exhaustive top-k: ``keyword_score`` per document + the index's tie-break.

    Same scorer as the shipped fallback and the same ordering key as the index,
    so a mismatch here is a real scoring or posting-traversal difference, never
    a tie-break disagreement.
    """
    scored = [
        (ranking_key(doc["id"], keyword_score(query, doc), doc_instant(doc)),
         doc["id"], keyword_score(query, doc))
        for doc in corpus
    ]
    scored.sort(key=lambda item: item[0])
    return [(doc_id, score) for _, doc_id, score in scored[:top_k]]


def measure_exhaustive(
    corpus: List[Dict[str, Any]], queries: Sequence[str], retriever, top_k: int
) -> List[float]:
    """Per-query latency of the shipped path, timed exactly as scaling_bench does.

    The timed region is the whole per-query retrieval: the full-corpus candidate
    build (the linear scan) plus the ranking over that pool.
    """
    latencies_ms: List[float] = []
    for query in queries:
        started = time.perf_counter()
        candidates = build_candidates(corpus, query)
        retriever.smart_search(query, keyword_results=candidates, top_k=top_k)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    return latencies_ms


def measure_index(
    corpus: List[Dict[str, Any]], queries: Sequence[str], top_k: int
) -> Tuple[float, List[float]]:
    """Index build time (once per corpus) and per-query search latency."""
    started = time.perf_counter()
    index = KeywordIndex(corpus)
    build_ms = (time.perf_counter() - started) * 1000.0
    latencies_ms: List[float] = []
    for query in queries:
        started = time.perf_counter()
        index.search(query, top_k=top_k)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    return build_ms, latencies_ms


def percentiles(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """p50/p95 with the same formulas scaling_bench uses."""
    ordered = sorted(latencies_ms)
    return {
        "p50_ms": ordered[len(ordered) // 2],
        "p95_ms": ordered[int(len(ordered) * 0.95)],
        "mean_ms": statistics.fmean(ordered),
    }


def check_correctness(
    corpus: List[Dict[str, Any]], queries: Sequence[str], seed: int, top_k: int,
    sample_size: int,
) -> Dict[str, Any]:
    """Exact top-k equality, index vs exhaustive reference, on sampled queries."""
    rng = random.Random(seed ^ 0x5EED)  # a stream separate from the corpus/query seed
    count = min(sample_size, len(queries))
    sampled = [queries[i] for i in sorted(rng.sample(range(len(queries)), count))]
    index = KeywordIndex(corpus)
    mismatches: List[Dict[str, Any]] = []
    for query in sampled:
        indexed = [(hit.id, hit.score) for hit in index.search(query, top_k=top_k)]
        reference = reference_rank(query, corpus, top_k)
        if indexed != reference:
            mismatches.append({"query": query, "indexed": indexed, "reference": reference})
    return {
        "queries_checked": count,
        "passed": not mismatches,
        "mismatches": mismatches,
    }


def run_bench(
    sizes: Sequence[int],
    query_count: int,
    seed: int = DEFAULT_SEED,
    top_k: int = DEFAULT_TOP_K,
    correctness_queries: int = DEFAULT_CORRECTNESS_QUERIES,
) -> Dict[str, Any]:
    """The full measurement: every size, one deterministic query set, both arms."""
    queries = build_scaling_queries(query_count, seed)
    retriever = build_retriever()
    entries: List[Dict[str, Any]] = []
    for size in sizes:
        corpus = build_synthetic_corpus(size, seed)
        exhaustive_ms = measure_exhaustive(corpus, queries, retriever, top_k)
        build_ms, index_ms = measure_index(corpus, queries, top_k)
        exhaustive = percentiles(exhaustive_ms)
        indexed = percentiles(index_ms)
        entries.append({
            "corpus_size": size,
            "queries": len(queries),
            "exhaustive": exhaustive,
            "index": {"build_ms": build_ms, **indexed},
            "speedup_p50": exhaustive["p50_ms"] / indexed["p50_ms"] if indexed["p50_ms"] else None,
            "speedup_p95": exhaustive["p95_ms"] / indexed["p95_ms"] if indexed["p95_ms"] else None,
            "correctness": check_correctness(corpus, queries, seed, top_k, correctness_queries),
        })
    all_passed = all(entry["correctness"]["passed"] for entry in entries)
    return {
        "method": (
            "exhaustive arm: full-corpus candidate build plus ranking timed per query "
            "(scaling_bench method); index arm: KeywordIndex.search timed per query, "
            "build cost reported separately; correctness: exact top-k equality vs an "
            "exhaustive keyword_score reference with the index's own tie-break; "
            "offline, no API key, stdlib only"
        ),
        "seed": seed,
        "top_k": top_k,
        "correctness": all_passed,
        "sizes": entries,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def parse_sizes(raw: str) -> Tuple[int, ...]:
    """``--sizes`` as a tuple of positive integers, refused otherwise.

    Lenient about the count (unlike scaling_bench, which needs a curve of at
    least three): a single size is a legitimate spot measurement here, since the
    correctness check runs at every size.
    """
    try:
        sizes = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError:
        raise ValueError(f"--sizes must be comma-separated integers, got {raw!r}")
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError(f"every corpus size must be a positive integer, got {raw!r}")
    return sizes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        default=DEFAULT_SIZES,
        metavar="N,N,N",
        help=f"comma-separated synthetic corpus sizes (default: {DEFAULT_SIZES})",
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=DEFAULT_QUERIES,
        metavar="N",
        help=f"queries per size (default: {DEFAULT_QUERIES})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help=f"deterministic seed for the synthetic corpus and queries (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"results per query (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--correctness-queries",
        type=int,
        default=DEFAULT_CORRECTNESS_QUERIES,
        metavar="N",
        help=f"sampled queries for the exact top-k correctness check "
        f"(default: {DEFAULT_CORRECTNESS_QUERIES})",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="write the JSON report to this path (it is also printed to stdout)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        sizes = parse_sizes(args.sizes)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.queries <= 0 or args.top_k <= 0:
        print("error: --queries and --top-k must be positive integers", file=sys.stderr)
        return 2
    if args.correctness_queries <= 0:
        print("error: --correctness-queries must be a positive integer", file=sys.stderr)
        return 2

    report = run_bench(
        sizes, args.queries, seed=args.seed, top_k=args.top_k,
        correctness_queries=args.correctness_queries,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if not report["correctness"]:
        print(
            "error: correctness check failed -- indexed top-k differs from the "
            "exhaustive reference; see the mismatches above",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
