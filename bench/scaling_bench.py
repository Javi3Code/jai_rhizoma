"""Scaling bench: linear-scan retrieval latency vs synthetic corpus size.

Why this exists (audit S4/S10): the full-corpus retrieval path is a linear
scan, and nobody had measured how that scan actually scales with corpus size
before deciding whether a vector index is needed. This tool measures it --
offline, with no API key, no network and no new dependency: stdlib only, the
keyword retrieval path only.

What is timed. The whole per-query retrieval: building the candidate pool
(the full-corpus keyword scan, the linear part whose cost grows with corpus
size) plus the ranking over that pool. Timing only the ranking would measure
the wrong half of the scan; the main benchmark's per-query latency, which
times only ``smart_search`` over a pre-built pool, is a different quantity and
the two are not comparable.

Determinism. The synthetic corpus and the query set are generated from
``--seed`` (default 42), so two runs with the same seed build the same
corpora and the same queries. The latency itself is a machine measurement and
varies run to run; the seed makes the *inputs* repeatable, not the clock.

Output: JSON on stdout (or ``--out``), with, per corpus size, the corpus size,
the query count and the measured p50/p95/mean query latency in milliseconds.
The p50/p95 formulas match ``run_benchmark.py``'s own aggregates: p50 is the
middle of the sorted latencies, p95 the element at ``int(n * 0.95)``.

Usage:
    python3 bench/scaling_bench.py                          # default sizes
    python3 bench/scaling_bench.py --sizes 100,500,2000 --queries 10
    python3 bench/scaling_bench.py --seed 7 --out /tmp/scaling.json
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

from providers import KeywordProvider  # noqa: E402
from run_benchmark import build_candidates  # noqa: E402
from smart_retrieval import SmartRetrieval  # noqa: E402

# A fixed vocabulary so the synthetic corpora are built from known words and
# the seeded queries can actually match them: a scaling measurement with no
# hits would measure a scan that returns nothing, which is not the path in use.
VOCAB = (
    "token", "bucket", "rate", "limit", "memory", "vector", "index", "query",
    "rerank", "fusion", "embedding", "provider", "cache", "store", "graph",
    "agent", "context", "retrieval", "keyword", "semantic", "threshold",
    "window", "budget", "throttle", "latency", "corpus", "document", "score",
    "rank", "recall", "precision", "session", "project", "user", "permission",
    "visibility", "trust", "consolidation", "episode", "relational", "episodic",
    "working", "short", "long", "knowledge", "base", "stack", "layer", "wiki",
    "link", "dedup", "duplicate", "invalidated", "superseded", "current",
    "obsolete", "contradiction", "temporal", "decay", "half", "life",
)

# At least three sizes: a scaling claim needs a curve, not a point.
DEFAULT_SIZES = "500,2000,8000"
DEFAULT_QUERIES = 20
DEFAULT_SEED = 42
DEFAULT_TOP_K = 10


def build_synthetic_corpus(size: int, seed: int) -> List[Dict[str, Any]]:
    """A deterministic synthetic corpus of *size* documents, shaped like the bench's.

    Same seed, same corpus: the measurement's inputs are repeatable even though
    the clock is not. Documents carry ``id``, ``title`` and ``content`` -- the
    shape ``build_candidates`` and the keyword scorer consume.
    """
    rng = random.Random(seed)
    docs: List[Dict[str, Any]] = []
    for doc_id in range(1, size + 1):
        words = [rng.choice(VOCAB) for _ in range(rng.randint(20, 60))]
        docs.append(
            {"id": doc_id, "title": f"note {doc_id}", "content": " ".join(words)}
        )
    return docs


def build_scaling_queries(count: int, seed: int) -> List[str]:
    """A deterministic query set, identical across every corpus size.

    A separate RNG stream from the corpus, seeded independently, so the query
    set depends on ``(count, seed)`` alone and every size is measured over the
    same queries.
    """
    rng = random.Random(seed)
    return [
        " ".join(rng.choice(VOCAB) for _ in range(3)) for _ in range(count)
    ]


def build_retriever() -> SmartRetrieval:
    """The offline retrieval path: the keyword arm, exactly as the bench builds it.

    No provider, no endpoint, no credential: ``KeywordProvider`` is pure Python,
    so the measurement never touches the network and never needs ``NAN_API_KEY``.
    """
    return SmartRetrieval(provider=KeywordProvider(), strict=False)


def measure_size(
    corpus: List[Dict[str, Any]],
    queries: Sequence[str],
    retriever: SmartRetrieval,
    top_k: int,
) -> Dict[str, Any]:
    """One corpus size: the per-query retrieval, timed, and its percentiles."""
    latencies_ms: List[float] = []
    for query in queries:
        started = time.perf_counter()
        # The timed region is the whole per-query retrieval: the full-corpus
        # candidate build (the linear scan) plus the ranking over that pool.
        candidates = build_candidates(corpus, query)
        retriever.smart_search(query, keyword_results=candidates, top_k=top_k)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    ordered = sorted(latencies_ms)
    return {
        "queries": len(queries),
        "p50_latency_ms": ordered[len(ordered) // 2],
        "p95_latency_ms": ordered[int(len(ordered) * 0.95)],
        "mean_latency_ms": statistics.fmean(ordered),
    }


def run_scaling_bench(
    sizes: Sequence[int],
    query_count: int,
    seed: int = DEFAULT_SEED,
    top_k: int = DEFAULT_TOP_K,
) -> Dict[str, Any]:
    """The full measurement: every size, one deterministic query set, one retriever."""
    queries = build_scaling_queries(query_count, seed)
    retriever = build_retriever()
    entries: List[Dict[str, Any]] = []
    for size in sizes:
        corpus = build_synthetic_corpus(size, seed)
        entry = measure_size(corpus, queries, retriever, top_k)
        entries.append({"corpus_size": size, **entry})
    return {
        "method": (
            "keyword linear-scan retrieval (SmartRetrieval + KeywordProvider): "
            "full-corpus candidate build plus ranking timed per query; offline, "
            "no API key, stdlib only"
        ),
        "seed": seed,
        "top_k": top_k,
        "sizes": entries,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def parse_sizes(raw: str) -> Tuple[int, ...]:
    """``--sizes`` as a tuple of positive integers, refused otherwise.

    At least three sizes: a scaling claim needs a curve, not a point, and the
    tool's whole purpose (S4) is to measure how the scan grows before any
    vector-index decision.
    """
    try:
        sizes = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError:
        raise ValueError(f"--sizes must be comma-separated integers, got {raw!r}")
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError(f"every corpus size must be a positive integer, got {raw!r}")
    if len(sizes) < 3:
        raise ValueError(
            f"at least three corpus sizes are needed to measure scaling, got {len(sizes)}: {raw!r}"
        )
    return sizes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        default=DEFAULT_SIZES,
        metavar="N,N,N",
        help=f"comma-separated synthetic corpus sizes, at least three "
        f"(default: {DEFAULT_SIZES})",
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

    report = run_scaling_bench(sizes, args.queries, seed=args.seed, top_k=args.top_k)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())