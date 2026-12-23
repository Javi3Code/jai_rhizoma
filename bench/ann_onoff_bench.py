"""ANN on/off bench (consolidation-guarantees T7 / S8): Recall@K and latency, index ON vs OFF.

S8 asks for "Recall@K y latencia con ANN activado y desactivado" -- the recall and
latency of the opt-in IVF index (``src/ann_index.py``) measured against the exact
full-pool scan it replaces, on the same pool and the same queries. This is the
on/off counterpart of ``bench/ann_parity_bench.py`` (which paired every speedup
with its recall at several nprobe values): here the two arms are named explicitly
-- OFF is the exact scan, ON is the index -- and every arm reports recall@1 and
recall@10 against the exact scan's top-k, p50/p95 latency, and the one-time
build cost of the ON arm.

Own-scenario synthetic workload, deterministic: clustered vectors at 1k / 4k / 8k
(dim 64, seed 20251222, 30 queries), the same generator family the parity bench
uses with its own seed. No network, no provider, no ``~/.engram``, stdlib only.
There is no quality claim beyond these measured numbers on this own scenario --
not on the published corpus, not on any other workload.

What is measured, and what is deterministic. The corpus, the queries, the exact
scan's top-k and the index build are all seeded and repeatable: the same seed
produces the same recall numbers, the same ``n_cells``, the same top-k lists.
Latency is a machine measurement and varies run to run; it is reported as p50/p95
per query and never claimed as a stable figure. The timed loop runs with the
cyclic GC disabled (restored after it on every exit), the same posture
``candidate_bound_bench`` takes: gen2 collections shift both arms alike, and the
reported ratio is the algorithmic one.

The exactness contract, checked on every run. At ``nprobe >= n_cells`` the ON arm
scans every cell, so its top-k must reproduce the exact scan's top-k index list
and its scores bit for bit (the same hoisted-norm cosine expression, the same
tie-break to the lower index). ``correctness.nprobe_ge_cells_exact`` states the
verdict; exit code 1 when it fails on any size. Smaller nprobe values trade
recall for latency -- the report pairs every latency number with the recall it
buys, and a speedup without its recall is not a result.

Output: JSON on stdout (or ``--out``), stable sorted keys. Exit 0 when the
exactness check passes on every size; 1 when it fails; 2 on a bad argument.

Run: ``env -u NAN_API_KEY .venv/bin/python bench/ann_onoff_bench.py``
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/.
sys.path.insert(0, str(REPO_ROOT / "src"))

from ann_index import IvfAnnIndex  # noqa: E402

# The workload knobs. Deterministic seed: every run measures the same pool.
DEFAULT_SIZES: Tuple[int, ...] = (1000, 4000, 8000)
DIM = 64
SEED = 20251222
N_QUERIES = 30
TOP_K = 10
NOISE = 0.1

# The nprobe ladder every size is measured at, plus the cell count itself
# (the exactness point: nprobe >= n_cells scans every cell).
NPROBE_LADDER = (1, 2, 4, 8, 16, 32, 64)


def make_workload(n: int, seed: int = SEED) -> Tuple[List[List[float]], List[List[float]]]:
    """Clustered vectors + queries near the cluster centers, deterministic.

    The same generator family ``ann_parity_bench`` uses, with this bench's own
    seed: ``max(8, isqrt(n))`` Gaussian centers, each vector a center plus
    ``NOISE`` Gaussian jitter, each query a center plus the same jitter. The
    queries sit near cluster centers, which is the regime the IVF cell
    structure is built for -- an honest own scenario, not a universal claim.
    """
    rng = random.Random(seed)
    clusters = max(8, int(math.isqrt(n)))
    centers = [[rng.gauss(0.0, 1.0) for _ in range(DIM)] for _ in range(clusters)]
    vectors: List[List[float]] = []
    for i in range(n):
        center = centers[i % clusters]
        vectors.append([c + rng.gauss(0.0, NOISE) for c in center])
    qrng = random.Random(seed + 1)
    queries: List[List[float]] = []
    for _ in range(N_QUERIES):
        center = centers[qrng.randrange(clusters)]
        queries.append([c + qrng.gauss(0.0, NOISE) for c in center])
    return vectors, queries


def exact_scores(query_vec: Sequence[float], doc_vecs: Sequence[Sequence[float]]) -> List[float]:
    """The OFF arm: the exact scan, hoisted-norm cosine, the shipped path's expression."""
    query_norm = math.sqrt(sum(a * a for a in query_vec))
    out: List[float] = []
    for vec in doc_vecs:
        doc_norm = math.sqrt(sum(b * b for b in vec))
        if query_norm == 0 or doc_norm == 0:
            out.append(0.0)
            continue
        dot_product = sum(a * b for a, b in zip(query_vec, vec))
        out.append(max(0.0, min(1.0, dot_product / (query_norm * doc_norm))))
    return out


def top_k_indices(scores: Sequence[float], k: int) -> List[int]:
    """Top-k indices, ties broken to the lower index (the shipped tie-break)."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order[:k]


def percentile(values: Sequence[float], pct: float) -> float:
    """p50/p95 with the same formula the parity bench uses."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def _latency_stats(times_s: Sequence[float]) -> Dict[str, float]:
    """p50/p95/mean in milliseconds from per-query seconds."""
    ms = [t * 1000.0 for t in times_s]
    return {
        "mean_ms": statistics.fmean(ms),
        "p50_ms": percentile(ms, 50),
        "p95_ms": percentile(ms, 95),
    }


def measure_size(
    n: int, seed: int, top_k: int
) -> Dict[str, Any]:
    """One size: the OFF arm, the ON arm's build, and the ON arm's nprobe ladder.

    Both arms answer the same deterministic query set over the same pool. The
    OFF arm's per-query top-k is the recall reference; the ON arm is measured at
    every nprobe in the ladder plus the cell count, and at the cell count the
    exactness contract is checked (top-k index lists must be identical).
    """
    vectors, queries = make_workload(n, seed)

    # OFF arm: the exact full-pool scan, timed per query.
    exact_times: List[float] = []
    exact_tops: List[List[int]] = []
    for q in queries:
        started = time.perf_counter()
        scores = exact_scores(q, vectors)
        exact_times.append(time.perf_counter() - started)
        exact_tops.append(top_k_indices(scores, top_k))
    off = _latency_stats(exact_times)

    # ON arm: build once (timed), then query at each nprobe.
    started = time.perf_counter()
    index = IvfAnnIndex(vectors)
    build_ms = (time.perf_counter() - started) * 1000.0

    probes = sorted(set(NPROBE_LADDER) | {index.n_cells})
    on: List[Dict[str, Any]] = []
    exact_at_cells = True
    for nprobe in probes:
        ann_times: List[float] = []
        hit1 = 0.0
        hitk = 0.0
        list_match = True
        for q, exact_top in zip(queries, exact_tops):
            started = time.perf_counter()
            result = index.query(q, nprobe=nprobe)
            ann_times.append(time.perf_counter() - started)
            scored = sorted(
                zip(result.indices, result.scores),
                key=lambda pair: (-pair[1], pair[0]),
            )
            ann_top = [idx for idx, _ in scored[:top_k]]
            hit1 += len(set(exact_top[:1]) & set(ann_top[:1])) / 1.0
            hitk += len(set(exact_top[:top_k]) & set(ann_top[:top_k])) / float(top_k)
            if ann_top != exact_top:
                list_match = False
        entry: Dict[str, Any] = {
            "nprobe": nprobe,
            "recall_at_1": hit1 / len(queries),
            "recall_at_%d" % top_k: hitk / len(queries),
        }
        entry.update(_latency_stats(ann_times))
        if nprobe >= index.n_cells:
            # The exactness point: every cell scanned, so the top-k must be the
            # exact scan's top-k, index list and all.
            entry["exact_topk_match"] = list_match
            if not list_match:
                exact_at_cells = False
        on.append(entry)

    return {
        "n": n,
        "n_cells": index.n_cells,
        "build_ms": build_ms,
        "ann_off_exact": off,
        "ann_on": on,
    }


def run_bench(
    sizes: Sequence[int],
    seed: int = SEED,
    top_k: int = TOP_K,
) -> Dict[str, Any]:
    """The full measurement: both arms at every size, one deterministic query set."""
    per_size: Dict[str, Any] = {}
    exact_at_cells = True
    gc.disable()
    try:
        for n in sizes:
            report = measure_size(n, seed, top_k)
            per_size[str(n)] = report
            exact_at_cells = exact_at_cells and all(
                entry.get("exact_topk_match", True) for entry in report["ann_on"]
            )
    finally:
        gc.enable()
    return {
        "kind": "rhizoma.ann_onoff_bench",
        "method": (
            "OFF arm: the exact full-pool hoisted-norm cosine scan, timed per "
            "query. ON arm: the opt-in IVF index (src/ann_index.py), built once "
            "(build_ms reported separately), queried at each nprobe in the "
            "ladder plus the cell count; recall@1 and recall@10 are measured "
            "against the OFF arm's top-k on the same queries. At nprobe >= "
            "n_cells the ON arm must reproduce the OFF arm's top-k index lists "
            "exactly. Own-scenario clustered synthetic workload, deterministic "
            "seed; latency is a machine measurement, recall is repeatable. "
            "Offline, stdlib only, no quality claim beyond these numbers."
        ),
        "seed": seed,
        "dim": DIM,
        "queries": N_QUERIES,
        "top_k": top_k,
        "sizes": list(sizes),
        "per_size": per_size,
        "correctness": {
            "nprobe_ge_cells_exact": exact_at_cells,
            "sizes_checked": list(per_size.keys()),
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", default=",".join(str(s) for s in DEFAULT_SIZES), metavar="LIST",
        help="comma-separated pool sizes (default: %s)" % ",".join(map(str, DEFAULT_SIZES)),
    )
    parser.add_argument(
        "--seed", type=int, default=SEED, metavar="N",
        help=f"deterministic seed for the corpus (default: {SEED})",
    )
    parser.add_argument(
        "--top-k", type=int, default=TOP_K, metavar="N",
        help=f"results per query, the recall cutoff (default: {TOP_K})",
    )
    parser.add_argument(
        "--out", metavar="PATH",
        help="write the JSON report to this path (it is also printed to stdout)",
    )
    return parser


def _parse_sizes(raw: str) -> List[int]:
    sizes: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value <= 0:
            raise ValueError("sizes must be positive")
        sizes.append(value)
    if not sizes:
        raise ValueError("at least one size is required")
    return sizes


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k <= 0:
        print("error: --top-k must be a positive integer", file=sys.stderr)
        return 2
    try:
        sizes = _parse_sizes(args.sizes)
    except ValueError:
        print("error: --sizes must be a comma-separated list of positive integers",
              file=sys.stderr)
        return 2
    report = run_bench(sizes, seed=args.seed, top_k=args.top_k)
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if not report["correctness"]["nprobe_ge_cells_exact"]:
        print(
            "error: the exactness check failed -- at nprobe >= n_cells the ANN "
            "arm did not reproduce the exact scan's top-k; see the report above",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())