"""Parallel scoring bench (E15/S25): sequential vs thread vs process over synthetic vector pools.

Spec: ``odd/tasks/product-evolution.md`` E15 (S25 — parallelism only where it
pays, measured; S7 — stdlib-only, offline, no quality claim without numbers).
An offline, stdlib-only instrument that measures the shipped semantic scoring
loop's shape — cosine of one query vector against a pool of document vectors —
through ``parallel_scoring.parallel_map_chunks`` in three arms:

* ``sequential`` — ``workers=1``: the shipped path, byte-identical baseline;
* ``thread`` — ``workers=N`` threads claiming bounded chunks dynamically;
* ``process`` — ``workers=N`` processes (stdlib ``ProcessPoolExecutor``; the
  honest note: ``fn`` and every item/result must pickle, and the pickled bytes
  are part of what is measured).

For every arm and every corpus size it reports avg/p50/p95 (``run_benchmark.py``'s
own formulas: p50 is the element at ``n // 2`` of the sorted latencies, p95 the
element at ``int(n * 0.95)`` — the same ``summarize`` shape
``efficiency_bench.py`` uses), the speedup ratio against the sequential arm,
the chunk-claim count, and the crossover size where the arm starts to pay (the
first size whose p50 beats the sequential p50 by more than the documented
noise margin ``CROSSOVER_MARGIN`` -- a 5 % gain, because run-to-run timing
noise is of that order and a 0.2 % "crossover" would be a lie -- or ``null``
if it never does).
Output is stable-key JSON on stdout (``sort_keys=True``), deterministic in
structure: fixed seed, fixed repeats; timings still vary run to run and are
machine-specific. GC is disabled around the timed loops (the
``efficiency_bench.py`` principle); the pool build and the correctness check
run outside every timed region.

The honest verdict the instrument exists to record (S25: "documents the scale
threshold where it pays and where threads stop helping (GIL versus processes)
with measured numbers"): in CPython the cosine loop is pure-Python float
arithmetic under the GIL — threads cannot run two chunks' bytecode at once, so
the thread arm measures handoff cost, not scaling, and the report says so with
the observed speedup. The process arm pays the pickle of every vector before
any parallelism is bought; whether that crosses over within the measured sizes
is reported, not assumed.

Usage:

    env -u NAN_API_KEY .venv/bin/python bench/parallel_scoring_bench.py
    env -u NAN_API_KEY .venv/bin/python bench/parallel_scoring_bench.py \
        --sizes 5000,20000,60000 --dims 384 --workers 4 --repeats 3

Exit codes: 0 ok; a bad argument exits with a message (SystemExit, the
``efficiency_bench.py`` convention). No network, no daemon, no credential.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from parallel_scoring import DEFAULT_CHUNK_SIZE, parallel_map_chunks  # noqa: E402

DEFAULT_SIZES = "5000,20000,60000"
DEFAULT_DIMS = 384
DEFAULT_WORKERS = 4
DEFAULT_REPEATS = 3
DEFAULT_SEED = 7
DEFAULT_CHUNK_SIZE_BENCH = DEFAULT_CHUNK_SIZE

# A gain below this is run-to-run timing noise, not a crossover: the thread arm
# of this very instrument measures within a few percent of 1.0x at every size,
# and reporting 1.002x as "parallel starts to pay" would be dishonest.
CROSSOVER_MARGIN: float = 1.05

# The chunk id of every item, recorded by the scoring fn so the sequential and
# thread arms can report a *measured* chunk-claim count (the process arm records
# inside the child processes, which is not observable here — it reports the
# scheduled count and says so).
_ACTIVE_RECORDER: Optional[Dict[int, Any]] = None


class _ClaimRecorder:
    """Records which chunk ids ran, thread-safely (the thread arm fans out)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.chunks: set = set()

    def record(self, chunk_id: int) -> None:
        with self._lock:
            self.chunks.add(chunk_id)


def cosine_pair(pair: Tuple[List[float], List[float]]) -> float:
    """Cosine of one (query, document) vector pair — the shipped loop's shape.

    Module-level and picklable so the process arm can ship it by reference.
    Same float operations as ``SmartRetrieval._cosine_similarity``.
    """
    query_vec, doc_vec = pair
    if len(query_vec) != len(doc_vec) or not query_vec:
        return 0.0
    dot_product = sum(a * b for a, b in zip(query_vec, doc_vec))
    norm_a = math.sqrt(sum(a * a for a in query_vec))
    norm_b = math.sqrt(sum(b * b for b in doc_vec))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return max(0.0, min(1.0, dot_product / (norm_a * norm_b)))


def score_entry(entry: Tuple[int, Tuple[List[float], List[float]]]) -> float:
    """One item's score, recording its chunk id when a recorder is active.

    ``entry`` is ``(chunk_id, (query_vec, doc_vec))``; the recorder is a module
    global so this function stays picklable by reference (the process arm's
    child processes simply never set one, which is why that arm's claim count
    is reported as scheduled, not measured).
    """
    chunk_id, pair = entry
    recorder = _ACTIVE_RECORDER
    if recorder is not None:
        recorder.record(chunk_id)
    return cosine_pair(pair)


def build_vector_pool(n: int, dims: int, seed: int) -> Tuple[List[float], List[List[float]]]:
    """A deterministic synthetic pool: one query vector and ``n`` document vectors.

    ``random.Random(seed)`` makes the inputs repeatable (the ``efficiency_bench``
    principle: the seed makes the inputs repeatable, not the clock).
    """
    rng = random.Random(seed)
    query = [rng.random() for _ in range(dims)]
    vecs = [[rng.random() for _ in range(dims)] for _ in range(n)]
    return query, vecs


def build_items(
    query: List[float], vecs: Sequence[List[float]], chunk_size: int
) -> List[Tuple[int, Tuple[List[float], List[float]]]]:
    """The bench's own chunk geometry: ``(chunk_id, (query, vec))`` per item."""
    items: List[Tuple[int, Tuple[List[float], List[float]]]] = []
    for position, vec in enumerate(vecs):
        items.append((position // chunk_size, (query, vec)))
    return items


def summarize(latencies_ms: Sequence[float]) -> Dict[str, Any]:
    """avg/p50/p95 in ms over per-call latencies, run_benchmark's own formulas."""
    lat = sorted(latencies_ms)
    n = len(lat)
    return {
        "calls": n,
        "avg_ms": round(sum(lat) / n, 6),
        "p50_ms": round(lat[n // 2], 6),
        "p95_ms": round(lat[int(n * 0.95)], 6),
    }


def _timed_calls(fn, calls: int) -> List[float]:
    """Per-call latency in ms of *calls* invocations of *fn*."""
    latencies_ms: List[float] = []
    for _ in range(calls):
        started = time.perf_counter()
        fn()
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    return latencies_ms


def parse_sizes(raw: str) -> List[int]:
    try:
        sizes = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError:
        raise SystemExit(f"parallel_scoring_bench: --sizes must be integers, got {raw!r}")
    if not sizes or any(size < 1 for size in sizes):
        raise SystemExit(
            f"parallel_scoring_bench: --sizes must be positive integers, got {raw!r}"
        )
    return sizes


def run_arm(
    arm: str,
    items: Sequence[Tuple[int, Tuple[List[float], List[float]]]],
    workers: int,
    chunk_size: int,
    repeats: int,
    baseline: Optional[List[float]],
) -> Tuple[List[float], bool, Optional[int], bool]:
    """One arm's measurement over one size's items.

    Returns ``(latencies_ms, scores_match, chunk_claims, claims_measured)``.
    The correctness run happens first, outside every timed region, and compares
    the arm's score list to the sequential baseline (``None`` for the sequential
    arm itself, which *is* the baseline); the timed loop then runs *repeats*
    full scoring calls with GC disabled and the claim recorder off, so the
    measurement carries no recording overhead.
    """
    global _ACTIVE_RECORDER

    executor = "process" if arm == "process" else "thread"
    effective_workers = 1 if arm == "sequential" else workers

    # Correctness (untimed): every arm must return the identical score list.
    # The claim recorder runs here only (sequential and thread arms record in
    # this process; the process arm's children never set one, which is why that
    # arm's claim count is reported as scheduled, not measured).
    _ACTIVE_RECORDER = _ClaimRecorder() if arm in ("sequential", "thread") else None
    try:
        correctness_scores = parallel_map_chunks(
            items, score_entry, workers=effective_workers, chunk_size=chunk_size,
            executor=executor,
        )
        claims_measured = _ACTIVE_RECORDER is not None
        chunk_claims = _ACTIVE_RECORDER.chunks if claims_measured else None
        chunk_claims_count = len(chunk_claims) if claims_measured else None
    finally:
        _ACTIVE_RECORDER = None

    scores_match = True if baseline is None else correctness_scores == baseline

    # Timed loop (GC disabled around it, the efficiency_bench principle).
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        latencies = _timed_calls(
            lambda: parallel_map_chunks(
                items, score_entry, workers=effective_workers, chunk_size=chunk_size,
                executor=executor,
            ),
            repeats,
        )
    finally:
        if gc_was_enabled:
            gc.enable()

    return latencies, scores_match, chunk_claims_count, claims_measured


def run_report(
    sizes: Sequence[int],
    dims: int,
    workers: int,
    repeats: int,
    seed: int,
    chunk_size: int,
) -> Dict[str, Any]:
    """The full E15 measurement: three arms over every size, stable-key report."""
    arms: Dict[str, Dict[str, Any]] = {
        "sequential": {"per_size": {}},
        "thread": {"per_size": {}},
        "process": {"per_size": {}},
    }
    correctness = True
    seq_p50_by_size: Dict[int, float] = {}
    baseline_by_size: Dict[int, List[float]] = {}

    for sizes_index, size in enumerate(sizes):
        query, vecs = build_vector_pool(size, dims, seed)
        items = build_items(query, vecs, chunk_size)
        expected_chunks = -(-size // chunk_size)  # ceil(size / chunk_size)

        for arm in ("sequential", "thread", "process"):
            latencies, scores_match, chunk_claims, claims_measured = run_arm(
                arm, items, workers, chunk_size, repeats,
                baseline_by_size.get(sizes_index),
            )
            summary = summarize(latencies)
            if arm == "sequential":
                # The sequential arm's scores are the baseline every other arm
                # at this size is compared against; its own match is trivial.
                scores_match = True
                baseline_by_size[sizes_index] = _sequential_baseline(items)
                seq_p50_by_size[sizes_index] = summary["p50_ms"]
            correctness = correctness and scores_match
            speedup = (
                round(seq_p50_by_size[sizes_index] / summary["p50_ms"], 3)
                if summary["p50_ms"]
                else None
            )
            arms[arm]["per_size"][str(size)] = {
                **summary,
                "speedup_vs_sequential": speedup,
                "chunk_claims": (
                    chunk_claims if chunk_claims is not None else expected_chunks
                ),
                "chunk_claims_measured": bool(claims_measured),
            }

    crossover: Dict[str, Optional[int]] = {}
    for arm in ("sequential", "thread", "process"):
        found: Optional[int] = None
        for sizes_index, size in enumerate(sizes):
            if arm == "sequential":
                continue
            entry = arms[arm]["per_size"][str(size)]
            if entry["speedup_vs_sequential"] is not None and entry["speedup_vs_sequential"] > CROSSOVER_MARGIN:
                found = size
                break
        crossover[arm] = found

    report: Dict[str, Any] = {
        "kind": "rhizoma.parallel_scoring_bench",
        "sizes": list(sizes),
        "dims": dims,
        "workers": workers,
        "chunk_size": chunk_size,
        "repeats": repeats,
        "seed": seed,
        "arms": arms,
        "correctness": correctness,
        "crossover": crossover,
        "verdict": _verdict(arms, crossover, sizes, workers),
    }
    return report


def _sequential_baseline(
    items: Sequence[Tuple[int, Tuple[List[float], List[float]]]]
) -> List[float]:
    """The sequential arm's scores at this size — the baseline, computed plainly."""
    return [score_entry(entry) for entry in items]


def _verdict(
    arms: Dict[str, Dict[str, Any]],
    crossover: Dict[str, Optional[int]],
    sizes: Sequence[int],
    workers: int,
) -> str:
    """The honest verdict, assembled from the observed numbers (S25)."""
    def best(arm: str) -> Tuple[Optional[float], Optional[int]]:
        top_speedup = None
        top_size = None
        for size in sizes:
            entry = arms[arm]["per_size"][str(size)]
            speedup = entry["speedup_vs_sequential"]
            if speedup is not None and (top_speedup is None or speedup > top_speedup):
                top_speedup = speedup
                top_size = size
        return top_speedup, top_size

    thread_speedup, thread_size = best("thread")
    process_speedup, process_size = best("process")
    parts = [
        "In CPython the cosine loop is pure-Python float arithmetic under the GIL: "
        f"threads cannot run two chunks' bytecode at once, so the thread arm "
        f"measures handoff cost, not scaling (best observed {thread_speedup}x at "
        f"{thread_size} docs with {workers} workers). "
        f"The process arm buys parallelism with the pickle of every vector: "
        f"best observed {process_speedup}x at {process_size} docs. "
    ]
    if crossover["thread"] is None and crossover["process"] is None:
        parts.append(
            "No crossover was observed at any measured size (a crossover needs "
            f"a speedup above {CROSSOVER_MARGIN}x, the documented noise margin): "
            "at these sizes and vector widths the sequential path is not beaten. "
            "The RHIZOMA_PARALLEL_SCORING switch stays off (unset) by default."
        )
    else:
        paid = [
            arm
            for arm in ("thread", "process")
            if crossover[arm] is not None
        ]
        parts.append(
            "Crossover where parallel starts to pay: "
            + (", ".join(f"{arm} at {crossover[arm]} docs" for arm in paid) if paid else "none")
            + ". Below each threshold the switch stays off; above it the measured "
              "numbers, not the mechanism, decide which arm (if any) to enable."
        )
    parts.append(
        "Limits: machine-specific timings on synthetic seeded vectors; the seed "
        "makes the inputs repeatable, not the clock; own-scenario cost "
        "measurement, never a quality claim."
    )
    return " ".join(parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sizes", default=DEFAULT_SIZES,
        help="comma-separated corpus sizes in documents (default %(default)s)",
    )
    parser.add_argument(
        "--dims", type=int, default=DEFAULT_DIMS,
        help="vector dimensions per document (default %(default)s)",
    )
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help="worker count for the thread and process arms (default %(default)s)",
    )
    parser.add_argument(
        "--repeats", type=int, default=DEFAULT_REPEATS,
        help="timed calls per arm per size (default %(default)s)",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help="seed of the synthetic vector pool (default %(default)s)",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE_BENCH,
        help="bounded chunk size of the work scheduler (default %(default)s)",
    )
    args = parser.parse_args(argv)

    sizes = parse_sizes(args.sizes)
    if args.workers < 1:
        raise SystemExit(
            f"parallel_scoring_bench: --workers must be >= 1, got {args.workers}"
        )
    if args.repeats < 1:
        raise SystemExit(
            f"parallel_scoring_bench: --repeats must be >= 1, got {args.repeats}"
        )
    if args.dims < 1:
        raise SystemExit(
            f"parallel_scoring_bench: --dims must be >= 1, got {args.dims}"
        )
    if args.chunk_size < 1:
        raise SystemExit(
            f"parallel_scoring_bench: --chunk-size must be >= 1, got {args.chunk_size}"
        )

    report = run_report(sizes, args.dims, args.workers, args.repeats, args.seed, args.chunk_size)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())