"""IVF ANN parity bench (perf-040 T4 / S4): the sublinear bet, measured.

Own-scenario synthetic workload -- clustered vectors at 2k / 8k / 16k,
deterministic seed -- measuring the exact cosine scan against the opt-in IVF
index (``src/ann_index.py``) at several ``nprobe`` values:

* latency p50 / p95 per query, exact vs ANN (build time reported separately);
* top-k recall@k against the exact scan's top-k at every nprobe.

The table is honest by construction: every speedup number is printed next to
the recall number it buys. There is no quality claim here beyond the measured
numbers -- a speedup without its recall is not a result.

Run: ``env -u NAN_API_KEY .venv/bin/python bench/ann_parity_bench.py``
(stdlib only; no provider, no network, no ``~/.engram``).
"""

import heapq
import math
import os
import random
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from ann_index import IvfAnnIndex  # noqa: E402

# The workload knobs. Deterministic seed: every run measures the same pool.
SIZES = (2000, 8000, 16000)
DIM = 64
SEED = 20250401
N_QUERIES = 30
TOP_K = 10
NOISE = 0.1


def make_workload(n, seed=SEED):
    """Clustered vectors + queries near the cluster centers, deterministic."""
    rng = random.Random(seed)
    clusters = max(8, int(math.isqrt(n)))
    centers = [[rng.gauss(0.0, 1.0) for _ in range(DIM)] for _ in range(clusters)]
    vectors = []
    for i in range(n):
        center = centers[i % clusters]
        vectors.append([c + rng.gauss(0.0, NOISE) for c in center])
    qrng = random.Random(seed + 1)
    queries = []
    for i in range(N_QUERIES):
        center = centers[qrng.randrange(clusters)]
        queries.append([c + qrng.gauss(0.0, NOISE) for c in center])
    return vectors, queries


def exact_scores(query_vec, doc_vecs):
    """The exact scan: hoisted-norm cosine, the shipped path's expression."""
    query_norm = math.sqrt(sum(a * a for a in query_vec))
    doc_norms = [math.sqrt(sum(b * b for b in vec)) for vec in doc_vecs]
    out = []
    for i, vec in enumerate(doc_vecs):
        if query_norm == 0 or doc_norms[i] == 0:
            out.append(0.0)
            continue
        dot_product = sum(a * b for a, b in zip(query_vec, vec))
        out.append(max(0.0, min(1.0, dot_product / (query_norm * doc_norms[i]))))
    return out


def top_k_indices(scores, k):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order[:k]


def percentile(values, pct):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def fmt_ms(seconds):
    return "%8.2f ms" % (seconds * 1000.0)


def main():
    print("IVF ANN parity bench (perf-040 T4 / S4) -- synthetic clustered workload")
    print("dim=%d seed=%d queries=%d recall@%d against the exact scan" % (
        DIM, SEED, N_QUERIES, TOP_K))
    print("Latency is per query; ANN build time is reported separately.")
    print()

    for n in SIZES:
        vectors, queries = make_workload(n)
        clusters = max(8, int(math.isqrt(n)))

        # Exact scan: the shipped full-pool cosine, timed per query.
        exact_times = []
        exact_tops = []
        for q in queries:
            started = time.perf_counter()
            scores = exact_scores(q, vectors)
            exact_times.append(time.perf_counter() - started)
            exact_tops.append(top_k_indices(scores, TOP_K))
        exact_p50 = percentile(exact_times, 50)
        exact_p95 = percentile(exact_times, 95)

        # ANN: build once (timed), then query at each nprobe.
        started = time.perf_counter()
        index = IvfAnnIndex(vectors)
        build_seconds = time.perf_counter() - started

        print("n=%d  cells=%d  exact p50=%s  p95=%s  ANN build=%s" % (
            n, index.n_cells, fmt_ms(exact_p50), fmt_ms(exact_p95),
            fmt_ms(build_seconds)))
        print("  nprobe |   p50    |   p95    | speedup(p50) | recall@%d" % TOP_K)
        probes = sorted({1, 2, 4, 8, 16, 32, 64, index.n_cells})
        for nprobe in probes:
            ann_times = []
            hits = 0.0
            for q, exact_top in zip(queries, exact_tops):
                started = time.perf_counter()
                result = index.query(q, nprobe=nprobe)
                ann_times.append(time.perf_counter() - started)
                scored = sorted(
                    zip(result.indices, result.scores),
                    key=lambda pair: (-pair[1], pair[0]),
                )
                ann_top = [idx for idx, _ in scored[:TOP_K]]
                hits += len(set(exact_top) & set(ann_top)) / float(TOP_K)
            recall = hits / len(queries)
            p50 = percentile(ann_times, 50)
            p95 = percentile(ann_times, 95)
            speedup = exact_p50 / p50 if p50 > 0 else float("inf")
            print("  %6d | %s | %s | %12.2fx | %8.4f" % (
                nprobe, fmt_ms(p50), fmt_ms(p95), speedup, recall))
        print()

    print("Honesty note: every speedup above is paired with the recall@%d it" % TOP_K)
    print("buys at that nprobe. nprobe = cells is the exact scan (recall 1.0);")
    print("smaller probes trade recall for latency. No quality claim beyond")
    print("these measured numbers.")


if __name__ == "__main__":
    main()