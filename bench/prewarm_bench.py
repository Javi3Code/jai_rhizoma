"""Embedding-cache prewarm bench: cold-start cost, paid ahead vs paid on query.

Why this exists (odd/tasks/ontological-perf.md, T3 / S1): a cold embedding
cache makes the first query of a new process pay for every vector at once --
measured find_related latencies of 6.6-18.9 s for a 20-document corpus
(tools/mcp/rhizoma_mcp.py:19-23). ``EmbeddingStore.prewarm`` evaluates the
existing ``vectors()`` path earlier so that payment can happen ahead of
queries. This tool measures the latency shape of that move: what the cold
pass costs, what prewarm costs, and what the first query costs once the cache
is warm -- in memory and from a cache file a later process loads.

What is measured, all through the shipped ``EmbeddingStore`` -- nothing
re-implemented:

* ``cold_ms``: a fresh in-memory store, one ``vectors()`` call over the whole
  corpus. This is the cold-start cost the prewarm exists to move.
* ``prewarm_ms``: a fresh in-memory store, one ``prewarm()`` call over the
  same corpus. The same work, paid at a chosen moment instead of at query
  time.
* ``warm_ms``: the same store after prewarm, one ``vectors()`` call over the
  same corpus. Pure cache hits: no provider call at all.
* ``warm_from_disk_ms``: a *new* store instance pointed at the cache file the
  prewarm wrote, one ``vectors()`` call. This mirrors the documented cold
  start -- a new MCP process finding the corpus already embedded on disk --
  and is the arm the 6.6-18.9 s figures describe.

The embedder is a deterministic stdlib stub (``StubEmbedder``): one vector per
text, computed from the text's own characters, no network, no API key, no
randomness beyond the seeded corpus. It does real per-character work, so the
cold pass has a measurable cost to move; there is no artificial delay. The
corpus and its order come from ``--seed``; latency is a machine measurement
and varies run to run, the seed makes the inputs repeatable, not the clock.

Latency shape only: this tool reports where the cold cost lands, never a
quality claim -- a prewarmed vector is the vector the lazy path computes, by
construction (content-hash keys, one batch, one persist path).

Output: JSON on stdout (or ``--out``). Exit 0 on a completed run. Offline:
stdlib only, no dependencies.

Usage:
    python3 bench/prewarm_bench.py
    python3 bench/prewarm_bench.py --docs 500 --dim 128 --seed 7
    python3 bench/prewarm_bench.py --out /tmp/prewarm.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from stores import EmbeddingStore  # noqa: E402

# A small fixed vocabulary keeps the corpus deterministic and the vectors
# text-dependent: the stub embedder mixes each character's code point into the
# vector, so two different texts never collide by construction.
VOCAB = (
    "root", "network", "remembers", "context", "retrieval", "agent",
    "memory", "cache", "vector", "query", "document", "index", "score",
    "candidate", "recall", "embed", "store", "graph", "node", "edge",
)


class StubEmbedder:
    """Deterministic local stand-in for an embedding endpoint.

    One vector per text, computed from the text's own characters: real
    per-character work (so the cold pass has a cost to move), no network, no
    randomness, no dependencies.
    """

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.calls = 0

    def name(self) -> str:
        return "stub"

    def fingerprint(self) -> str:
        return "stub:v1"

    def is_available(self) -> bool:
        return True

    def embed(self, texts: List[str]) -> List[List[float]]:
        self.calls += 1
        vectors: List[List[float]] = []
        for text in texts:
            vector = [0.0] * self.dim
            for index, char in enumerate(text):
                vector[(ord(char) + index) % self.dim] += (ord(char) % 17) / 17.0
            vectors.append(vector)
        return vectors


def make_corpus(count: int, seed: int) -> List[str]:
    """A deterministic corpus: seeded word sequences over the fixed vocabulary."""
    rng = random.Random(seed)
    return [
        " ".join(rng.choice(VOCAB) for _ in range(rng.randint(6, 14)))
        for _ in range(count)
    ]


def timed(fn) -> Dict[str, Any]:
    """Run *fn* once; report its milliseconds and its cache counters after."""
    start = time.perf_counter()
    fn()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {"ms": round(elapsed_ms, 3)}


def run_bench(docs: int, dim: int, seed: int) -> Dict[str, Any]:
    corpus = make_corpus(docs, seed)
    report: Dict[str, Any] = {
        "embedder": "stub",
        "network": False,
        "docs": docs,
        "dim": dim,
        "seed": seed,
        "note": "latency shape only; no quality claim",
    }

    # Cold: a fresh in-memory store pays for every vector on the first query.
    cold_store = EmbeddingStore()
    cold_provider = StubEmbedder(dim)
    cold = timed(lambda: cold_store.vectors(cold_provider, corpus))
    cold["stats"] = cold_store.stats()
    cold["embed_calls"] = cold_provider.calls
    report["cold"] = cold

    # Prewarm: the same work, paid at a chosen moment.
    prewarm_store = EmbeddingStore()
    prewarm_provider = StubEmbedder(dim)
    prewarm = timed(lambda: prewarm_store.prewarm(prewarm_provider, corpus))
    prewarm["paid"] = prewarm_store.stats()
    prewarm["embed_calls"] = prewarm_provider.calls
    report["prewarm"] = prewarm

    # Warm: the same store, the same texts -- pure cache hits, no provider call.
    calls_before = prewarm_provider.calls
    warm = timed(lambda: prewarm_store.vectors(prewarm_provider, corpus))
    warm["stats"] = prewarm_store.stats()
    warm["embed_calls_during_warm"] = prewarm_provider.calls - calls_before
    report["warm"] = warm

    # Warm from disk: a new process-shaped store loads the cache file the
    # prewarm wrote; the first query is served from disk, not re-embedded.
    with tempfile.TemporaryDirectory(prefix="prewarm_bench_") as tmp:
        cache_path = Path(tmp) / "embeddings.json"
        disk_store = EmbeddingStore(str(cache_path))
        disk_provider = StubEmbedder(dim)
        disk_prewarm = timed(lambda: disk_store.prewarm(disk_provider, corpus))
        disk_prewarm["embed_calls"] = disk_provider.calls
        report["prewarm_to_disk"] = disk_prewarm

        fresh_store = EmbeddingStore(str(cache_path))
        fresh_provider = StubEmbedder(dim)
        warm_from_disk = timed(lambda: fresh_store.vectors(fresh_provider, corpus))
        warm_from_disk["stats"] = fresh_store.stats()
        warm_from_disk["embed_calls_during_warm"] = fresh_provider.calls
        report["warm_from_disk"] = warm_from_disk

    return report


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docs", type=int, default=200, help="corpus size (default 200)")
    parser.add_argument("--dim", type=int, default=64, help="stub vector dimension (default 64)")
    parser.add_argument("--seed", type=int, default=42, help="corpus seed (default 42)")
    parser.add_argument("--out", type=str, default=None, help="write the JSON report here instead of stdout")
    args = parser.parse_args(argv)

    report = run_bench(args.docs, args.dim, args.seed)
    payload = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())