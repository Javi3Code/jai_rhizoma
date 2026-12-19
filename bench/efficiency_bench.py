"""Efficiency-pass microbench: identity canonicalization and ontology hot paths.

Spec: ``odd/tasks/efficiency-pass.md`` E2 (S2). An offline, stdlib-only
microbenchmark of the two hot paths the efficiency pass optimises:

* identity: repeated ``canonical_key`` over a set of representative surface
  forms (the pure normalization rule, memoized since E2), and an
  ``IdentityRegistry.resolve`` loop over registered surface forms;
* ontology: the public read paths of a constructed ``OntologySchema`` --
  ``is_subtype``, ``types_in_order`` and ``validate_relation`` -- measured
  through the public API only, so the bench works before and after the
  ontology-side caching lands (no private cache is imported or touched).

Honest labelling: these are microbenchmarks on a synthetic workload --
own-scenario measurements of the shipped operations in isolation. They are
not a retrieval-quality measurement, carry no quality claim, and no
comparative percentage claim is made (S18). The p50/p95 formulas match
``run_benchmark.py``'s own aggregates: p50 is the element at ``n // 2`` of
the sorted latencies, p95 the element at ``int(n * 0.95)``.

Determinism. The ontology schema is generated from ``--seed`` (default 42),
so the same seed rebuilds the same schema; the identity strings are a fixed
curated set. The latency itself is a machine measurement and varies run to
run; the seed makes the *inputs* repeatable, not the clock. The JSON carries
no clock-derived field, so the same inputs produce the same bytes.

Cyclic GC is disabled around the timed loops (re-enabled in ``finally``),
consistent with ``keyword_index_bench.py``: the per-call cost measured here
is sub-millisecond, where a GC pause would otherwise dominate the sample.

Output: JSON on stdout. No network, no file writes, no API key.

Usage:
    env -u NAN_API_KEY .venv/bin/python bench/efficiency_bench.py
    env -u NAN_API_KEY .venv/bin/python bench/efficiency_bench.py --sizes 64,256 --repeats 2000
    env -u NAN_API_KEY .venv/bin/python bench/efficiency_bench.py --seed 7
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The modules under test live flat in src/.
sys.path.insert(0, str(REPO_ROOT / "src"))

from memory_identity import IdentityRegistry, canonical_key  # noqa: E402
from memory_ontology import OntologySchema  # noqa: E402

DEFAULT_SIZES = "64,256"
DEFAULT_REPEATS = 2000
DEFAULT_SEED = 42

# Representative surface forms for the identity arm: trimming, accents, NFKC
# (ligature, fullwidth, roman numeral), casefold (sharp s), whitespace runs,
# NBSP and plain keys. Fixed and curated -- deterministic without a seed.
IDENTITY_STRINGS: Tuple[str, ...] = (
    "  Alice Smith  ",
    "ÉCOLE Polytechnique",
    "ﬁle",
    "ＡＢＣ",
    "Ⅻ",
    "ß",
    "SS",
    "a\tb\n\nc",
    "A\u00a0B",
    "alice-smith",
    "  zeta   omega \t alpha ",
    "memory_graph_node_42",
)

# Registered entities for the resolve arm: canonical + aliases per entity.
IDENTITY_ENTITIES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("  Alice Smith ", ("ALI", "alice-smith")),
    ("bob", ("robert", "bobby")),
    ("carol dave", ("carol",)),
    ("école", ("ecole",)),
    ("memory graph", ("memory-graph", "mg")),
    ("zeta", ("  Z ",)),
)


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


def build_identity_registry() -> IdentityRegistry:
    """A registry with the curated entities registered (build time not timed)."""
    registry = IdentityRegistry()
    for canonical, aliases in IDENTITY_ENTITIES:
        registry.register(canonical, aliases)
    return registry


def identity_surface_forms() -> Tuple[str, ...]:
    """Every surface form the resolve arm queries: canonicals and aliases."""
    forms: List[str] = []
    for canonical, aliases in IDENTITY_ENTITIES:
        forms.append(canonical_key(canonical))
        forms.extend(canonical_key(alias) for alias in aliases)
    return tuple(forms)


def bench_identity(repeats: int) -> Dict[str, Any]:
    """Repeated canonical_key over the curated strings, and a resolve loop."""
    # canonical_key: one timing sample per call; the repeat workload is the
    # point of the measurement (memoized repeated calls are hits).
    canonical_latencies: List[float] = []
    for text in IDENTITY_STRINGS:
        for _ in range(repeats):
            start = time.perf_counter_ns()
            canonical_key(text)
            canonical_latencies.append((time.perf_counter_ns() - start) / 1e6)

    # resolve: the same repeat count over every registered surface form.
    registry = build_identity_registry()
    forms = identity_surface_forms()
    resolve_latencies: List[float] = []
    for _ in range(repeats):
        for form in forms:
            start = time.perf_counter_ns()
            registry.resolve(form)
            resolve_latencies.append((time.perf_counter_ns() - start) / 1e6)

    return {
        "canonical_key": {
            "strings": len(IDENTITY_STRINGS),
            "repeats_per_string": repeats,
            **summarize(canonical_latencies),
        },
        "resolve": {
            "entities": len(IDENTITY_ENTITIES),
            "surface_forms": len(forms),
            "repeats_per_form": repeats,
            **summarize(resolve_latencies),
        },
    }


def build_ontology_schema(size: int, seed: int) -> OntologySchema:
    """A deterministic layered type hierarchy of *size* types (build not timed).

    ``type_0000`` is the root; every later type picks 1-2 already-registered
    types with a smaller index as parents, so the graph is acyclic by
    construction and every parent is known at registration. Predicates carry
    root domain/range, so every type satisfies them through the transitive
    closure. Public API only -- no private schema state is touched.
    """
    rng = random.Random(seed)
    schema = OntologySchema()
    schema.register_type("type_0000")
    for i in range(1, size):
        name = f"type_{i:04d}"
        parent_count = rng.randrange(1, min(2, i) + 1)
        parents = [f"type_{rng.randrange(i):04d}" for _ in range(parent_count)]
        schema.register_type(name, sorted(set(parents)))
    schema.register_predicate("knows", domain=["type_0000"], range=["type_0000"], symmetric=True)
    schema.register_predicate("mentions", domain=["type_0000"], range=["type_0000"])
    schema.register_predicate("supersedes", domain=["type_0000"], range=["type_0000"], transitive=True)
    return schema


def ontology_pairs(size: int, seed: int) -> Tuple[Tuple[str, str], ...]:
    """Deterministic is_subtype pairs: deep (child -> root) and adjacent."""
    rng = random.Random(seed + 1)
    pairs: List[Tuple[str, str]] = []
    step = max(1, size // 8)
    for i in range(step, size, step):  # deep closure walks to the root
        pairs.append((f"type_{i:04d}", "type_0000"))
    for _ in range(8):  # pairs at a random depth against a smaller-index type
        child_index = rng.randrange(1, size)
        child = f"type_{child_index:04d}"
        parent = f"type_{rng.randrange(child_index):04d}"
        pairs.append((child, parent))
    return tuple(pairs)


def bench_ontology(size: int, repeats: int, seed: int) -> Dict[str, Any]:
    """The three public read paths over the constructed schema."""
    schema = build_ontology_schema(size, seed)
    pairs = ontology_pairs(size, seed)

    # is_subtype: every pair, once per repeat.
    subtype_latencies: List[float] = []
    for _ in range(repeats):
        for child, parent in pairs:
            start = time.perf_counter_ns()
            schema.is_subtype(child, parent)
            subtype_latencies.append((time.perf_counter_ns() - start) / 1e6)

    # types_in_order: the full topological order, repeat-scaled by size so the
    # arm stays bounded (the pre-cache path is O(V^2 log V) per call).
    order_repeats = max(10, 2000 // size)
    order_latencies: List[float] = []
    for _ in range(order_repeats):
        start = time.perf_counter_ns()
        schema.types_in_order()
        order_latencies.append((time.perf_counter_ns() - start) / 1e6)

    # validate_relation: valid triples over the root-domain predicates.
    triples = (
        ("type_0007", "knows", "type_0013"),
        ("type_0001", "mentions", "type_0002"),
        ("type_0000", "supersedes", f"type_{size - 1:04d}"),
        (f"type_{size // 2:04d}", "knows", "type_0000"),
    )
    relation_repeats = 200
    relation_latencies: List[float] = []
    for _ in range(relation_repeats):
        for subject, predicate, object_type in triples:
            start = time.perf_counter_ns()
            schema.validate_relation(subject, predicate, object_type)
            relation_latencies.append((time.perf_counter_ns() - start) / 1e6)

    return {
        "types": size,
        "predicates": len(schema.predicates),
        "is_subtype_pairs": len(pairs),
        "is_subtype": summarize(subtype_latencies),
        "types_in_order_repeats": order_repeats,
        "types_in_order": summarize(order_latencies),
        "validate_relation_triples": len(triples),
        "validate_relation_repeats": relation_repeats,
        "validate_relation": summarize(relation_latencies),
    }


def parse_sizes(raw: str) -> List[int]:
    try:
        sizes = [int(part) for part in raw.split(",")]
    except ValueError:
        raise SystemExit(f"efficiency_bench: --sizes must be comma-separated integers, got {raw!r}")
    if not sizes or any(size < 2 for size in sizes):
        raise SystemExit("efficiency_bench: every --sizes entry must be an integer >= 2")
    return sizes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sizes",
        default=DEFAULT_SIZES,
        help=f"comma-separated ontology schema sizes in types (default {DEFAULT_SIZES})",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"repeats per identity surface form (default {DEFAULT_REPEATS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"deterministic seed for the generated ontology schema (default {DEFAULT_SEED})",
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        raise SystemExit("efficiency_bench: --repeats must be >= 1")
    sizes = parse_sizes(args.sizes)

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        identity = bench_identity(args.repeats)
        ontology = [bench_ontology(size, args.repeats, args.seed) for size in sizes]
    finally:
        if gc_was_enabled:
            gc.enable()

    report = {
        "bench": "efficiency-pass E2 microbenchmark (identity canonical_key/resolve, ontology read paths)",
        "workload": (
            "own-scenario synthetic workload, microbenchmark only: per-call timings of the "
            "shipped operations in isolation; no quality claim, no comparative percentage "
            "claim (S18); latency is a machine measurement, the seed makes inputs repeatable"
        ),
        "parameters": {
            "seed": args.seed,
            "sizes": sizes,
            "repeats": args.repeats,
            "gc_disabled_in_timed_loops": True,
        },
        "identity": identity,
        "ontology": ontology,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())