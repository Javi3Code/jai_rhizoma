"""Efficiency-pass microbench: identity/ontology hot paths + the E14 growth mode.

Spec: ``odd/tasks/efficiency-pass.md`` E2 (S2) and ``odd/tasks/product-evolution.md``
E14 (S24, complexity budget). An offline, stdlib-only microbenchmark in two
modes.

Default mode -- the two hot paths the efficiency pass optimised:

* identity: repeated ``canonical_key`` over a set of representative surface
  forms (the pure normalization rule, memoized since E2), and an
  ``IdentityRegistry.resolve`` loop over registered surface forms;
* ontology: the public read paths of a constructed ``OntologySchema`` --
  ``is_subtype``, ``types_in_order`` and ``validate_relation`` -- measured
  through the public API only, so the bench works before and after the
  ontology-side caching lands (no private cache is imported or touched).

Growth mode (``--growth``, E14/S24) -- the per-call cost of the retrieval
hot paths at two corpus sizes (default 5 000 and 10 000 synthetic documents,
through the shipped keyword path and the offline-stubbed semantic path),
printing per hot path the measured cost class with the observed numbers.
The cost classes, each with its ``path:line`` (verified against the source;
the JSON report carries the same table). The E14 pass changed what several
hot paths cost per call; each entry's note records what the audit observed
and what the pass changed:

* scope filter (``smart_search``'s per-row loop): O(n) per call -- inherent,
  every row must be inspected -- ``src/rhizoma_core.py:952-957`` (the loop),
  ``src/rhizoma_core.py:203`` (the ``scope_matches`` seam) and
  ``src/candidate_store.py:867`` (``CompiledScopeFilter.matches``). The audit
  observed per-row clock reads and per-row re-parsing of the filter's
  ``since``/``until`` bounds; the pass amortises both into one compile per
  call (``compile_scope_filter``), so the loop stays O(n) at a constant per
  row. The public rule itself is unchanged
  (``src/candidate_store.py:698``).
* keyword ranking (abstention scan, instants, ordering-key scan, selection):
  O(n) per call plus an O(n log k) partial top-k selection (``k`` = ``top_k``,
  constant per caller) -- ``src/rhizoma_core.py:1053-1076``. The audit
  observed a full-pool sort (O(n log n)) and a per-row result dict for every
  pool row while only ``top_k`` are returned; the pass replaced both with a
  decorated-key partial selection (``heapq.nlargest``) that builds the result
  dicts only for the selected rows. The indexed fast path
  (``src/rhizoma_core.py:644``) is untouched.
* semantic ranking (embed-cache hashing, cosine, subset selection, fusion,
  boost, tiering, selection): O(n) per call plus O(n log depth) subset and
  O(n log k) final partial selections -- ``src/rhizoma_core.py:1117`` and
  ``src/rhizoma_core.py:1205-1216``. The audit observed two full-pool sorts
  (O(n log n)); the pass replaced both with partial selections and builds the
  result dicts only for the selected rows. The per-call embedding-cache hash
  scan (``src/stores.py:588-597``, not an edit surface) is O(n) per call.
* fusion (default ``WeightedFusion``): O(n) per call, inherent zip --
  ``src/fusion.py:80``; the opt-in ``RRFFusion`` sorts per signal list and is
  O(n log n) per call (``src/fusion.py:23``).
* tiering: O(n log n) per call -- the full-pool sort inside ``tiers`` --
  ``src/tiering.py:30`` (not an edit surface; recorded as a finding).
* contract funnel: O(k) per call -- result dicts built only for the ``k``
  selected rows (the pass moved the funnel behind the selection) --
  ``src/rhizoma_core.py:547``. The audit observed one dict per pool row
  (O(n)) while only ``top_k`` are returned; the ordering-key scan keeps the
  funnel's numeric conversion per row so a junk score raises where it raised
  before.
* ``_explained``: O(1) per row when the flag is off (one branch) --
  ``src/rhizoma_core.py:871``.
* dedup (opt-in stage): O(n x content) per cold call -- shingles + 64-family
  MinHash per candidate -- ``src/dedup.py:265`` (``_resolve_signatures``),
  ``src/dedup.py:145`` (``minhash``). A stage held across calls reuses the
  signatures through a bounded LRU cache (``src/dedup.py:106``,
  ``DEDUP_SIGNATURE_CACHE_SIZE`` = 4096): O(n) per warm call while the pool
  stays within the bound, and no worse than cold above it (LRU eviction).
* query features (``analyze``): O(1) per call, bounded by query length and
  independent of corpus size -- ``src/query_features.py:295``.

Growth-mode honesty. The corpus is synthetic (``scaling_bench``'s generator),
the semantic arm runs the established offline stub provider pattern
(``_offline`` in ``bench/test_bench.py`` / ``offline_provider`` in
``bench/pipeline_loss_diag.py``: ``embed`` returns one constant marker vector
per text, ``rerank`` returns nothing), so the semantic arm's scores are
stub-level -- the arm measures per-call *cost*, not quality. Timings are
machine-specific and vary run to run; the seed makes the inputs repeatable,
not the clock. At two corpus sizes the expected growth ratio of O(n) is 2.00
and of O(n log n) is about 2.16 (5 000 -> 10 000), within timing noise of
each other: the ratio is corroborating evidence, and the class distinction
comes from the source audit above (the presence or absence of a full-pool
sort at the cited ``path:line``). The report carries both.

Honest labelling (both modes): these are microbenchmarks on a synthetic
workload -- own-scenario measurements of the shipped operations in isolation.
They are not a retrieval-quality measurement, carry no quality claim, and no
comparative percentage claim is made (S18). The p50/p95 formulas match
``run_benchmark.py``'s own aggregates: p50 is the element at ``n // 2`` of
the sorted latencies, p95 the element at ``int(n * 0.95)``.

Determinism. The ontology schema and the growth corpus/queries are generated
from ``--seed`` (default 42), so the same seed rebuilds the same inputs; the
identity strings are a fixed curated set. The latency itself is a machine
measurement and varies run to run; the seed makes the *inputs* repeatable, not
the clock. The JSON carries no clock-derived field, so the same inputs produce
the same bytes.

Cyclic GC is disabled around the timed loops (re-enabled in ``finally``),
consistent with ``keyword_index_bench.py``: in the growth mode a long-running
process's gen2 collections would shift both corpus sizes' latencies alike;
in the default mode the per-call cost is sub-millisecond, where a GC pause
would otherwise dominate the sample.

Output: JSON on stdout. No network, no file writes, no API key.

Usage:
    env -u NAN_API_KEY .venv/bin/python bench/efficiency_bench.py
    env -u NAN_API_KEY .venv/bin/python bench/efficiency_bench.py --sizes 64,256 --repeats 2000
    env -u NAN_API_KEY .venv/bin/python bench/efficiency_bench.py --seed 7
    env -u NAN_API_KEY .venv/bin/python bench/efficiency_bench.py --growth
    env -u NAN_API_KEY .venv/bin/python bench/efficiency_bench.py --growth --growth-sizes 5000,10000 --growth-queries 8
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The modules under test live flat in src/; the bench helpers (scaling_bench,
# run_benchmark) live flat in bench/.
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from memory_identity import IdentityRegistry, canonical_key  # noqa: E402
from memory_ontology import OntologySchema  # noqa: E402

DEFAULT_SIZES = "64,256"
DEFAULT_REPEATS = 2000
DEFAULT_SEED = 42

# Growth mode (E14/S24): two corpus sizes, a small deterministic query set per
# size, and the shipped top_k. The dedup arm is the expensive one (MinHash over
# every candidate's content), so it gets fewer calls per size.
DEFAULT_GROWTH_SIZES = "5000,10000"
DEFAULT_GROWTH_QUERIES = 8
DEFAULT_GROWTH_TOP_K = 10
GROWTH_DEDUP_COLD_CALLS = 1
GROWTH_DEDUP_WARM_CALLS = 3

# The representative scope filter the scoped arm and the scope-filter arm run
# with: an exact kind/project, a trust cut and a date window -- the filter
# shape that makes ``scope_matches`` re-parse its bounds per row.
GROWTH_SCOPE_FILTER = {
    "kind": "project",
    "project": "bench",
    "min_trust": 0.3,
    "since": "2026-01-01T00:00:00+00:00",
}

# The audited hot-path table the growth report carries: path:line + cost class
# + note, as verified against the source at the pass. Kept next to the arms
# that measure them so the two cannot drift in the report.
GROWTH_HOT_PATHS = {
    "scope_filter": {
        "path_line": (
            "src/rhizoma_core.py:952-957 + src/rhizoma_core.py:203 + "
            "src/candidate_store.py:867"
        ),
        "cost_class": "O(n) per call",
        "note": (
            "inherent: every row must be inspected; the audit observed per-row "
            "clock reads and since/until re-parsing, amortised by the pass "
            "into one compile per call (compile_scope_filter)"
        ),
    },
    "keyword_ranking": {
        "path_line": "src/rhizoma_core.py:1053-1076",
        "cost_class": "O(n) per call + O(n log k) selection",
        "note": (
            "decorated-key partial selection (heapq.nlargest), result dicts "
            "only for the selected rows; the audit observed a full-pool sort "
            "(O(n log n)) and a dict per pool row before the pass"
        ),
    },
    "semantic_ranking": {
        "path_line": "src/rhizoma_core.py:1117 + src/rhizoma_core.py:1205-1216",
        "cost_class": "O(n) per call + O(n log depth) / O(n log k) selection",
        "note": (
            "partial selections replace the audit's two full-pool sorts; the "
            "per-call embedding-cache hash scan (src/stores.py:588-597, not an "
            "edit surface) is O(n) per call"
        ),
    },
    "fusion": {
        "path_line": "src/fusion.py:80",
        "cost_class": "O(n) per call",
        "note": (
            "inherent zip in the default WeightedFusion; the opt-in RRFFusion "
            "sorts per signal list and is O(n log n) per call (src/fusion.py:23)"
        ),
    },
    "tiering": {
        "path_line": "src/tiering.py:30",
        "cost_class": "O(n log n) per call",
        "note": "full-pool sort inside tiers; not an edit surface (finding)",
    },
    "contract_funnel": {
        "path_line": "src/rhizoma_core.py:547",
        "cost_class": "O(k) per call",
        "note": (
            "result dicts only for the k selected rows (the pass moved the "
            "funnel behind the selection); the audit observed one dict per pool "
            "row (O(n)) before the pass"
        ),
    },
    "explained": {
        "path_line": "src/rhizoma_core.py:871",
        "cost_class": "O(1) per row when the flag is off",
        "note": "one flag branch, no work when explain is off",
    },
    "dedup": {
        "path_line": "src/dedup.py:265 + src/dedup.py:145 + src/dedup.py:106",
        "cost_class": "O(n x content) per cold call; O(n) per warm call in bound",
        "note": (
            "shingles + 64-family MinHash per candidate; a stage held across "
            "calls reuses signatures through the bounded LRU cache "
            "(DEDUP_SIGNATURE_CACHE_SIZE = 4096), opt-in stage"
        ),
    },
    "query_features": {
        "path_line": "src/query_features.py:295",
        "cost_class": "O(1) per call",
        "note": "bounded by query length, independent of corpus size",
    },
}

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


# --- growth mode (E14 / S24) -------------------------------------------------


def parse_growth_sizes(raw: str) -> List[int]:
    """``--growth-sizes`` as two increasing corpus sizes (N and 2N)."""
    sizes = parse_sizes(raw)
    if len(sizes) != 2:
        raise SystemExit(
            f"efficiency_bench: --growth-sizes must carry exactly two corpus sizes (N and 2N), got {raw!r}"
        )
    if sizes[1] <= sizes[0]:
        raise SystemExit(
            f"efficiency_bench: --growth-sizes must increase (N then 2N), got {raw!r}"
        )
    return sizes


def build_growth_pool(
    corpus: Sequence[Dict[str, Any]], query: str, top_k: int
) -> List[Dict[str, Any]]:
    """The candidate pool the shipped keyword path ranks, shaped like EngramSource's rows.

    One row per corpus document: ``id``/``title``/``content`` plus the
    ``keyword_score`` of the query (the bench's own scorer, the same one
    ``keyword_index_bench`` uses) and the projected ``_temporal`` view exactly
    as ``EngramSource._attach_temporal_view`` produces it (``TemporalFields``
    with deterministic ISO instants), so the recency tie-break and the boost
    read a real instant like the shipped path. Every third row carries a scope
    mapping (the shape ``tests/test_scoped_retrieval.py`` builds: scope fields
    nested under ``scope``) with deterministic trust, visibility, expiry and
    dates, so the scope filter exercises the normalized-scope path and the
    scope-less fast path over the same pool. Deterministic: same corpus +
    query -> same rows, no clock involved.
    """
    from run_benchmark import keyword_score  # noqa: E402 (lazy: growth mode only)
    from sources import TEMPORAL_METADATA_PREFIX, TemporalFields  # noqa: E402

    epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows: List[Dict[str, Any]] = []
    for position, doc in enumerate(corpus):
        created = epoch + timedelta(days=(position * 7) % 365, hours=position % 24)
        updated = created + timedelta(days=(position % 5) + 1)
        row: Dict[str, Any] = {
            "id": doc["id"],
            "title": doc.get("title", ""),
            "content": doc.get("content", ""),
            "keyword_score": keyword_score(query, doc),
        }
        row[TEMPORAL_METADATA_PREFIX] = TemporalFields(
            created_at=created.isoformat(), updated_at=updated.isoformat()
        )
        if position % 3 == 0:
            row["scope"] = {
                "kind": "project",
                "project": "bench",
                "visibility": "private" if position % 9 == 0 else "shared",
                "trust": round(0.1 + 0.8 * ((position // 3) % 10) / 9.0, 2),
                "created_at": created.isoformat(),
                "expires_at": (
                    "2025-06-01T00:00:00+00:00" if position % 15 == 0 else None
                ),
            }
        rows.append(row)
    return rows


def _timed_calls(fn: Callable[[], Any], calls: int) -> List[float]:
    """Per-call latency in ms of *calls* invocations of *fn*."""
    latencies_ms: List[float] = []
    for _ in range(calls):
        started = time.perf_counter()
        fn()
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    return latencies_ms


def _growth_arm(
    latencies_by_size: Dict[int, List[float]],
    audited_class: str,
    path_line: str,
    expected_ratio: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """One arm's report entry: per-size aggregates, growth ratio, audited class."""
    small, large = sorted(latencies_by_size)
    p50_small = summarize(latencies_by_size[small])["p50_ms"]
    p50_large = summarize(latencies_by_size[large])["p50_ms"]
    ratio = round(p50_large / p50_small, 3) if p50_small else None
    entry: Dict[str, Any] = {
        "calls_per_size": {str(size): len(latencies_by_size[size]) for size in sorted(latencies_by_size)},
        "per_size": {str(size): summarize(latencies_by_size[size]) for size in sorted(latencies_by_size)},
        "growth_ratio": ratio,
        "expected_ratio_for_class": round(expected_ratio, 3),
        "audited_class": audited_class,
        "path_line": path_line,
    }
    if extra:
        entry.update(extra)
    return entry


def run_growth(
    sizes: Sequence[int],
    queries_per_size: int,
    seed: int,
    top_k: int,
) -> Dict[str, Any]:
    """The E14 growth measurement: per-call hot-path cost at two corpus sizes.

    Every arm times one shipped operation per call over a pre-built pool (the
    pool build itself is not part of any arm's timed region -- it is the
    caller's candidate source, and ``keyword_index_bench.py`` already measures
    the full-corpus scan separately). The semantic arm warms its embedding
    cache outside the timed loop and reports the one-time build as
    ``warmup_ms``, the principle ``keyword_index_bench.py`` follows for the
    index build. GC is disabled around the timed loops.
    """
    from dedup import SemanticDedup  # noqa: E402
    from fusion import WeightedFusion  # noqa: E402
    from providers import KeywordProvider, NaNProvider  # noqa: E402
    from query_features import analyze  # noqa: E402
    from rhizoma_core import (  # noqa: E402
        SmartRetrieval,
        compile_scope_filter,
        scope_matches,
    )
    from scaling_bench import build_scaling_queries, build_synthetic_corpus  # noqa: E402
    from stores import EmbeddingStore, RerankStore  # noqa: E402
    from tiering import tiers  # noqa: E402

    small, large = sizes[0], sizes[1]
    expected_linear = large / small
    expected_nlogn = 2.0 * math.log(large) / math.log(small)

    keyword_retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)
    scoped_retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)

    # The established offline stub pattern (``_offline`` in bench/test_bench.py,
    # ``offline_provider`` in bench/pipeline_loss_diag.py): embed returns one
    # constant marker vector per text, rerank returns nothing. Stub-level
    # scores by construction; the arm measures cost, not quality.
    semantic_provider = NaNProvider()
    semantic_provider.embed = lambda texts: [[1.0, 0.0] for _ in texts]
    semantic_provider.rerank = lambda query, docs: []
    semantic_retriever = SmartRetrieval(
        provider=semantic_provider,
        strict=False,
        store=EmbeddingStore(),
        rerank_store=RerankStore(),
    )

    arms: Dict[str, Dict[int, List[float]]] = {}
    warmups: Dict[str, float] = {}
    matched_rows: Dict[str, int] = {}

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for size in (small, large):
            corpus = build_synthetic_corpus(size, seed)
            queries = build_scaling_queries(queries_per_size, seed)
            pools = [build_growth_pool(corpus, query, top_k) for query in queries]

            # The semantic arm's one-time embedding build (the stub embeds every
            # content once; the timed loop then runs on the warm cache), reported
            # separately and never mixed into per-call latency -- the principle
            # keyword_index_bench.py follows for the index build.
            started = time.perf_counter()
            semantic_retriever.smart_search(
                queries[0], keyword_results=pools[0], top_k=top_k
            )
            warmups[str(size)] = round((time.perf_counter() - started) * 1000.0, 3)

            keyword_latencies: List[float] = []
            scoped_latencies: List[float] = []
            semantic_latencies: List[float] = []
            scope_loop_latencies: List[float] = []
            for query, pool in zip(queries, pools):
                started = time.perf_counter()
                keyword_retriever.smart_search(query, keyword_results=pool, top_k=top_k)
                keyword_latencies.append((time.perf_counter() - started) * 1000.0)

                started = time.perf_counter()
                scoped_retriever.smart_search(
                    query, keyword_results=pool, top_k=top_k, scope=GROWTH_SCOPE_FILTER
                )
                scoped_latencies.append((time.perf_counter() - started) * 1000.0)

                started = time.perf_counter()
                semantic_retriever.smart_search(query, keyword_results=pool, top_k=top_k)
                semantic_latencies.append((time.perf_counter() - started) * 1000.0)

                # The shipped per-row scope loop (E14/S24): one compile per
                # call, every row decided through the ``scope_matches`` seam
                # against the compiled structure.
                compiled_scope = compile_scope_filter(GROWTH_SCOPE_FILTER)
                started = time.perf_counter()
                [
                    scope_matches(
                        item, GROWTH_SCOPE_FILTER, compiled=compiled_scope
                    )
                    for item in pool
                ]
                scope_loop_latencies.append((time.perf_counter() - started) * 1000.0)

            # fusion / tiering / query-features arms: size-derived inputs.
            fusion_kw = [float(i % 16) for i in range(size)]
            fusion_sem = [float((i * 7) % 13) for i in range(size)]
            fusion_rer = [0.0] * size
            fusion = WeightedFusion()
            fusion_latencies = _timed_calls(
                lambda: fusion.fuse(fusion_kw, fusion_sem, fusion_rer), queries_per_size
            )
            tier_scores = [float(i % 16) for i in range(size)]
            tier_latencies = _timed_calls(lambda: tiers(tier_scores), queries_per_size)
            qf_latencies = _timed_calls(
                lambda: analyze(queries[0]), queries_per_size
            )

            # dedup arms: the expensive one. Cold = a fresh stage per call;
            # warm = one stage across calls over the same content.
            dedup_views = [
                {
                    "id": row["id"],
                    "content": row["content"],
                    "hybrid_score": float(row["keyword_score"]),
                }
                for row in pools[0]
            ]
            dedup_cold_latencies = _timed_calls(
                lambda: SemanticDedup().keep_indices(dedup_views),
                GROWTH_DEDUP_COLD_CALLS,
            )
            warm_stage = SemanticDedup()
            dedup_warm_latencies = _timed_calls(
                lambda: warm_stage.keep_indices(dedup_views),
                GROWTH_DEDUP_WARM_CALLS,
            )

            matched_rows[str(size)] = sum(
                1 for item in pools[0] if scope_matches(item, GROWTH_SCOPE_FILTER)
            )

            arms.setdefault("keyword_ranking", {})[size] = keyword_latencies
            arms.setdefault("keyword_ranking_scoped", {})[size] = scoped_latencies
            arms.setdefault("semantic_ranking", {})[size] = semantic_latencies
            arms.setdefault("scope_filter_loop", {})[size] = scope_loop_latencies
            arms.setdefault("fusion", {})[size] = fusion_latencies
            arms.setdefault("tiering", {})[size] = tier_latencies
            arms.setdefault("query_features", {})[size] = qf_latencies
            arms.setdefault("dedup_cold", {})[size] = dedup_cold_latencies
            arms.setdefault("dedup_warm", {})[size] = dedup_warm_latencies
    finally:
        if gc_was_enabled:
            gc.enable()

    report_arms = {
        "keyword_ranking": _growth_arm(
            arms["keyword_ranking"],
            GROWTH_HOT_PATHS["keyword_ranking"]["cost_class"],
            GROWTH_HOT_PATHS["keyword_ranking"]["path_line"],
            expected_nlogn,
        ),
        "keyword_ranking_scoped": _growth_arm(
            arms["keyword_ranking_scoped"],
            GROWTH_HOT_PATHS["scope_filter"]["cost_class"],
            GROWTH_HOT_PATHS["scope_filter"]["path_line"],
            expected_linear,
            extra={"scope_filter": GROWTH_SCOPE_FILTER, "scope_matched_rows": matched_rows},
        ),
        "semantic_ranking": _growth_arm(
            arms["semantic_ranking"],
            GROWTH_HOT_PATHS["semantic_ranking"]["cost_class"],
            GROWTH_HOT_PATHS["semantic_ranking"]["path_line"],
            expected_nlogn,
            extra={"warmup_ms": warmups},
        ),
        "scope_filter_loop": _growth_arm(
            arms["scope_filter_loop"],
            GROWTH_HOT_PATHS["scope_filter"]["cost_class"],
            GROWTH_HOT_PATHS["scope_filter"]["path_line"],
            expected_linear,
            extra={"note": "the public scope_matches loop, unchanged by the compiled filter"},
        ),
        "fusion": _growth_arm(
            arms["fusion"],
            GROWTH_HOT_PATHS["fusion"]["cost_class"],
            GROWTH_HOT_PATHS["fusion"]["path_line"],
            expected_linear,
        ),
        "tiering": _growth_arm(
            arms["tiering"],
            GROWTH_HOT_PATHS["tiering"]["cost_class"],
            GROWTH_HOT_PATHS["tiering"]["path_line"],
            expected_nlogn,
        ),
        "query_features": _growth_arm(
            arms["query_features"],
            GROWTH_HOT_PATHS["query_features"]["cost_class"],
            GROWTH_HOT_PATHS["query_features"]["path_line"],
            1.0,
        ),
        "dedup_cold": _growth_arm(
            arms["dedup_cold"],
            GROWTH_HOT_PATHS["dedup"]["cost_class"],
            GROWTH_HOT_PATHS["dedup"]["path_line"],
            expected_linear,
        ),
        "dedup_warm": _growth_arm(
            arms["dedup_warm"],
            GROWTH_HOT_PATHS["dedup"]["cost_class"],
            GROWTH_HOT_PATHS["dedup"]["path_line"],
            expected_linear,
            extra={"note": "one stage across calls over identical content"},
        ),
    }

    return {
        "bench": "efficiency-pass E14 growth mode (S24 complexity budget): per-call cost of the retrieval hot paths at two corpus sizes",
        "mode": "growth",
        "workload": (
            "own-scenario synthetic workload: the shipped keyword path over a "
            "pre-built Engram-shaped pool and the offline-stubbed semantic path "
            "(established marker-stub pattern; stub-level scores by construction); "
            "no quality claim, no comparative percentage claim (S18); latency is "
            "a machine measurement, the seed makes inputs repeatable"
        ),
        "parameters": {
            "seed": seed,
            "sizes": [small, large],
            "queries_per_size": queries_per_size,
            "top_k": top_k,
            "gc_disabled_in_timed_loops": True,
        },
        "hot_paths": GROWTH_HOT_PATHS,
        "arms": report_arms,
    }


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
    parser.add_argument(
        "--growth",
        action="store_true",
        help="run the E14 growth mode: per-call hot-path cost at two corpus sizes "
        "(N and 2N) instead of the identity/ontology microbench",
    )
    parser.add_argument(
        "--growth-sizes",
        default=DEFAULT_GROWTH_SIZES,
        metavar="N,2N",
        help=f"the two growth corpus sizes (default {DEFAULT_GROWTH_SIZES})",
    )
    parser.add_argument(
        "--growth-queries",
        type=int,
        default=DEFAULT_GROWTH_QUERIES,
        help=f"queries per size in growth mode (default {DEFAULT_GROWTH_QUERIES})",
    )
    args = parser.parse_args(argv)
    if args.growth:
        if args.growth_queries < 1:
            raise SystemExit("efficiency_bench: --growth-queries must be >= 1")
        sizes = parse_growth_sizes(args.growth_sizes)
        report = run_growth(sizes, args.growth_queries, args.seed, DEFAULT_GROWTH_TOP_K)
        print(json.dumps(report, indent=2))
        return 0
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