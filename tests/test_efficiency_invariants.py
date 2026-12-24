"""Efficiency invariants pinned for the E14 complexity pass (S24).

Spec: ``odd/tasks/product-evolution.md`` E14 (S24, S7). The pass changes the
cost class of the retrieval hot paths without moving one output byte, so this
suite pins both halves of that claim:

* the per-call constant work: the scope filter compiles once per call (not
  once per row) and reads the clock once per call -- pinned by counting the
  compiles and the clock reads a scoped search makes over an N-row pool;
* output byte-identity: the keyword path over a fixture set and the shipped
  79-query corpus, and the offline-stubbed semantic path over a fixed clock,
  are compared against the pre-optimization algorithm written plainly in this
  file (the reference) and against golden digests recorded before the pass.

The semantic fixtures run the established offline stub pattern
(``VectorStubProvider`` in ``bench/test_expansion_eval.py``: a ``Provider``
subclass whose ``embed``/``rerank`` are local) with a pinned clock, so the
golden bytes carry no clock-derived field. The reference keyword implementation
mirrors the shipped algorithm as it was before the pass: resolve the scope
filter, filter with ``scope_matches``, abstain on an all-zero scored pool, one
recency instant per row, one result dict per row, a stable full-pool sort and
the caller's slice. The scope filter's own decisions are pinned separately
(compiled-vs-public equivalence over a matrix), because the reference pins the
ranking construction, ordering and slice -- not the filter.

Determinism: no test here reads a live endpoint or the wall clock except where
a fixed clock is injected; the fixture bytes are therefore repeatable.
"""

import hashlib
import json
import os
import sys
import time
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "bench"))

from candidate_store import scope_matches  # noqa: E402
from dedup import SemanticDedup  # noqa: E402
from memory import MemoryFactors  # noqa: E402
from providers import KeywordProvider, Provider  # noqa: E402
from rhizoma_core import (  # noqa: E402
    SCORE_PARTS_KEY,
    SmartRetrieval,
    resolve_scope_filter,
)
from sources import TEMPORAL_METADATA_PREFIX  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

BENCH_DIR = REPO_ROOT / "bench"

# The fixed instant every semantic fixture runs against (2026-01-01T00:00:00Z):
# the boost reads one shared instant per search and the golden bytes must not
# carry a clock-derived field.
FIXED_EPOCH = 1767225600.0

# The golden digests of the semantic fixture bytes, recorded at HEAD a55dd75
# before the E14 change (the capture script ran the shipped path over the same
# fixtures, stub provider and fixed clock). Any move of one output byte fails
# these pins.
SEMANTIC_GOLDEN_SHA256 = (
    "06cace69ffa717a0edf304ab140f2498d80c943584e261c47e1f4d03b56dc5ac"
)


class EfficiencyStubProvider(Provider):
    """Offline stub in the established bench-test pattern (no socket, no key).

    ``embed`` returns one constant marker vector per text and ``rerank``
    returns nothing, so the semantic stage scores every candidate identically:
    the fixtures measure the shipped ranking construction, not a quality claim.
    """

    def embed(self, texts, *, role="document"):
        return [[1.0, 0.0] for _ in texts]

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "efficiency-stub"


def fixture_rows():
    """Hand-built rows: ties, instants, scope shapes, junk, private/expired."""
    return [
        # three exact score ties at 2.0, mixed instants (dated / undated)
        {"id": 1, "title": "tie a", "content": "alpha beta", "keyword_score": 2.0,
         "_temporal": {"created_at": "2025-12-20T00:00:00+00:00",
                       "updated_at": "2025-12-21T00:00:00+00:00"}},
        {"id": 2, "title": "tie b", "content": "alpha beta", "keyword_score": 2.0},
        {"id": 3, "title": "tie c", "content": "alpha beta", "keyword_score": 2.0,
         "_temporal": {"created_at": "2025-12-19T00:00:00+00:00"}},
        {"id": 4, "title": "high", "content": "alpha beta gamma", "keyword_score": 3.0,
         "_temporal": {"created_at": "2025-12-18T00:00:00+00:00"}},
        # scope shapes: nested, flat, metadata
        {"id": 5, "title": "scoped nested", "content": "alpha delta", "keyword_score": 2.5,
         "scope": {"kind": "project", "project": "ai_suite", "visibility": "shared",
                   "trust": 0.9, "created_at": "2025-12-17T00:00:00+00:00"}},
        {"id": 6, "title": "scoped flat", "content": "alpha delta", "keyword_score": 2.5,
         "kind": "project", "project": "other", "visibility": "shared", "trust": 0.8},
        {"id": 7, "title": "scoped metadata", "content": "alpha delta", "keyword_score": 2.5,
         "metadata": {"scope": {"kind": "technical", "project": "ai_suite", "trust": 0.2}}},
        # private row (excluded without include_private / a matching identity)
        {"id": 8, "title": "private", "content": "alpha epsilon", "keyword_score": 2.5,
         "scope": {"kind": "project", "project": "ai_suite", "visibility": "private",
                   "agent": "agent-x", "trust": 0.95}},
        # expired row (excluded without include_expired)
        {"id": 9, "title": "expired", "content": "alpha zeta", "keyword_score": 2.5,
         "scope": {"kind": "project", "project": "ai_suite", "visibility": "shared",
                   "trust": 0.9, "expires_at": "2025-06-01T00:00:00+00:00"}},
        # a string-numeric score (floats fine) and a junk score (raises)
        {"id": 10, "title": "str score", "content": "alpha eta", "keyword_score": "1.5"},
        {"id": 11, "title": "low", "content": "alpha theta", "keyword_score": 0.5},
        {"id": 12, "title": "junk score", "content": "alpha iota", "keyword_score": "junk"},
    ]


SCOPES = {
    "none": None,
    "kind": {"kind": "project"},
    "project_trust": {"kind": "project", "project": "ai_suite", "min_trust": 0.3},
    "with_since": {"kind": "project", "project": "ai_suite",
                   "since": "2025-12-01T00:00:00+00:00"},
    "private_ok": {"kind": "project", "project": "ai_suite", "include_private": True},
    "expired_ok": {"kind": "project", "project": "ai_suite", "include_expired": True},
}
TOP_KS = (1, 3, 10, 0, -2, None, 100)


# --- the reference: the pre-optimization keyword algorithm, written plainly ---


def _ref_parse_timestamp(value):
    """``MemoryFactors._parse_timestamp``'s rule, mirrored: ISO with Z, else epoch."""
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        try:
            return float(value)
        except (ValueError, TypeError):
            return 0.0


def _ref_instant(row):
    """The row's recency instant: the temporal view first, then the bare keys."""
    temporal = row.get(TEMPORAL_METADATA_PREFIX)
    value = None
    if isinstance(temporal, Mapping):
        updated = temporal.get("updated_at")
        value = updated if updated is not None else temporal.get("created_at")
    elif temporal is not None:
        effective = getattr(temporal, "effective", None)
        if callable(effective):
            value = effective()
    if value is None:
        for key in ("timestamp", "updated_at", "created_at"):
            value = row.get(key)
            if value is not None:
                break
    if value is None:
        return None
    try:
        parsed = _ref_parse_timestamp(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _ref_contract_row(row, retriever):
    """``_apply_contract_keys`` + ``_keyword_result_row`` with the stage off."""
    new_r = {
        k: v for k, v in row.items()
        if k != SCORE_PARTS_KEY and not str(k).startswith(TEMPORAL_METADATA_PREFIX)
    }
    defaults = {
        "id": None, "title": "", "content": "", "keyword_score": 0.0,
        "semantic_score": 0.0, "rerank_score": 0.0, "fusion_score": 0.0,
        "hybrid_score": 0.0, "provider": "", "tier": "",
    }
    for k, v in defaults.items():
        if k not in new_r:
            new_r[k] = v
    for key in ("keyword_score", "semantic_score", "rerank_score",
                "fusion_score", "hybrid_score"):
        new_r[key] = float(new_r[key])
    new_r["provider"] = retriever.provider.name()
    new_r["tier"] = "keyword"
    # The invalidation stage is off in every fixture: the factor is 1.0 and the
    # multiplication is exact, so the ordering key is the keyword score itself.
    new_r["hybrid_score"] = new_r["keyword_score"] * 1.0
    new_r["fusion_score"] = new_r["hybrid_score"]
    if retriever._auto_fallback_reason:
        new_r["degraded_reason"] = retriever._auto_fallback_reason
    return new_r


def reference_keyword_search(retriever, rows, scope, top_k):
    """The shipped keyword ranking before the pass: build all, sort all, slice.

    The scope filter itself stays the shipped public contract
    (``resolve_scope_filter`` + ``scope_matches``): this reference pins the
    ranking construction, ordering and slice semantics -- including the
    abstention rule, the recency tie-break and the ``rows[:top_k]`` slice for
    every ``top_k`` shape -- not the filter's decisions, which are pinned by
    the compiled-vs-public equivalence test below.
    """
    scope_filter = resolve_scope_filter(scope)
    if scope_filter is not None:
        rows = [item for item in (rows or ()) if scope_matches(item, scope_filter)]
    if not rows:
        return []
    scored = []
    for r in rows:
        raw = r.get("keyword_score")
        if raw is None:
            continue
        try:
            scored.append(float(raw))
        except (TypeError, ValueError):
            continue
    if scored and max(scored) <= 0.0:
        return []
    k_top = top_k or retriever.top_k
    ranked = [(_ref_contract_row(r, retriever), _ref_instant(r)) for r in rows]
    ranked.sort(
        key=lambda pair: (
            pair[0]["hybrid_score"],
            pair[1] if pair[1] is not None else float("-inf"),
        ),
        reverse=True,
    )
    return [new_r for new_r, _ in ranked[:k_top]]


def keyword_retriever():
    return SmartRetrieval(provider=KeywordProvider(), strict=False, explain=False)


def semantic_retriever():
    return SmartRetrieval(
        provider=EfficiencyStubProvider(),
        strict=False,
        store=EmbeddingStore(),
        rerank_store=RerankStore(),
        memory_factors=MemoryFactors(clock=lambda: FIXED_EPOCH),
        rerank_depth=3,
        explain=False,
        reranker="provider",
    )


def run_case(fn):
    try:
        return {"results": fn()}
    except Exception as exc:  # the raise shape is data too
        return {"raised": type(exc).__name__, "message": str(exc)}


# --- RED: the per-call constant work the pass introduces -----------------------


def test_scope_filter_compiles_once_per_call(monkeypatch):
    """The compiled scope filter is built once per call, not once per row.

    A scoped search over an N-row pool compiles the filter exactly once: the
    build count must not scale with the pool. Before the pass there is no
    compiled filter at all, so the count is zero and this fails.
    """
    import rhizoma.core.rhizoma_core as rhizoma_core

    builds = {"n": 0}
    real = getattr(rhizoma_core, "compile_scope_filter", None)
    if real is None:
        pytest.fail(
            "rhizoma_core.compile_scope_filter does not exist: the scope filter "
            "is not compiled once per call (E14/S24)"
        )

    def counting_compile(scope_filter, **kwargs):
        builds["n"] += 1
        return real(scope_filter, **kwargs)

    monkeypatch.setattr(rhizoma_core, "compile_scope_filter", counting_compile)
    rows = [
        {"id": i, "title": f"row {i}", "content": "alpha beta", "keyword_score": 1.0,
         "scope": {"kind": "project", "project": "p", "visibility": "shared"}}
        for i in range(200)
    ]
    retriever = keyword_retriever()
    results = retriever.smart_search("alpha", keyword_results=rows, top_k=5,
                                     scope={"kind": "project", "project": "p"})
    assert len(results) == 5
    assert builds["n"] == 1, (
        f"the scope filter compiled {builds['n']} times over a 200-row pool; "
        "it must compile once per call"
    )


def test_scope_filter_reads_the_clock_once_per_call(monkeypatch):
    """A scoped search reads the clock once per call, not once per row.

    ``scope_matches`` reads ``time.time()`` per call, so a row-by-row filter
    over an N-row pool reads the clock N times; the compiled filter resolves
    one instant for the whole call. Before the pass this fails with N reads.
    """
    reads = {"n": 0}
    real_time = time.time

    def counting_time():
        reads["n"] += 1
        return real_time()

    rows = [
        {"id": i, "title": f"row {i}", "content": "alpha beta gamma",
         "keyword_score": 1.0,
         "scope": {"kind": "project", "project": "p", "visibility": "shared"}}
        for i in range(150)
    ]
    retriever = keyword_retriever()
    monkeypatch.setattr(time, "time", counting_time)
    try:
        results = retriever.smart_search("alpha", keyword_results=rows, top_k=5,
                                         scope={"kind": "project", "project": "p"})
    finally:
        monkeypatch.undo()
    assert len(results) == 5
    assert reads["n"] == 1, (
        f"the scoped search read the clock {reads['n']} times over a 150-row "
        "pool; the compiled filter must resolve one instant per call"
    )


def test_compiled_filter_decisions_match_scope_matches():
    """The compiled filter decides exactly what ``scope_matches`` decides.

    Over the fixture matrix (scope shapes x filters x explicit instants,
    including expiry boundaries, trust cuts, unreadable bounds and junk
    min_trust), ``CompiledScopeFilter.matches`` equals
    ``scope_matches(item, filter, now=X)`` for every pair.
    """
    from candidate_store import compile_scope_filter

    now = FIXED_EPOCH
    items = fixture_rows()
    # boundary expiry items: one just expired, one just fresh
    items = items + [
        {"id": 100, "title": "expiring", "content": "alpha", "keyword_score": 1.0,
         "scope": {"kind": "project", "project": "ai_suite",
                   "expires_at": now - 1.0}},
        {"id": 101, "title": "fresh", "content": "alpha", "keyword_score": 1.0,
         "scope": {"kind": "project", "project": "ai_suite",
                   "expires_at": now + 3600.0}},
        # scope-less shapes: bare row, nested non-mapping scope, junk metadata
        {"id": 102, "title": "bare", "content": "alpha", "keyword_score": 1.0},
        {"id": 103, "title": "junk scope", "content": "alpha", "keyword_score": 1.0,
         "scope": "not-a-mapping"},
        {"id": 104, "title": "junk metadata", "content": "alpha", "keyword_score": 1.0,
         "metadata": 5},
    ]
    filters = [
        {},
        {"kind": "project"},
        {"kind": "project", "project": "ai_suite"},
        {"kind": "project", "project": "ai_suite", "min_trust": 0.3},
        {"kind": "project", "project": "ai_suite", "since": "2025-12-01T00:00:00+00:00"},
        {"kind": "project", "project": "ai_suite", "until": "2025-12-31T00:00:00+00:00"},
        {"kind": "project", "project": "ai_suite", "include_private": True},
        {"kind": "project", "project": "ai_suite", "include_expired": True},
        {"kind": "project", "agent": "agent-x"},
        {"kind": "project", "user": "u1"},
        {"kind": "technical", "trust": None},
        {"kind": "project", "since": "not-a-date"},          # unreadable bound
        {"kind": "project", "until": "not-a-date"},
        {"min_trust": "0.5"},                                 # junk cut (string numeric)
        {"min_trust": "junk"},                                # junk cut (raises)
        {"visibility": "private"},
        {"visibility": "shared", "include_expired": True},
    ]
    mismatches = []
    for scope_filter in filters:
        # the junk-min_trust filter that raises must raise on the same items
        # through both paths; compare the raise shape too.
        try:
            compiled = compile_scope_filter(scope_filter, now=now)
            compiled_raises = None
        except Exception as exc:
            compiled = None
            compiled_raises = type(exc).__name__
        for item in items:
            try:
                expected = scope_matches(dict(item), scope_filter, now=now)
                expected_raises = None
            except Exception as exc:
                expected_raises = type(exc).__name__
            if compiled is None:
                got_raises = compiled_raises
                got = None
            else:
                try:
                    got = compiled.matches(dict(item))
                    got_raises = None
                except Exception as exc:
                    got = None
                    got_raises = type(exc).__name__
            if got_raises != expected_raises or (
                got_raises is None and got != expected
            ):
                mismatches.append({
                    "filter": scope_filter, "item_id": item.get("id"),
                    "expected": expected, "expected_raises": expected_raises,
                    "got": got, "got_raises": got_raises,
                })
    assert not mismatches, f"compiled filter diverges from scope_matches: {mismatches[:5]}"


def test_dedup_signature_cache_is_bounded_and_lru():
    """The dedup signature cache evicts at the documented bound, LRU order.

    A stage held across calls over more distinct contents than the bound keeps
    at most ``DEDUP_SIGNATURE_CACHE_SIZE`` entries; the most recent ones stay
    and a fresh content re-inserts with the oldest going. Output stays correct
    throughout (unique contents never suppress each other).
    """
    import dedup
    from dedup import normalize_tokens

    bound = dedup.DEDUP_SIGNATURE_CACHE_SIZE
    assert bound > 0
    stage = SemanticDedup(threshold=0.8)
    assert hasattr(stage, "_signature_cache"), (
        "SemanticDedup carries no signature cache: repeat calls over identical "
        "content recompute the MinHash signatures (E14/S24)"
    )

    def content(i):
        # distinct single-shingle contents: unique shingle sets, so nothing is
        # ever suppressed and every candidate survives.
        return f"unique{i} tokens here"

    def key(i):
        # the cache is keyed by the normalized token tuple: hashable by
        # construction and the exact identity the shingles depend on.
        return tuple(normalize_tokens(content(i)))

    first = [content(i) for i in range(bound + 5)]
    rows = [{"id": i, "content": c, "hybrid_score": 1.0} for i, c in enumerate(first)]
    kept = stage.keep_indices(rows)
    assert kept == list(range(len(rows)))
    assert len(stage._signature_cache) == bound, (
        f"the cache holds {len(stage._signature_cache)} entries past a bound "
        f"of {bound}"
    )
    # LRU order: the oldest content went, the most recent stayed
    assert key(0) not in stage._signature_cache
    assert key(bound + 4) in stage._signature_cache
    # a fresh call over two new contents inserts both with the two oldest
    # entries evicting (a 1-candidate pool has nothing to compare and the
    # stage correctly never hashes it)
    fresh = [
        {"id": 999, "content": content(bound + 100), "hybrid_score": 1.0},
        {"id": 1000, "content": content(bound + 99), "hybrid_score": 1.0},
    ]
    kept = stage.keep_indices(fresh)
    assert kept == [0, 1]
    assert len(stage._signature_cache) == bound
    assert key(bound + 100) in stage._signature_cache
    assert key(bound + 99) in stage._signature_cache
    assert key(5) not in stage._signature_cache
    assert key(6) not in stage._signature_cache
    # a repeated call over the pool returns the same decision, from cache or not
    again = stage.keep_indices(rows)
    assert again == list(range(len(rows)))


# --- PRESERVE: output byte-identity -------------------------------------------


def test_keyword_path_matches_the_reference_on_fixtures():
    """The keyword path is byte-identical to the pre-pass algorithm.

    Fixture set (ties, instants, scope shapes, private/expired rows, junk
    scores, string-numeric scores) x scopes x top_k shapes -- including the
    degenerate ``0``, ``-2`` and ``None`` -- compared as JSON bytes.
    """
    retriever = keyword_retriever()
    rows = fixture_rows()
    no_junk = [r for r in rows if r["id"] != 12]
    cases = []
    for scope_name, scope in SCOPES.items():
        for top_k in TOP_KS:
            cases.append((scope_name, top_k, no_junk, scope))
    cases.append(("junk_unscoped", 10, rows, None))
    for scope_name, top_k, case_rows, scope in cases:
        shipped = run_case(lambda: retriever.smart_search(
            "alpha", keyword_results=[dict(r) for r in case_rows], top_k=top_k,
            scope=scope))
        reference = run_case(lambda: reference_keyword_search(
            retriever, [dict(r) for r in case_rows], scope, top_k))
        assert json.dumps(shipped, indent=2) == json.dumps(reference, indent=2), (
            f"keyword path diverges from the reference: scope={scope_name} "
            f"top_k={top_k}"
        )


def test_keyword_path_matches_the_reference_on_79_queries():
    """The shipped 79-query keyword arm is byte-identical to the reference.

    The published corpus and queries, the shipped candidate build, one scope
    variant over a scope-augmented pool, and the raise shapes recorded as data.
    """
    from run_benchmark import build_candidates

    retriever = keyword_retriever()
    corpus = [
        json.loads(line)
        for line in (BENCH_DIR / "corpus.jsonl").read_text().splitlines()
        if line.strip()
    ]
    queries = [
        json.loads(line)
        for line in (BENCH_DIR / "queries.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(corpus) == 70 and len(queries) == 79

    for entry in queries:
        pool = build_candidates(corpus, entry["query"])
        shipped = run_case(lambda: retriever.smart_search(
            entry["query"], keyword_results=pool, top_k=10))
        reference = run_case(lambda: reference_keyword_search(
            retriever, pool, None, 10))
        assert json.dumps(shipped, indent=2) == json.dumps(reference, indent=2), (
            f"79-query keyword arm diverges on {entry['query']!r}"
        )

    # a scoped arm over scope-augmented rows (the shipped rows carry no scope,
    # so a filter would exclude everything -- the augmented copy is the arm
    # that exercises the filter over real rankings)
    augmented = []
    for doc in corpus:
        row = dict(doc)
        if doc["id"] % 3 == 0:
            row["scope"] = {
                "kind": "project", "project": "ai_suite", "visibility": "shared",
                "trust": 0.1 + 0.8 * ((doc["id"] // 3) % 10) / 9.0,
                "created_at": "2025-12-%02dT00:00:00+00:00" % (1 + doc["id"] % 28),
            }
        augmented.append(row)
    scope = {"kind": "project", "project": "ai_suite", "min_trust": 0.3}
    for entry in queries[:20]:
        pool = build_candidates(augmented, entry["query"])
        shipped = run_case(lambda: retriever.smart_search(
            entry["query"], keyword_results=pool, top_k=10, scope=scope))
        reference = run_case(lambda: reference_keyword_search(
            retriever, pool, scope, 10))
        assert json.dumps(shipped, indent=2) == json.dumps(reference, indent=2), (
            f"scoped 79-query arm diverges on {entry['query']!r}"
        )


def test_semantic_path_golden_digest():
    """The offline-stubbed semantic path keeps its pre-pass golden bytes.

    Fixed clock, stub provider, fixture set x scopes x top_k: the JSON bytes
    hash to the digest recorded before the pass, and the readable projections
    (ids, scores, tiers) pin the same bytes for a human reader.
    """
    retriever = semantic_retriever()
    rows = [r for r in fixture_rows() if r["id"] != 12]
    cases = []
    for scope_name, scope in SCOPES.items():
        for top_k in (3, 10):
            cases.append({"scope": scope_name, "top_k": top_k,
                          "case": run_case(lambda: retriever.smart_search(
                              "alpha", keyword_results=[dict(r) for r in rows],
                              top_k=top_k, scope=scope))})
    all_rows = fixture_rows()
    cases.append({"scope": "junk_unscoped", "top_k": 10,
                  "case": run_case(lambda: retriever.smart_search(
                      "alpha", keyword_results=[dict(r) for r in all_rows],
                      top_k=10))})

    digest = hashlib.sha256(json.dumps(cases, indent=2).encode("utf-8")).hexdigest()
    assert digest == SEMANTIC_GOLDEN_SHA256, (
        f"semantic golden bytes moved: {digest} != {SEMANTIC_GOLDEN_SHA256}"
    )

    # readable projections of the same bytes (recorded at capture time: the
    # 2.5 tie group leads on the undated rows' boost 1.0, the dated 3.0 row
    # drops behind on its recency boost, row 11 misses the cut at top_k=10)
    by_scope = {(c["scope"], c["top_k"]): c["case"] for c in cases}
    kind_top10 = by_scope[("kind", 10)]["results"]
    assert [r["id"] for r in kind_top10] == [5, 6]
    assert all(r["hybrid_score"] == 1.0 for r in kind_top10)
    assert all(r["tier"] == "weak" for r in kind_top10)
    none_top10 = by_scope[("none", 10)]["results"]
    assert [r["id"] for r in none_top10] == [5, 6, 7, 8, 9, 2, 10, 4, 1, 3]
    assert all(r["hybrid_score"] == 1.0 for r in none_top10[:5])
    assert all(r["tier"] == "soft" for r in none_top10[:5])
    junk = by_scope[("junk_unscoped", 10)]
    assert junk["raised"] == "ValueError"


def test_two_runs_are_byte_identical():
    """Determinism: the same inputs produce the same bytes, run over run."""
    keyword = keyword_retriever()
    rows = [dict(r) for r in fixture_rows() if r["id"] != 12]
    first = json.dumps(keyword.smart_search("alpha", keyword_results=rows, top_k=7),
                       indent=2)
    second = json.dumps(keyword.smart_search("alpha", keyword_results=rows, top_k=7),
                       indent=2)
    assert first == second

    semantic = semantic_retriever()
    srows = [dict(r) for r in fixture_rows() if r["id"] != 12]
    first = json.dumps(semantic.smart_search("alpha", keyword_results=srows, top_k=7),
                       indent=2)
    second = json.dumps(semantic.smart_search("alpha", keyword_results=srows, top_k=7),
                       indent=2)
    assert first == second


def test_growth_bench_reports_cost_classes():
    """The growth bench runs and reports the audited cost-class table.

    A tiny-size run pins the CLI contract of the E14 growth mode: the report
    carries the mode, the parameters, the hot-path table (every entry with a
    ``path:line`` and a cost class) and one arm per measured hot path with its
    observed growth ratio.
    """
    import efficiency_bench

    report = efficiency_bench.run_growth([32, 64], 1, 42, 10)
    assert report["mode"] == "growth"
    assert report["parameters"]["sizes"] == [32, 64]
    assert len(report["hot_paths"]) == 9
    for name, entry in report["hot_paths"].items():
        assert entry["path_line"], name
        assert entry["cost_class"], name
    assert len(report["arms"]) == 9
    for name, arm in report["arms"].items():
        assert arm["audited_class"], name
        assert arm["path_line"], name
        assert isinstance(arm["growth_ratio"], float), name
        assert arm["per_size"]["32"]["calls"] >= 1
    # the dedup arms carry their documented call counts per size
    assert report["arms"]["dedup_cold"]["per_size"]["32"]["calls"] == 1
    assert report["arms"]["dedup_warm"]["per_size"]["32"]["calls"] == 3
