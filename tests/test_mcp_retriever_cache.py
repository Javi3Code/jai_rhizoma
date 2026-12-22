"""Retriever-cache amortization for the MCP transport (ontological-perf T4, S1).

The verified premise: the MCP transport built a fresh retriever per call --
``run_smart_search`` and ``run_find_related`` each call ``get_smart_retrieval``,
which constructs a new ``EmbeddingStore`` (reading the whole disk cache at
construction), a new ``RerankStore``, a new provider and fusion, and a new
``SmartRetrieval``. The retriever's single-slot index caches
(``_keyword_index_cache`` / ``_ann_cache`` in ``rhizoma_core``) die with the
instance, so the index builds they guard are re-paid per query. The transport
now caches the retriever per ``(plan, environment snapshot)``; the invalidation
story lives on ``get_smart_retrieval``'s docstring.

What this suite pins, one group per contract line:

* reuse: repeated ``get_smart_retrieval`` / ``run_smart_search`` calls over one
  configuration return the same retriever and byte-identical results;
* keying: a different store configuration (``NAN_CACHE_PATH``) or a different
  plan is a different cache entry -- a fresh build, never a stale reuse;
* invalidation: an environment change is a new key and a fresh build, and a
  changed pool rebuilds the retriever's content-keyed index cache -- the cached
  retriever can never serve a stale index, because the key is recomputed from
  the current pool on every search;
* the default path: the first call over an empty cache builds exactly what the
  pre-T4 transport built, results are byte-identical to the reference
  retriever, and a monkeypatched ``get_smart_retrieval`` is always honored
  (the cache lives inside the real function, so the existing test pattern that
  replaces it keeps working);
* the bound: the cache holds at most ``RETRIEVER_CACHE_MAX_ENTRIES`` entries,
  oldest inserted evicted first.

Plus the offline instrument (ontological-perf T4, S1): repeated smart_search
calls over one pool with ``keyword_index=True``, before (a fresh retriever per
call -- the pre-T4 MCP shape) vs after (one retriever kept alive across calls
-- the shape the process-level cache now preserves). The structural facts are
asserted (the index is built K times before, once after); the latency numbers
are printed for the report and are a machine measurement, never an assertion.

No test reads ``~/.engram`` and no test touches the network.
"""

import json
import os
import random
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (
    os.path.join(REPO, "src"),
    os.path.join(REPO, "tools", "mcp"),
    os.path.join(REPO, "bench"),
):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import keyword_index as keyword_index_module  # noqa: E402
import rhizoma_mcp as mcp  # noqa: E402  (importing it puts src/ on sys.path)
from fusion import WeightedFusion  # noqa: E402
from providers import KeywordProvider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from run_benchmark import build_candidates  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

VOCAB = (
    "token", "bucket", "rate", "limit", "memory", "vector", "index", "query",
    "rerank", "fusion", "embedding", "provider", "cache", "store", "graph",
)


def _seeded_corpus(size: int, seed: int) -> list:
    """The dense synthetic corpus shape the keyword bench measures at."""
    rng = random.Random(seed)
    docs = []
    for doc_id in range(1, size + 1):
        words = [rng.choice(VOCAB) for _ in range(rng.randint(3, 25))]
        docs.append(
            {"id": doc_id, "title": f"note {doc_id}", "content": " ".join(words)}
        )
    return docs


def _rows(corpus: list, query: str) -> list:
    """The bench candidate pool: every doc scored with the exact overlap scorer."""
    return build_candidates(corpus, query)


def _cache() -> "dict | None":
    """The module cache, or ``None`` while the cache does not exist yet."""
    return getattr(mcp, "_RETRIEVER_CACHE", None)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """The offline keyword configuration, with the retriever cache cleared.

    The cache is process-level module state: every test starts from an empty
    one (and leaves it empty), so no test can observe another's entry. The
    ``getattr`` guard keeps the fixture working before the cache exists.
    """
    for name in (
        "NAN_ROUTER",
        "NAN_STRATEGY",
        "NAN_FUSION",
        "NAN_TELEMETRY_PATH",
        "NAN_RERANK_CACHE_PATH",
        "NAN_ENGRAM_DB",
        "NAN_EMBED_API_KEY",
        "NAN_API_KEY",
        "NAN_POOL_WIDTH",
        "NAN_TOP_K",
        "NAN_RERANK_DEPTH",
        "NAN_RERANKER",
        "NAN_EXPLAIN",
        "NAN_CANDIDATE_SOURCE",
        "NAN_USE_ENGRAM_CANDIDATES",
        "RHIZOMA_ANN",
        "RHIZOMA_ANN_NPROBE",
        "RHIZOMA_ANN_K",
        "RHIZOMA_ANN_MIN_POOL",
        "RHIZOMA_STRICT",
        "JAI_CTX_STRICT",
        "NAN_STRICT",
        "RHIZOMA_LOCAL_STORE_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAN_PROVIDER", "keyword")
    monkeypatch.setenv("NAN_CACHE_PATH", str(tmp_path / "embeddings.json"))
    monkeypatch.setenv("NAN_RERANK_CACHE_PATH", str(tmp_path / "rerank.json"))
    cache = _cache()
    if cache is not None:
        cache.clear()
    yield tmp_path
    cache = _cache()
    if cache is not None:
        cache.clear()


# --- reuse ------------------------------------------------------------------


def test_repeated_get_smart_retrieval_reuses_one_instance(clean_env):
    """The amortization itself: one configuration, one retriever."""
    first = mcp.get_smart_retrieval()
    second = mcp.get_smart_retrieval()
    assert first is second, (
        "the same configuration must reuse the cached retriever instead of "
        "building a fresh one per call"
    )


def test_run_smart_search_reuses_the_retriever_and_results(clean_env):
    """Two transport calls over one configuration: byte-identical results and
    a single cache entry -- no thrash, no rebuild."""
    pool = _rows(_seeded_corpus(40, 1), "memory vector")
    first, error = mcp.run_smart_search(
        "memory vector", keyword_results=pool, top_k=5
    )
    second, error_again = mcp.run_smart_search(
        "memory vector", keyword_results=pool, top_k=5
    )
    assert error is None and error_again is None
    assert json.dumps(first) == json.dumps(second)
    cache = _cache()
    assert cache is not None and len(cache) == 1, (
        "one configuration must occupy exactly one cache entry"
    )


# --- keying per store / plan ------------------------------------------------


def test_store_configuration_is_keyed_separately(clean_env, monkeypatch):
    """A different embedding cache path is a different store: a different
    entry, a fresh build -- and the first configuration stays cached."""
    first = mcp.get_smart_retrieval()
    monkeypatch.setenv("NAN_CACHE_PATH", str(clean_env / "other-embeddings.json"))
    second = mcp.get_smart_retrieval()
    assert first is not second
    cache = _cache()
    assert cache is not None and len(cache) == 2
    monkeypatch.setenv("NAN_CACHE_PATH", str(clean_env / "embeddings.json"))
    third = mcp.get_smart_retrieval()
    assert third is first, "the first configuration must still be cached"


def test_plan_is_keyed_separately(clean_env):
    """The plan the retriever is built from is part of the key: two plans are
    two entries, and each plan comes back as the instance it built."""
    import gating

    weighted = gating.plan_for_strategy("weighted", top_k=10, rerank_depth=20)
    rrf = gating.plan_for_strategy("rrf", top_k=10, rerank_depth=20)
    first = mcp.get_smart_retrieval(plan=weighted)
    second = mcp.get_smart_retrieval(plan=rrf)
    assert first is not second
    again = mcp.get_smart_retrieval(plan=weighted)
    assert again is first


# --- invalidation -----------------------------------------------------------


def test_environment_change_rebuilds(clean_env, monkeypatch):
    """Any environment change is a new key: a fresh build that honors the new
    environment (PRESERVE shape -- the pre-T4 transport rebuilt per call too).
    """
    first = mcp.get_smart_retrieval()
    monkeypatch.setenv("NAN_STRATEGY", "rrf")
    second = mcp.get_smart_retrieval()
    assert first is not second
    from fusion import RRFFusion

    assert isinstance(second.fusion, RRFFusion), (
        "the rebuilt retriever must reflect the changed environment"
    )


def test_pool_change_rebuilds_the_index_cache(clean_env):
    """The invalidation story's load-bearing property: the retriever the cache
    keeps alive rebuilds its content-keyed index when the pool changes, and a
    single slot means a returning pool rebuilds again -- no entry can outlive
    its pool, so staleness is impossible by design.
    """
    corpus_a = _seeded_corpus(80, 42)
    corpus_b = _seeded_corpus(80, 99)
    retriever = SmartRetrieval(
        provider=KeywordProvider(),
        store=EmbeddingStore(cache_path=None),
        keyword_index=True,
    )
    pool_a = _rows(corpus_a, "token bucket")
    pool_b = _rows(corpus_b, "token bucket")
    retriever.smart_search("token bucket", keyword_results=pool_a, top_k=10)
    assert retriever._keyword_index_cache is not None
    cached_index = retriever._keyword_index_cache[1]
    retriever.smart_search("token bucket", keyword_results=pool_a, top_k=10)
    assert retriever._keyword_index_cache[1] is cached_index, (
        "the same pool content reuses the cached index"
    )
    retriever.smart_search("token bucket", keyword_results=pool_b, top_k=10)
    changed_index = retriever._keyword_index_cache[1]
    assert changed_index is not cached_index, "a changed pool rebuilds"
    retriever.smart_search("token bucket", keyword_results=pool_a, top_k=10)
    assert retriever._keyword_index_cache[1] is not changed_index, (
        "the single slot was replaced; the returning pool rebuilds"
    )


def test_run_smart_search_over_changing_pools_never_serves_a_stale_answer(
    clean_env,
):
    """Transport level: the cached retriever serves pool A, then pool B, then
    pool A again -- each answer tracks its own pool, byte-identically.
    """
    pool_a = _rows(_seeded_corpus(60, 11), "memory")
    pool_b = _rows(_seeded_corpus(60, 23), "memory")
    first_a, error = mcp.run_smart_search("memory", keyword_results=pool_a, top_k=5)
    middle_b, error_b = mcp.run_smart_search("memory", keyword_results=pool_b, top_k=5)
    second_a, error_again = mcp.run_smart_search("memory", keyword_results=pool_a, top_k=5)
    assert error is None and error_b is None and error_again is None
    assert json.dumps(first_a) == json.dumps(second_a), (
        "the same pool over the cached retriever answers identically"
    )
    assert json.dumps(middle_b) != json.dumps(first_a), (
        "a different pool must not be answered with the previous pool's ranking"
    )


# --- the default path -------------------------------------------------------


def test_default_path_is_byte_identical(clean_env):
    """PRESERVE: over an empty cache the first call builds exactly what the
    pre-T4 transport built, and the results are the reference retriever's.
    """
    pool = _rows(_seeded_corpus(40, 5), "worktree isolation")
    results, error = mcp.run_smart_search(
        "worktree isolation", keyword_results=pool, top_k=5
    )
    assert error is None
    reference = SmartRetrieval(
        provider=KeywordProvider(),
        fusion=WeightedFusion(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        rerank_depth=20,
        top_k=10,
    )
    expected = reference.smart_search(
        "worktree isolation", keyword_results=pool, top_k=5
    )
    assert json.dumps(results) == json.dumps(expected)


def test_monkeypatched_get_smart_retrieval_bypasses_the_cache(clean_env, monkeypatch):
    """PRESERVE: the existing test pattern that replaces ``get_smart_retrieval``
    keeps working -- the cache lives inside the real function, so a patched
    module attribute is always honored and the cache stays empty.
    """
    sentinel = SmartRetrieval(
        provider=KeywordProvider(), store=EmbeddingStore(cache_path=None)
    )
    monkeypatch.setattr(mcp, "get_smart_retrieval", lambda: sentinel)
    pool = _rows(_seeded_corpus(20, 3), "memory")
    results, error = mcp.run_smart_search("memory", keyword_results=pool, top_k=5)
    assert error is None
    cache = _cache()
    assert cache is None or len(cache) == 0, (
        "a patched retriever factory must not populate the cache"
    )


# --- the bound --------------------------------------------------------------


def test_cache_is_bounded(clean_env, monkeypatch):
    """At most ``RETRIEVER_CACHE_MAX_ENTRIES`` entries, oldest inserted first
    out: a long run under varied plans cannot grow the cache without bound.
    """
    limit = getattr(mcp, "RETRIEVER_CACHE_MAX_ENTRIES", None)
    assert limit is not None and limit >= 1
    first = None
    for i in range(limit + 2):
        monkeypatch.setenv("NAN_CACHE_PATH", f"/tmp/rhizoma-cache-bound-{i}.json")
        built = mcp.get_smart_retrieval()
        if first is None:
            first = built
    cache = _cache()
    assert cache is not None and len(cache) <= limit
    # The oldest entry was evicted: asking for it again rebuilds.
    monkeypatch.setenv("NAN_CACHE_PATH", "/tmp/rhizoma-cache-bound-0.json")
    rebuilt = mcp.get_smart_retrieval()
    assert rebuilt is not first, "the evicted oldest entry must rebuild"


# --- the offline instrument (ontological-perf T4, S1) -----------------------


def test_instrument_repeated_smart_search_index_build_amortization(
    clean_env, monkeypatch
):
    """The measured shape: repeated smart_search over one pool with
    ``keyword_index=True``, before vs after.

    Slice 1 is the opt-in surface the task names: K calls, each over the same
    pool. The BEFORE arm builds a fresh retriever per call -- the pre-T4 MCP
    shape, where the single-slot index cache dies with the instance and the
    KeywordIndex build is re-paid per query. The AFTER arm keeps one retriever
    alive across the K calls -- the lifecycle the process-level retriever cache
    now preserves -- so the index is built once. The build counts are asserted
    (deterministic); the latencies are printed for the report (a machine
    measurement, never an assertion).

    Slice 2 is the shipped transport: K ``run_smart_search`` calls over a
    seeded embedding cache file. BEFORE clears the retriever cache between
    calls (the pre-T4 fresh-build-per-call shape, re-reading the disk cache
    each time); AFTER leaves it in place. Again: numbers printed, not asserted.
    """
    calls = 10

    # --- slice 1: keyword_index=True over one pool -------------------------
    corpus = _seeded_corpus(2000, 42)
    pool = _rows(corpus, "memory vector index")
    query = "memory vector index"

    builds = [0]
    original_index = keyword_index_module.KeywordIndex

    class CountingIndex(original_index):
        def __init__(self, rows, *args, **kwargs):
            builds[0] += 1
            super().__init__(rows, *args, **kwargs)

    monkeypatch.setattr(keyword_index_module, "KeywordIndex", CountingIndex)

    def make_retriever():
        return SmartRetrieval(
            provider=KeywordProvider(),
            store=EmbeddingStore(cache_path=None),
            keyword_index=True,
        )

    builds[0] = 0
    started = time.perf_counter()
    for _ in range(calls):
        make_retriever().smart_search(query, keyword_results=pool, top_k=10)
    before_ms = (time.perf_counter() - started) * 1000.0
    before_builds = builds[0]

    builds[0] = 0
    started = time.perf_counter()
    shared = make_retriever()
    for _ in range(calls):
        shared.smart_search(query, keyword_results=pool, top_k=10)
    after_ms = (time.perf_counter() - started) * 1000.0
    after_builds = builds[0]

    assert before_builds == calls, (
        "the pre-T4 shape re-pays the index build on every call"
    )
    assert after_builds == 1, (
        "the cached shape builds the index once for the whole run"
    )

    # --- slice 2: the shipped transport over a seeded disk cache -----------
    cache_file = clean_env / "seeded-embeddings.json"
    seeded = {
        f"hash{i:06d}": [float((i + dim) % 97) for dim in range(16)]
        for i in range(5000)
    }
    cache_file.write_text(json.dumps(seeded))
    monkeypatch.setenv("NAN_CACHE_PATH", str(cache_file))
    transport_pool = _rows(_seeded_corpus(60, 8), "worktree")

    cache = _cache()
    started = time.perf_counter()
    for _ in range(calls):
        if cache is not None:
            cache.clear()  # the pre-T4 shape: a fresh build per call
        mcp.run_smart_search("worktree", keyword_results=transport_pool, top_k=5)
    transport_before_ms = (time.perf_counter() - started) * 1000.0

    if cache is not None:
        cache.clear()
    started = time.perf_counter()
    for _ in range(calls):
        mcp.run_smart_search("worktree", keyword_results=transport_pool, top_k=5)
    transport_after_ms = (time.perf_counter() - started) * 1000.0

    print(
        "\n[instrument] ontological-perf T4: repeated smart_search, "
        f"{calls} calls\n"
        f"  slice 1 (keyword_index=True, one pool of {len(pool)} rows):\n"
        f"    before (fresh retriever per call): {before_ms:.1f} ms total, "
        f"{before_ms / calls:.2f} ms/call, index builds={before_builds}\n"
        f"    after  (one retriever kept alive):  {after_ms:.1f} ms total, "
        f"{after_ms / calls:.2f} ms/call, index builds={after_builds}\n"
        f"  slice 2 (run_smart_search, seeded {len(seeded)}-entry disk cache):\n"
        f"    before (cache cleared per call): {transport_before_ms:.1f} ms "
        f"total, {transport_before_ms / calls:.2f} ms/call\n"
        f"    after  (cache left in place):    {transport_after_ms:.1f} ms "
        f"total, {transport_after_ms / calls:.2f} ms/call"
    )