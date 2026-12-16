"""Pin the widened first-stage candidate pool of the MCP transport.

Spec: odd/tasks/advanced-retrieval.md, T2; docs/architecture-evolution/
IMPROVEMENT_PROPOSALS.md card P0-1.

The measured problem: the MCP path asked the lexical first stage for exactly
``top_k`` candidates, so the semantic, rerank and fusion stages could only
permute those ``k`` memories and no ordering improvement could ever raise
recall above that permutation. The transport now over-fetches
``pool_width = max(4 * top_k, 60)`` candidates (``NAN_POOL_WIDTH`` overrides
it) and the retriever still trims to ``top_k``. Over-fetching belongs to the
transport: ``top_k`` travels to the retriever untouched, the result contract
stays closed, and no new dependency is introduced.

Every test runs without a network provider and without touching the real
Engram DB: candidates come from a recording stand-in and the retriever is the
real one wired to the pure-Python KeywordProvider.
"""

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (os.path.join(REPO, "src"), os.path.join(REPO, "tools", "mcp")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import jai_context_retrieval_mcp as mcp
from fusion import WeightedFusion
from providers import KeywordProvider
from smart_retrieval import SmartRetrieval
from stores import EmbeddingStore, RerankStore

# The closed result contract (_apply_contract_keys, src/smart_retrieval.py).
CONTRACT_KEYS = {
    "id",
    "title",
    "content",
    "keyword_score",
    "semantic_score",
    "rerank_score",
    "fusion_score",
    "hybrid_score",
    "provider",
    "tier",
}


def _candidates(n, score=1.0):
    return [
        {"id": i, "title": f"memory {i}", "content": f"memory body {i}", "keyword_score": score}
        for i in range(n)
    ]


class _RecordingEngram:
    """Stand-in for EngramSource that records the width it was asked for.

    Like the real source it never returns more than the width it was asked
    for (the LIKE query carries that LIMIT), so the recorded width and the
    pool size stay comparable.
    """

    def __init__(self, n=200):
        self.n = n
        self.widths = []
        self.last_error = None

    def is_available(self):
        return True

    def candidates(self, query, top_k=10):
        self.widths.append(top_k)
        return _candidates(min(self.n, top_k))


class _RecordingRetriever:
    """Retriever stand-in: records what the transport propagated.

    It returns *every* candidate it was given, which is exactly what the real
    pipeline does on its degraded path (src/smart_retrieval.py, the exception
    fallback). The transport must not let that reach the caller unbounded.
    """

    def __init__(self):
        self.top_ks = []
        self.scopes = []
        self.provider = KeywordProvider()

    def smart_search(self, query, keyword_results=None, top_k=None, scope=None):
        # The transport forwards ``scope`` (audit S3 / T2, c956d67); the fake
        # must accept the real call shape so the tests exercise the real path.
        self.top_ks.append(top_k)
        self.scopes.append(scope)
        return [dict(r) for r in (keyword_results or [])]


def _keyword_retriever():
    """The real retriever on the dependency-free KeywordProvider (no network)."""
    return SmartRetrieval(
        provider=KeywordProvider(),
        fusion=WeightedFusion(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        rerank_depth=20,
        top_k=10,
    )


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Keep every path this transport touches out of the repository."""
    for name in (
        "NAN_TELEMETRY_PATH",
        "NAN_CACHE_PATH",
        "NAN_RERANK_CACHE_PATH",
        "NAN_POOL_WIDTH",
        "NAN_FUSION",
        "NAN_PROVIDER",
        "NAN_ENGRAM_DB",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAN_USE_ENGRAM_CANDIDATES", "true")
    return tmp_path


def _install(monkeypatch, retriever=None, engram=None):
    retriever = retriever or _keyword_retriever()
    engram = engram or _RecordingEngram()
    monkeypatch.setattr(mcp, "get_smart_retrieval", lambda: retriever)
    monkeypatch.setattr(mcp, "get_engram_source", lambda: engram)
    return retriever, engram


# --- the width the first stage is asked for ---------------------------------


def test_requested_width_is_four_times_top_k_floor_sixty(isolated, monkeypatch):
    """top_k=10 must ask the first stage for 60 candidates, not 10."""
    retriever, engram = _install(monkeypatch)
    results, error = mcp.run_smart_search("memory", top_k=10)

    assert error is None
    assert engram.widths == [60]
    assert len(results) == 10


def test_requested_width_grows_with_top_k(isolated, monkeypatch):
    retriever, engram = _install(monkeypatch)
    results, error = mcp.run_smart_search("memory", top_k=20)

    assert error is None
    assert engram.widths == [80]
    assert len(results) == 20


def test_width_default_formula(isolated):
    """The named component: max(4 * top_k, 60)."""
    assert mcp.resolve_pool_width(1, {}) == 60
    assert mcp.resolve_pool_width(10, {}) == 60
    assert mcp.resolve_pool_width(15, {}) == 60
    assert mcp.resolve_pool_width(20, {}) == 80
    assert mcp.resolve_pool_width(100, {}) == 400


def test_env_width_overrides_the_default(isolated, monkeypatch):
    monkeypatch.setenv("NAN_POOL_WIDTH", "100")
    retriever, engram = _install(monkeypatch)
    results, error = mcp.run_smart_search("memory", top_k=10)

    assert error is None
    assert engram.widths == [100]
    assert len(results) == 10


def test_env_width_is_read_from_the_given_mapping(isolated):
    assert mcp.resolve_pool_width(10, {"NAN_POOL_WIDTH": "250"}) == 250
    assert mcp.resolve_pool_width(10, {"NAN_POOL_WIDTH": " 250 "}) == 250


@pytest.mark.parametrize("value", ["", "   ", "abc", "ten", "0", "-5", "12.5", "None"])
def test_invalid_env_width_falls_back_to_the_default(value, isolated, monkeypatch):
    """A bad setting must never fail or shrink the query: it falls back."""
    monkeypatch.setenv("NAN_POOL_WIDTH", value)
    assert mcp.resolve_pool_width(10, {"NAN_POOL_WIDTH": value}) == 60

    retriever, engram = _install(monkeypatch)
    results, error = mcp.run_smart_search("memory", top_k=10)

    assert error is None
    assert engram.widths == [60]
    assert len(results) == 10


def test_telemetry_records_the_widened_pool(isolated, monkeypatch):
    """Evidence the pool really widened: n_candidates is the pool, not top_k."""
    log = isolated / "events.jsonl"
    monkeypatch.setenv("NAN_TELEMETRY_PATH", str(log))
    retriever, engram = _install(monkeypatch)
    mcp.run_smart_search("memory", top_k=10)

    events = [json.loads(line) for line in log.read_text().splitlines() if line]
    assert len(events) == 1
    assert events[0]["n_candidates"] == 60
    assert events[0]["n_results"] == 10


# --- the returned count and the contract ------------------------------------


def test_output_never_exceeds_top_k(isolated, monkeypatch):
    """A 60-candidate pool still yields exactly the requested count."""
    retriever, engram = _install(monkeypatch, engram=_RecordingEngram(n=200))
    results, error = mcp.run_smart_search("memory", top_k=3)

    assert error is None
    assert engram.widths == [60]
    assert len(results) == 3


def test_degraded_fallback_never_exceeds_top_k(isolated, monkeypatch):
    """The degraded path returns the whole pool; the transport trims it."""
    retriever, engram = _install(monkeypatch, retriever=_RecordingRetriever())
    results, error = mcp.run_smart_search("memory", top_k=5)

    assert error is None
    assert engram.widths == [60]
    assert retriever.top_ks == [5]
    assert retriever.scopes == [None]  # no scope given: the fake saw the real call
    assert len(results) == 5


def test_top_k_is_propagated_intact_to_the_retriever(isolated, monkeypatch):
    """Over-fetching is the transport's business: top_k travels untouched."""
    retriever, engram = _install(monkeypatch, retriever=_RecordingRetriever())
    mcp.run_smart_search("memory", top_k=7)

    assert retriever.top_ks == [7]
    assert engram.widths == [60]


def test_result_contract_keys_are_unchanged(isolated, monkeypatch):
    """The closed ten-key contract is what the retriever emits, key for key."""
    retriever, engram = _install(monkeypatch, engram=_RecordingEngram(n=200))
    results, error = mcp.run_smart_search("memory", top_k=3)

    assert error is None
    assert len(results) == 3
    for result in results:
        assert set(result) == CONTRACT_KEYS

    # Same keys as the retriever produces directly on the same pool: the
    # transport only trims, it never rewrites a result dict.
    direct = retriever.smart_search(
        "memory", keyword_results=_candidates(200), top_k=3
    )
    assert [set(r) for r in results] == [set(r) for r in direct]
    assert [r["id"] for r in results] == [r["id"] for r in direct]
    assert [r["provider"] for r in results] == ["keyword"] * 3
    assert [r["tier"] for r in results] == ["keyword"] * 3


def test_null_top_k_does_not_crash_the_pool_width(isolated, monkeypatch):
    """A JSON null top_k reaches this path; sizing the pool must not raise."""
    retriever, engram = _install(monkeypatch)
    results, error = mcp.run_smart_search("memory", top_k=None)

    assert error is None
    assert engram.widths == [60]
    assert len(results) == 10  # the retriever's own default ceiling


def test_caller_supplied_candidates_are_not_over_fetched(isolated, monkeypatch):
    """When the caller brings the pool, the transport asks Engram for nothing."""
    retriever, engram = _install(monkeypatch)
    results, error = mcp.run_smart_search(
        "memory", keyword_results=_candidates(2), top_k=10
    )

    assert error is None
    assert engram.widths == []
    assert len(results) == 2
