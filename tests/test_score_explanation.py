"""T19 / P2-18 — the optional score explanation field.

Spec: ``odd/tasks/advanced-retrieval.md`` T19; ``docs/architecture-evolution/
IMPLEMENTATION_ROADMAP.md`` §6 P2-18.

The problem this closes: a ``hybrid_score`` is a product of five stages and four
numbers, so when a result moves there is nothing in the answer that says which
stage moved it. The frozen result contract (ten keys) is the reason that
diagnosis lives outside it: ``score_parts`` appears **only** when
``NAN_EXPLAIN=1``, carries numbers already computed by the stages that ran, and
is stripped everywhere else -- including out of a candidate a caller tried to
pass in with it already attached.

What is pinned here:

* default output: exactly the ten contract keys, no ``score_parts`` anywhere;
* ``NAN_EXPLAIN=1``: exactly those ten plus one ``score_parts`` object;
* the component relationships: every part equals the number the corresponding
  result key or stage produced, ``fusion`` is the weighted sum of the three
  signals, and ``hybrid`` is ``fusion × memory_boost × invalidation``;
* the keyword path and the degraded path, where the fused stages contribute
  nothing and the explanation must say so (identity multipliers, not silence);
* telemetry: the event is the same with the flag on and off, and no explanation
  reaches the log;
* an invalid value (anything but ``1``) keeps the contract closed and byte
  identical-- no raise, because this is a diagnostic and not a decision.

Every test is offline: the provider is a deterministic bag-of-words stand-in, the
caches are in memory and no Engram database is opened.
"""

import json
import math
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (os.path.join(REPO, "src"), os.path.join(REPO, "tools", "mcp")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import jai_context_retrieval_mcp as mcp
from fusion import (
    DEFAULT_W_KEYWORD,
    DEFAULT_W_RERANK,
    DEFAULT_W_SEMANTIC,
)
from memory import MemoryFactors
from providers import KeywordProvider, Provider
import smart_retrieval
from smart_retrieval import SmartRetrieval
from stores import EmbeddingStore, RerankStore

# The closed result contract (_apply_contract_keys, src/smart_retrieval.py). Ten
# keys, and the whole point of the flag is that this set does not grow.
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

# The components an explanation carries, in a fixed order: three signals that
# went in, the fusion output, the two multipliers applied to it, and the result.
PART_FIELDS = (
    "keyword",
    "semantic",
    "rerank",
    "fusion",
    "memory_boost",
    "invalidation",
    "hybrid",
)

FIXED_NOW = 1_700_000_000.0
DAY = 86400.0
QUERY = "alpha beta gamma"

_VOCAB = ("alpha", "beta", "gamma", "delta")


def _vec(text):
    words = text.lower().split()
    return [float(words.count(term)) for term in _VOCAB]


class _FakeProvider(Provider):
    """Deterministic, offline provider: bag-of-words vectors and shared-term rerank.

    Same query, same documents, same numbers on every machine and every run --
    which is what makes the arithmetic of an explanation checkable.
    """

    def embed(self, texts, *, role="document"):
        return [_vec(text) for text in texts]

    def rerank(self, query, docs):
        terms = set(query.lower().split())
        return [
            {
                "index": i,
                "score": len(terms & set(doc.lower().split())) / max(1, len(terms)),
            }
            for i, doc in enumerate(docs)
        ]

    def is_available(self):
        return True

    def name(self):
        return "fake"


class _BrokenProvider(_FakeProvider):
    """A provider that fails inside the ranking path, to reach the degraded exit."""

    def embed(self, texts, *, role="document"):
        raise RuntimeError("embedding endpoint is down")

    def name(self):
        return "broken"


class _FixedInvalidations:
    """Stand-in for ``contradiction.InvalidationStage``: fixed multipliers."""

    def __init__(self, factors):
        self._factors = list(factors)
        self.calls = 0

    def factors(self, views):
        self.calls += 1
        return list(self._factors)


def _candidates():
    """Three candidates, no metadata: exactly the ten result keys come back."""
    return [
        {"id": 1, "title": "one", "content": "alpha beta gamma", "keyword_score": 0.5},
        {"id": 2, "title": "two", "content": "alpha beta delta", "keyword_score": 0.4},
        {"id": 3, "title": "three", "content": "delta gamma", "keyword_score": 0.3},
    ]


def _aged_candidates():
    """The same pool with a real temporal view, so the boost is not the identity."""
    age = {1: 0.0, 2: 30 * DAY, 3: 60 * DAY}
    pool = _candidates()
    for item in pool:
        item["_temporal"] = {"updated_at": FIXED_NOW - age[item["id"]]}
    return pool


def _retriever(provider=None, *, invalidations=None, **kwargs):
    """The real retriever over an in-memory cache and the fake provider."""
    return SmartRetrieval(
        provider=provider or _FakeProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        rerank_depth=20,
        top_k=10,
        memory_factors=MemoryFactors(clock=lambda: FIXED_NOW),
        invalidations=invalidations,
        **kwargs,
    )


@pytest.fixture
def clean_env(monkeypatch):
    """No explanation flag, no telemetry file, no disk cache: env is the variable."""
    for name in (
        "NAN_EXPLAIN",
        "NAN_TELEMETRY_PATH",
        "NAN_CACHE_PATH",
        "NAN_RERANK_CACHE_PATH",
        "NAN_FUSION",
        "NAN_STRATEGY",
        "NAN_ROUTER",
        "NAN_PROVIDER",
        "NAN_POOL_WIDTH",
        "NAN_ENGRAM_DB",
        "NAN_EMBED_INSTRUCTION",
        "NAN_EMBED_MAX_CHARS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAN_USE_ENGRAM_CANDIDATES", "true")


def _run(monkeypatch, retriever, pool, top_k=3):
    """One call through the transport, which is the public interface."""
    monkeypatch.setattr(mcp, "get_smart_retrieval", lambda: retriever)
    results, error = mcp.run_smart_search(QUERY, keyword_results=pool, top_k=top_k)
    assert error is None
    assert results, "the fake provider ranks this pool"
    return results


# --- the default: ten keys, and nothing else --------------------------------


def test_without_the_flag_the_result_has_exactly_the_ten_contract_keys(clean_env, monkeypatch):
    retriever = _retriever()
    results = _run(monkeypatch, retriever, _candidates())

    assert retriever.explain is False
    for result in results:
        assert set(result) == CONTRACT_KEYS


@pytest.mark.parametrize("value", ["0", "", "  ", "true", "TRUE", "yes", "on", "2", "-1", "01", "1.0"])
def test_any_other_value_keeps_the_contract_closed(value, clean_env, monkeypatch):
    """Only the literal ``1`` explains. A typo must not add a key or raise."""
    monkeypatch.setenv("NAN_EXPLAIN", value)
    retriever = _retriever()
    results = _run(monkeypatch, retriever, _candidates())

    assert retriever.explain is False
    assert smart_retrieval.resolve_explain({"NAN_EXPLAIN": value}) is False
    for result in results:
        assert set(result) == CONTRACT_KEYS


def test_a_caller_cannot_inject_score_parts_past_the_default(clean_env, monkeypatch):
    """The frozen contract wins over a candidate that already carries the field."""
    pool = _candidates()
    for item in pool:
        item["score_parts"] = {"hybrid": 1.0}
    retriever = _retriever()
    results = _run(monkeypatch, retriever, pool)

    for result in results:
        assert "score_parts" not in result
        assert set(result) == CONTRACT_KEYS


def test_the_flag_is_only_enabled_by_the_literal_one(clean_env, monkeypatch):
    monkeypatch.setenv("NAN_EXPLAIN", "1")
    assert smart_retrieval.resolve_explain() is True
    # A value typed with surrounding whitespace still says one thing.
    assert smart_retrieval.resolve_explain({"NAN_EXPLAIN": " 1 "}) is True
    assert smart_retrieval.resolve_explain({}) is False


def test_an_explicit_argument_wins_over_the_environment(clean_env, monkeypatch):
    monkeypatch.setenv("NAN_EXPLAIN", "1")
    assert _retriever(explain=False).explain is False
    monkeypatch.delenv("NAN_EXPLAIN", raising=False)
    assert _retriever(explain=True).explain is True


# --- the enabled path: one extra object, numeric only -----------------------


def test_the_flag_adds_one_numeric_score_parts_object(clean_env, monkeypatch):
    monkeypatch.setenv("NAN_EXPLAIN", "1")
    retriever = _retriever()
    results = _run(monkeypatch, retriever, _candidates())

    assert retriever.explain is True
    for result in results:
        assert set(result) == CONTRACT_KEYS | {"score_parts"}
        parts = result["score_parts"]
        assert tuple(parts) == PART_FIELDS
        for name, value in parts.items():
            assert isinstance(value, float), f"{name} must be a number, not {type(value)}"
            assert not isinstance(value, bool)
            assert math.isfinite(value)


def test_every_component_is_the_number_the_stage_produced(clean_env, monkeypatch):
    """Every part is traceable: five of them are the result's own keys or a stage.

    ``fusion`` is the fusion stage's raw output, before the two multipliers; the
    result's ``fusion_score`` key is the post-boost score (equal to
    ``hybrid_score``), which is the existing contract and stays untouched.
    """
    monkeypatch.setenv("NAN_EXPLAIN", "1")
    pool = _aged_candidates()
    invalidations = _FixedInvalidations([1.0, 0.5, 0.0])
    retriever = _retriever(invalidations=invalidations)
    results = _run(monkeypatch, retriever, pool)

    assert invalidations.calls == 1
    by_id = {result["id"]: result for result in results}
    assert set(by_id) == {1, 2, 3}

    for result in results:
        parts = result["score_parts"]
        assert parts["keyword"] == result["keyword_score"]
        assert parts["semantic"] == result["semantic_score"]
        assert parts["rerank"] == result["rerank_score"]
        assert parts["hybrid"] == result["hybrid_score"]
        # The frozen key keeps its pre-existing meaning: the post-boost score.
        assert result["fusion_score"] == result["hybrid_score"]
        # The weighted fusion's own arithmetic, from the constants the default
        # reads (fusion.DEFAULT_W_*), so the numbers cannot be restated here.
        expected_fusion = (
            DEFAULT_W_KEYWORD * parts["keyword"]
            + DEFAULT_W_SEMANTIC * parts["semantic"]
            + DEFAULT_W_RERANK * parts["rerank"]
        )
        assert math.isclose(parts["fusion"], expected_fusion, rel_tol=1e-12, abs_tol=1e-12)
        # And the product that produced the ranked score.
        assert math.isclose(
            parts["hybrid"],
            parts["fusion"] * parts["memory_boost"] * parts["invalidation"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

    # The multipliers are the stage's real ones, not placeholders: without that
    # the product above would hold trivially at 1.0.
    assert math.isclose(by_id[1]["score_parts"]["memory_boost"], 1.0)
    assert math.isclose(by_id[2]["score_parts"]["memory_boost"], 0.5, rel_tol=1e-9)
    assert math.isclose(by_id[3]["score_parts"]["memory_boost"], 0.25, rel_tol=1e-9)
    assert [by_id[i]["score_parts"]["invalidation"] for i in (1, 2, 3)] == [1.0, 0.5, 0.0]
    # The invalidated candidate sinks to 0.0 by scoring, and is still in the pool.
    assert by_id[3]["score_parts"]["hybrid"] == 0.0
    assert by_id[3]["hybrid_score"] == 0.0


def test_ordering_is_unchanged_by_the_flag(clean_env, monkeypatch):
    """Explainability measures nothing: the ranking is identical with it on."""
    retriever = _retriever()
    without = _run(monkeypatch, retriever, _candidates())

    monkeypatch.setenv("NAN_EXPLAIN", "1")
    retriever = _retriever()
    with_parts = _run(monkeypatch, retriever, _candidates())

    assert [r["id"] for r in with_parts] == [r["id"] for r in without]
    assert [r["hybrid_score"] for r in with_parts] == [r["hybrid_score"] for r in without]
    expected = []
    for result in without:
        stripped = dict(result)
        expected.append(stripped)
    for explained, plain in zip(with_parts, expected):
        assert {k: v for k, v in explained.items() if k != "score_parts"} == plain


# --- the keyword path and the degraded path ---------------------------------


def test_keyword_path_explains_identity_multipliers(clean_env, monkeypatch):
    monkeypatch.setenv("NAN_EXPLAIN", "1")
    retriever = SmartRetrieval(
        provider=KeywordProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        top_k=10,
    )
    results = _run(monkeypatch, retriever, _candidates())

    for result in results:
        assert result["tier"] == "keyword"
        parts = result["score_parts"]
        assert tuple(parts) == PART_FIELDS
        assert parts["keyword"] == result["keyword_score"]
        assert parts["semantic"] == 0.0
        assert parts["rerank"] == 0.0
        # No fused stage ran: the ordering key is the keyword score itself.
        assert parts["fusion"] == result["hybrid_score"]
        assert parts["hybrid"] == result["hybrid_score"]
        assert parts["memory_boost"] == 1.0
        assert parts["invalidation"] == 1.0


def test_keyword_path_without_the_flag_is_unchanged(clean_env, monkeypatch):
    """PRESERVE: the fallback's own keys and numbers do not move."""
    retriever = SmartRetrieval(
        provider=KeywordProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        top_k=10,
    )
    results = _run(monkeypatch, retriever, _candidates())

    assert [r["id"] for r in results] == [1, 2, 3]
    for result in results:
        assert set(result) == CONTRACT_KEYS
        assert result["tier"] == "keyword"
        assert result["hybrid_score"] == result["keyword_score"]


def test_degraded_path_still_explains_what_it_scored(clean_env, monkeypatch):
    monkeypatch.setenv("NAN_EXPLAIN", "1")
    retriever = _retriever(provider=_BrokenProvider())
    results = _run(monkeypatch, retriever, _candidates())

    for result in results:
        assert result["tier"] == "keyword"
        assert result["degraded_reason"] == "RuntimeError"
        assert set(result) == CONTRACT_KEYS | {"degraded_reason", "score_parts"}
        parts = result["score_parts"]
        assert tuple(parts) == PART_FIELDS
        assert parts["keyword"] == result["keyword_score"]
        assert parts["semantic"] == 0.0
        assert parts["rerank"] == 0.0
        assert parts["fusion"] == result["hybrid_score"]
        assert parts["hybrid"] == result["hybrid_score"]
        assert parts["memory_boost"] == 1.0
        assert parts["invalidation"] == 1.0


def test_degraded_path_without_the_flag_is_unchanged(clean_env, monkeypatch):
    """PRESERVE: the degraded exit keeps its keys, reason and numbers."""
    retriever = _retriever(provider=_BrokenProvider())
    results = _run(monkeypatch, retriever, _candidates())

    for result in results:
        assert set(result) == CONTRACT_KEYS | {"degraded_reason"}
        assert result["degraded_reason"] == "RuntimeError"
        assert result["hybrid_score"] == result["keyword_score"]


# --- telemetry stays compatible ---------------------------------------------


def _events(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _without_timing(event):
    return {k: v for k, v in event.items() if k not in ("latency_ms", "ts")}


def test_telemetry_event_is_the_same_with_and_without_the_flag(
    clean_env, tmp_path, monkeypatch
):
    """The logged event carries no explanation, and the flag moves no field."""
    monkeypatch.setenv("NAN_TELEMETRY_PATH", str(tmp_path / "off.jsonl"))
    _run(monkeypatch, _retriever(), _candidates())
    off = _events(tmp_path / "off.jsonl")

    monkeypatch.setenv("NAN_EXPLAIN", "1")
    monkeypatch.setenv("NAN_TELEMETRY_PATH", str(tmp_path / "on.jsonl"))
    _run(monkeypatch, _retriever(), _candidates())
    on = _events(tmp_path / "on.jsonl")

    assert len(off) == 1 and len(on) == 1
    assert set(off[0]) == set(on[0])
    assert _without_timing(off[0]) == _without_timing(on[0])
    assert "score_parts" not in on[0]
    assert on[0]["top_score"] == off[0]["top_score"]
    assert on[0]["n_results"] == off[0]["n_results"]
