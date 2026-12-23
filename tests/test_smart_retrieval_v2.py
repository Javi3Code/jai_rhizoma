import pytest
import os
import sys
import math
from unittest.mock import MagicMock, patch

# Add src to sys.path
sys.path.append(os.path.abspath("src"))

from rhizoma_core import SmartRetrieval, NaNProvider, KeywordProvider, OpenAIProvider, Provider
from providers import Provider as ProviderBase
from stores import EMBED_SIDECAR_VERSION_KEY, EmbeddingStore
from fusion import RRFFusion, WeightedFusion
from tiering import tiers
from memory import MemoryFactors
from sources import EngramSource

def test_embedding_store_cache(tmp_path):
    mock_provider = MagicMock(spec=ProviderBase)
    mock_provider.name.return_value = "mock"
    mock_provider.embed.return_value = [[0.1, 0.2]]
    
    cache_file = tmp_path / "cache.json"   # never write into the repo
    
    store = EmbeddingStore(cache_path=cache_file)
    
    # First call: Miss
    vecs1 = store.vectors(mock_provider, ["text1"])
    assert vecs1 == [[0.1, 0.2]]
    assert mock_provider.embed.call_count == 1
    assert store.stats()["misses"] == 1
    assert store.stats()["hits"] == 0

    # Second call: Hit
    vecs2 = store.vectors(mock_provider, ["text1"])
    assert vecs2 == [[0.1, 0.2]]
    assert mock_provider.embed.call_count == 1 # Still 1
    assert store.stats()["hits"] == 1
    
    if os.path.exists(cache_file):
        os.remove(cache_file)

def test_rrf_is_rank_only():
    rrf = RRFFusion(k=60)
    # Case 1
    scores1 = [0.1, 0.2, 0.3, 0.4]
    scores2 = [10.0, 20.0, 30.0, 40.0]
    scores3 = [0.001, 0.002, 0.003, 0.004]
    
    # RRF only cares about ranks. Since these are all monotonically increasing,
    # the ranks will be the same.
    res1 = rrf.fuse(scores1, scores1, scores1)
    res2 = rrf.fuse(scores2, scores2, scores2)
    res3 = rrf.fuse(scores3, scores3, scores3)
    
    for i in range(4):
        assert math.isclose(res1[i], res2[i])
        assert math.isclose(res1[i], res3[i])

def test_weighted_fusion_order():
    wf = WeightedFusion(w_semantic=0.8, w_rerank=0.2)
    # doc 0: sem 1.0, rerank 0.0 -> 0.8
    # doc 1: sem 0.0, rerank 1.0 -> 0.2
    res = wf.fuse([0, 0], [1.0, 0.0], [0.0, 1.0])
    assert res[0] > res[1]

def test_tiering_separation():
    # Clear winner
    scores = [0.9, 0.1, 0.1, 0.1]
    t = tiers(scores)
    assert t[0] == "smart"
    assert t[1] == "weak"
    
    # Flat distribution
    scores_flat = [0.5, 0.5, 0.5, 0.5]
    t_flat = tiers(scores_flat)
    for label in t_flat:
        assert label == "weak"

def test_memory_factors():
    mf = MemoryFactors(half_life=30.0)
    
    # Neutral when missing
    assert mf.boost({}) == 1.0
    
    # Recency decay
    import time
    now = time.time()
    thirty_days_ago = now - (30 * 24 * 3600)
    
    # item with timestamp 30 days ago should have boost approx 0.5
    item = {"timestamp": thirty_days_ago}
    boost = mf.boost(item)
    assert 0.4 < boost < 0.6

def test_engram_source_bogus_path():
    source = EngramSource(db_path="/tmp/non_existent_engram.db")
    assert source.is_available() is False
    assert source.candidates("query") == []

def test_rerank_depth_limit():
    mock_provider = MagicMock(spec=ProviderBase)
    mock_provider.is_available.return_value = True
    mock_provider.name.return_value = "mock"
    mock_provider.embed.return_value = [[0.1]*4096]
    mock_provider.rerank.return_value = []
    
    # SmartRetrieval with depth 2
    retriever = SmartRetrieval(
        provider=mock_provider, 
        rerank_depth=2, 
        store=EmbeddingStore(cache_path=None)  # in-memory: a test must not touch disk
    )
    
    keyword_results = [
        {"id": 1, "content": "c1", "keyword_score": 0.9},
        {"id": 2, "content": "c2", "keyword_score": 0.8},
        {"id": 3, "content": "c3", "keyword_score": 0.7},
    ]
    
    retriever.smart_search("query", keyword_results=keyword_results)
    
    # Verify provider.rerank was called with only 2 docs
    # The first argument is query, second is the subset of docs
    args, _ = mock_provider.rerank.call_args
    assert len(args[1]) == 2

def test_exception_path_contract():
    mock_provider = MagicMock(spec=ProviderBase)
    mock_provider.is_available.return_value = True
    mock_provider.name.return_value = "mock"
    mock_provider.embed.side_effect = Exception("Boom")
    
    retriever = SmartRetrieval(provider=mock_provider)
    keyword_results = [{"id": 1, "content": "c", "keyword_score": 0.5}]
    
    results = retriever.smart_search("q", keyword_results=keyword_results)
    
    assert len(results) == 1
    res = results[0]
    assert res["degraded_reason"] == "Exception"
    assert res["tier"] == "keyword"
    assert "hybrid_score" in res
    assert "fusion_score" in res
    assert "semantic_score" in res
    assert "rerank_score" in res


def test_rerank_window_is_chosen_by_relevance_not_arrival_order():
    """Regression: rerank_depth must select the HEAD of the first stage.

    The first implementation used range(rerank_depth), i.e. the first N documents
    in arrival order. With more candidates than the window, every relevant
    document past that window was pinned at rerank 0.0 and silently penalised --
    measured as recall@1 falling from 0.633 to 0.233 on the 75-query benchmark.
    """
    from unittest.mock import MagicMock
    from providers import Provider as ProviderBase
    from rhizoma_core import SmartRetrieval
    from fusion import WeightedFusion

    provider = MagicMock(spec=ProviderBase)
    provider.is_available.return_value = True
    provider.name.return_value = "mock"
    provider.embed.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    seen = {}

    def fake_rerank(query, docs):
        seen["docs"] = list(docs)
        return [{"index": i, "score": 0.5} for i in range(len(docs))]

    provider.rerank.side_effect = fake_rerank

    # 30 candidates; the relevant one sits at the END, so arrival-order slicing
    # would never rerank it.
    candidates = [
        {"id": i, "title": f"d{i}", "content": f"doc {i}", "keyword_score": 0.0}
        for i in range(30)
    ]
    candidates[-1]["keyword_score"] = 0.9  # strong first-stage signal, late arrival

    retriever = SmartRetrieval(provider=provider, fusion=WeightedFusion(), rerank_depth=5)
    retriever.smart_search("q", keyword_results=candidates, top_k=5)

    assert len(seen["docs"]) == 5, "rerank must respect rerank_depth"
    assert "doc 29" in seen["docs"], (
        "rerank window must follow first-stage relevance, not arrival order; "
        f"got {seen['docs']}"
    )


def test_transient_429_is_retried_then_succeeds():
    """A rate limit must not look like 'the semantic layer found nothing'."""
    import io, json, urllib.error
    from unittest.mock import patch
    from providers import NaNProvider

    provider = NaNProvider(api_key="sk-test")
    provider.max_retries = 2
    provider.max_retry_wait = 0.0  # keep the test fast

    ok_body = json.dumps({"data": [{"index": 0, "embedding": [0.1, 0.2]}]}).encode()
    calls = {"n": 0}

    class FakeResponse(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b""))
        return FakeResponse(ok_body)

    with patch("urllib.request.urlopen", fake_urlopen):
        vecs = provider.embed(["hola"])

    assert calls["n"] == 2, f"expected one retry, saw {calls['n']} attempts"
    assert vecs == [[0.1, 0.2]]


def test_retries_are_bounded_and_still_surface():
    """Retrying must not loop forever: exhaustion still raises so the caller degrades."""
    import io, urllib.error
    from unittest.mock import patch
    from providers import NaNProvider

    provider = NaNProvider(api_key="sk-test")
    provider.max_retries = 2
    provider.max_retry_wait = 0.0
    calls = {"n": 0}

    def always_429(req, timeout=None):
        calls["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b""))

    with patch("urllib.request.urlopen", always_429):
        try:
            provider.embed(["hola"])
            raise AssertionError("expected the retry budget to be exhausted")
        except urllib.error.HTTPError as exc:
            assert exc.code == 429

    assert calls["n"] == 3, f"expected 1 initial + 2 retries, saw {calls['n']}"


# --- T3: the embedding cache must survive a process restart -----------------
#
# Measured: find_related on a 20-document corpus took 6.6-18.9 s in the live
# log because every new MCP process re-embedded the whole corpus. These tests
# pin an on-disk, content-addressed cache and its failure modes. Every path is
# a tmp_path: no test reads or writes the real ~/.engram/ state directory.

_TOOLS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools", "mcp"))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import rhizoma_mcp


class _CountingProvider:
    """Deterministic stand-in that records how often it was asked to embed."""

    def __init__(self):
        self.embed_calls = 0
        self.texts = 0

    def name(self):
        return "counting"

    def is_available(self):
        return True

    def embed(self, texts):
        self.embed_calls += 1
        self.texts += len(texts)
        return [[float(len(t)), 0.25] for t in texts]

    def rerank(self, query, docs):
        return [{"index": i, "score": 0.0} for i in range(len(docs))]


def test_second_process_does_not_re_embed_with_disk_cache(tmp_path):
    """The decisive case: a fresh store on the same path embeds nothing."""
    import json

    cache_file = str(tmp_path / "embeddings.json")
    corpus = [f"memory number {i}" for i in range(20)]

    p1 = _CountingProvider()
    store1 = EmbeddingStore(cache_path=cache_file)
    first = store1.vectors(p1, corpus)
    assert p1.embed_calls == 1
    assert p1.texts == 20
    assert json.loads(open(cache_file, encoding="utf-8").read())

    # A new EmbeddingStore is exactly what a new MCP process builds: same path,
    # empty in-memory state.
    p2 = _CountingProvider()
    store2 = EmbeddingStore(cache_path=cache_file)
    second = store2.vectors(p2, corpus)

    assert p2.embed_calls == 0, "a warm cache must not call the provider at all"
    assert p2.texts == 0
    assert second == first
    assert store2.stats() == {"hits": 20, "misses": 0, "size": 20}


def test_corrupt_cache_file_is_an_empty_cache(tmp_path, capsys):
    """Invalid JSON must degrade to an empty cache, silently on stdout."""
    import json

    cache_file = tmp_path / "embeddings.json"
    cache_file.write_text("{not json at all", encoding="utf-8")

    store = EmbeddingStore(cache_path=str(cache_file))
    assert store.stats()["size"] == 0

    provider = _CountingProvider()
    assert store.vectors(provider, ["hola"]) == [[4.0, 0.25]]
    assert provider.embed_calls == 1
    assert json.loads(cache_file.read_text(encoding="utf-8")), "cache must repair itself"
    assert capsys.readouterr().out == ""


def test_unreadable_cache_file_is_an_empty_cache(tmp_path):
    """A path that cannot be opened (a directory) is an empty cache, not a crash."""
    cache_path = tmp_path / "cache.json"
    cache_path.mkdir()

    store = EmbeddingStore(cache_path=str(cache_path))
    assert store.stats()["size"] == 0
    # Saving there fails too; the retrieval path must not see the exception.
    assert store.vectors(_CountingProvider(), ["x"]) == [[1.0, 0.25]]


def test_missing_cache_parent_directory_is_created(tmp_path):
    import json

    cache_file = tmp_path / "nested" / "deeper" / "embeddings.json"
    store = EmbeddingStore(cache_path=str(cache_file))
    store.vectors(_CountingProvider(), ["a", "b"])

    assert cache_file.is_file()
    snapshot = json.loads(cache_file.read_text(encoding="utf-8"))
    # T16: the snapshot carries an additive version stamp beside the vectors.
    assert snapshot[EMBED_SIDECAR_VERSION_KEY] == 1
    assert len(
        {k: v for k, v in snapshot.items() if k != EMBED_SIDECAR_VERSION_KEY}
    ) == 2


def test_cache_save_failure_never_raises(tmp_path):
    """A read-only / impossible target must not break retrieval."""
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")

    store = EmbeddingStore(cache_path=str(blocker / "embeddings.json"))
    assert store.vectors(_CountingProvider(), ["q"]) == [[1.0, 0.25]]


class _OfflineNaNProvider(NaNProvider):
    """NaNProvider with the network call replaced by a model-dependent vector."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.embed_calls = 0

    def embed(self, texts):
        self.embed_calls += 1
        # Different embedding models produce different vector spaces, so the same
        # text legitimately gets a different vector. No network call happens.
        scale = 1.0 if self.embed_model == "qwen3-embedding" else 2.0
        return [[scale * len(t)] for t in texts]


def test_different_embedding_model_re_embeds_instead_of_reusing_old_vectors(
    tmp_path, monkeypatch
):
    """D1: the cache key must identify the embedding function, not the class.

    A store warmed by one NaN model must not answer for another: the provider
    name is "nan" for every model, so a name-based key serves stale vectors.
    """
    cache_file = str(tmp_path / "embeddings.json")
    monkeypatch.setenv("NAN_API_KEY", "test-key")

    monkeypatch.setenv("NAN_EMBED_MODEL", "qwen3-embedding")
    p_old = _OfflineNaNProvider()
    store_old = EmbeddingStore(cache_path=cache_file)
    assert store_old.vectors(p_old, ["hola"]) == [[4.0]]
    assert os.path.isfile(cache_file), "the first model's cache is already on disk"

    monkeypatch.setenv("NAN_EMBED_MODEL", "qwen3-embedding-v2")
    p_new = _OfflineNaNProvider()
    assert p_new.name() == p_old.name() == "nan", "the two models share a provider name"

    store_new = EmbeddingStore(cache_path=cache_file)
    vectors = store_new.vectors(p_new, ["hola"])

    assert p_new.embed_calls == 1, "a new model must embed, never reuse the old vectors"
    assert vectors == [[8.0]], "the second model's vector, not the first model's"
    assert store_new.stats() == {"hits": 0, "misses": 1, "size": 2}


def test_fingerprint_covers_model_and_base_url(monkeypatch):
    """D1: everything that changes the vector space is part of the identity."""
    monkeypatch.setenv("NAN_API_KEY", "test-key")
    monkeypatch.setenv("NAN_EMBED_MODEL", "qwen3-embedding")
    monkeypatch.setenv("NAN_BASE_URL", "https://one.example/v1")
    base = _OfflineNaNProvider().fingerprint()

    monkeypatch.setenv("NAN_EMBED_MODEL", "qwen3-embedding-v2")
    assert _OfflineNaNProvider().fingerprint() != base, "the model id is part of the key"

    monkeypatch.setenv("NAN_EMBED_MODEL", "qwen3-embedding")
    monkeypatch.setenv("NAN_BASE_URL", "https://two.example/v1")
    assert _OfflineNaNProvider().fingerprint() != base, "the base URL is part of the key"

    # A provider that does not override fingerprint() keeps today's behaviour.
    assert KeywordProvider().fingerprint() == KeywordProvider().name()

    # A third-party provider with no fingerprint() at all is keyed by name().
    plain = _CountingProvider()
    assert not hasattr(plain, "fingerprint")
    in_memory = EmbeddingStore(cache_path=None)
    in_memory.vectors(plain, ["same"])
    in_memory.vectors(plain, ["same"])
    assert plain.embed_calls == 1

    generic = OpenAIProvider(api_key="k", base_url="https://one.example/v1")
    same = OpenAIProvider(api_key="k", base_url="https://one.example/v1")
    other_model = OpenAIProvider(
        api_key="k", base_url="https://one.example/v1", embed_model="text-embedding-3-large"
    )
    other_url = OpenAIProvider(api_key="k", base_url="https://two.example/v1")
    assert generic.fingerprint() == same.fingerprint()
    assert generic.fingerprint() != other_model.fingerprint()
    assert generic.fingerprint() != other_url.fingerprint()


def test_unserialisable_vector_never_breaks_the_retrieval_path(tmp_path):
    """D2: serialisation failures are swallowed, exactly like filesystem ones."""
    import json

    cache_file = tmp_path / "embeddings.json"
    store = EmbeddingStore(cache_path=str(cache_file))
    store.vectors(_CountingProvider(), ["cached"])
    before = json.loads(cache_file.read_text(encoding="utf-8"))

    broken = [object()]

    class _OneShotProvider(_CountingProvider):
        def embed(self, texts):
            self.embed_calls += 1
            self.texts += len(texts)
            return broken

    vectors = store.vectors(_OneShotProvider(), ["not json serialisable"])

    assert vectors == broken, "the vectors are still returned to the caller"
    assert json.loads(cache_file.read_text(encoding="utf-8")) == before, (
        "the previous cache file is neither truncated nor replaced"
    )


def test_save_is_atomic_and_leaves_no_temporary_file(tmp_path):
    """D2: a save replaces the file atomically and cleans up after itself."""
    import json

    cache_file = tmp_path / "embeddings.json"
    store = EmbeddingStore(cache_path=str(cache_file))
    store.vectors(_CountingProvider(), ["a", "b"])

    assert json.loads(cache_file.read_text(encoding="utf-8"))
    assert [p.name for p in tmp_path.iterdir()] == ["embeddings.json"], (
        "no temporary file may be left behind"
    )


def test_in_memory_store_still_caches_without_touching_disk(tmp_path, monkeypatch):
    """PRESERVE: cache_path=None keeps working and writes no file."""
    monkeypatch.chdir(tmp_path)
    provider = _CountingProvider()
    store = EmbeddingStore(cache_path=None)

    store.vectors(provider, ["same text"])
    store.vectors(provider, ["same text"])

    assert provider.embed_calls == 1
    assert store.stats() == {"hits": 1, "misses": 1, "size": 1}
    assert list(tmp_path.iterdir()) == [], "an in-memory store must write nothing"


def test_cache_path_resolution_unset_uses_engram_state_dir():
    expected = os.path.join(
        os.path.expanduser("~"), ".engram", "smart-retrieval", "embeddings.json"
    )
    assert rhizoma_mcp.resolve_cache_path(None) == expected
    assert rhizoma_mcp.resolve_cache_path("") == expected
    assert rhizoma_mcp.resolve_cache_path("   ") == expected


def test_cache_path_resolution_explicit_path_wins(tmp_path):
    explicit = str(tmp_path / "elsewhere" / "cache.json")
    assert rhizoma_mcp.resolve_cache_path(explicit) == explicit


def test_cache_path_resolution_disable_value_means_in_memory():
    for value in ("-", "off", "OFF", " Off ", "OFF\n"):
        assert rhizoma_mcp.resolve_cache_path(value) is None, value


# --- T3 / P0-2: MemoryFactors trust repair and an injectable clock ----------
#
# The pre-T3 `boost` read the clock inside itself, once per item, so two items
# of one search decayed against different instants and no test could pin the
# time. `trust` was read and discarded and `trust_weight` was inert. These tests
# pin the repaired contract: one clock read per search, a boost in [0, 1] that
# is neutral without a timestamp, a trust term that interpolates the effective
# half-life monotonically, and byte-identical default numbers.

_T3_NOW = 1_700_000_000.0
_T3_DAY = 24 * 3600


class _FixedClock:
    """A clock the test owns, counting how often it was asked the time."""

    def __init__(self, value: float):
        self.value = value
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.value


def _at(days_ago: float) -> float:
    return _T3_NOW - days_ago * _T3_DAY


def test_memory_factors_fixed_clock_gives_a_deterministic_boost():
    """Same item and same clock -> same number, computed from the stated formula."""
    clock = _FixedClock(_T3_NOW)
    mf = MemoryFactors(half_life=30.0, trust_weight=0.5, clock=clock)
    item = {"timestamp": _at(10), "trust": 0.25}

    first = mf.boost(item)
    second = mf.boost(item)
    assert first == second

    # half_life * (1 + trust_weight * (2*trust - 1)) with half_life 30,
    # trust_weight 0.5 and trust 0.25 -> 30 * 0.75 = 22.5 days.
    expected = 0.5 ** (10 / 22.5)
    assert math.isclose(first, expected, rel_tol=1e-12), (first, expected)

    # An explicit `now` wins and never touches the clock.
    assert mf.boost(item, now=_T3_NOW) == first
    assert clock.calls == 2, "boost(item, now=...) must not read the clock"


def test_memory_factors_default_reproduces_the_previous_numbers():
    """trust_weight defaults to 0.0, which is exactly the pre-T3 decay."""
    clock = _FixedClock(_T3_NOW)
    mf = MemoryFactors(half_life=30.0, clock=clock)
    assert mf.trust_weight == 0.0

    for days_ago in (0.0, 1.0, 30.0, 45.0, 60.0, 365.0):
        got = mf.boost({"timestamp": _at(days_ago)})
        expected = 0.5 ** (days_ago / 30.0)
        assert math.isclose(got, expected, rel_tol=1e-12), (days_ago, got, expected)

    # A future timestamp clamps to zero age, as before.
    assert mf.boost({"timestamp": _at(-5)}) == 1.0

    # Default trust_weight also ignores trust entirely: the factor is 1.0.
    assert mf.boost({"timestamp": _at(10), "trust": 0.0}) == mf.boost(
        {"timestamp": _at(10), "trust": 1.0}
    )


def test_memory_factors_without_a_timestamp_is_neutral():
    """No usable timestamp -> 1.0, whatever the trust says."""
    clock = _FixedClock(_T3_NOW)
    mf = MemoryFactors(half_life=30.0, trust_weight=1.0, clock=clock)
    for item in (
        {},
        {"trust": 1.0},
        {"timestamp": None},
        {"timestamp": 0},
        {"timestamp": ""},
        {"timestamp": "not a date"},
    ):
        assert mf.boost(item) == 1.0, item


def test_memory_factors_trust_is_monotonic_and_stays_in_unit_range():
    """More trust -> slower decay, inside [0, 1], never inverted at the extremes."""
    clock = _FixedClock(_T3_NOW)
    boosts = []
    for trust in (0.0, 0.25, 0.5, 0.75, 1.0):
        mf = MemoryFactors(half_life=30.0, trust_weight=1.0, clock=clock)
        value = mf.boost({"timestamp": _at(45), "trust": trust})
        assert 0.0 <= value <= 1.0, (trust, value)
        boosts.append(value)

    assert boosts == sorted(boosts), boosts
    assert boosts[0] < boosts[-1]
    # trust 0.0 at trust_weight 1.0 collapses the half-life to zero: the
    # documented factor of the formula, not a crash or a NaN.
    assert boosts[0] == 0.0
    assert math.isclose(boosts[-1], 0.5 ** (45 / 60.0), rel_tol=1e-12)

    # Out-of-range trust metadata must never escape the invariant either.
    for trust in (-3.0, 7.0):
        value = MemoryFactors(30.0, 1.0, clock=clock).boost(
            {"timestamp": _at(45), "trust": trust}
        )
        assert 0.0 <= value <= 1.0, (trust, value)


def test_memory_factors_rejects_a_trust_weight_outside_the_unit_range():
    """The interpolation is defined on [0, 1]; anything else is a caller bug."""
    for bad in (-0.1, 1.1, 2.0):
        with pytest.raises(ValueError):
            MemoryFactors(half_life=30.0, trust_weight=bad)


def test_smart_search_reads_the_clock_once_per_search():
    """One instant per search: N candidates must not decay against N instants."""
    clock = _FixedClock(_T3_NOW)
    mf = MemoryFactors(half_life=30.0, trust_weight=0.5, clock=clock)

    provider = MagicMock(spec=ProviderBase)
    provider.is_available.return_value = True
    provider.name.return_value = "mock"
    provider.embed.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    provider.rerank.side_effect = lambda query, docs: [
        {"index": i, "score": 0.5} for i in range(len(docs))
    ]

    candidates = [
        {
            "id": i,
            "content": f"doc {i}",
            "keyword_score": 0.9 - 0.1 * i,
            # Distinct ages: a per-item clock read would give each its own instant.
            "timestamp": _at(5 * i),
            "trust": 0.5,
        }
        for i in range(4)
    ]

    retriever = SmartRetrieval(
        provider=provider,
        store=EmbeddingStore(cache_path=None),
        memory_factors=mf,
        rerank_depth=10,
    )
    results = retriever.smart_search("q", keyword_results=candidates, top_k=4)

    assert len(results) == 4
    assert clock.calls == 1, f"expected exactly one clock read, saw {clock.calls}"

    # The single instant is the one the boosts were computed against.
    item = candidates[1]
    assert clock.value == _T3_NOW
    assert 0.0 <= mf.boost(item, now=_T3_NOW) <= 1.0


def test_boost_with_trust_is_gone():
    """The dead delegating method the audit found must not survive the repair."""
    assert not hasattr(MemoryFactors, "boost_with_trust")
    assert not hasattr(MemoryFactors(30.0), "boost_with_trust")
