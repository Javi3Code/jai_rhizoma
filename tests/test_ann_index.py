"""Opt-in IVF approximate nearest-neighbor index (perf-040 T4 / S4) — the rules pinned here.

Feature ``odd/tasks/perf-040.md`` task T4, spec S4: a pure-Python IVF ANN index
(k-means centroids, nprobe cells scanned exactly) behind an explicit opt-in,
with measured parity against the exact scan. ``src/ann_index.py`` is stdlib
only (math, random, heapq, struct); ``src/rhizoma_core.py`` wires it behind
``RHIZOMA_ANN`` (and the ``ann`` constructor argument), default OFF with the
exact scan byte-identical; ``bench/ann_parity_bench.py`` measures the parity.

The vocabulary pinned here:

* build/assign/query determinism — the same seed builds the same index;
* full-nprobe parity — scanning every cell reproduces the exact scan's scores;
* recall is monotone in nprobe — shrinking nprobe never raises recall;
* degenerate pools (empty, n < k, zero vectors, duplicates) never crash;
* default-off byte-identity — the exact path is unchanged, pinned differentially
  against the shipped per-pair cosine formula;
* opt-in-on keeps the frozen result contract, and full nprobe through the
  pipeline reproduces the default output exactly.

Stdlib only; every provider is a deterministic fake; no test opens a socket or
touches ``~/.engram`` (caches are ``cache_path=None``).
"""

import math
import random
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = str(REPO / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.core.ann_index as ann_index  # noqa: E402  (the module object, for patching its struct)
from ann_index import (  # noqa: E402
    IvfAnnIndex,
    default_cell_count,
    pool_fingerprint,
)
from providers import Provider  # noqa: E402
from rhizoma_core import (  # noqa: E402
    SmartRetrieval,
    resolve_ann_settings,
)
from stores import EmbeddingStore, RerankStore  # noqa: E402


# --------------------------------------------------------------------------
# Reference implementations (the exact scan, as the shipped path computes it)
# --------------------------------------------------------------------------

def _exact_scores(query_vec, doc_vecs):
    """The hoisted-norm cosine scan, the exact path's own expression."""
    query_norm = math.sqrt(sum(a * a for a in query_vec))
    out = []
    for vec in doc_vecs:
        if len(vec) != len(query_vec) or not query_vec:
            out.append(0.0)
            continue
        doc_norm = math.sqrt(sum(b * b for b in vec))
        if query_norm == 0 or doc_norm == 0:
            out.append(0.0)
            continue
        dot_product = sum(a * b for a, b in zip(query_vec, vec))
        out.append(max(0.0, min(1.0, dot_product / (query_norm * doc_norm))))
    return out


def _naive_cosine(v1, v2):
    """The shipped ``_cosine_similarity`` per-pair formula, pre-hoisting.

    The differential pin's reference: the exact path must keep producing the
    numbers this formula produces, byte for byte, with the ANN flag off.
    """
    if len(v1) != len(v2) or not v1:
        return 0.0
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm_a = math.sqrt(sum(a * a for a in v1))
    norm_b = math.sqrt(sum(b * b for b in v2))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return max(0.0, min(1.0, dot_product / (norm_a * norm_b)))


def _clustered_vectors(n, dim=16, clusters=8, seed=7):
    """Well-separated cluster workload: centers + small noise, deterministic."""
    rng = random.Random(seed)
    centers = [
        [rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(clusters)
    ]
    vectors = []
    for i in range(n):
        center = centers[i % clusters]
        vectors.append([c + rng.gauss(0.0, 0.05) for c in center])
    return vectors


def _queries(n, dim=16, clusters=8, seed=99):
    """Query vectors near the cluster centers, deterministic."""
    rng = random.Random(seed)
    centers = [
        [rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(clusters)
    ]
    return [
        [c + rng.gauss(0.0, 0.05) for c in centers[i % clusters]]
        for i in range(n)
    ]


def _recall_at_k(exact_top, ann_top, k):
    exact = set(exact_top[:k])
    ann = set(ann_top[:k])
    return len(exact & ann) / float(k) if k else 1.0


def _top_k(scores, k):
    """Exact-scan top-k: highest score, ties by lower pool index first."""
    import heapq
    order = sorted(
        range(len(scores)), key=lambda i: (-scores[i], i)
    )
    return order[:k]


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------

def test_same_seed_builds_the_same_index():
    vectors = _clustered_vectors(200)
    a = IvfAnnIndex(vectors, seed=1234)
    b = IvfAnnIndex(vectors, seed=1234)
    assert a.centroids == b.centroids
    assert a.assignments == b.assignments
    # The same seed over the same pool is the same index, query included.
    qa = a.query([0.5] * 16, nprobe=3)
    qb = b.query([0.5] * 16, nprobe=3)
    assert qa == qb


def test_pool_fingerprint_is_stable_and_sensitive():
    vectors = _clustered_vectors(50, seed=3)
    key_a = pool_fingerprint(vectors)
    key_b = pool_fingerprint([list(v) for v in vectors])
    assert key_a == key_b
    mutated = [list(v) for v in vectors]
    mutated[7][0] += 1e-9
    assert pool_fingerprint(mutated) != key_a


def test_fingerprint_cache_hit_does_not_repack(monkeypatch):
    """Unchanged pool: the same key, and the O(N*d) pack is never paid again.

    The retrieval path's warm-cache posture: repeated searches over one pool
    hand back the same vector objects (the content-addressed embedding cache
    returns them unchanged), so the O(N) signal matches and the cached key is
    returned without a single ``struct.pack`` call -- the hit costs the
    signal's O(N), never the pack's O(N*d).
    """
    vectors = _clustered_vectors(50, seed=3)
    key_a = pool_fingerprint(vectors)  # cold: pays the pack once

    class _CountingStruct:
        def __init__(self):
            self.calls = 0

        def pack(self, fmt, *args):
            self.calls += 1
            return struct.pack(fmt, *args)

    counter = _CountingStruct()
    monkeypatch.setattr(ann_index, "struct", counter)
    key_b = pool_fingerprint(vectors)  # the very same pool objects: a hit
    assert key_b == key_a
    assert counter.calls == 0  # cache hit: no re-pack, no byte reads


def test_fingerprint_changes_on_membership_and_content_change():
    """Added, removed, or replaced row: the key moves -- a stale index is
    never reused for a changed pool.

    A content change in this system is a new vector object for the changed
    row (the embedding cache never mutates a vector; a changed content is a
    cache miss, which embeds a fresh one), so the signal moves and the pack
    is paid once; a membership change moves ``n``.
    """
    vectors = _clustered_vectors(50, seed=3)
    base = pool_fingerprint(vectors)

    added = pool_fingerprint(vectors + [[0.25] * 16])
    removed = pool_fingerprint(vectors[:-1])
    replaced = list(vectors)
    replaced[3] = [x + 1.0 for x in vectors[3]]
    updated = pool_fingerprint(replaced)
    mutated = [list(v) for v in vectors]
    mutated[7][0] += 1e-9
    mutated_key = pool_fingerprint(mutated)

    assert added != base
    assert removed != base
    assert updated != base
    assert mutated_key != base


def test_fingerprint_hit_reads_no_vector_bytes():
    """The hit path is identity+length only: it never reads a vector's bytes.

    An unchanged pool's fingerprint no longer depends on the vector bytes of
    its unchanged rows -- the cold call pays the pack once, and the hit
    returns the cached key without touching a single coordinate.
    """

    class ByteReadingList(list):
        def __init__(self, seq):
            super().__init__(seq)
            self.reads = 0

        def __iter__(self):
            self.reads += 1
            return super().__iter__()

        def __getitem__(self, i):
            self.reads += 1
            return super().__getitem__(i)

    rows = [ByteReadingList(v) for v in _clustered_vectors(20, seed=5)]
    pool_fingerprint(rows)  # cold: pays the pack once, caches the signal
    reads_after_cold = sum(r.reads for r in rows)
    assert reads_after_cold > 0  # the cold path really read the bytes

    key = pool_fingerprint(rows)  # hit: the very same objects
    assert sum(r.reads for r in rows) == reads_after_cold  # zero byte reads
    # The same content in fresh objects still keys identically: the key is
    # the content hash; the cache only skips re-paying for it.
    assert key == pool_fingerprint([list(v) for v in rows])


def test_default_cell_count_is_sqrt_clamped():
    assert default_cell_count(0) == 0
    assert default_cell_count(1) == 1
    assert default_cell_count(4) == 2
    assert default_cell_count(100) == 10
    assert default_cell_count(3) == 1  # clamped: at least one cell


# --------------------------------------------------------------------------
# Parity and recall
# --------------------------------------------------------------------------

def test_full_nprobe_matches_the_exact_scan():
    vectors = _clustered_vectors(300, seed=11)
    index = IvfAnnIndex(vectors, seed=5)
    for q in _queries(5, seed=12):
        result = index.query(q, nprobe=index.n_cells)
        exact = _exact_scores(q, vectors)
        got = [0.0] * len(vectors)
        for idx, score in zip(result.indices, result.scores):
            got[idx] = score
        # Byte-identical scores: same expression, every vector scanned.
        assert got == exact
        assert sorted(result.scanned_cells) == list(range(index.n_cells))


def test_recall_is_monotone_in_nprobe():
    vectors = _clustered_vectors(400, seed=21)
    index = IvfAnnIndex(vectors, seed=6)
    queries = _queries(20, seed=22)
    k = 10
    exact_tops = [
        _top_k(_exact_scores(q, vectors), k) for q in queries
    ]
    probes = sorted({1, 2, 4, 8, 16, index.n_cells})
    recalls = {}
    for nprobe in probes:
        hits = 0.0
        for q, exact_top in zip(queries, exact_tops):
            result = index.query(q, nprobe=nprobe)
            scored = sorted(
                zip(result.indices, result.scores),
                key=lambda pair: (-pair[1], pair[0]),
            )
            ann_top = [idx for idx, _ in scored[:k]]
            hits += _recall_at_k(exact_top, ann_top, k)
        recalls[nprobe] = hits / len(queries)
    # Full nprobe is the exact scan: recall 1.0.
    assert recalls[index.n_cells] == 1.0
    # Shrinking nprobe never raises recall (aggregate over the queries).
    ascending = sorted(probes)
    for lo, hi in zip(ascending, ascending[1:]):
        assert recalls[lo] <= recalls[hi] + 1e-12
    # And the bet is real: the smallest probe loses something.
    assert recalls[1] < recalls[index.n_cells]


# --------------------------------------------------------------------------
# Degenerate pools
# --------------------------------------------------------------------------

def test_empty_pool_query_does_not_crash():
    index = IvfAnnIndex([])
    result = index.query([1.0, 0.0], nprobe=4)
    assert result.indices == []
    assert result.scores == []
    assert result.scanned_cells == []
    assert result.n_scored == 0


def test_fewer_vectors_than_k_clamps():
    vectors = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    index = IvfAnnIndex(vectors, k=10)
    assert index.k <= len(vectors)
    result = index.query([1.0, 0.0], nprobe=100)
    assert result.n_scored == len(vectors)


def test_zero_vectors_score_zero_without_crash():
    vectors = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.5, 0.5]]
    index = IvfAnnIndex(vectors, seed=2)
    result = index.query([1.0, 1.0], nprobe=index.n_cells)
    scores = dict(zip(result.indices, result.scores))
    assert scores[0] == 0.0
    assert scores[2] == 0.0
    # A zero query scores everything 0.0, exactly like the exact path.
    zero_result = index.query([0.0, 0.0], nprobe=index.n_cells)
    assert set(zero_result.scores) == {0.0}


def test_duplicate_vectors_get_identical_scores():
    vectors = [[1.0, 2.0]] * 5 + [[0.0, 1.0]]
    index = IvfAnnIndex(vectors, seed=4)
    result = index.query([1.0, 2.0], nprobe=index.n_cells)
    scores = dict(zip(result.indices, result.scores))
    assert len(set(scores[i] for i in range(5))) == 1
    assert scores[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Wiring: default-off byte-identity and opt-in contract
# --------------------------------------------------------------------------

class _StubSemanticProvider(Provider):
    """Deterministic 8-dim embed over character statistics of the text."""

    def embed(self, texts, *, role="document"):
        out = []
        for t in texts:
            base = sum(ord(c) for c in t)
            out.append([
                float((base >> 3) % 5),
                float((base >> 7) % 7),
                float(base % 3) + 0.5,
                float((base >> 11) % 11) + 0.25,
                float((base >> 2) % 4) + 0.1,
                float((base >> 5) % 6) + 0.2,
                float((base >> 9) % 8) + 0.3,
                float(base % 13) * 0.1,
            ])
        return out

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "stub-semantic"


def make_retrieval(**kwargs):
    return SmartRetrieval(
        provider=_StubSemanticProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        strict=False,
        **kwargs,
    )


def pool(n=40):
    return [
        {
            "id": i,
            "title": "t%d" % i,
            "content": "document number %d filler %d %d" % (i, i * 7 % 13, i * 3 % 11),
            "keyword_score": 0.1 + (i % 97) * 0.001,
        }
        for i in range(n)
    ]


QUERY = "filler document number"


def test_default_off_is_byte_identical_to_the_exact_path(monkeypatch):
    """Differential pin: with the flag off the exact path is untouched.

    Three runs must agree exactly -- the flag unset (the shipped default), the
    flag explicitly off, and the flag on but the pool below the engagement
    threshold -- and every returned ``semantic_score`` must equal the shipped
    per-pair cosine formula's number for that (query, document) pair.
    """
    monkeypatch.delenv("RHIZOMA_ANN", raising=False)
    monkeypatch.delenv("RHIZOMA_ANN_NPROBE", raising=False)
    monkeypatch.delenv("RHIZOMA_ANN_K", raising=False)
    monkeypatch.delenv("RHIZOMA_ANN_MIN_POOL", raising=False)

    rows = pool(40)
    default = make_retrieval().smart_search(QUERY, keyword_results=rows)
    explicit_off = make_retrieval(ann=False).smart_search(QUERY, keyword_results=rows)
    on_but_below_threshold = make_retrieval(
        ann=True,
    ).smart_search(QUERY, keyword_results=rows)
    # Default min pool is 64 > 40 rows, so even "on" stays on the exact path.
    assert default == explicit_off == on_but_below_threshold

    # The differential reference: the pre-hoisting shipped formula.
    provider = _StubSemanticProvider()
    query_vec = provider.embed([QUERY], role="query")[0]
    doc_vecs = provider.embed([r["content"] for r in rows])
    by_id = {r["id"]: r for r in rows}
    for result in default:
        row = by_id[result["id"]]
        position = rows.index(row)
        expected = _naive_cosine(query_vec, doc_vecs[position])
        assert result["semantic_score"] == expected


def test_opt_in_on_keeps_the_contract_and_full_nprobe_is_exact(monkeypatch):
    """Opt-in on: same contract keys, and full nprobe reproduces the default."""
    monkeypatch.delenv("RHIZOMA_ANN_NPROBE", raising=False)
    monkeypatch.delenv("RHIZOMA_ANN_K", raising=False)
    monkeypatch.delenv("RHIZOMA_ANN_MIN_POOL", raising=False)

    rows = pool(200)  # above the default 64 threshold
    default = make_retrieval().smart_search(QUERY, keyword_results=rows)

    monkeypatch.setenv("RHIZOMA_ANN", "1")
    monkeypatch.setenv("RHIZOMA_ANN_NPROBE", "100000")  # >= every cell count
    on_full = make_retrieval().smart_search(QUERY, keyword_results=rows)
    assert on_full == default  # full nprobe: the exact scan's scores, end to end

    retriever = make_retrieval()
    results = retriever.smart_search(QUERY, keyword_results=rows)
    diagnostics = retriever.ann_last_diagnostics
    assert diagnostics is not None
    assert diagnostics["n_pool"] == len(rows)
    assert diagnostics["n_scored"] == len(rows)
    assert set(diagnostics["cells_scanned"]) <= set(
        range(diagnostics["n_cells"])
    )
    # The frozen contract keys are the same set as the default run's.
    assert default and results
    for got, want in zip(results, default):
        assert set(got.keys()) == set(want.keys())

    # A narrow probe still returns the contract, and discloses what it scanned.
    monkeypatch.setenv("RHIZOMA_ANN_NPROBE", "1")
    narrow = make_retrieval().smart_search(QUERY, keyword_results=rows)
    assert narrow
    for result in narrow:
        assert set(result.keys()) == set(default[0].keys())
    assert retriever.ann_last_diagnostics["n_scored"] <= len(rows)


def test_resolve_ann_settings_rules(monkeypatch):
    """Only the literal 1 turns it on; overrides parse; junk warns and defaults."""
    monkeypatch.delenv("RHIZOMA_ANN", raising=False)
    monkeypatch.delenv("RHIZOMA_ANN_NPROBE", raising=False)
    monkeypatch.delenv("RHIZOMA_ANN_K", raising=False)
    monkeypatch.delenv("RHIZOMA_ANN_MIN_POOL", raising=False)

    enabled, nprobe, k, min_pool = resolve_ann_settings()
    assert enabled is False
    assert nprobe is None and k is None
    assert min_pool > 0

    monkeypatch.setenv("RHIZOMA_ANN", "1")
    assert resolve_ann_settings()[0] is True
    for junk in ("0", "true", "yes", "on", ""):
        monkeypatch.setenv("RHIZOMA_ANN", junk)
        assert resolve_ann_settings()[0] is False

    # An explicit argument wins over the environment.
    assert resolve_ann_settings(explicit=False)[0] is False
    assert resolve_ann_settings(explicit=True)[0] is True

    monkeypatch.setenv("RHIZOMA_ANN", "1")
    monkeypatch.setenv("RHIZOMA_ANN_NPROBE", "7")
    monkeypatch.setenv("RHIZOMA_ANN_K", "32")
    monkeypatch.setenv("RHIZOMA_ANN_MIN_POOL", "128")
    enabled, nprobe, k, min_pool = resolve_ann_settings()
    assert (enabled, nprobe, k, min_pool) == (True, 7, 32, 128)

    # Junk overrides warn and fall back to the defaults, never raise.
    monkeypatch.setenv("RHIZOMA_ANN_NPROBE", "many")
    monkeypatch.setenv("RHIZOMA_ANN_K", "")
    with pytest.warns(RuntimeWarning):
        enabled, nprobe, k, min_pool = resolve_ann_settings()
    assert enabled is True
    assert nprobe is None and k is None


# --------------------------------------------------------------------------
# ontological-perf T2 / S1 — the same opt-in gate on the find_related scan.
# --------------------------------------------------------------------------

RELATED_KEYS = {"id", "title", "content", "similarity"}


def _clear_ann_env(monkeypatch):
    for name in (
        "RHIZOMA_ANN",
        "RHIZOMA_ANN_NPROBE",
        "RHIZOMA_ANN_K",
        "RHIZOMA_ANN_MIN_POOL",
    ):
        monkeypatch.delenv(name, raising=False)


def test_find_related_default_off_is_byte_identical_to_the_exact_path(monkeypatch):
    """Differential pin: with the flag off the find_related scan is untouched.

    Three runs must agree exactly -- the flag unset (the shipped default), the
    flag explicitly off, and the flag on but the corpus below the engagement
    threshold -- and every returned ``similarity`` must equal the shipped
    per-pair cosine formula's number for that (query, document) pair.
    """
    _clear_ann_env(monkeypatch)

    rows = pool(40)  # below the default 64 threshold
    default = make_retrieval().find_related(
        0, content=QUERY, corpus=rows, top_k=5
    )
    explicit_off = make_retrieval(ann=False).find_related(
        0, content=QUERY, corpus=rows, top_k=5
    )
    on_but_below_threshold = make_retrieval(ann=True).find_related(
        0, content=QUERY, corpus=rows, top_k=5
    )
    assert default == explicit_off == on_but_below_threshold
    assert default  # the corpus really ranked a neighbourhood

    # The differential reference: the pre-hoisting shipped formula.
    provider = _StubSemanticProvider()
    query_vec = provider.embed([QUERY], role="query")[0]
    doc_vecs = provider.embed([r["content"] for r in rows])
    position_of = {r["id"]: i for i, r in enumerate(rows)}
    for result in default:
        expected = _naive_cosine(query_vec, doc_vecs[position_of[result["id"]]])
        assert result["similarity"] == expected
        assert set(result) == RELATED_KEYS

    # The exact path never touches the ANN diagnostics.
    retriever = make_retrieval()
    retriever.find_related(0, content=QUERY, corpus=rows, top_k=5)
    assert retriever.ann_last_diagnostics is None


def test_find_related_opt_in_full_nprobe_is_exact_and_discloses(monkeypatch):
    """Opt-in on, full nprobe: same output as the default, diagnostics filled."""
    _clear_ann_env(monkeypatch)

    rows = pool(200)  # above the default 64 threshold
    default = make_retrieval().find_related(
        0, content=QUERY, corpus=rows, top_k=5
    )

    monkeypatch.setenv("RHIZOMA_ANN", "1")
    monkeypatch.setenv("RHIZOMA_ANN_NPROBE", "100000")  # >= every cell count
    retriever = make_retrieval()
    on_full = retriever.find_related(
        0, content=QUERY, corpus=rows, top_k=5
    )
    assert on_full == default  # full nprobe: the exact scan's scores, end to end

    diagnostics = retriever.ann_last_diagnostics
    assert diagnostics is not None
    assert diagnostics["n_pool"] == len(rows)
    assert diagnostics["n_scored"] == len(rows)
    assert set(diagnostics["cells_scanned"]) <= set(
        range(diagnostics["n_cells"])
    )


def test_find_related_opt_in_narrow_probe_discloses_unmeasured_rows(monkeypatch):
    """A narrow probe keeps the contract and discloses what it did not score.

    Every unmeasured row keeps ``0.0`` -- an unmeasured score, disclosed
    through ``ann_last_diagnostics``, never hidden -- and the result keeps
    exactly the four shipped keys.
    """
    _clear_ann_env(monkeypatch)

    rows = pool(200)
    monkeypatch.setenv("RHIZOMA_ANN", "1")
    monkeypatch.setenv("RHIZOMA_ANN_NPROBE", "1")
    retriever = make_retrieval()
    results = retriever.find_related(
        0, content=QUERY, corpus=rows, top_k=len(rows)
    )

    diagnostics = retriever.ann_last_diagnostics
    assert diagnostics is not None
    assert diagnostics["n_pool"] == len(rows)
    # The approximation is real: one cell of a multi-cell pool scores a part.
    assert 0 < diagnostics["n_scored"] < diagnostics["n_pool"]
    assert len(diagnostics["cells_scanned"]) == 1

    # The frozen contract: the same four keys, nothing invented or dropped.
    assert results
    for result in results:
        assert set(result) == RELATED_KEYS

    # Unmeasured rows keep 0.0. At most one unmeasured row can be the
    # excluded self row, so the 0.0 count is bounded below by the unmeasured
    # count minus one.
    zero_scored = sum(1 for r in results if r["similarity"] == 0.0)
    unmeasured = diagnostics["n_pool"] - diagnostics["n_scored"]
    assert zero_scored >= unmeasured - 1