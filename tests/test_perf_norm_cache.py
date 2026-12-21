"""perf-040 T1 / S1 — norm hoisting in the semantic scoring hot path.

The hot path used to recompute BOTH norms for every (query, doc) pair inside
``_cosine_similarity``: for a pool of n documents the query norm was computed
n times and each document norm once per pair. The optimized
``_score_candidate_pool`` hoists the norms out of the per-pair loop — the
query norm once per query, each document norm once per pool — and the per-pair
work becomes a dot product plus one division by the precomputed norms.

The hard constraint is byte-identical scores, so ``reference_cosine`` below is
a verbatim copy of the shipped per-pair math: every test here compares the
engine against it with exact float equality, including the ranked order
derived from the scores.

Stdlib only; no sockets, no ``~/.engram``, caches are ``cache_path=None``.
"""

import math
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = str(REPO / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from parallel_scoring import MIN_PARALLEL_ITEMS, PARALLEL_SCORING_ENV  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402


def reference_cosine(v1, v2):
    """Verbatim copy of the shipped per-pair cosine math (pre-optimization).

    This is the byte-identity reference: the optimized loop must produce
    exactly these floats, not merely close ones.
    """
    if len(v1) != len(v2) or not v1:
        return 0.0
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm_a = math.sqrt(sum(a * a for a in v1))
    norm_b = math.sqrt(sum(b * b for b in v2))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return max(0.0, min(1.0, dot_product / (norm_a * norm_b)))


class _NullProvider:
    """The scoring loop never touches the provider; this only satisfies __init__."""

    def embed(self, texts, *, role="document"):
        return [[0.0] for _ in texts]

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "null"


def make_engine():
    """A retriever with in-memory caches: no I/O at all."""
    return SmartRetrieval(
        provider=_NullProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        strict=False,
    )


def random_vectors(rng, dims, count, zero_probability=0.15):
    """Random vectors, with some exact zeros mixed in on purpose."""
    vecs = []
    for _ in range(count):
        if rng.random() < zero_probability:
            vecs.append([0.0] * dims)
        else:
            vecs.append([rng.uniform(-1.0, 1.0) for _ in range(dims)])
    return vecs


# --------------------------------------------------------------------------
# (a) Differential: the optimized loop is bit-identical to the shipped math
# --------------------------------------------------------------------------

@pytest.mark.parametrize("dims", [3, 8, 64, 256])
def test_score_candidate_pool_is_bit_identical_to_the_shipped_math(dims):
    """Exact float equality of every score, and of the ranked order.

    The pool mixes random vectors, exact zeros, duplicates (ties), and a
    scalar multiple of the query (cosine 1.0), across low and high
    dimensions.
    """
    rng = random.Random(0x40 + dims)
    query = [rng.uniform(-1.0, 1.0) for _ in range(dims)]
    docs = random_vectors(rng, dims, 40)
    docs.append(list(query))
    docs.append(list(query))  # duplicates: tied scores, tie-break must not move
    docs.append([x * 3.7 for x in query])  # cosine exactly 1.0 before clamping
    n = len(docs)
    docs_copy = [list(vec) for vec in docs]
    query_copy = list(query)

    engine = make_engine()
    got = engine._score_candidate_pool(query, docs, n)
    expected = [reference_cosine(query, d) for d in docs]

    # Byte-identical: exact float equality, element for element.
    assert got == expected
    # The ranked order derived from the scores is identical too.
    order_got = sorted(range(n), key=lambda i: (-got[i], i))
    order_expected = sorted(range(n), key=lambda i: (-expected[i], i))
    assert order_got == order_expected
    # The loop must not mutate its inputs (pre-normalization would).
    assert docs == docs_copy
    assert query == query_copy


# --------------------------------------------------------------------------
# (b) The query norm is computed once per query (the RED pin)
# --------------------------------------------------------------------------

def test_query_norm_is_computed_once_per_query(monkeypatch):
    """Counting wrapper: a pool of n documents costs exactly n + 1 sqrt calls.

    The shipped per-pair math recomputed both norms per pair (2n sqrt calls
    for n documents). The optimized loop computes the query norm once and
    each document norm once: n + 1. Against the unoptimized code this
    observes 2n and fails -- that failure is the RED for perf-040 T1.
    """
    rng = random.Random(7)
    dims = 16
    query = [rng.uniform(-1.0, 1.0) for _ in range(dims)]
    docs = random_vectors(rng, dims, 5, zero_probability=0.2)
    n = len(docs)
    expected = [reference_cosine(query, d) for d in docs]
    engine = make_engine()

    calls = []
    real_sqrt = math.sqrt

    def counting_sqrt(x):
        calls.append(x)
        return real_sqrt(x)

    monkeypatch.setattr(math, "sqrt", counting_sqrt)
    got = engine._score_candidate_pool(query, docs, n)
    monkeypatch.undo()

    assert got == expected
    # One query norm + one norm per document: the query norm is not
    # recomputed per pair, and no document norm is computed twice.
    assert len(calls) == n + 1


# --------------------------------------------------------------------------
# (c) Zero-vector and degenerate edge cases match the shipped behavior
# --------------------------------------------------------------------------

def test_zero_and_degenerate_vectors_match_the_shipped_behavior():
    """Every degenerate shape keeps the exact 0.0 / clamp behavior."""
    engine = make_engine()
    cases = [
        # (query, docs)
        ([0.0, 0.0, 0.0], [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]),  # zero query
        ([1.0, 2.0, 3.0], [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]),  # zero doc
        ([], [[1.0, 2.0]]),  # empty query
        ([1.0, 2.0], [[]]),  # empty doc vector
        ([1.0, 2.0, 3.0], [[1.0, 2.0]]),  # length mismatch
        ([1.0, 2.0], [[1.0, 2.0, 3.0]]),  # length mismatch, other side
        ([], []),  # both empty, empty pool
        ([1.0, -1.0], [[-1.0, 1.0]]),  # cosine -1.0 clamped to 0.0
        ([1.0, 0.0], [[2.0, 0.0]]),  # cosine 1.0
        ([1e-200, 1e-200], [[1e-200, 1e-200]]),  # tiny norms, no underflow
    ]
    for query, docs in cases:
        got = engine._score_candidate_pool(query, docs, len(docs))
        expected = [reference_cosine(query, d) for d in docs]
        assert got == expected, (query, docs)


# --------------------------------------------------------------------------
# PRESERVE: the parallel fan-out and the per-pair helper itself
# --------------------------------------------------------------------------

def test_parallel_fan_out_stays_byte_identical(monkeypatch):
    """With the switch on, threads produce the same bits as the loop."""
    rng = random.Random(99)
    dims = 12
    query = [rng.uniform(-1.0, 1.0) for _ in range(dims)]
    docs = random_vectors(rng, dims, MIN_PARALLEL_ITEMS + 8)
    n = len(docs)
    expected = [reference_cosine(query, d) for d in docs]

    monkeypatch.delenv(PARALLEL_SCORING_ENV, raising=False)
    sequential = make_engine()._score_candidate_pool(query, docs, n)
    monkeypatch.setenv(PARALLEL_SCORING_ENV, "4")
    parallel = make_engine()._score_candidate_pool(query, docs, n)

    assert sequential == expected
    assert parallel == expected
    assert parallel == sequential


def test_cosine_similarity_itself_is_unchanged():
    """The per-pair helper keeps the shipped math for its other callers."""
    engine = make_engine()
    rng = random.Random(1234)
    for _ in range(50):
        dims = rng.choice([1, 2, 5, 17])
        v1 = [rng.uniform(-2.0, 2.0) for _ in range(dims)]
        v2 = [rng.uniform(-2.0, 2.0) for _ in range(dims)]
        assert engine._cosine_similarity(v1, v2) == reference_cosine(v1, v2)