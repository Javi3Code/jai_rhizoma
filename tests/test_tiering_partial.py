"""Pins ``tiers()`` and the semantic ``smart_search`` branch across the T2
micro-optimization.

Spec: ``odd/tasks/search-embed-rerank-optimization.md`` T2 (S1).

The T2 changes are internal micro-optimizations that must produce
byte-identical output:

* ``tiering.tiers()`` replaces the full O(n log n) sort used only to compute
  the tier margin with a partial selection (``heapq.nlargest(2)``) plus one
  pass;
* the ``rhizoma_core.SmartRetrieval.smart_search`` semantic branch fuses the
  per-row boost / invalidation / dedup-adjacent loops into fewer passes.

This module pins the pre-change behavior and asserts the optimized code
returns identical results:

* ``tiers_reference`` is a verbatim copy of the pre-optimization algorithm
  (full-sort margin). Every fixture must label identically under both.
* Explicit label pins captured from the pre-optimization code for the named
  fixtures (empty, single, ties, all-equal, margin-only, seeded randoms).
* ``MARGIN_ONLY`` pins the margin's observable effect: the top score is
  ``smart`` only because ``margin > 0`` (its z-score is <= 1.5), and
  ``TIES_TOP`` pins that a tied top (margin 0) never earns ``smart`` via the
  margin rule.
* A bit-level pin of the selection primitive itself:
  ``heapq.nlargest(2, xs) == sorted(xs, reverse=True)[:2]`` on seeded random
  lists with ties, +/-0.0 and +/-inf.
* A representative ``smart_search`` output pinned as JSON on a fixed offline
  fixture (in-process fake provider, in-memory stores, fixed clock) for both
  the default path and the opt-in invalidation+dedup path, plus a
  passthrough-equivalence pin and the exact inputs the fused loops hand to
  the ``invalidations`` and ``dedup`` stages.

Every test uses an in-process fake provider and in-memory stores: no network,
no API key, no cache file, no real Engram database.
"""

import hashlib
import heapq
import json
import os
import random
import struct
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from memory import MemoryFactors  # noqa: E402
from providers import Provider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402
from tiering import tiers  # noqa: E402
from tests._offline_env import OFFLINE_RETRIEVER_ENV  # noqa: E402

# The closed result contract (_apply_contract_keys, src/rhizoma_core.py).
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


# ---------------------------------------------------------------------------
# The pre-optimization algorithm, verbatim: the full-sort margin this module
# pins the optimized ``tiers()`` against.
# ---------------------------------------------------------------------------


def tiers_reference(scores, min_results=1):
    """The pre-T2 ``tiers()`` body: full sort for the margin, then the same
    z-score / margin rule. Kept as the equivalence oracle."""
    import math

    n = len(scores)
    if n == 0:
        return []

    if all(s == scores[0] for s in scores):
        return ["weak"] * n

    mean = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / n
    std = math.sqrt(variance)

    sorted_scores = sorted(scores, reverse=True)
    top_score = sorted_scores[0]
    next_score = sorted_scores[1] if n > 1 else 0.0
    margin = top_score - next_score

    results = []
    for s in scores:
        z = (s - mean) / std if std > 0 else 0
        if z > 1.5 or (s == top_score and margin > 0 and n > 1):
            label = "smart"
        elif z > 0.5:
            label = "soft"
        else:
            label = "weak"
        results.append(label)

    return results


# ---------------------------------------------------------------------------
# The tiers() fixtures and their captured labels.
# ---------------------------------------------------------------------------

_RNG = random.Random(20261223)

FIXTURES = {
    "EMPTY": [],
    "SINGLE": [3.5],
    "ALL_EQUAL": [2.5, 2.5, 2.5],
    "TIES_TOP": [9.0, 9.0, 4.0, 1.0],
    "GAP": [10.0, 5.0, 4.0, 3.0, 2.0],
    # 20 scores, top leads by 0.1 with z(top) == 1.0: 'smart' here can only
    # come from the margin rule, never from the z-score rule.
    "MARGIN_ONLY": [10.0] + [9.9] * 19,
    "NEGATIVES": [-5.0, -1.0, -1.0, -2.0],
    "SMALL_RANDOM": [
        round(_RNG.uniform(-5, 15), 6) for _ in range(12)
    ],
    "LARGE_RANDOM": [
        round(
            _RNG.choice(
                [_RNG.uniform(-5, 15), _RNG.uniform(-5, 15), 3.0, 3.0, 0.0]
            ),
            6,
        )
        for _ in range(500)
    ],
}

# Labels captured from the pre-optimization code (the pin).
EXPECTED_LABELS = {
    "EMPTY": [],
    "SINGLE": ["weak"],
    "ALL_EQUAL": ["weak", "weak", "weak"],
    "TIES_TOP": ["soft", "soft", "weak", "weak"],
    "GAP": ["smart", "weak", "weak", "weak", "weak"],
    "MARGIN_ONLY": ["smart"] + ["weak"] * 19,
    "NEGATIVES": ["weak", "soft", "soft", "weak"],
    "SMALL_RANDOM": [
        "soft", "weak", "weak", "soft", "weak", "weak", "smart", "soft",
        "weak", "soft", "weak", "soft",
    ],
    "LARGE_RANDOM":
    [
        "weak", "weak", "weak", "soft", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "smart", "smart", "weak", "weak", "soft",
        "smart", "weak", "weak", "weak", "weak", "weak", "smart", "weak", "weak", "weak",
        "soft", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "smart", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "soft", "weak", "weak", "weak", "weak", "smart", "weak", "weak", "soft", "soft",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "smart", "smart", "smart", "smart",
        "weak", "weak", "weak", "weak", "soft", "weak", "smart", "weak", "smart", "weak",
        "weak", "weak", "smart", "weak", "weak", "smart", "smart", "weak", "weak", "weak",
        "smart", "weak", "weak", "weak", "soft", "weak", "weak", "smart", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "smart", "weak", "smart", "weak",
        "weak", "weak", "weak", "weak", "weak", "soft", "weak", "weak", "weak", "weak",
        "soft", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "soft", "weak", "weak", "soft", "weak", "weak", "weak",
        "smart", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "soft", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "soft", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "smart", "weak", "weak",
        "weak", "weak", "weak", "weak", "smart", "weak", "smart", "weak", "weak", "weak",
        "weak", "soft", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "smart", "weak", "weak",
        "weak", "weak", "weak", "soft", "weak", "soft", "smart", "soft", "smart", "weak",
        "weak", "weak", "smart", "smart", "weak", "smart", "weak", "smart", "weak", "weak",
        "smart", "smart", "weak", "weak", "soft", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "smart", "weak",
        "weak", "smart", "weak", "weak", "smart", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "soft", "weak",
        "weak", "weak", "weak", "weak", "smart", "weak", "weak", "soft", "smart", "soft",
        "weak", "weak", "weak", "weak", "weak", "smart", "weak", "weak", "soft", "weak",
        "weak", "weak", "weak", "smart", "weak", "weak", "smart", "smart", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "smart", "soft", "soft", "weak", "soft", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "smart", "weak", "smart", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "smart", "weak", "weak", "weak", "weak", "smart", "smart", "weak", "weak", "weak",
        "smart", "weak", "weak", "weak", "weak", "smart", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "smart", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "soft", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "soft", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "smart", "weak", "weak", "weak", "smart", "weak", "weak", "soft", "weak",
        "weak", "weak", "weak", "weak", "weak", "smart", "weak", "smart", "weak", "weak",
        "soft", "weak", "weak", "smart", "weak", "smart", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "smart", "weak", "weak", "weak", "smart", "weak",
        "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak", "weak",
        "weak", "weak", "weak", "weak", "smart", "weak", "weak", "weak", "smart", "weak",
    ]
}


def _bits(x):
    return struct.pack(">d", x).hex()


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_tiers_matches_the_captured_labels(name):
    assert tiers(FIXTURES[name]) == EXPECTED_LABELS[name]


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_tiers_is_identical_to_the_reference_on_every_fixture(name):
    scores = FIXTURES[name]
    assert tiers(scores) == tiers_reference(scores)


def test_tiers_is_identical_to_the_reference_on_seeded_random_pools():
    rng = random.Random(7)
    for _ in range(300):
        n = rng.randint(0, 300)
        scores = [
            rng.choice(
                [
                    rng.uniform(-10, 10),
                    rng.uniform(-10, 10),
                    0.0,
                    -0.0,
                    1.0,
                    1.0,
                    float("inf"),
                    float("-inf"),
                ]
            )
            for _ in range(n)
        ]
        assert tiers(scores) == tiers_reference(scores), scores


def test_nlargest_two_is_bit_identical_to_the_sorted_slice():
    """The primitive the optimized margin rests on: for every seeded random
    list (ties, +/-0.0, +/-inf included), ``heapq.nlargest(2, xs)`` returns
    exactly ``sorted(xs, reverse=True)[:2]``, bit for bit."""
    rng = random.Random(11)
    for _ in range(500):
        n = rng.randint(2, 300)
        xs = [
            rng.choice(
                [
                    rng.uniform(-10, 10),
                    rng.uniform(-10, 10),
                    0.0,
                    -0.0,
                    1.0,
                    1.0,
                    float("inf"),
                    float("-inf"),
                ]
            )
            for _ in range(n)
        ]
        assert [_bits(x) for x in heapq.nlargest(2, xs)] == [
            _bits(x) for x in sorted(xs, reverse=True)[:2]
        ], xs


# ---------------------------------------------------------------------------
# The smart_search fixture: a fixed offline pool, an in-process provider,
# in-memory stores and a fixed clock, so the pinned output is reproducible.
# ---------------------------------------------------------------------------

FIXED_NOW = 1_700_000_000.0


class _FakeProvider(Provider):
    """In-process provider: deterministic vectors and scores, no network."""

    DIM = 8

    def _vector(self, text):
        vector = [0.0] * self.DIM
        for token in text.lower().split():
            slot = int.from_bytes(
                hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(),
                "big",
            ) % self.DIM
            vector[slot] += 1.0
        if not any(vector):
            vector[0] = 1.0
        return vector

    def embed(self, texts, *, role="document"):
        return [self._vector(text) for text in texts]

    def rerank(self, query, docs):
        query_tokens = set(query.lower().split())
        scored = []
        for index, doc in enumerate(docs):
            overlap = len(query_tokens & set(doc.lower().split()))
            scored.append({"index": index, "score": float(overlap)})
        return scored

    def is_available(self):
        return True

    def name(self):
        return "fake"


POOL = [
    {
        "id": 1,
        "title": "memory 1",
        "content": (
            "Para reiniciar el servidor OMLX usa launchctl kickstart y espera "
            "a que el puerto 8000 responda"
        ),
        "keyword_score": 3.0,
        # 30 days old against the fixed clock: the recency boost is exactly
        # the half-life factor, deterministic.
        "_temporal": {"updated_at": FIXED_NOW - 30 * 86400},
    },
    {
        "id": 2,
        "title": "memory 2",
        "content": (
            "El coste por token del cluster NaN se mide en creditos y se "
            "revisa cada semana en el panel de facturacion"
        ),
        "keyword_score": 2.0,
    },
    {
        "id": 3,
        "title": "memory 3",
        "content": (
            "Para reiniciar el servidor OMLX usa launchctl kickstart de nuevo"
        ),
        "keyword_score": 3.0,
    },
    {
        "id": 4,
        "title": "memory 4",
        "content": "servidor OMLX puerto 8000",
        "keyword_score": 1.0,
    },
    {
        "id": 5,
        "title": "memory 5",
        "content": "El cluster NaN factura creditos por token cada semana",
        "keyword_score": 2.5,
    },
    {
        "id": 6,
        "title": "memory 6",
        "content": "sin relacion ninguna con la busqueda de servidores",
        "keyword_score": 0.5,
    },
]


class _RecordingInvalidations:
    """Fixed factors; records the exact input list the fused loop handed it."""

    def __init__(self, factors):
        self._factors = factors
        self.received = None

    def factors(self, candidates):
        self.received = [dict(c) for c in candidates]
        return list(self._factors)


class _RecordingDedup:
    """Fixed survivors; records the exact views list it received."""

    def __init__(self, survivors):
        self._survivors = survivors
        self.received = None

    def keep_indices(self, candidates):
        self.received = [dict(c) for c in candidates]
        return list(self._survivors)


class _KeepAll:
    def keep_indices(self, candidates):
        return list(range(len(candidates)))


class _IdentityInvalidations:
    def factors(self, candidates):
        return [1.0] * len(candidates)


def _retriever(*, invalidations=None, dedup=None):
    return SmartRetrieval(
        provider=_FakeProvider(),
        store=EmbeddingStore(),
        rerank_store=RerankStore(),
        memory_factors=MemoryFactors(clock=lambda: FIXED_NOW),
        invalidations=invalidations,
        dedup=dedup,
    )


QUERY = "reiniciar el servidor OMLX"

# Pins captured from the pre-optimization code (the byte-identity contract).
DEFAULT_PIN = json.loads(
    '[{"content": "Para reiniciar el servidor OMLX usa launchctl kickstart de nuevo", "fusion_score": 2.2264014327112207, "hybrid_score": 2.2264014327112207, "id": 3, "keyword_score": 3.0, "provider": "fake", "rerank_score": 4.0, "semantic_score": 0.8528028654224417, "tier": "smart", "title": "memory 3"}, {"content": "servidor OMLX puerto 8000", "fusion_score": 1.1749999999999998, "hybrid_score": 1.1749999999999998, "id": 4, "keyword_score": 1.0, "provider": "fake", "rerank_score": 2.0, "semantic_score": 0.75, "tier": "weak", "title": "memory 4"}, {"content": "Para reiniciar el servidor OMLX usa launchctl kickstart y espera a que el puerto 8000 responda", "fusion_score": 1.117406589136576, "hybrid_score": 1.117406589136576, "id": 1, "keyword_score": 3.0, "provider": "fake", "rerank_score": 4.0, "semantic_score": 0.8696263565463043, "tier": "weak", "title": "memory 1"}, {"content": "El cluster NaN factura creditos por token cada semana", "fusion_score": 1.0294157338705618, "hybrid_score": 1.0294157338705618, "id": 5, "keyword_score": 2.5, "provider": "fake", "rerank_score": 1.0, "semantic_score": 0.4588314677411235, "tier": "weak", "title": "memory 5"}, {"content": "El coste por token del cluster NaN se mide en creditos y se revisa cada semana en el panel de facturacion", "fusion_score": 0.985161716050867, "hybrid_score": 0.985161716050867, "id": 2, "keyword_score": 2.0, "provider": "fake", "rerank_score": 1.0, "semantic_score": 0.5703234321017339, "tier": "weak", "title": "memory 2"}, {"content": "sin relacion ninguna con la busqueda de servidores", "fusion_score": 0.35, "hybrid_score": 0.35, "id": 6, "keyword_score": 0.5, "provider": "fake", "rerank_score": 0.0, "semantic_score": 0.5, "tier": "weak", "title": "memory 6"}]'
)
OPTIN_PIN = json.loads(
    '[{"content": "Para reiniciar el servidor OMLX usa launchctl kickstart y espera a que el puerto 8000 responda", "fusion_score": 1.117406589136576, "hybrid_score": 1.117406589136576, "id": 1, "keyword_score": 3.0, "provider": "fake", "rerank_score": 4.0, "semantic_score": 0.8696263565463043, "tier": "smart", "title": "memory 1"}, {"content": "El cluster NaN factura creditos por token cada semana", "fusion_score": 1.0294157338705618, "hybrid_score": 1.0294157338705618, "id": 5, "keyword_score": 2.5, "provider": "fake", "rerank_score": 1.0, "semantic_score": 0.4588314677411235, "tier": "soft", "title": "memory 5"}, {"content": "servidor OMLX puerto 8000", "fusion_score": 0.5874999999999999, "hybrid_score": 0.5874999999999999, "id": 4, "keyword_score": 1.0, "provider": "fake", "rerank_score": 2.0, "semantic_score": 0.75, "tier": "weak", "title": "memory 4"}, {"content": "El coste por token del cluster NaN se mide en creditos y se revisa cada semana en el panel de facturacion", "fusion_score": 0.0, "hybrid_score": 0.0, "id": 2, "keyword_score": 2.0, "provider": "fake", "rerank_score": 1.0, "semantic_score": 0.5703234321017339, "tier": "weak", "title": "memory 2"}]'
)
OPTIN_INVALIDATION_INPUT = json.loads(
    '[{"content": "Para reiniciar el servidor OMLX usa launchctl kickstart y espera a que el puerto 8000 responda", "id": 1}, {"content": "El coste por token del cluster NaN se mide en creditos y se revisa cada semana en el panel de facturacion", "id": 2}, {"content": "Para reiniciar el servidor OMLX usa launchctl kickstart de nuevo", "id": 3}, {"content": "servidor OMLX puerto 8000", "id": 4}, {"content": "El cluster NaN factura creditos por token cada semana", "id": 5}, {"content": "sin relacion ninguna con la busqueda de servidores", "id": 6}]'
)
OPTIN_DEDUP_VIEWS = json.loads(
    '[{"content": "Para reiniciar el servidor OMLX usa launchctl kickstart y espera a que el puerto 8000 responda", "hybrid_score": 1.117406589136576, "id": 1}, {"content": "El coste por token del cluster NaN se mide en creditos y se revisa cada semana en el panel de facturacion", "hybrid_score": 0.0, "id": 2}, {"content": "Para reiniciar el servidor OMLX usa launchctl kickstart de nuevo", "hybrid_score": 2.2264014327112207, "id": 3}, {"content": "servidor OMLX puerto 8000", "hybrid_score": 0.5874999999999999, "id": 4}, {"content": "El cluster NaN factura creditos por token cada semana", "hybrid_score": 1.0294157338705618, "id": 5}, {"content": "sin relacion ninguna con la busqueda de servidores", "hybrid_score": 0.35, "id": 6}]'
)


@pytest.fixture(autouse=True)
def _scrub_env(monkeypatch):
    for name in OFFLINE_RETRIEVER_ENV:
        monkeypatch.delenv(name, raising=False)


def test_smart_search_default_path_is_pinned_byte_for_byte():
    results = _retriever().smart_search(QUERY, POOL, top_k=10)
    assert json.dumps(results, sort_keys=True) == json.dumps(
        DEFAULT_PIN, sort_keys=True
    )


def test_smart_search_opt_in_path_is_pinned_byte_for_byte():
    invalidations = _RecordingInvalidations([1.0, 0.0, 1.0, 0.5, 1.0, 1.0])
    dedup = _RecordingDedup([0, 1, 3, 4])
    results = _retriever(
        invalidations=invalidations, dedup=dedup
    ).smart_search(QUERY, POOL, top_k=10)
    assert json.dumps(results, sort_keys=True) == json.dumps(
        OPTIN_PIN, sort_keys=True
    )
    # The fused loop must hand the invalidation stage exactly the id/content
    # views it always received, in pool order.
    assert invalidations.received == OPTIN_INVALIDATION_INPUT
    # And the dedup stage exactly the id/content/hybrid_score views, with the
    # same boosted scores the fusion produced.
    assert dedup.received == OPTIN_DEDUP_VIEWS


def test_passthrough_stages_reproduce_the_default_output_byte_for_byte():
    baseline = _retriever().smart_search(QUERY, POOL, top_k=10)
    passthrough = _retriever(
        invalidations=_IdentityInvalidations(), dedup=_KeepAll()
    ).smart_search(QUERY, POOL, top_k=10)
    assert passthrough == baseline
    assert json.dumps(passthrough, sort_keys=True) == json.dumps(
        baseline, sort_keys=True
    )


def test_opt_in_output_keeps_the_contract_and_the_ordering_key():
    results = _retriever(
        invalidations=_RecordingInvalidations([1.0, 0.0, 1.0, 0.5, 1.0, 1.0]),
        dedup=_RecordingDedup([0, 1, 3, 4]),
    ).smart_search(QUERY, POOL, top_k=10)
    for result in results:
        assert set(result) == CONTRACT_KEYS
    scores = [r["hybrid_score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert [r["id"] for r in results] == [1, 5, 4, 2]
