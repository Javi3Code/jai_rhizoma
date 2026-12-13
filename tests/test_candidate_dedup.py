"""Semantic candidate deduplication, applied after fusion and before tiers.

Spec: ``odd/tasks/advanced-retrieval.md`` T9 and
``docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md`` card P1-8.

The measured problem: nothing in the pipeline collapses near-duplicates, so two
memories holding the same fact in different words take two slots of ``top_k``,
inflate recall and push genuinely different evidence out. The external dedup is
an exact hash, which cannot see a paraphrase.

The rules these tests pin, and nothing else:

* exact duplicates collapse, paraphrases (a near-duplicate that only appends a
  clause) collapse, and distinct memories do not;
* the survivor of a group is the highest ``hybrid_score``, and a tie is broken by
  arrival order, so two runs over the same pool cannot disagree;
* the threshold is an explicit deterministic cut: a pair at or above it collapses,
  a pair below it does not;
* an empty or missing vector (no content, hence no shingles) is *no evidence* and
  is never suppressed, and an empty pool is empty, not an error;
* ``dedup=None`` — the default — changes nothing: result keys, ordering, counts
  and the keyword fallback path are what they were before this module existed.

Every test uses an in-process fake provider and in-memory stores: no network, no
API key, no cache file, no real Engram database.
"""

import hashlib
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

import dedup  # noqa: E402
from providers import KeywordProvider, Provider  # noqa: E402
from smart_retrieval import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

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

# A memory and the same memory with one clause appended: a paraphrase the exact
# hash of the old external dedup cannot see. Their 3-shingle Jaccard is 14/16.
BASE = (
    "Para reiniciar el servidor OMLX usa launchctl kickstart y espera a que el "
    "puerto 8000 responda"
)
NEAR = BASE + " de nuevo"

DISTINCT = (
    "El coste por token del cluster NaN se mide en creditos y se revisa cada "
    "semana en el panel de facturacion"
)


def _cand(id_, content, score, title=None):
    # A post-fusion candidate: ``hybrid_score`` is the documented ordering key and
    # the one the survivor of a duplicate group is chosen by.
    return {
        "id": id_,
        "title": title if title is not None else f"memory {id_}",
        "content": content,
        "keyword_score": score,
        "hybrid_score": score,
    }


# ---------------------------------------------------------------------------
# The pure primitives.
# ---------------------------------------------------------------------------


def test_normalize_tokens_folds_case_accents_and_punctuation():
    tokens = dedup.normalize_tokens("Configuración del SERVIDOR, en 127.0.0.1:8000!")
    assert "configuracion" in tokens
    assert "servidor" in tokens
    # Case and accents are folded, so a Spanish paraphrase is not a spelling
    # difference first and a duplication second.
    assert tokens == dedup.normalize_tokens("configuracion del servidor en 127.0.0.1:8000")
    assert dedup.normalize_tokens("") == []
    assert dedup.normalize_tokens(None) == []


def test_shingles_are_a_set_of_sliding_token_windows():
    tokens = ["a", "b", "c", "d", "e"]
    assert dedup.shingles(tokens, size=3) == {"a b c", "b c d", "c d e"}
    # Shorter than the window: unigrams, so a one-line memory still has a
    # signature instead of an empty one.
    assert dedup.shingles(["solo"], size=3) == {"solo"}
    assert dedup.shingles([], size=3) == set()


def test_shingles_reject_a_non_positive_size():
    for bad in (0, -1):
        with pytest.raises(ValueError):
            dedup.shingles(["a", "b"], size=bad)


def test_minhash_is_stable_across_calls_and_token_order():
    one = dedup.minhash({"a b c", "b c d", "c d e"})
    two = dedup.minhash({"c d e", "a b c", "b c d"})
    assert one == two, "the signature must not depend on set iteration order"
    assert len(one) == dedup.DEFAULT_NUM_HASHES
    assert 32 <= len(one) <= 64, "the card fixes 32-64 hashes"
    assert all(isinstance(value, int) and value >= 0 for value in one)
    # hashlib-based, not builtin hash(): the same seed range reused twice would
    # shift under PYTHONHASHSEED, which the subprocess test below also pins.
    assert dedup.minhash({"a b c"}) == dedup.minhash({"a b c"})


def test_minhash_of_no_shingles_is_an_empty_signature_not_an_error():
    assert dedup.minhash(set()) == ()


def test_minhash_rejects_a_non_positive_hash_count():
    for bad in (0, -3):
        with pytest.raises(ValueError):
            dedup.minhash({"a b c"}, num_hashes=bad)


def test_jaccard_bounds_and_the_empty_cases():
    assert dedup.jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert dedup.jaccard({"a", "b"}, {"c", "d"}) == 0.0
    assert dedup.jaccard({"a", "b", "c"}, {"b", "c", "d"}) == pytest.approx(0.5)
    # No shingles is no evidence: two empty vectors are never "identical", which
    # would collapse every content-less candidate into one.
    assert dedup.jaccard(set(), set()) == 0.0
    assert dedup.jaccard(set(), {"a"}) == 0.0


# ---------------------------------------------------------------------------
# find_duplicates: exact, near, distinct.
# ---------------------------------------------------------------------------


def test_exact_duplicates_collapse_keeping_the_highest_hybrid_score():
    pool = [
        _cand(1, BASE, 1.0),
        _cand(2, BASE, 3.0),
        _cand(3, DISTINCT, 2.0),
    ]
    groups = dedup.find_duplicates(pool)
    assert len(groups) == 1
    group = groups[0]
    assert group.winner_index == 1
    assert group.winner_id == 2
    assert group.suppressed_indices == (0,)
    assert group.suppressed_ids == (1,)
    assert group.similarity == 1.0


def test_near_duplicate_paraphrase_collapses():
    pool = [_cand(1, BASE, 1.0), _cand(2, NEAR, 2.0)]
    groups = dedup.find_duplicates(pool)
    assert len(groups) == 1
    assert groups[0].winner_index == 1
    assert groups[0].suppressed_indices == (0,)
    assert 0.8 <= groups[0].similarity < 1.0, "a paraphrase is similar, not identical"


def test_distinct_memories_are_not_collapsed():
    pool = [_cand(1, BASE, 1.0), _cand(2, DISTINCT, 2.0)]
    assert dedup.find_duplicates(pool) == []


def test_transitive_near_duplicates_collapse_into_one_group():
    # 1~2 and 2~3 are duplicates; 1~3 falls below the threshold on its own. The
    # group is closed transitively, because leaving 1 and 3 as separate survivors
    # of the same fact is the duplication this stage exists to remove.
    pool = [
        _cand(1, BASE, 1.0),
        _cand(2, NEAR, 2.0),
        _cand(3, NEAR + " otra vez", 3.0),
    ]
    shingles = [dedup.shingles(dedup.normalize_tokens(c["content"])) for c in pool]
    assert dedup.jaccard(shingles[0], shingles[2]) < dedup.DEFAULT_DEDUP_THRESHOLD
    groups = dedup.find_duplicates(pool)
    assert len(groups) == 1
    assert groups[0].winner_index == 2
    assert groups[0].suppressed_indices == (0, 1)


# ---------------------------------------------------------------------------
# Empty input, missing vectors, ties, threshold: the degenerate cases the card
# names explicitly.
# ---------------------------------------------------------------------------


def test_empty_pool_is_empty_not_an_error():
    assert dedup.find_duplicates([]) == []
    assert dedup.SemanticDedup().keep_indices([]) == []


def test_missing_content_is_never_suppressed():
    pool = [
        _cand(1, "", 1.0),
        _cand(2, "", 2.0),
        _cand(3, None, 3.0),
        {"id": 4, "title": "no content key at all", "keyword_score": 4.0},
    ]
    assert dedup.find_duplicates(pool) == []
    assert dedup.SemanticDedup().keep_indices(pool) == [0, 1, 2, 3]


def test_missing_content_beside_a_real_duplicate_does_not_merge_with_it():
    pool = [_cand(1, BASE, 1.0), _cand(2, "", 2.0), _cand(3, BASE, 3.0)]
    groups = dedup.find_duplicates(pool)
    assert len(groups) == 1
    assert groups[0].winner_index == 2
    assert groups[0].suppressed_indices == (0,), "the empty candidate must survive"


def test_score_tie_is_broken_by_arrival_order_either_way():
    pool = [_cand(1, BASE, 2.0), _cand(2, BASE, 2.0), _cand(3, BASE, 2.0)]
    groups = dedup.find_duplicates(pool)
    assert len(groups) == 1
    assert groups[0].winner_index == 0
    assert groups[0].suppressed_indices == (1, 2)
    assert dedup.SemanticDedup().keep_indices(pool) == [0]

    # Same set, arrived in the opposite order: the earliest of *that* pool wins.
    reversed_pool = list(reversed(pool))
    reversed_groups = dedup.find_duplicates(reversed_pool)
    assert reversed_groups[0].winner_index == 0
    assert reversed_groups[0].winner_id == 3


def test_find_duplicates_is_deterministic_across_repeated_calls():
    pool = [
        _cand(1, BASE, 1.0),
        _cand(2, NEAR, 2.0),
        _cand(3, DISTINCT, 3.0),
        _cand(4, BASE, 0.5),
    ]
    first = [g.winner_index for g in dedup.find_duplicates(pool)]
    for _ in range(5):
        assert [g.winner_index for g in dedup.find_duplicates(pool)] == first
    assert first == [1]


def test_threshold_is_an_explicit_deterministic_cut():
    pool = [_cand(1, BASE, 1.0), _cand(2, NEAR, 2.0)]
    similarity = dedup.jaccard(
        dedup.shingles(dedup.normalize_tokens(BASE)),
        dedup.shingles(dedup.normalize_tokens(NEAR)),
    )
    assert similarity < 1.0
    assert dedup.find_duplicates(pool, threshold=similarity) != []
    assert dedup.find_duplicates(pool, threshold=min(1.0, similarity + 0.01)) == []
    # Identical content sits at 1.0 and collapses even at the strictest cut.
    assert dedup.find_duplicates(
        [_cand(1, BASE, 1.0), _cand(2, BASE, 1.0)], threshold=1.0
    ) != []


def test_keep_indices_preserves_arrival_order_of_the_survivors():
    pool = [
        _cand(1, BASE, 1.0),
        _cand(2, DISTINCT, 3.0),
        _cand(3, NEAR, 2.0),
    ]
    # Winner of the duplicate group is candidate 3 (higher score); the output
    # keeps the original arrival order [candidate 2, candidate 3].
    assert dedup.SemanticDedup().keep_indices(pool) == [1, 2]


# ---------------------------------------------------------------------------
# The threshold setting.
# ---------------------------------------------------------------------------


def test_semantic_dedup_uses_the_documented_default_threshold():
    assert dedup.SemanticDedup().threshold == dedup.DEFAULT_DEDUP_THRESHOLD
    assert 0.0 < dedup.DEFAULT_DEDUP_THRESHOLD <= 1.0


def test_nan_dedup_threshold_sets_the_threshold(monkeypatch):
    monkeypatch.setenv(dedup.NAN_DEDUP_THRESHOLD, "0.55")
    assert dedup.resolve_dedup_threshold() == pytest.approx(0.55)
    assert dedup.SemanticDedup().threshold == pytest.approx(0.55)
    # An explicit argument wins over the environment, like every other setting.
    assert dedup.SemanticDedup(threshold=0.9).threshold == pytest.approx(0.9)


def test_a_malformed_or_out_of_range_threshold_is_rejected_loudly(monkeypatch):
    # Blank is "unset", not a value: nothing overrides the default.
    for blank in ("", "   "):
        monkeypatch.setenv(dedup.NAN_DEDUP_THRESHOLD, blank)
        assert dedup.resolve_dedup_threshold() == dedup.DEFAULT_DEDUP_THRESHOLD
    for bad in ("abc", "0", "-0.2", "1.5"):
        monkeypatch.setenv(dedup.NAN_DEDUP_THRESHOLD, bad)
        with pytest.raises(ValueError):
            dedup.resolve_dedup_threshold()
    for bad in (0.0, -1.0, 1.5):
        with pytest.raises(ValueError):
            dedup.SemanticDedup(threshold=bad)


def test_dedup_name_reports_the_effective_configuration():
    name = dedup.SemanticDedup().name()
    assert str(dedup.DEFAULT_DEDUP_THRESHOLD) in name
    assert dedup.SemanticDedup(threshold=0.9).name() != name


def test_minhash_is_independent_of_python_hash_seed():
    """The signature must not move between processes: builtin hash() would."""
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {os.path.join(REPO, 'src')!r})\n"
        "import dedup\n"
        "texts = ["
        f"{BASE!r}, {NEAR!r}, {DISTINCT!r}]\n"
        "out = []\n"
        "for text in texts:\n"
        "    sig = dedup.minhash(dedup.shingles(dedup.normalize_tokens(text)))\n"
        "    out.append(list(sig))\n"
        "print(json.dumps(out))\n"
    )
    runs = []
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            cwd=REPO,
            check=True,
        )
        runs.append(json.loads(completed.stdout))
    assert runs[0] == runs[1] == runs[2]
    expected = [
        list(dedup.minhash(dedup.shingles(dedup.normalize_tokens(text))))
        for text in (BASE, NEAR, DISTINCT)
    ]
    assert runs[0] == expected


# ---------------------------------------------------------------------------
# The retrieval path: the stage runs after fusion and before tiers, and the
# default path is untouched.
# ---------------------------------------------------------------------------


class _FakeProvider(Provider):
    """In-process provider: deterministic vectors and scores, no network."""

    DIM = 8

    def __init__(self):
        self.embed_calls = 0
        self.rerank_calls = 0

    def _vector(self, text):
        vector = [0.0] * self.DIM
        for token in dedup.normalize_tokens(text):
            slot = int.from_bytes(
                hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big"
            ) % self.DIM
            vector[slot] += 1.0
        if not any(vector):
            vector[0] = 1.0
        return vector

    def embed(self, texts, *, role="document"):
        self.embed_calls += 1
        return [self._vector(text) for text in texts]

    def rerank(self, query, docs):
        self.rerank_calls += 1
        query_tokens = set(dedup.normalize_tokens(query))
        scored = []
        for index, doc in enumerate(docs):
            overlap = len(query_tokens & set(dedup.normalize_tokens(doc)))
            scored.append({"index": index, "score": float(overlap)})
        return scored

    def is_available(self):
        return True

    def name(self):
        return "fake"


def _retriever(dedup_strategy=..., provider=None):
    kwargs = dict(
        provider=provider if provider is not None else _FakeProvider(),
        store=EmbeddingStore(),
        rerank_store=RerankStore(),
    )
    if dedup_strategy is not ...:
        kwargs["dedup"] = dedup_strategy
    return SmartRetrieval(**kwargs)


POOL = [
    _cand(1, BASE, 3.0),
    _cand(2, DISTINCT, 2.0),
    _cand(3, NEAR, 3.0),
]


def test_dedup_is_off_by_default_and_the_pool_survives_intact():
    retriever = _retriever()
    assert retriever.dedup is None
    results = retriever.smart_search("reiniciar el servidor OMLX", POOL, top_k=10)
    assert [r["id"] for r in results] and len(results) == 3, (
        "with dedup=None the duplicate candidates must still be there"
    )
    assert {r["id"] for r in results} == {1, 2, 3}


def test_dedup_runs_on_the_semantic_path_and_keeps_the_highest_score():
    default_results = _retriever().smart_search("reiniciar el servidor OMLX", POOL, top_k=10)
    deduped = _retriever(dedup_strategy=dedup.SemanticDedup())

    kept = deduped.smart_search("reiniciar el servidor OMLX", POOL, top_k=10)

    assert len(default_results) == 3
    assert len(kept) == 2, "one of the two near-duplicates must be suppressed"
    near_duplicates = [r for r in default_results if r["id"] in {1, 3}]
    # The survivor is the duplicate with the highest hybrid_score; an exact tie
    # goes to the earlier candidate. Both rules are stated, so the assertion can
    # be derived from the default run instead of presuming which branch fired.
    winner = min(
        enumerate(near_duplicates),
        key=lambda pair: (-pair[1]["hybrid_score"], pair[0]),
    )[1]
    loser = next(r for r in near_duplicates if r["id"] != winner["id"])
    assert {r["id"] for r in kept} == {winner["id"], 2}
    assert loser["id"] not in {r["id"] for r in kept}
    assert next(r for r in kept if r["id"] == winner["id"])["hybrid_score"] == pytest.approx(
        winner["hybrid_score"]
    )


def test_result_contract_and_ordering_survive_a_dedup_run():
    kept = _retriever(dedup_strategy=dedup.SemanticDedup()).smart_search(
        "reiniciar el servidor OMLX", POOL, top_k=10
    )
    for result in kept:
        assert set(result) == CONTRACT_KEYS, "dedup must not add or drop a key"
    scores = [r["hybrid_score"] for r in kept]
    assert scores == sorted(scores, reverse=True), "ordering key is still hybrid_score"


def test_an_injected_passthrough_dedup_reproduces_the_default_output():
    class _KeepAll:
        def keep_indices(self, candidates):
            return list(range(len(candidates)))

    baseline = _retriever().smart_search("reiniciar el servidor OMLX", POOL, top_k=10)
    passthrough = _retriever(dedup_strategy=_KeepAll()).smart_search(
        "reiniciar el servidor OMLX", POOL, top_k=10
    )
    assert passthrough == baseline, (
        "the staging of the dedup step must not move a single number"
    )


def test_top_k_trimming_still_applies_after_dedup():
    wide = _retriever(dedup_strategy=dedup.SemanticDedup()).smart_search(
        "reiniciar el servidor OMLX", POOL, top_k=10
    )
    kept = _retriever(dedup_strategy=dedup.SemanticDedup()).smart_search(
        "reiniciar el servidor OMLX", POOL, top_k=1
    )
    assert len(kept) == 1
    assert kept[0] == wide[0], "top_k trimming must not change which candidate leads"


def test_keyword_fallback_path_is_unchanged_by_dedup():
    """PRESERVE: dedup sits after fusion, so the keyword path has no such stage."""
    provider = KeywordProvider()
    pool = [
        _cand(1, BASE, 2.0),
        _cand(2, NEAR, 2.0),
        _cand(3, DISTINCT, 1.0),
    ]
    baseline = _retriever(provider=provider).smart_search("servidor OMLX", pool, top_k=10)
    injected = _retriever(
        dedup_strategy=dedup.SemanticDedup(), provider=provider
    ).smart_search("servidor OMLX", pool, top_k=10)
    assert injected == baseline
    assert len(baseline) == 3
    assert all(r["tier"] == "keyword" for r in baseline)


def test_empty_pool_through_the_retriever_stays_empty():
    assert _retriever(dedup_strategy=dedup.SemanticDedup()).smart_search(
        "servidor OMLX", None, top_k=10
    ) == []
    assert _retriever(dedup_strategy=dedup.SemanticDedup()).smart_search(
        "servidor OMLX", [], top_k=10
    ) == []
