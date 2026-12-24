"""Contradiction detection via bi-temporal invalidation.

Spec: ``odd/tasks/advanced-retrieval.md`` T11,
``docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md`` card P1-10 and
``docs/architecture-evolution/MEMORY_INTELLIGENCE.md`` §5.2 (rows C1-C5).

The problem these tests pin: two memories that disagree were returned side by
side with no hierarchy, no validity window and no record of why one stopped
leading. The repair is deterministic and lexical — a closed verdict vocabulary,
one sidecar of invalidations beside the caches, an invalidated item scoring
``0.0`` and never being deleted — with no graph database and no LLM in the hot
path.

Rules pinned here, and nothing else:

* the reference pair of §5.2 (``trabaja con Python`` / ``ha migrado ... a
  TypeScript``) is a **temporal change**, not a contradiction, and carries the
  secondary complementary reading the design states;
* a negated predicate with the same subject and object is a contradiction, and so
  is an exclusive predicate asserting a different value;
* same subject, same predicate, same value is a duplicate; a different subject or
  a different predicate slot is complementary; anything without lexical evidence
  — including a bare value difference with no dates — is ``unknown``;
* the vocabulary is closed, the ordering of a pair is deterministic, and a tie
  goes to the reference memory, so two runs cannot disagree;
* deciding a pair mutates nothing: no key is added to a candidate and no counter
  moves;
* the sidecar is read once per search and never written by ``smart_search``; a
  missing, corrupt or wrong-shaped file is an empty sidecar, never a failure;
* ``invalidations=None`` — the default — changes nothing: result keys, ordering,
  counts and the keyword fallback path are what they were before this module
  existed.

Every test uses an in-process fake provider and in-memory stores: no network, no
API key, no cache file, and never the real ``~/.engram`` database.
"""

import copy
import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

import rhizoma.memory.contradiction as contradiction  # noqa: E402
from providers import KeywordProvider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

# The closed result contract (_apply_contract_keys, src/rhizoma_core.py). The
# invalidation stage must not add a key to it.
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

# The verbatim reference pair of MEMORY_INTELLIGENCE.md §5.2.
MEMORY_A = "El usuario trabaja con Python."
MEMORY_B = "El usuario ha migrado su proyecto a TypeScript."

DISTINCT = (
    "El coste por token del cluster NaN se mide en creditos y se revisa cada "
    "semana en el panel de facturacion"
)

NOW = 1_700_000_000.0
DAY = 24 * 3600.0


def _item(id_, content, created_at=None):
    item = {"id": id_, "content": content}
    if created_at is not None:
        item["created_at"] = created_at
    return item


def _cand(id_, content, score, created_at=None):
    candidate = {
        "id": id_,
        "title": f"memory {id_}",
        "content": content,
        "keyword_score": score,
        "hybrid_score": score,
    }
    if created_at is not None:
        candidate["created_at"] = created_at
    return candidate


# ---------------------------------------------------------------------------
# The closed vocabulary.
# ---------------------------------------------------------------------------


def test_the_verdict_vocabulary_is_closed_and_every_table_covers_it():
    assert contradiction.VERDICTS == (
        "complementary",
        "contradiction",
        "duplicate",
        "temporal_change",
        "unknown",
    ), "the card fixes one closed vocabulary; a new name is a new decision"
    assert isinstance(contradiction.VERDICTS, tuple)
    assert set(contradiction.RELATION_FOR_VERDICT) == set(contradiction.VERDICTS)
    assert set(contradiction.VERDICT_WEIGHTS) == set(contradiction.VERDICTS)
    for verdict, weight in contradiction.VERDICT_WEIGHTS.items():
        assert 0.0 <= weight <= 1.0, f"weight of {verdict!r} left [0, 1]"
    assert contradiction.RELATION_FOR_VERDICT["unknown"] is None
    assert contradiction.RELATION_FOR_VERDICT["contradiction"] == "contradicts"
    assert contradiction.RELATION_FOR_VERDICT["temporal_change"] == "supersedes"
    assert contradiction.RELATION_FOR_VERDICT["complementary"] == "related_to"
    # Only the two binding verdicts may record state; everything else is a
    # reading, and a weight of 0.0 is what says so.
    assert set(contradiction.INVALIDATING_VERDICTS) == {
        "contradiction",
        "temporal_change",
    }
    for verdict in contradiction.VERDICTS:
        binds = verdict in contradiction.INVALIDATING_VERDICTS
        assert (contradiction.VERDICT_WEIGHTS[verdict] > 0.0) is binds


def test_the_slots_are_a_closed_functional_predicate_list():
    assert contradiction.SLOTS == ("endpoint", "language", "path", "version")


# ---------------------------------------------------------------------------
# The reference pair of §5.2, resolved explicitly.
# ---------------------------------------------------------------------------


def test_the_reference_pair_is_a_temporal_change_not_a_contradiction():
    decision = contradiction.decide(_item(4, MEMORY_A), _item(5, MEMORY_B))
    assert decision.verdict == "temporal_change", (
        "§5.2 line 1: without exclusivity in A the pair is a transition, because "
        "A can still be true for the earlier period"
    )
    assert decision.relation == "supersedes"
    assert decision.weight == 1.0
    assert (decision.src_id, decision.dst_id) == (4, 5)
    assert decision.secondary == "complementary", (
        "§5.2 states a secondary complementary reading: both facts can stand"
    )


def test_the_reference_pair_never_becomes_a_contradiction_with_dates_present():
    """§5.2's stated falsifier: contradiction here, with dates, falsifies the row."""
    earlier = _item(4, MEMORY_A, created_at=NOW - 30 * DAY)
    later = _item(5, MEMORY_B, created_at=NOW - 2 * DAY)
    decision = contradiction.decide(earlier, later)
    assert decision.verdict == "temporal_change"
    assert decision.verdict != "contradiction"


def test_the_reference_pair_reversed_without_dates_is_unknown():
    # The change verb lives in B only. Reversed and dateless there is no lexical
    # evidence left, and the card's default is ``unknown``.
    decision = contradiction.decide(_item(5, MEMORY_B), _item(4, MEMORY_A))
    assert decision.verdict == "unknown"
    assert decision.relation is None


def test_the_reference_pair_reversed_with_dates_is_a_temporal_change():
    earlier = _item(5, MEMORY_B, created_at=NOW - 30 * DAY)
    later = _item(4, MEMORY_A, created_at=NOW - 2 * DAY)
    assert contradiction.decide(earlier, later).verdict == "temporal_change"


# ---------------------------------------------------------------------------
# C1/C2/C3/C4/C5 by lexical signal.
# ---------------------------------------------------------------------------


def test_negation_of_the_same_predicate_is_a_contradiction():
    affirmed = _item(1, "El usuario usa Redis para la cache.")
    denied = _item(2, "El usuario no usa Redis para la cache.")
    for earlier, later in ((affirmed, denied), (denied, affirmed)):
        decision = contradiction.decide(earlier, later)
        assert decision.verdict == "contradiction"
        assert decision.relation == "contradicts"
        assert decision.secondary is None


def test_an_exclusive_predicate_with_a_different_value_is_a_contradiction():
    # C1: same subject, exclusive predicate, different values, no change marker.
    # Dates are present on purpose: exclusivity is a logical conflict, so it wins
    # over the date branch of C2.
    earlier = _item(1, "El usuario solo trabaja con Python.", created_at=NOW - 30 * DAY)
    later = _item(2, "El usuario trabaja con TypeScript.", created_at=NOW - 2 * DAY)
    decision = contradiction.decide(earlier, later)
    assert decision.verdict == "contradiction"
    assert decision.relation == "contradicts"


def test_same_subject_and_same_value_is_a_duplicate():
    decision = contradiction.decide(
        _item(1, "El usuario trabaja con Python."),
        _item(2, "El usuario trabaja con Python."),
    )
    assert decision.verdict == "duplicate"
    assert decision.relation == "duplicate_of"
    assert decision.verdict not in contradiction.INVALIDATING_VERDICTS


def test_a_different_subject_is_complementary():
    # C3: proyecto Alpha frente a proyecto Beta. The windows stay intact.
    decision = contradiction.decide(
        _item(1, "El proyecto Alpha usa la ruta /srv/alpha/config.py."),
        _item(2, "El proyecto Beta usa la ruta /srv/beta/config.py."),
    )
    assert decision.verdict == "complementary"
    assert decision.relation == "related_to"
    assert decision.weight == 0.0


def test_a_different_predicate_slot_is_complementary():
    decision = contradiction.decide(
        _item(1, "El usuario trabaja con Python."),
        _item(2, "El usuario fija el endpoint https://127.0.0.1:8000/v1."),
    )
    assert decision.verdict == "complementary"


def test_a_bare_value_difference_without_evidence_is_unknown():
    # Different values, no change marker, no exclusivity, no dates: nothing
    # decides it, so the automatic answer is ``unknown`` and no state moves.
    decision = contradiction.decide(
        _item(1, "El usuario trabaja con Python."),
        _item(2, "El usuario programa en TypeScript."),
    )
    assert decision.verdict == "unknown"
    assert decision.weight == 0.0


def test_a_date_alone_closes_the_window():
    earlier = _item(1, "El usuario trabaja con Python.", created_at=NOW - 30 * DAY)
    later = _item(2, "El usuario programa en TypeScript.", created_at=NOW - 2 * DAY)
    assert contradiction.decide(earlier, later).verdict == "temporal_change"


def test_a_missing_predicate_is_unknown():
    decision = contradiction.decide(_item(1, "Python"), _item(2, "TypeScript"))
    assert decision.verdict == "unknown"


def test_a_missing_entity_is_unknown():
    # No subject token before the predicate: without an entity there is no
    # predicate key, which is exactly the card's C5 row.
    decision = contradiction.decide(
        _item(1, "usa Redis para la cache."),
        _item(2, "no usa Redis para la cache."),
    )
    assert decision.verdict == "unknown"


def test_missing_content_id_or_metadata_is_unknown_rather_than_an_error():
    reference = _item(1, MEMORY_A)
    for other in (
        {"content": MEMORY_B},
        {"id": 2},
        {"id": 2, "content": ""},
        {"id": 2, "content": None},
        {"id": 2, "content": 17},
    ):
        decision = contradiction.decide(reference, other)
        assert decision.verdict == "unknown", f"{other!r} produced evidence from nothing"
        assert decision.verdict in contradiction.VERDICTS


# ---------------------------------------------------------------------------
# Determinism and the no-mutation rule.
# ---------------------------------------------------------------------------


def test_deciding_the_same_pair_twice_gives_the_same_decision():
    # The transaction instant is pinned: the reading is deterministic, and the one
    # field that legitimately moves between two calls is when it was taken.
    first = contradiction.decide(_item(1, MEMORY_A), _item(2, MEMORY_B), now=NOW)
    second = contradiction.decide(_item(1, MEMORY_A), _item(2, MEMORY_B), now=NOW)
    assert first == second


def test_decide_against_candidates_orders_the_pair_by_created_at():
    reference = _item(1, MEMORY_A, created_at=NOW - 30 * DAY)
    newer = _item(2, MEMORY_B, created_at=NOW - 2 * DAY)
    decisions = contradiction.decide_against_candidates(reference, [newer])
    assert len(decisions) == 1
    assert (decisions[0].src_id, decisions[0].dst_id) == (1, 2)

    # The same candidate list seen from the newer memory: the pair is ordered by
    # the dates, not by the call, so the decision does not depend on which memory
    # was asked about.
    reversed_view = contradiction.decide_against_candidates(newer, [reference])
    assert (reversed_view[0].src_id, reversed_view[0].dst_id) == (1, 2)
    assert reversed_view[0].verdict == decisions[0].verdict


def test_a_tie_on_created_at_keeps_the_reference_memory_earlier():
    tie = NOW - 2 * DAY
    reference = _item(1, MEMORY_A, created_at=tie)
    candidate = _item(2, MEMORY_B, created_at=tie)
    decision = contradiction.decide_against_candidates(reference, [candidate])[0]
    assert (decision.src_id, decision.dst_id) == (1, 2)
    assert decision.verdict == "temporal_change"


def test_deciding_a_pair_mutates_neither_memory():
    reference = _item(1, MEMORY_A, created_at=NOW - 30 * DAY)
    candidate = _item(2, MEMORY_B, created_at=NOW - 2 * DAY)
    before = copy.deepcopy([reference, candidate])

    contradiction.decide(reference, candidate)
    contradiction.decide_against_candidates(reference, [candidate])
    contradiction.invalidations_from_decisions(
        contradiction.decide_against_candidates(reference, [candidate]), now=NOW
    )

    assert [reference, candidate] == before, (
        "a decision is a reading; storing it is a separate, explicit step"
    )


def test_the_edge_row_is_the_cards_six_columns():
    decision = contradiction.decide(_item(1, MEMORY_A), _item(2, MEMORY_B))
    row = decision.as_row()
    assert set(row) == {
        "src_id",
        "dst_id",
        "kind",
        "weight",
        "valid_at",
        "invalid_at",
    }, "the card fixes the row: (src_id, dst_id, kind, weight, valid_at, invalid_at)"
    assert row["kind"] == "temporal_change"
    assert row["src_id"] == 1 and row["dst_id"] == 2


def test_the_edge_carries_valid_time_and_transaction_time_separately():
    # Bi-temporal: ``valid_at``/``invalid_at`` are when the facts were true,
    # ``expired_at`` is when this reading was taken. Collapsing the two would make
    # a retroactive correction indistinguishable from a real change.
    earlier = _item(1, MEMORY_A, created_at=NOW - 30 * DAY)
    later = _item(2, MEMORY_B, created_at=NOW - 2 * DAY)
    decision = contradiction.decide(earlier, later, now=NOW)
    assert decision.valid_at == pytest.approx(NOW - 30 * DAY)
    assert decision.invalid_at == pytest.approx(NOW - 2 * DAY), (
        "nothing is deleted: the old window closes where the new one opens"
    )
    assert decision.expired_at == pytest.approx(NOW)


# ---------------------------------------------------------------------------
# The sidecar: entries, windows, resolution.
# ---------------------------------------------------------------------------


def test_only_binding_verdicts_become_sidecar_entries():
    binding = contradiction.decide_against_candidates(
        _item(1, MEMORY_A), [_item(2, MEMORY_B)]
    )
    entries = contradiction.invalidations_from_decisions(binding, now=NOW)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["id"] == 1, "the earlier memory is the one that stops leading"
    assert entry["kind"] == "temporal_change"
    assert entry["relation"] == "supersedes"
    assert entry["superseded_by"] == 2
    assert entry["expired_at"] == pytest.approx(NOW, abs=1e-6)

    non_binding = [
        contradiction.decide(_item(1, "El usuario usa Redis."), _item(2, "El usuario usa Redis.")),
        contradiction.decide(_item(1, "El proyecto Alpha usa Redis."), _item(2, "El proyecto Beta usa Redis.")),
        contradiction.decide(_item(1, "Python"), _item(2, "TypeScript")),
    ]
    assert [d.verdict for d in non_binding] == ["duplicate", "complementary", "unknown"]
    for decision in non_binding:
        assert contradiction.invalidations_from_decisions([decision], now=NOW) == []


def test_a_contradiction_also_records_an_invalidation():
    decision = contradiction.decide(
        _item(1, "El usuario usa Redis para la cache."),
        _item(2, "El usuario no usa Redis para la cache."),
    )
    entry = contradiction.invalidations_from_decisions([decision], now=NOW)[0]
    assert entry["kind"] == "contradiction"
    assert entry["relation"] == "contradicts"
    assert entry["id"] == 1


def test_the_sidecar_roundtrips_and_stamps_its_version(tmp_path):
    path = tmp_path / "invalidations.json"
    entries = [{"id": 1, "kind": "temporal_change", "superseded_by": 2}]
    contradiction.save_invalidations(str(path), entries)
    assert json.loads(path.read_text())["version"] == contradiction.INVALIDATIONS_VERSION
    assert contradiction.load_invalidations(str(path)) == entries


def test_a_missing_corrupt_or_wrong_shaped_sidecar_is_empty(tmp_path):
    missing = tmp_path / "absent.json"
    assert contradiction.load_invalidations(str(missing)) == []
    assert contradiction.load_invalidations(None) == []

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json")
    assert contradiction.load_invalidations(str(corrupt)) == []

    wrong_shape = tmp_path / "list.json"
    wrong_shape.write_text(json.dumps([{"id": 1, "kind": "temporal_change"}]))
    assert contradiction.load_invalidations(str(wrong_shape)) == []

    future_version = tmp_path / "v99.json"
    future_version.write_text(
        json.dumps(
            {
                "version": 99,
                "invalidations": [{"id": 1, "kind": "temporal_change"}],
            }
        )
    )
    assert contradiction.load_invalidations(str(future_version)) == [], (
        "an unknown sidecar shape is empty, never guessed"
    )


def test_resolution_honours_the_bi_temporal_window():
    items = [_item(1, MEMORY_A), _item(2, MEMORY_B), _item(3, DISTINCT)]
    past = NOW - DAY
    future = NOW + DAY

    def resolved(entry):
        return contradiction.resolve_invalidations(items, [entry], now=NOW)

    assert 1 in resolved({"id": 1, "kind": "temporal_change", "invalid_at": past})
    assert resolved({"id": 1, "kind": "temporal_change", "invalid_at": future}) == {}, (
        "the superseding window has not opened yet, so the old memory still leads"
    )
    assert 1 in resolved({"id": 1, "kind": "temporal_change"}), (
        "no window recorded is no future: the entry applies immediately"
    )
    assert resolved({"id": 1, "kind": "temporal_change", "invalid_at": "not a date"}) == {}, (
        "an unreadable window is not an unbounded one"
    )
    assert resolved({"id": 99, "kind": "temporal_change"}) == {}, (
        "an entry for an id outside this pool resolves nothing"
    )
    assert resolved({"id": 1, "kind": "complementary"}) == {}, (
        "a non-binding kind can never invalidate, whatever the file says"
    )
    assert resolved({"kind": "temporal_change"}) == {}
    assert resolved({"id": 1, "kind": "invented"}) == {}, (
        "the sidecar cannot introduce a verdict outside the vocabulary"
    )


def test_the_last_sidecar_entry_for_an_id_wins():
    items = [_item(1, MEMORY_A)]
    entries = [
        {"id": 1, "kind": "temporal_change", "invalid_at": NOW + DAY},
        {"id": 1, "kind": "temporal_change", "invalid_at": NOW - DAY},
    ]
    resolved = contradiction.resolve_invalidations(items, entries, now=NOW)
    assert resolved[1] == entries[1]


def test_the_sidecar_path_resolution_mirrors_the_caches():
    resolve = contradiction.resolve_invalidations_path
    assert resolve({"NAN_INVALIDATIONS_PATH": "/tmp/x/this.json"}, None) == "/tmp/x/this.json"
    assert resolve({"NAN_INVALIDATIONS_PATH": "-"}, None) is None
    assert resolve({"NAN_INVALIDATIONS_PATH": "OFF"}, "/tmp/x/embeddings.json") is None
    assert resolve({"NAN_INVALIDATIONS_PATH": "   "}, "/tmp/x/embeddings.json") == os.path.join(
        "/tmp/x", contradiction.INVALIDATIONS_FILENAME
    )
    assert resolve({}, "/tmp/x/embeddings.json") == os.path.join(
        "/tmp/x", contradiction.INVALIDATIONS_FILENAME
    )
    assert resolve({}, None) is None, (
        "the library default is an in-memory store, so it must not read a surprise file"
    )


def test_the_names_are_the_documented_ones():
    assert contradiction.INVALIDATIONS_FILENAME == "invalidations.json"
    assert contradiction.NAN_INVALIDATIONS_PATH == "NAN_INVALIDATIONS_PATH"


# ---------------------------------------------------------------------------
# The stage: one sidecar read per search, 0.0 for an invalidated item.
# ---------------------------------------------------------------------------


def _stage(tmp_path, entries, clock=lambda: NOW):
    path = tmp_path / "invalidations.json"
    contradiction.save_invalidations(str(path), entries)
    return contradiction.InvalidationStage(path=str(path), clock=clock)


def test_the_stage_zeroes_only_the_invalidated_items_and_reads_once(tmp_path):
    stage = _stage(
        tmp_path, [{"id": 1, "kind": "temporal_change", "invalid_at": NOW - DAY}]
    )
    items = [_item(1, MEMORY_A), _item(2, MEMORY_B), _item(3, DISTINCT)]
    factors = stage.factors(items)
    assert factors == [0.0, 1.0, 1.0]
    assert stage.reads == 1, "the sidecar is read once per search, not once per item"


def test_the_stage_is_neutral_without_a_sidecar_or_a_path(tmp_path):
    items = [_item(1, MEMORY_A), _item(2, MEMORY_B)]
    assert contradiction.InvalidationStage(path=None).factors(items) == [1.0, 1.0]
    empty = _stage(tmp_path, [])
    assert empty.factors(items) == [1.0, 1.0]
    assert empty.name().startswith("InvalidationStage(")


def test_the_stage_reports_the_pool_decisions_as_data(tmp_path):
    stage = _stage(tmp_path, [])
    decisions = stage.decisions(
        [
            _item(1, MEMORY_A, created_at=NOW - 30 * DAY),
            _item(2, MEMORY_B, created_at=NOW - 2 * DAY),
        ]
    )
    assert len(decisions) == 1
    assert decisions[0].verdict == "temporal_change"


# ---------------------------------------------------------------------------
# The pipeline: off by default, 0.0 when injected, nothing written.
# ---------------------------------------------------------------------------


class _FakeProvider:
    """In-process provider: no network, no key, no cache file."""

    def _vector(self, text):
        tokens = contradiction.normalize_tokens(text)
        vector = [0.0] * 32
        for token in tokens:
            vector[int.from_bytes(token.encode()[:2], "big") % 32] += 1.0
        return vector

    def embed(self, texts, *, role="document"):
        return [self._vector(text) for text in texts]

    def rerank(self, query, docs):
        query_tokens = set(contradiction.normalize_tokens(query))
        return [
            {
                "index": index,
                "score": float(len(query_tokens & set(contradiction.normalize_tokens(doc)))),
            }
            for index, doc in enumerate(docs)
        ]

    def is_available(self):
        return True

    def name(self):
        return "fake"


def _retriever(invalidations=..., provider=None):
    kwargs = dict(
        provider=provider if provider is not None else _FakeProvider(),
        store=EmbeddingStore(),
        rerank_store=RerankStore(),
    )
    if invalidations is not ...:
        kwargs["invalidations"] = invalidations
    return SmartRetrieval(**kwargs)


POOL = [
    _cand(4, MEMORY_A, 3.0),
    _cand(5, MEMORY_B, 2.0),
    _cand(6, DISTINCT, 1.0),
]

QUERY = "usuario proyecto Python TypeScript"


def test_invalidations_are_off_by_default_and_nothing_is_written(tmp_path):
    retriever = _retriever()
    assert retriever.invalidations is None
    sidecar = tmp_path / "invalidations.json"
    results = retriever.smart_search(QUERY, POOL, top_k=10)
    assert len(results) == 3
    assert not sidecar.exists(), "smart_search never writes the sidecar"


def test_an_injected_stage_zeroes_the_invalidated_item_without_deleting_it(tmp_path):
    stage = _stage(tmp_path, [{"id": 4, "kind": "temporal_change", "invalid_at": NOW - DAY}])
    baseline = _retriever().smart_search(QUERY, POOL, top_k=10)
    staged = _retriever(invalidations=stage).smart_search(QUERY, POOL, top_k=10)

    assert len(staged) == len(baseline) == 3, "an invalidated item is scored, not deleted"
    assert {r["id"] for r in staged} == {4, 5, 6}
    zeroed = next(r for r in staged if r["id"] == 4)
    assert zeroed["hybrid_score"] == 0.0
    assert zeroed["fusion_score"] == 0.0
    assert zeroed["keyword_score"] == 3.0, (
        "the raw signals stay readable for the audit; only the ordering key moves"
    )
    assert [r["id"] for r in staged][-1] == 4, "it sinks instead of disappearing"
    for result in staged:
        assert set(result) == CONTRACT_KEYS, "the stage must not add or drop a key"
    scores = [r["hybrid_score"] for r in staged]
    assert scores == sorted(scores, reverse=True)
    # The other two memories keep the score they had on the default path.
    for other in (5, 6):
        before = next(r for r in baseline if r["id"] == other)
        after = next(r for r in staged if r["id"] == other)
        assert after["hybrid_score"] == pytest.approx(before["hybrid_score"])


def test_the_zeroed_item_participates_in_the_tier_distribution(tmp_path):
    """Documented consequence: tiers() is relative to the pool that is returned.

    The invalidated memory is not removed, so its 0.0 joins the per-query
    distribution and the memories above it are re-tiered against it — the same
    consequence the dedup stage has when it changes the survivor pool.
    """
    stage = _stage(tmp_path, [{"id": 4, "kind": "temporal_change", "invalid_at": NOW - DAY}])
    baseline = _retriever().smart_search(QUERY, POOL, top_k=10)
    staged = _retriever(invalidations=stage).smart_search(QUERY, POOL, top_k=10)
    assert {r["id"]: r["tier"] for r in baseline} == {
        4: "smart",
        5: "soft",
        6: "weak",
    }
    assert {r["id"]: r["tier"] for r in staged} == {
        5: "smart",
        6: "weak",
        4: "weak",
    }


def test_a_future_window_leaves_the_default_output_untouched(tmp_path):
    stage = _stage(tmp_path, [{"id": 4, "kind": "temporal_change", "invalid_at": NOW + DAY}])
    baseline = _retriever().smart_search(QUERY, POOL, top_k=10)
    staged = _retriever(invalidations=stage).smart_search(QUERY, POOL, top_k=10)
    assert staged == baseline


def test_a_passthrough_stage_reproduces_the_default_output_exactly(tmp_path):
    class _Neutral:
        def factors(self, items):
            return [1.0 for _ in items]

    baseline = _retriever().smart_search(QUERY, POOL, top_k=10)
    neutral = _retriever(invalidations=_Neutral()).smart_search(QUERY, POOL, top_k=10)
    assert neutral == baseline, "the staging of the step must not move a single number"


def test_an_invalidated_item_falls_out_of_a_narrow_top_k(tmp_path):
    stage = _stage(tmp_path, [{"id": 4, "kind": "temporal_change", "invalid_at": NOW - DAY}])
    narrow = _retriever(invalidations=stage).smart_search(QUERY, POOL, top_k=1)
    assert [r["id"] for r in narrow] == [5], (
        "it is suppressed from the ranking by scoring 0.0, never removed from storage"
    )


def test_the_stage_reads_the_sidecar_once_for_a_whole_search(tmp_path):
    stage = _stage(tmp_path, [{"id": 4, "kind": "temporal_change", "invalid_at": NOW - DAY}])
    _retriever(invalidations=stage).smart_search(QUERY, POOL, top_k=10)
    assert stage.reads == 1


def test_smart_search_never_writes_an_existing_sidecar(tmp_path):
    stage = _stage(tmp_path, [{"id": 4, "kind": "temporal_change", "invalid_at": NOW - DAY}])
    path = tmp_path / "invalidations.json"
    before = path.read_bytes()
    _retriever(invalidations=stage).smart_search(QUERY, POOL, top_k=10)
    assert path.read_bytes() == before


def test_the_keyword_fallback_path_applies_the_stage_when_supplied(tmp_path):
    """T22 / S15: the keyword branch runs the same opt-in stage as the semantic one.

    The pre-T22 pin was that a supplied stage left the keyword output
    byte-identical — "the keyword path has no fusion stage for this one to sit
    behind" — which is exactly the measured failure T22 repairs: on the keyword
    path a superseded fact beat its current replacement (docs/benchmark.md §12,
    ``obsolete_recovered@1 = 1.0``). Now an in-force-invalidated item is scored
    ``0.0`` there too — kept in the pool, never filtered, and sinking below its
    replacement — while the raw signals stay readable and the frozen keys do
    not move. The off-by-default pin
    (``test_invalidations_are_off_by_default_and_nothing_is_written``) and the
    neutral passthrough (``test_a_passthrough_stage_reproduces_the_default_output_exactly``)
    keep theirs: with no stage, or a stage multiplying 1.0, nothing moves.
    """
    stage = _stage(tmp_path, [{"id": 4, "kind": "temporal_change", "invalid_at": NOW - DAY}])
    baseline = _retriever(provider=KeywordProvider()).smart_search(QUERY, POOL, top_k=10)
    injected = _retriever(invalidations=stage, provider=KeywordProvider()).smart_search(
        QUERY, POOL, top_k=10
    )
    # Off-by-default behaviour is untouched: without a stage the keyword order is
    # the keyword-score order (3.0, 2.0, 1.0).
    assert [r["id"] for r in baseline] == [4, 5, 6]
    assert all(r["tier"] == "keyword" for r in baseline)

    # With the stage supplied the invalidated memory is scored, not deleted.
    assert len(injected) == len(baseline) == 3, "an invalidated item is scored, not deleted"
    assert {r["id"] for r in injected} == {4, 5, 6}, "it stays retrievable"
    zeroed = next(r for r in injected if r["id"] == 4)
    assert zeroed["hybrid_score"] == 0.0
    assert zeroed["keyword_score"] == 3.0, (
        "the raw signals stay readable for the audit; only the ordering key moves"
    )
    assert [r["id"] for r in injected] == [5, 6, 4], (
        "it sinks below its replacement instead of disappearing"
    )
    for result in injected:
        assert set(result) == CONTRACT_KEYS, "the stage must not add or drop a key"
    scores = [r["hybrid_score"] for r in injected]
    assert scores == sorted(scores, reverse=True)
    # The non-invalidated memories keep the score they had on the default path.
    for other in (5, 6):
        before = next(r for r in baseline if r["id"] == other)
        after = next(r for r in injected if r["id"] == other)
        assert after["hybrid_score"] == pytest.approx(before["hybrid_score"])


def test_the_staged_path_is_deterministic_across_runs(tmp_path):
    stage = _stage(tmp_path, [{"id": 4, "kind": "temporal_change", "invalid_at": NOW - DAY}])
    runs = [
        [
            (r["id"], round(r["hybrid_score"], 12))
            for r in _retriever(invalidations=stage).smart_search(QUERY, POOL, top_k=10)
        ]
        for _ in range(3)
    ]
    assert runs[0] == runs[1] == runs[2]


def test_an_empty_pool_through_the_staged_path_stays_empty(tmp_path):
    stage = _stage(tmp_path, [{"id": 4, "kind": "temporal_change"}])
    retriever = _retriever(invalidations=stage)
    assert retriever.smart_search(QUERY, None, top_k=10) == []
    assert retriever.smart_search(QUERY, [], top_k=10) == []
