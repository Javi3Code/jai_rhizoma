"""Lightweight memory relationship graph (T17 / P2-15).

Spec: ``odd/tasks/advanced-retrieval.md`` T17,
``docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md`` backlog row P2-15 and
``docs/architecture-evolution/MEMORY_INTELLIGENCE.md`` §5.5 (the seven kinds of
thing, the closed ``RELATION_KINDS`` vocabulary, the ``relations(src_id, dst_id,
kind, weight, valid_from, invalid_at)`` table) with §5.9's degradation rule.

The problem these tests pin: ``find_related`` can only see direct neighbours, so
a memory that is one relation away — the same person, the same project, the
conclusion of a decision — is invisible to it. The repair is a stdlib sidecar of
lightweight relations plus **one** budgeted expansion hop. No graph database, no
``networkx``, no LLM, no new result key.

Rules pinned here, and nothing else:

* two closed vocabularies: ``ENTITY_KINDS`` (the seven kinds of thing of §5.5)
  and ``RELATION_KINDS`` (§5.7's seven edge names). A name outside them raises.
* add and query: a relation is readable from both of its ends, a re-add replaces
  instead of duplicating, and a relation from a fact to itself is refused.
* one hop with a strict budget: at most ``EXPANSION_PER_FACT`` additions per
  direct fact and at most ``EXPANSION_TOTAL_FACTOR * len(facts)`` in total, and
  never a second hop.
* cycles and missing endpoints: a cycle adds nothing new and never loops; a
  relation whose far end is not in the pool adds nothing and raises nothing.
* deterministic ordering, independent of insertion order.
* the sidecar round-trips through sqlite: write, close, reopen, same neighbours;
  a read-only graph never creates the file and never writes to it.
* ``relationships=None`` — the default — changes nothing: same items, same order,
  same four keys.

Every test uses an in-process fake provider and in-memory stores: no network, no
API key, no cache file, and never the real ``~/.engram`` database.
"""

import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

import rhizoma.memory.memory_graph as memory_graph  # noqa: E402
from memory_graph import (  # noqa: E402
    DEFAULT_MIN_WEIGHT,
    ENTITY_KINDS,
    EXPANSION_PER_FACT,
    EXPANSION_TOTAL_FACTOR,
    RELATION_KINDS,
    MemoryGraph,
    MemoryGraphReadOnlyError,
    Relation,
    resolve_memory_graph_path,
    select_expansion,
)
from providers import KeywordProvider, Provider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

# ``find_related``'s own result contract: four keys, and the expansion hop is not
# allowed to add a fifth.
RELATED_KEYS = {"id", "title", "content", "similarity"}

TARGET = "alpha beta"


class FakeSemanticProvider(Provider):
    """Deterministic 4-dim embed: dim *i* fires on the *i*-th beacon word.

    With ``TARGET = "alpha beta"`` the corpus below has four distinct cosines
    (``0.8165``, ``0.7071``, ``0.5``, ``0.0``), so the direct ``top_k`` is a fact
    of the fixture and not of the sort's tie-break.
    """

    BEACONS = ("alpha", "beta", "gamma", "delta")

    def embed(self, texts):
        return [[1.0 if beacon in text else 0.0 for beacon in self.BEACONS] for text in texts]

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "fake-semantic"


CORPUS = [
    {"id": 2, "title": "m2", "content": "alpha beta gamma"},
    {"id": 3, "title": "m3", "content": "alpha"},
    {"id": 4, "title": "m4", "content": "beta delta"},
    {"id": 5, "title": "m5", "content": "gamma"},
    {"id": 6, "title": "m6", "content": "delta"},
    {"id": 7, "title": "m7", "content": "gamma delta"},
]


def _retriever(relationships=None, provider=None, top_k=10):
    """A retriever with in-memory stores: no cache file, no network, no key."""
    return SmartRetrieval(
        provider=provider or FakeSemanticProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        top_k=top_k,
        relationships=relationships,
    )


def _ids(items):
    return [item["id"] for item in items]


def _dst(relations):
    """The neighbour end of each relation, in order."""
    return [relation.dst_id for relation in relations]


class RecordingGraph:
    """A graph wrapper that records the hop it was asked for."""

    def __init__(self, graph):
        self.graph = graph
        self.calls = []

    def expand(self, facts, **kwargs):
        self.calls.append({"facts": list(facts), "kwargs": dict(kwargs)})
        return self.graph.expand(facts, **kwargs)


class BrokenGraph:
    """A graph that fails the way a damaged sidecar would."""

    def __init__(self):
        self.calls = []

    def expand(self, facts, **kwargs):
        self.calls.append({"facts": list(facts), "kwargs": dict(kwargs)})
        raise RuntimeError("sidecar is unreadable")


# ---------------------------------------------------------------------------
# The two closed vocabularies of §5.5 / §5.7.
# ---------------------------------------------------------------------------


def test_the_two_vocabularies_are_closed_and_named_by_the_spec():
    assert ENTITY_KINDS == (
        "person",
        "project",
        "experience",
        "event",
        "decision",
        "concept",
        "fact",
    ), "§5.5 fixes seven kinds of thing; a new name is a new decision"
    assert RELATION_KINDS == (
        "mentions",
        "about_person",
        "in_project",
        "precedes",
        "supersedes",
        "contradicts",
        "consolidated_into",
    ), "§5.7 fixes the closed edge vocabulary"
    for name, vocabulary in (
        ("kind", RELATION_KINDS),
        ("entity kind", ENTITY_KINDS),
    ):
        assert isinstance(vocabulary, tuple), f"the {name} list must be immutable"


def test_an_edge_kind_outside_the_vocabulary_raises():
    graph = MemoryGraph()
    with pytest.raises(ValueError) as raised:
        graph.add(1, 2, "related_to")
    assert "related_to" in str(raised.value)
    assert "mentions" in str(raised.value), "the error must name the closed list"

    with pytest.raises(ValueError):
        memory_graph.validate_kind("unknown_kind")


def test_the_entity_vocabulary_is_validated_loudly():
    assert memory_graph.validate_entity_kind("decision") == "decision"
    with pytest.raises(ValueError):
        memory_graph.validate_entity_kind("memory")


def test_the_weight_must_stay_in_the_unit_interval():
    graph = MemoryGraph()
    with pytest.raises(ValueError):
        graph.add(1, 2, "mentions", weight=1.5)
    with pytest.raises(ValueError):
        graph.add(1, 2, "mentions", weight=-0.1)


# ---------------------------------------------------------------------------
# Add and query.
# ---------------------------------------------------------------------------


def test_a_relation_is_readable_from_both_of_its_ends():
    graph = MemoryGraph()
    added = graph.add(1, 2, "about_person", weight=0.9)
    assert added == Relation(src_id=1, dst_id=2, kind="about_person", weight=0.9)
    assert graph.count() == 1

    assert graph.relations(1) == (added,), "the tail of an edge must be reachable"
    assert graph.relations(2) == (added,), "the head of an edge must be reachable"
    assert graph.relations(3) == (), "an unrelated fact has no neighbours"


def test_the_min_weight_threshold_filters_what_is_read():
    graph = MemoryGraph()
    graph.add(1, 2, "mentions", weight=0.9)
    graph.add(1, 3, "mentions", weight=0.4)
    assert _dst(graph.neighbours([1])) == [2]
    assert _dst(graph.neighbours([1], min_weight=0.4)) == [2, 3]
    assert _dst(graph.neighbours([1], min_weight=0.95)) == []


def test_re_adding_a_triple_replaces_instead_of_duplicating():
    graph = MemoryGraph()
    graph.add(1, 2, "in_project", weight=0.6)
    graph.add(1, 2, "in_project", weight=0.8)
    assert graph.count() == 1
    assert graph.relations(1)[0].weight == 0.8


def test_a_fact_cannot_be_related_to_itself():
    graph = MemoryGraph()
    with pytest.raises(ValueError):
        graph.add(1, 1, "precedes")


def test_string_ids_round_trip_unchanged():
    graph = MemoryGraph()
    graph.add("obs-a", "obs-b", "contradicts", weight=0.7)
    assert _dst(graph.neighbours(["obs-a"])) == ["obs-b"], (
        "an id must come back with the type it went in with, or a caller's "
        "membership test silently fails"
    )


# ---------------------------------------------------------------------------
# One hop, with a strict budget.
# ---------------------------------------------------------------------------


def _hub_graph():
    """Fact 2 is a hub, fact 3 a smaller hub, and 3 → 9 is a second hop."""
    graph = MemoryGraph()
    graph.add(2, 4, "mentions", weight=0.9)
    graph.add(2, 5, "mentions", weight=0.8)
    graph.add(2, 6, "mentions", weight=0.7)
    graph.add(2, 7, "mentions", weight=0.6)
    graph.add(3, 5, "mentions", weight=0.55)
    graph.add(3, 9, "mentions", weight=0.95)
    return graph


def test_the_per_fact_budget_bounds_the_hop():
    graph = _hub_graph()
    # One fact alone would be capped at 2·1 = 2 by the total budget, so the
    # per-fact cap is read here with a total that cannot bind.
    expansion = graph.expand([2], total_factor=10)
    assert _dst(expansion.added) == [4, 5, 6], (
        f"at most {EXPANSION_PER_FACT} additions per fact, highest weight first"
    )
    assert len(expansion.candidates) == 4, "the read is the whole adjacency of fact 2"


def test_the_hop_is_never_taken_twice():
    graph = _hub_graph()
    # 3 → 9 is a valid relation, but 3 is only reachable from 2: one hop stops
    # there, so 9 can never enter the expansion of fact 2.
    assert 9 not in _dst(graph.expand([2]).added)
    assert 9 not in _dst(graph.expand([2], total_factor=10).added)


def test_the_total_budget_caps_the_whole_hop():
    graph = _hub_graph()
    expansion = graph.expand([2, 3])
    # 2 * len(facts) = 4 additions, and 2 → 9 stays unreachable for the same
    # one-hop reason.
    assert _dst(expansion.added) == [4, 5, 6, 9]
    assert len(expansion.added) == EXPANSION_TOTAL_FACTOR * 2


def test_a_relation_below_the_threshold_is_never_expanded():
    graph = MemoryGraph()
    graph.add(1, 2, "mentions", weight=0.49)
    assert graph.expand([1]).added == ()
    assert _dst(graph.expand([1], min_weight=0.49).added) == [2]


def test_expansion_keeps_the_rank_order_of_the_direct_facts():
    graph = MemoryGraph()
    graph.add(10, 100, "in_project", weight=0.5)
    graph.add(20, 200, "in_project", weight=0.99)
    # The facts arrive in rank order; the neighbour of the first fact comes first
    # even though the second relation is heavier.
    assert _dst(graph.expand([10, 20]).added) == [100, 200]


def test_a_degenerate_budget_adds_nothing():
    graph = _hub_graph()
    assert graph.expand([]).added == ()
    assert graph.expand([2], per_fact=0).added == ()
    assert graph.expand([2], total_factor=0).added == ()


# ---------------------------------------------------------------------------
# Cycles, missing endpoints and determinism.
# ---------------------------------------------------------------------------


def test_a_cycle_adds_nothing_new_and_never_loops():
    graph = MemoryGraph()
    graph.add(1, 2, "precedes", weight=0.9)
    graph.add(2, 1, "precedes", weight=0.9)
    assert _dst(graph.expand([1]).added) == [2], "one entry, not one per direction"
    assert graph.expand([1, 2]).added == (), (
        "a relation whose two ends are both direct reaches nothing"
    )
    assert graph.expand([1]).added == graph.expand([1]).added


def test_a_relation_to_an_absent_endpoint_is_not_followed():
    graph = MemoryGraph()
    graph.add(2, 99, "mentions", weight=0.9)
    expansion = graph.expand([2], excluded={2, 99})
    assert expansion.added == ()
    assert expansion.candidates == (Relation(2, 99, "mentions", 0.9),)


def test_ordering_is_independent_of_insertion_order():
    triples = [
        (1, 4, "mentions", 0.6),
        (1, 3, "mentions", 0.9),
        (1, 2, "mentions", 0.9),
        (1, 5, "about_person", 0.9),
    ]
    forward = MemoryGraph()
    reverse = MemoryGraph()
    for src, dst, kind, weight in triples:
        forward.add(src, dst, kind, weight=weight)
    for src, dst, kind, weight in reversed(triples):
        reverse.add(src, dst, kind, weight=weight)
    assert forward.expand([1]).added == reverse.expand([1]).added
    # Equal weight falls back to the kind (`about_person` before `mentions`) and
    # then to the neighbour id; the total does not bind here, so the per-fact
    # budget keeps the first three of the four.
    assert _dst(forward.expand([1], total_factor=10).added) == [5, 2, 3]
    assert _dst(reverse.expand([1], total_factor=10).added) == [5, 2, 3]


def test_select_expansion_is_pure_and_budgeted():
    relations = [
        Relation(1, 2, "mentions", 0.9),
        Relation(1, 3, "mentions", 0.8),
        Relation(1, 4, "mentions", 0.7),
    ]
    assert _dst(select_expansion(relations, [1], per_fact=2, total=10)) == [2, 3]
    assert _dst(select_expansion(relations, [1], per_fact=5, total=1)) == [2]
    assert select_expansion([], [1]) == []


# ---------------------------------------------------------------------------
# The sidecar: persistence and read-only access.
# ---------------------------------------------------------------------------


def test_the_sidecar_round_trips_through_sqlite(tmp_path):
    path = tmp_path / "memory_graph.sqlite3"
    graph = MemoryGraph(path)
    graph.add(1, 2, "about_person", weight=0.9, valid_from="2026-01-01T00:00:00Z")
    graph.add(1, 3, "supersedes", weight=0.7)
    graph.close()

    reopened = MemoryGraph(path)
    try:
        assert reopened.count() == 2
        assert reopened.relations(1) == graph_expected_rows()
        assert _dst(reopened.expand([1]).added) == [2, 3]
    finally:
        reopened.close()


def graph_expected_rows():
    return (
        Relation(1, 2, "about_person", 0.9, valid_from="2026-01-01T00:00:00Z"),
        Relation(1, 3, "supersedes", 0.7),
    )


def test_an_empty_graph_exposes_no_neighbours():
    graph = MemoryGraph()
    assert graph.neighbours([1]) == []
    assert graph.expand([1]).added == ()
    assert graph.is_available() is True


def test_a_read_only_graph_never_creates_the_sidecar(tmp_path):
    path = tmp_path / "absent.sqlite3"
    graph = MemoryGraph(path, read_only=True)
    try:
        assert graph.is_available() is False
        assert graph.neighbours([1]) == []
        assert graph.expand([1]).added == ()
        assert not path.exists(), "a search must never create state"
    finally:
        graph.close()


def test_a_read_only_graph_refuses_to_write(tmp_path):
    path = tmp_path / "memory_graph.sqlite3"
    writer = MemoryGraph(path)
    writer.add(1, 2, "mentions", weight=0.9)
    writer.close()
    before = path.read_bytes()

    reader = MemoryGraph(path, read_only=True)
    try:
        assert _dst(reader.neighbours([1])) == [2]
        with pytest.raises(MemoryGraphReadOnlyError):
            reader.add(1, 3, "mentions")
    finally:
        reader.close()
    assert path.read_bytes() == before, "the read path must leave the file bytes alone"


def test_a_read_only_file_without_the_table_is_an_empty_graph(tmp_path):
    path = tmp_path / "other.sqlite3"
    import sqlite3

    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE something_else (a INTEGER)")
    connection.commit()
    connection.close()

    graph = MemoryGraph(path, read_only=True)
    try:
        assert graph.is_available() is False
        assert graph.expand([1]).added == ()
    finally:
        graph.close()


# ---------------------------------------------------------------------------
# Path resolution, cache-style.
# ---------------------------------------------------------------------------


def test_the_path_setting_follows_the_cache_conventions(tmp_path):
    cache = str(tmp_path / "embeddings.json")
    assert resolve_memory_graph_path({}, embedding_cache_path=cache) == str(
        tmp_path / "memory_graph.sqlite3"
    )
    assert resolve_memory_graph_path({"NAN_MEMORY_GRAPH_PATH": str(tmp_path / "g.db")}) == str(
        tmp_path / "g.db"
    )
    assert resolve_memory_graph_path({"NAN_MEMORY_GRAPH_PATH": "off"}) is None
    assert resolve_memory_graph_path({"NAN_MEMORY_GRAPH_PATH": "-"}) is None
    assert resolve_memory_graph_path({}, embedding_cache_path=None) is None


def test_the_explicit_path_value_expands_a_leading_tilde(tmp_path, monkeypatch):
    """Explicit ``~`` values expand at resolution (installer-skills I3c / S3,
    the same rule the cache-path resolvers got in cfead41): a literal ``~``
    handed to sqlite is a directory *name*, never the home. The sibling
    derivation expands too, and blank/disable/relative semantics stay
    byte-identical (``expanduser`` only rewrites a leading ``~``)."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    assert (
        resolve_memory_graph_path(
            {"NAN_MEMORY_GRAPH_PATH": "~/graph/memory_graph.sqlite3"}
        )
        == str(home / "graph" / "memory_graph.sqlite3")
    )
    assert (
        resolve_memory_graph_path(
            {}, embedding_cache_path="~/emb/embeddings.json"
        )
        == str(home / "emb" / "memory_graph.sqlite3")
    )
    for value in ("-", "off", "OFF", " Off "):
        assert (
            resolve_memory_graph_path({"NAN_MEMORY_GRAPH_PATH": value}) is None
        ), value
    assert (
        resolve_memory_graph_path({"NAN_MEMORY_GRAPH_PATH": "rel/graph.db"})
        == "rel/graph.db"
    )
    assert resolve_memory_graph_path({}, embedding_cache_path=None) is None


def test_the_default_weight_and_threshold_are_the_documented_ones():
    assert Relation(1, 2, "mentions").weight == 0.5
    assert DEFAULT_MIN_WEIGHT == 0.5
    assert EXPANSION_PER_FACT == 3
    assert EXPANSION_TOTAL_FACTOR == 2


# ---------------------------------------------------------------------------
# find_related: unchanged by default, extended by one hop when opted in.
# ---------------------------------------------------------------------------


def test_find_related_is_unchanged_without_a_graph():
    plain = _retriever()
    explicit_none = _retriever(relationships=None)
    first = plain.find_related(1, content=TARGET, corpus=CORPUS, top_k=2)
    second = explicit_none.find_related(1, content=TARGET, corpus=CORPUS, top_k=2)

    assert first == second, "relationships=None must be inert"
    assert _ids(first) == [2, 3], "the direct neighbourhood is the fixture's"
    for item in first:
        assert set(item) == RELATED_KEYS, "the expansion hop must not add a key"
    assert plain.related_diagnostics.get("expansion") is None


def test_a_graph_extends_find_related_with_one_budgeted_hop():
    graph = MemoryGraph()
    graph.add(2, 4, "about_person", weight=0.9)
    graph.add(2, 6, "in_project", weight=0.55)
    graph.add(3, 5, "mentions", weight=0.6)
    graph.add(2, 7, "mentions", weight=0.45)  # below the threshold
    recording = RecordingGraph(graph)

    retriever = _retriever(relationships=recording)
    results = retriever.find_related(1, content=TARGET, corpus=CORPUS, top_k=2)

    assert _ids(results) == [2, 3, 4, 6, 5], (
        "direct results keep their order and the hop is appended rank-major, "
        "highest weight first inside one fact"
    )
    for item in results:
        assert set(item) == RELATED_KEYS, "an expanded item carries the same four keys"
    assert results[:2] == _retriever().find_related(
        1, content=TARGET, corpus=CORPUS, top_k=2
    ), "the direct prefix must be what it was before the hop"

    # The similarity of an expanded item is its own, computed by the stage that
    # already scored every candidate: nothing is invented for it.
    assert results[2]["similarity"] == pytest.approx(0.5)
    assert results[3]["similarity"] == pytest.approx(0.0)

    assert recording.calls == [
        {"facts": [2, 3], "kwargs": {}}
    ], "one hop, asked once, from the direct results only"

    expansion = retriever.related_diagnostics["expansion"]
    assert expansion == {
        "facts": 2,
        "candidates": 3,
        "added": 3,
        "per_fact": EXPANSION_PER_FACT,
        "total": EXPANSION_TOTAL_FACTOR * 2,
        "min_weight": DEFAULT_MIN_WEIGHT,
    }


def test_the_hop_respects_the_total_budget_from_top_k():
    graph = MemoryGraph()
    for dst in (4, 5, 6, 7):
        graph.add(2, dst, "mentions", weight=0.9)
        graph.add(3, dst, "mentions", weight=0.8)

    results = _retriever(relationships=graph).find_related(
        1, content=TARGET, corpus=CORPUS, top_k=1
    )
    assert _ids(results) == [2, 4, 5], (
        "with top_k=1 the total budget is 2, so the hop adds two items after the "
        "direct result"
    )


def test_a_neighbour_that_is_not_in_the_pool_is_skipped():
    graph = MemoryGraph()
    graph.add(2, 999, "mentions", weight=0.9)
    graph.add(3, 5, "mentions", weight=0.9)
    results = _retriever(relationships=graph).find_related(
        1, content=TARGET, corpus=CORPUS, top_k=2
    )
    assert _ids(results) == [2, 3, 5], "a missing endpoint cannot be expanded into"


def test_a_broken_graph_never_empties_a_search():
    retriever = _retriever(relationships=BrokenGraph())
    results = retriever.find_related(1, content=TARGET, corpus=CORPUS, top_k=2)
    assert _ids(results) == [2, 3], "the layer degrades; the query still answers"
    assert retriever.related_diagnostics["expansion"] == {
        "facts": 2,
        "candidates": 0,
        "added": 0,
        "error_type": "RuntimeError",
    }


def test_the_keyword_fallback_never_expands():
    recording = RecordingGraph(MemoryGraph())
    retriever = _retriever(relationships=recording, provider=KeywordProvider())
    assert retriever.find_related(1, content=TARGET, corpus=CORPUS, top_k=2) == []
    assert retriever.related_diagnostics["reason"] == "keyword_provider"
    assert recording.calls == [], "the structural keyword refusal happens first"


def test_an_empty_graph_stays_inert_but_reports_its_read():
    graph = MemoryGraph()
    retriever = _retriever(relationships=graph)
    results = retriever.find_related(1, content=TARGET, corpus=CORPUS, top_k=2)
    assert _ids(results) == [2, 3]
    assert retriever.related_diagnostics["expansion"]["candidates"] == 0
    assert retriever.related_diagnostics["expansion"]["added"] == 0
