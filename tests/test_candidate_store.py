"""Interchangeable candidate stores: the protocol, the adapters and the empty registry.

Spec: ``odd/tasks/advanced-retrieval.md`` T16, ``docs/architecture-evolution/
IMPROVEMENT_PROPOSALS.md`` card P2-16. The card's shape is the shape of this
file: a candidate *source* stops being ``EngramSource`` and becomes a
``CandidateStore`` that any adapter can satisfy, with ``engram`` still the
default. Rules pinned here, and nothing else:

* ``Candidate`` / ``CandidateStore`` are the contract, and the three shipped
  adapters satisfy it structurally -- ``name``, ``is_available``, ``search``,
  ``add``/``upsert``/``delete`` and a surviving ``last_error``;
* ``engram`` delegates to ``EngramSource.candidates`` -- one read, not a second
  one -- so ids, scores and order are exactly today's output, and the write
  half of the protocol is refused instead of silently dropping a write;
* ``memory`` and ``caller`` score the same rows with the same term policy, so a
  caller can be swapped without the transport noticing; ``caller`` never mutates
  the list it was handed;
* empty, absent and degenerate input is an empty list, never a raise: no query
  terms, ``top_k <= 0``, an unreadable store;
* ordering is deterministic, and a tie keeps the store's own order: insertion
  order for ``memory``, the SQL's ``created_at`` tie-break for ``engram``;
* the scope contract this module also owns: ``normalize_scope`` identities
  (stripped; empty or blank becomes ``None``), ``scope_matches`` exact fields
  with wildcards, the ``min_trust`` floor, inclusive expiry, and
  ``CompiledScopeFilter`` deciding the same fields with the same answers;
* importing the module loads no optional vector dependency, no adapter is
  imported at module load, and ``dependencies`` stays empty.

No test touches ``~/.engram/engram.db`` and none opens a socket: the database is
a ``tmp_path`` sqlite file with the same schema ``test_find_related`` uses.
"""

import copy
import os
import sqlite3
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
MCP_DIR = os.path.join(REPO, "tools", "mcp")
sys.path.append(SRC)
sys.path.append(MCP_DIR)

import candidate_store  # noqa: E402  (path setup must run first)
from candidate_store import (  # noqa: E402
    CANDIDATE_SOURCE_ENV,
    CANDIDATE_SOURCES,
    DEFAULT_CANDIDATE_SOURCE,
    OPTIONAL_VECTOR_MODULES,
    CallerCandidateStore,
    Candidate,
    CandidateStore,
    DuplicateCandidateError,
    EngramCandidateStore,
    InMemoryCandidateStore,
    ReadOnlyCandidateStoreError,
    compile_scope_filter,
    normalize_scope,
    register_candidate_source,
    resolve_candidate_source,
    scope_matches,
)
from providers import Provider  # noqa: E402
from sources import EngramSource, TEMPORAL_METADATA_PREFIX  # noqa: E402


# --- fixtures -------------------------------------------------------------

ROWS = [
    (1, "isolation", "git worktree isolation notes", "2026-01-01", None),
    (2, "dataset isolation", "worktree dataset isolation", "2026-01-02", None),
    (3, "jargon", "worktree unrelated jargon", "2026-01-03", None),
    # A soft-deleted trap: the store's read must keep ignoring it.
    (4, "draft", "worktree isolation deleted draft", "2026-01-04", "2026-01-05"),
]


def _make_db(path):
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE observations (id INTEGER PRIMARY KEY, title TEXT, "
        "content TEXT, created_at TEXT, deleted_at TEXT)"
    )
    conn.executemany("INSERT INTO observations VALUES (?, ?, ?, ?, ?)", ROWS)
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def engram_db(tmp_path):
    return _make_db(str(tmp_path / "engram.db"))


@pytest.fixture
def engram_store(engram_db):
    return EngramCandidateStore(db_path=engram_db)


@pytest.fixture
def memory_store():
    """The same live rows the sqlite fixture holds, in insertion (id) order."""
    return InMemoryCandidateStore(
        Candidate(id=i, title=t, content=c)
        for i, t, c, _created, deleted in ROWS
        if deleted is None
    )


# --- the contract itself --------------------------------------------------


def test_candidate_is_a_frozen_value_object():
    """A candidate is data: one id, the text, its score, its metadata."""
    import dataclasses

    assert dataclasses.is_dataclass(Candidate)
    assert Candidate.__dataclass_params__.frozen is True
    c = Candidate(id="a", title="t", content="c")
    assert (c.id, c.title, c.content, c.score) == ("a", "t", "c", 0.0)
    assert dict(c.metadata) == {}
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.score = 1.0
    # Engram ids are ints and must survive the wrap unchanged.
    assert Candidate(id=7).id == 7


@pytest.mark.parametrize(
    "factory",
    [
        lambda engram_db: EngramCandidateStore(db_path=engram_db),
        lambda engram_db: InMemoryCandidateStore(),
        lambda engram_db: CallerCandidateStore([Candidate(id=1, content="worktree")]),
    ],
    ids=["engram", "memory", "caller"],
)
def test_every_adapter_satisfies_the_protocol(factory, engram_db):
    """Conformance is structural, so an out-of-tree adapter needs no base class."""
    store = factory(engram_db)
    assert isinstance(store, CandidateStore)
    for member in ("name", "last_error", "is_available", "search", "add", "upsert", "delete"):
        assert hasattr(store, member), member
    assert isinstance(store.name, str) and store.name
    assert store.last_error is None


def test_adapter_names_are_distinct_and_stable(tmp_path):
    assert EngramCandidateStore(db_path=str(tmp_path / "x.db")).name == "engram"
    assert InMemoryCandidateStore().name == "memory"
    assert CallerCandidateStore([]).name == "caller"


# --- search, ordering and degenerate input --------------------------------


@pytest.mark.parametrize("query", ["", "   ", "the a of", "de la el", "x"])
def test_no_usable_term_is_an_empty_result_not_a_raise(query, engram_store, memory_store):
    """A query with no term of three characters yields nothing, never an error."""
    for store in (engram_store, memory_store):
        assert store.search(query) == []
        assert store.last_error is None


@pytest.mark.parametrize("top_k", [0, -1])
def test_non_positive_top_k_returns_nothing(top_k, engram_store, memory_store):
    for store in (engram_store, memory_store):
        assert store.search("worktree isolation", top_k=top_k) == []
        assert store.last_error is None


def test_top_k_limits_the_result_and_the_default_is_ten(engram_store, memory_store):
    for store in (engram_store, memory_store):
        assert len(store.search("worktree isolation", top_k=1)) == 1
        assert len(store.search("worktree isolation")) <= 10


def test_engram_adapter_returns_exactly_what_engram_source_returns(engram_db, engram_store):
    """One read, not a second one: same ids, same scores, same order."""
    source = EngramSource(db_path=engram_db)
    expected = source.candidates("worktree isolation")
    got = engram_store.search("worktree isolation")
    assert [c.id for c in got] == [row["id"] for row in expected]
    assert [c.score for c in got] == [row["keyword_score"] for row in expected]
    assert [c.title for c in got] == [row["title"] for row in expected]
    assert [c.content for c in got] == [row["content"] for row in expected]
    # The recency view travels with the candidate under the prefix the pipeline
    # already reads, so swapping the store cannot silently drop MemoryFactors.
    assert all(TEMPORAL_METADATA_PREFIX in c.metadata for c in got)


def test_engram_adapter_excludes_soft_deleted_rows(engram_store):
    assert [c.id for c in engram_store.search("worktree isolation")] == [2, 1, 3]


def test_memory_scores_the_same_rows_as_engram(engram_store, memory_store):
    """Interchangeability: same candidates, same per-candidate score."""
    engram = {c.id: c.score for c in engram_store.search("worktree isolation")}
    memory = {c.id: c.score for c in memory_store.search("worktree isolation")}
    assert engram == memory == {1: 3.0, 2: 3.0, 3: 1.0}


@pytest.mark.parametrize("store_name", ["engram", "memory"])
def test_search_order_is_by_score_descending_and_repeatable(store_name, engram_db, memory_store):
    store = EngramCandidateStore(db_path=engram_db) if store_name == "engram" else memory_store
    runs = [[(c.id, c.score) for c in store.search("worktree isolation")] for _ in range(5)]
    assert all(run == runs[0] for run in runs), runs
    scores = [score for _id, score in runs[0]]
    assert scores == sorted(scores, reverse=True)


def test_memory_ties_keep_insertion_order():
    """A tie between equal scores is decided by insertion, never by dict order."""
    store = InMemoryCandidateStore(
        [Candidate(id=i, content="worktree notes") for i in ("a", "b", "c")]
    )
    assert [c.id for c in store.search("worktree")] == ["a", "b", "c"]


def test_caller_store_scores_without_mutating_the_caller_list():
    corpus = [
        {"id": 1, "title": "isolation", "content": "git worktree isolation notes"},
        {"id": 2, "title": "dataset", "content": "worktree dataset isolation"},
    ]
    before = copy.deepcopy(corpus)
    store = CallerCandidateStore(corpus)
    got = store.search("worktree isolation")
    assert [c.id for c in got] == [1, 2]
    assert [c.score for c in got] == [3.0, 2.0]
    assert corpus == before  # nothing added, reordered or rewritten


def test_caller_store_accepts_plain_dicts_and_candidates():
    corpus = [{"id": "d1", "content": "worktree"}, Candidate(id="d2", content="worktree")]
    assert [c.id for c in CallerCandidateStore(corpus).search("worktree")] == ["d1", "d2"]


# --- read-only adapters refuse writes loudly ------------------------------


@pytest.mark.parametrize("adapter", ["engram", "caller"])
def test_read_only_adapters_refuse_writes_without_touching_the_store(adapter, engram_db):
    if adapter == "engram":
        store = EngramCandidateStore(db_path=engram_db)
        before = sqlite3.connect(engram_db).execute(
            "SELECT COUNT(*) FROM observations"
        ).fetchone()[0]
    else:
        store = CallerCandidateStore([Candidate(id=1, content="worktree")])
        before = len(store.search("worktree"))
    new = Candidate(id=99, content="worktree")
    with pytest.raises(ReadOnlyCandidateStoreError):
        store.add([new])
    with pytest.raises(ReadOnlyCandidateStoreError):
        store.upsert([new])
    with pytest.raises(ReadOnlyCandidateStoreError):
        store.delete([1])
    assert store.last_error is not None
    if adapter == "engram":
        after = sqlite3.connect(engram_db).execute(
            "SELECT COUNT(*) FROM observations"
        ).fetchone()[0]
        assert after == before
    else:
        assert len(store.search("worktree")) == before


# --- the in-memory write half --------------------------------------------


def test_memory_add_counts_and_refuses_a_duplicate_atomically():
    store = InMemoryCandidateStore([Candidate(id=1, content="worktree")])
    assert store.add([Candidate(id=2, content="worktree")]) == 1
    with pytest.raises(DuplicateCandidateError):
        # The batch is validated before it is applied: id 3 must not land when
        # id 1 collides.
        store.add([Candidate(id=3, content="worktree"), Candidate(id=1, content="x")])
    assert sorted(c.id for c in store.search("worktree")) == [1, 2]
    assert store.add([]) == 0


def test_memory_upsert_replaces_in_place_and_appends_new_ids():
    store = InMemoryCandidateStore(
        [Candidate(id=1, content="worktree isolation"), Candidate(id=2, content="worktree")]
    )
    assert store.upsert([Candidate(id=1, content="worktree isolation notes")]) == 1
    got = store.search("worktree isolation")
    assert [(c.id, c.content) for c in got] == [
        (1, "worktree isolation notes"),
        (2, "worktree"),
    ]
    assert store.upsert([Candidate(id=3, content="worktree isolation")]) == 1
    # A replaced candidate keeps its position; a new one goes last.
    assert [c.id for c in store.search("worktree isolation")] == [1, 3, 2]


def test_memory_delete_counts_and_tolerates_absent_ids():
    store = InMemoryCandidateStore(
        [Candidate(id=i, content="worktree") for i in (1, 2, 3)]
    )
    assert store.delete([2, 99]) == 1
    assert [c.id for c in store.search("worktree")] == [1, 3]
    assert store.delete([]) == 0
    assert store.delete([1, 3]) == 2
    assert store.search("worktree") == []


def test_memory_is_always_available_and_never_reports_an_error():
    store = InMemoryCandidateStore()
    assert store.is_available() is True
    assert store.search("worktree") == []
    assert store.last_error is None


# --- the opt-in indexed bound at its top-k boundary -----------------------


def test_indexed_selection_at_the_top_k_boundary_matches_the_full_sort():
    """The ``len(scored) > top_k`` boundary of the opt-in indexed bound,
    pinned. With exactly ``top_k`` scored rows the bounded selection and the
    full sort must agree element for element: ``heapq.nsmallest(top_k, ...)``
    over exactly ``top_k`` rows takes the stdlib's ``n >= size`` shortcut and
    returns ``sorted(...)`` under the same total order ``(-score, position)``
    -- the stable sort itself -- so the branch choice (``>`` vs ``>=``) cannot
    move the output. The equivalence is documented and pinned here, not
    assumed. The indexed path must actually have run: a populated index cache
    proves the bound was taken rather than the fallback scan."""
    rows = [
        Candidate(id=1, content="worktree isolation notes"),
        Candidate(id=2, content="worktree isolation"),
        Candidate(id=3, content="isolation"),
    ]
    indexed = InMemoryCandidateStore(rows, keyword_index=True)
    scanned = InMemoryCandidateStore(rows)
    # top_k == the number of scored rows: the boundary itself, not a cut.
    got = indexed.search("worktree isolation", top_k=3)
    assert indexed._keyword_index_cache is not None, "the indexed bound must have run"
    expected = scanned.search("worktree isolation", top_k=3)
    assert [(c.id, c.score) for c in got] == [(c.id, c.score) for c in expected]
    # Score descending, position ascending: the 2.0/2.0 tie keeps insertion
    # order and the 1.0 row follows.
    assert [c.id for c in got] == [1, 2, 3]
    assert [c.score for c in got] == [2.0, 2.0, 1.0]
    # One over the boundary: the cut takes the top two, same order.
    assert [c.id for c in indexed.search("worktree isolation", top_k=2)] == [1, 2]
    # One under: only the rows that score, same order.
    assert [c.id for c in indexed.search("worktree isolation", top_k=1)] == [1]


def test_postings_walk_selection_is_byte_identical_to_per_term_search(monkeypatch):
    """S5 T3 (S3): the opt-in indexed bound collects its candidate ids by
    walking the index's postings directly, instead of running a full ranked
    ``search`` per term and discarding the ranking. On a seeded corpus with
    multi-term queries, score ties and top-k cuts, the walk must return
    byte-identical selection results to the per-term search it replaced: the
    same ids in the same order with the same scores, element for element,
    against the untouched default scan as the reference. The bound must also
    actually walk: with ``KeywordIndex.search`` poisoned, the indexed path
    still answers identically."""
    import random

    from keyword_index import KeywordIndex

    rng = random.Random(20261223)
    vocabulary = ["worktree", "isolation", "notes", "dataset", "jargon", "deploy"]
    rows = [
        Candidate(
            id=i,
            title=" ".join(rng.choice(vocabulary) for _ in range(rng.randint(0, 3))),
            content=" ".join(rng.choice(vocabulary) for _ in range(rng.randint(0, 6))),
        )
        for i in range(64)
    ]
    indexed = InMemoryCandidateStore(rows, keyword_index=True)
    scanned = InMemoryCandidateStore(rows)

    queries = [
        ("worktree", 10),
        ("isolation notes", 3),
        ("dataset jargon deploy", 2),
        ("worktree isolation", 64),
        ("missingterm", 5),
    ]

    def shape(candidates):
        return [(c.id, c.title, c.content, c.score) for c in candidates]

    # 1) The selection itself: byte-identical to the untouched default scan.
    for query, top_k in queries:
        assert shape(indexed.search(query, top_k=top_k)) == shape(
            scanned.search(query, top_k=top_k)
        ), f"indexed and scanned paths diverge on {query!r} top_k={top_k}"
    assert indexed._keyword_index_cache is not None, "the indexed bound must have run"

    # 2) The accessor: the terms' postings are exactly the per-term search's
    #    hit ids -- the set the walk replaces -- as an immutable copy.
    index = indexed._keyword_index_cache[1]
    assert isinstance(index, KeywordIndex)
    for term in ("worktree", "isolation", "notes", "missingterm"):
        walked = index.postings(term)
        searched = {hit.id for hit in index.search(term, top_k=None)}
        assert walked == searched, f"postings({term!r}) diverges from per-term search"
        with pytest.raises(AttributeError):
            walked.add(-1)  # a frozenset copy: mutating it cannot corrupt the index

    # 3) The bound walks the postings, it does not search: with ``search``
    #    poisoned the indexed path still answers identically.
    def poisoned_search(self, query, **kwargs):
        raise AssertionError("the indexed bound must not call search() per term")

    monkeypatch.setattr(KeywordIndex, "search", poisoned_search)
    for query, top_k in queries:
        assert shape(indexed.search(query, top_k=top_k)) == shape(
            scanned.search(query, top_k=top_k)
        ), f"postings walk diverges on {query!r} top_k={top_k}"


# --- the scope contract: identities, exact fields and expiry --------------

SCOPE_KEYS = {
    "kind",
    "project",
    "user",
    "agent",
    "visibility",
    "trust",
    "created_at",
    "expires_at",
}


def test_normalize_scope_strips_identities_and_blank_becomes_none():
    """An identity is a stripped string; empty or blank becomes ``None`` --
    never the empty string and never a made-up identity."""
    scope = normalize_scope(
        {"kind": "project", "project": "  ai_suite  ", "user": "   "}
    )
    assert set(scope) == SCOPE_KEYS
    assert scope["kind"] == "project"
    assert scope["project"] == "ai_suite"
    assert scope["user"] is None


def test_scope_exact_fields_match_and_absent_fields_are_wildcards():
    item = {"id": 1, "scope": {"kind": "project", "project": "ai_suite"}}
    assert scope_matches(item, {"kind": "project"}) is True
    # Wildcard: an absent filter field matches any item value.
    assert scope_matches(item, {}) is True
    assert scope_matches(item, {"kind": "personal"}) is False


def test_expired_items_are_excluded_unless_include_expired():
    now = 1_800_000_000.0
    expired = {"id": 1, "scope": {"expires_at": now - 1}}
    boundary = {"id": 2, "scope": {"expires_at": now}}  # expires_at <= now: expired
    future = {"id": 3, "scope": {"expires_at": now + 1}}
    assert scope_matches(expired, {}, now=now) is False
    assert scope_matches(boundary, {}, now=now) is False
    assert scope_matches(future, {}, now=now) is True
    assert scope_matches(expired, {"include_expired": True}, now=now) is True


def test_private_visibility_rule_through_the_public_interface():
    """The private rule via ``scope_matches``: an identity-bearing private item
    matches only the filter that declares the same ``agent``/``user``; a private
    item without identity matches only ``include_private``; any other visibility
    is visible to a matching filter -- the private rule never fires for them."""
    private_agent = {"id": 1, "scope": {"visibility": "private", "agent": "coder"}}
    assert scope_matches(private_agent, {"agent": "coder"}) is True
    assert scope_matches(private_agent, {"agent": "research"}) is False
    private_user = {"id": 2, "scope": {"visibility": "private", "user": "javitxy"}}
    assert scope_matches(private_user, {"user": "javitxy"}) is True
    assert scope_matches(private_user, {"user": "someone-else"}) is False
    private_plain = {"id": 3, "scope": {"visibility": "private"}}
    assert scope_matches(private_plain, {}) is False
    assert scope_matches(private_plain, {"include_private": True}) is True
    # A shared item never enters the private rule: an empty filter matches it.
    shared = {"id": 4, "scope": {"visibility": "shared"}}
    assert scope_matches(shared, {}) is True


def test_since_and_until_boundaries_are_inclusive():
    """``since``/``until`` are inclusive on ``created_at``: an item created
    exactly at a bound matches; one second outside does not."""
    created = 1_800_000_000.0
    item = {"id": 1, "scope": {"created_at": created}}
    assert scope_matches(item, {"since": created}) is True
    assert scope_matches(item, {"until": created}) is True
    assert scope_matches(item, {"since": created + 1}) is False
    assert scope_matches(item, {"until": created - 1}) is False


def test_min_trust_is_a_floor_and_an_item_at_the_floor_passes():
    """``min_trust`` is a floor, not a ceiling: trust *at* the value matches,
    trust below it does not, and an item without trust fails the cut."""
    floor = 0.8
    at_floor = {"id": 1, "scope": {"trust": floor}}
    below = {"id": 2, "scope": {"trust": 0.5}}
    trustless = {"id": 3, "scope": {"kind": "project"}}
    assert scope_matches(at_floor, {"min_trust": floor}) is True
    assert scope_matches(below, {"min_trust": floor}) is False
    assert scope_matches(trustless, {"min_trust": floor}) is False


def test_compiled_filter_refuses_scopeless_rows_when_any_constraint_is_stated():
    """The scope-less fast path answers with the precomputed refusal: a row
    carrying no scope shape at all is refused by a filter stating an exact
    field or ``min_trust`` -- exactly where ``scope_matches`` refuses it (an
    all-``None`` scope never equals a stated value and never reaches a trust
    floor) -- and matched by a filter that states nothing."""
    row = {"id": 1, "content": "worktree isolation notes"}
    for scope_filter in (
        {"min_trust": 0.5},
        {"kind": "project"},
        {"project": "ai_suite"},
    ):
        assert scope_matches(row, scope_filter) is False
        assert compile_scope_filter(scope_filter).matches(row) is False
    assert scope_matches(row, {}) is True
    assert compile_scope_filter({}).matches(row) is True


def test_compiled_filter_exact_fields_match_and_absent_fields_are_wildcards():
    """The compiled exact-field checks mirror ``scope_matches`` field for
    field: a stated field the item carries matches, a stated field the item
    does not carry is refused, and an absent field is a wildcard -- including
    over an item that carries a value."""
    item = {"id": 1, "scope": {"kind": "project", "project": "ai_suite"}}
    assert scope_matches(item, {"kind": "project"}) is True
    assert compile_scope_filter({"kind": "project"}).matches(item) is True
    assert scope_matches(item, {"kind": "personal"}) is False
    assert compile_scope_filter({"kind": "personal"}).matches(item) is False
    # Wildcard: an absent kind matches an item that carries one.
    assert scope_matches(item, {}) is True
    assert compile_scope_filter({}).matches(item) is True


def test_compiled_filter_refuses_a_project_mismatch():
    """A stated ``project`` the item does not carry is refused on the compiled
    path exactly where ``scope_matches`` refuses it -- a mismatch must never
    come back as a match."""
    mismatch = {"id": 1, "scope": {"project": "beta"}}
    match = {"id": 2, "scope": {"project": "alpha"}}
    assert scope_matches(mismatch, {"project": "alpha"}) is False
    assert compile_scope_filter({"project": "alpha"}).matches(mismatch) is False
    assert scope_matches(match, {"project": "alpha"}) is True
    assert compile_scope_filter({"project": "alpha"}).matches(match) is True


def test_compiled_filter_date_window_is_inclusive_like_scope_matches():
    """``since``/``until`` are inclusive on the compiled path too: an item
    created exactly at a bound matches, one second outside does not -- the
    same decisions ``scope_matches`` makes on the same rows."""
    created = 1_800_000_000.0
    at_bound = {"id": 1, "scope": {"created_at": created}}
    before = {"id": 2, "scope": {"created_at": created - 1}}
    after = {"id": 3, "scope": {"created_at": created + 1}}
    cases = (
        ({"since": created}, at_bound, True),
        ({"since": created}, before, False),
        ({"since": created}, after, True),
        ({"until": created}, at_bound, True),
        ({"until": created}, after, False),
        ({"until": created}, before, True),
    )
    for scope_filter, item, expected in cases:
        assert scope_matches(item, scope_filter) is expected
        assert compile_scope_filter(scope_filter).matches(item) is expected


def test_compiled_filter_private_rule_matches_the_declared_identity():
    """The compiled private rule mirrors ``scope_matches``: a private item
    with an agent matches only the filter declaring that same agent -- never a
    different one, and never a filter that declares none."""
    private_agent = {"id": 1, "scope": {"visibility": "private", "agent": "coder"}}
    assert scope_matches(private_agent, {"agent": "coder"}) is True
    assert compile_scope_filter({"agent": "coder"}).matches(private_agent) is True
    assert scope_matches(private_agent, {"agent": "research"}) is False
    assert compile_scope_filter({"agent": "research"}).matches(private_agent) is False
    assert scope_matches(private_agent, {}) is False
    assert compile_scope_filter({}).matches(private_agent) is False


def test_compiled_filter_min_trust_is_a_floor_and_an_item_at_the_floor_passes():
    """The compiled ``min_trust`` mirrors ``scope_matches``: trust *at* the
    floor matches, trust below it does not, and an item without trust fails
    the cut. The boundary is the point of the compiled form: a floor that cut
    *at* the value (``<=``) would refuse the at-floor item the public contract
    keeps."""
    floor = 0.8
    at_floor = {"id": 1, "scope": {"trust": floor}}
    below = {"id": 2, "scope": {"trust": 0.5}}
    trustless = {"id": 3, "scope": {"kind": "project"}}
    compiled = compile_scope_filter({"min_trust": floor})
    assert scope_matches(at_floor, {"min_trust": floor}) is True
    assert compiled.matches(at_floor) is True
    assert scope_matches(below, {"min_trust": floor}) is False
    assert compiled.matches(below) is False
    assert scope_matches(trustless, {"min_trust": floor}) is False
    assert compiled.matches(trustless) is False
    # No floor stated: the field is a wildcard, even over a trust-less row.
    assert compile_scope_filter({}).matches(trustless) is True


def test_compiled_filter_visibility_is_an_exact_field_with_a_wildcard():
    """The compiled visibility check mirrors ``scope_matches``: a stated
    visibility keeps the matching item and drops the non-matching one, and a
    filter that states none keeps every visibility -- including over items
    that carry one."""
    shared = {"id": 1, "scope": {"visibility": "shared"}}
    public = {"id": 2, "scope": {"visibility": "public"}}
    assert scope_matches(shared, {"visibility": "shared"}) is True
    assert compile_scope_filter({"visibility": "shared"}).matches(shared) is True
    assert scope_matches(shared, {"visibility": "public"}) is False
    assert compile_scope_filter({"visibility": "public"}).matches(shared) is False
    # None visibility is a wildcard: every item passes, whatever it carries.
    assert compile_scope_filter({}).matches(shared) is True
    assert compile_scope_filter({}).matches(public) is True


# --- availability and last_error -----------------------------------------


def test_engram_availability_is_offline_and_never_raises(tmp_path, monkeypatch):
    """No probe, no socket: availability is a facts-of-the-filesystem question."""
    def boom(*a, **k):
        raise AssertionError("the candidate store must not open a socket")

    monkeypatch.setattr("socket.socket", boom)
    monkeypatch.setattr("socket.create_connection", boom)
    monkeypatch.setattr("socket.getaddrinfo", boom)

    missing = EngramCandidateStore(db_path=str(tmp_path / "absent.db"))
    assert missing.is_available() is False
    assert missing.search("worktree") == []
    assert missing.last_error is not None and missing.last_error.startswith("engram_unavailable")

    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    no_schema = EngramCandidateStore(db_path=str(empty))
    assert no_schema.is_available() is False
    assert no_schema.search("worktree") == []
    assert no_schema.last_error.startswith("engram_read_failed")


class _StubAvailabilitySource:
    """A minimal source for the wrapper's availability contract: whatever the
    stub is told to answer -- or to raise -- the store must pass it through or
    absorb it. Only ``is_available`` is exercised here."""

    def __init__(self, answer):
        self._answer = answer
        self.db_path = None

    def is_available(self):
        if isinstance(self._answer, BaseException):
            raise self._answer
        return self._answer


@pytest.mark.parametrize("answer", [True, False])
def test_engram_store_passes_source_availability_through(answer):
    """The wrapper is a passthrough: the source's own offline answer, unchanged
    in both directions -- available stays ``True``, unavailable stays ``False``."""
    store = EngramCandidateStore(source=_StubAvailabilitySource(answer))
    assert store.is_available() is answer


def test_engram_store_availability_absorbs_a_raising_source():
    """A source that explodes on the availability check must not explode the
    store: the wrapper answers ``False`` -- the same answer an unreadable store
    gives -- instead of propagating the raise. A store asking "can I read?"
    must never be the thing that raises."""
    store = EngramCandidateStore(source=_StubAvailabilitySource(RuntimeError("boom")))
    assert store.is_available() is False


def test_engram_last_error_survives_a_failed_read_and_clears_on_success(engram_db, tmp_path):
    broken = EngramCandidateStore(db_path=str(tmp_path / "absent.db"))
    broken.search("worktree")
    assert broken.last_error is not None
    # A broken store stays broken and keeps saying why: last_error is diagnosis,
    # not a transient log line.
    broken.search("worktree")
    assert broken.last_error is not None

    healthy = EngramCandidateStore(db_path=engram_db)
    assert healthy.search("worktree isolation")
    assert healthy.last_error is None


def test_non_positive_top_k_requests_no_read_and_records_no_error(tmp_path):
    """``top_k=0`` asks for nothing: the source is never read, so an
    unreadable store stays silent -- a refused read is not a failed read."""
    store = EngramCandidateStore(db_path=str(tmp_path / "absent.db"))
    assert store.search("worktree isolation", top_k=0) == []
    assert store.last_error is None


def test_engram_adapter_does_not_write_to_the_database(engram_db):
    """The wrap is read-only: the file's bytes must not move under a read."""
    with open(engram_db, "rb") as fh:
        before = fh.read()
    store = EngramCandidateStore(db_path=engram_db)
    store.search("worktree isolation")
    store.is_available()
    with open(engram_db, "rb") as fh:
        after = fh.read()
    assert after == before


# --- the registry and the environment knob --------------------------------


def test_registry_ships_three_adapters_and_defaults_to_engram():
    assert set(CANDIDATE_SOURCES) == {"engram", "memory", "caller"}
    assert DEFAULT_CANDIDATE_SOURCE == "engram"
    assert CANDIDATE_SOURCE_ENV == "NAN_CANDIDATE_SOURCE"


@pytest.mark.parametrize("value", [None, "", "   ", "engram"])
def test_resolve_defaults_to_engram(value):
    store = resolve_candidate_source(value)
    assert isinstance(store, EngramCandidateStore)
    assert store.name == "engram"


def test_resolve_reads_the_environment_variable():
    assert isinstance(
        resolve_candidate_source(environ={CANDIDATE_SOURCE_ENV: "memory"}),
        InMemoryCandidateStore,
    )
    assert isinstance(
        resolve_candidate_source(environ={CANDIDATE_SOURCE_ENV: "  memory  "}),
        InMemoryCandidateStore,
    )


def test_resolve_is_loud_on_an_unknown_source():
    with pytest.raises(ValueError) as exc:
        resolve_candidate_source("faiss", environ={})
    message = str(exc.value)
    assert "faiss" in message
    assert "engram" in message and "memory" in message and "caller" in message


def test_register_candidate_source_adds_without_taking_over_a_shipped_name():
    def factory(**kwargs):
        return InMemoryCandidateStore(**kwargs)

    register_candidate_source("test-extra", factory)
    try:
        assert "test-extra" in CANDIDATE_SOURCES
        assert isinstance(resolve_candidate_source("test-extra"), InMemoryCandidateStore)
        assert DEFAULT_CANDIDATE_SOURCE == "engram"
        with pytest.raises(ValueError):
            register_candidate_source("engram", factory)
        register_candidate_source("engram", factory, replace=True)
        assert CANDIDATE_SOURCES["engram"] is factory
    finally:
        register_candidate_source("engram", EngramCandidateStore, replace=True)
        CANDIDATE_SOURCES.pop("test-extra", None)


# --- nothing optional is imported, nothing is required --------------------


def test_importing_the_module_loads_no_optional_vector_dependency():
    """A FAISS/HNSW/pgvector/Qdrant adapter must stay optional and unimported."""
    assert OPTIONAL_VECTOR_MODULES, "the module must name what it refuses to load"
    script = (
        "import sys, json, candidate_store as m;"
        "print(json.dumps(sorted(n for n in m.OPTIONAL_VECTOR_MODULES if n in sys.modules)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": SRC},
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]", out.stdout + out.stderr
    for name in OPTIONAL_VECTOR_MODULES:
        assert name not in sys.modules


def test_an_optional_adapter_is_only_a_registered_factory():
    """The seam for a vector index is the registry, and only the registry."""
    assert set(CANDIDATE_SOURCES) == {"engram", "memory", "caller"}


def test_pyproject_registers_the_module_and_keeps_no_dependency():
    import tomllib

    with open(os.path.join(REPO, "pyproject.toml"), "rb") as fh:
        data = tomllib.load(fh)
    assert "candidate_store" in data["tool"]["setuptools"]["py-modules"]
    assert data["project"]["dependencies"] == []


# --- preserve: the wrapped read keeps its published behaviour -------------


def test_engram_source_public_behaviour_is_unchanged(engram_db):
    """The wrap must not have moved the source's own contract."""
    source = EngramSource(db_path=engram_db)
    rows = source.candidates("worktree isolation")
    assert [row["id"] for row in rows] == [2, 1, 3]
    assert [row["keyword_score"] for row in rows] == [3.0, 3.0, 1.0]
    for row in rows:
        assert set(row) == {"id", "title", "content", "keyword_score", TEMPORAL_METADATA_PREFIX}
        assert "created_at" not in row and "updated_at" not in row
    assert source.get(1) == {
        "id": 1,
        "title": "isolation",
        "content": "git worktree isolation notes",
    }
    assert source.get(4) is None  # soft-deleted
    assert source.last_error is None


# --- the transport: NAN_CANDIDATE_SOURCE at the MCP boundary --------------

# The result keys the MCP contract publishes. ``degraded_reason`` is the one
# optional addition, and it is absent on a clean run.
RESULT_KEYS = {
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


class _FakeSemanticProvider(Provider):
    """Deterministic 2-dim embedder: no network, no disk, always available."""

    def embed(self, texts):
        return [[1.0 if "isolation" in t else 0.0, 1.0 if "worktree" in t else 0.0] for t in texts]

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "fake-semantic"


@pytest.fixture
def mcp_env(monkeypatch, engram_db, tmp_path):
    """The tool module with a tmp Engram DB, keyword ranking and no network.

    Every setting that can reach outside the test is cleared first, including
    the three credential variables, so an ambient key can neither be read nor
    used: the suite must stay offline and must never touch a real store.
    """
    for name in (
        "NAN_PROVIDER",
        "NAN_CACHE_PATH",
        "NAN_RERANK_CACHE_PATH",
        "NAN_POOL_WIDTH",
        "NAN_FUSION",
        "NAN_STRATEGY",
        "NAN_ROUTER",
        "NAN_TELEMETRY_PATH",
        "NAN_ENGRAM_DB",
        "NAN_CANDIDATE_SOURCE",
        "NAN_USE_ENGRAM_CANDIDATES",
        "NAN_API_KEY",
        "NAN_EMBED_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAN_PROVIDER", "keyword")
    monkeypatch.setenv("NAN_CACHE_PATH", "off")
    monkeypatch.setenv("NAN_TELEMETRY_PATH", str(tmp_path / "events.jsonl"))
    monkeypatch.setenv("NAN_ENGRAM_DB", str(engram_db))
    monkeypatch.setenv("NAN_USE_ENGRAM_CANDIDATES", "true")
    import rhizoma_mcp as mcp

    return mcp


def _events(tmp_path):
    import json

    path = tmp_path / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_mcp_default_source_is_engram_and_returns_the_same_rows(mcp_env, engram_db):
    """Unset variable: the pool is what ``EngramSource.candidates`` returns."""
    results, error = mcp_env.run_smart_search("worktree isolation", top_k=5)
    assert error is None
    expected = EngramSource(db_path=engram_db).candidates("worktree isolation", top_k=5)
    assert [r["id"] for r in results] == [row["id"] for row in expected] == [2, 1, 3]
    assert [r["keyword_score"] for r in results] == [row["keyword_score"] for row in expected]
    assert [r["title"] for r in results] == [row["title"] for row in expected]
    assert [r["content"] for r in results] == [row["content"] for row in expected]


def test_mcp_result_keys_are_unchanged(mcp_env):
    """The seam adds no key and drops none: the published contract is the same."""
    results, error = mcp_env.run_smart_search("worktree isolation", top_k=5)
    assert error is None and results
    for result in results:
        assert set(result) == RESULT_KEYS
        assert "degraded_reason" not in result
        assert TEMPORAL_METADATA_PREFIX not in str(list(result))


def test_mcp_default_path_records_engram_db_as_the_source(mcp_env, tmp_path):
    results, error = mcp_env.run_smart_search("worktree isolation", top_k=5)
    assert error is None and results
    event = _events(tmp_path)[-1]
    assert event["tool"] == "smart_search"
    assert event["source"] == "engram_db"
    assert event["n_candidates"] == 3


@pytest.mark.parametrize("value", [None, "", "   ", "engram", " ENGRAM "])
def test_mcp_blank_or_engram_leaves_the_default_path_alone(value, mcp_env, monkeypatch, tmp_path):
    baseline, error = mcp_env.run_smart_search("worktree isolation", top_k=5)
    assert error is None and baseline
    if value is None:
        monkeypatch.delenv("NAN_CANDIDATE_SOURCE", raising=False)
    else:
        monkeypatch.setenv("NAN_CANDIDATE_SOURCE", value)
    again, error = mcp_env.run_smart_search("worktree isolation", top_k=5)
    assert error is None
    assert again == baseline
    assert _events(tmp_path)[-1]["source"] == "engram_db"


def test_mcp_memory_source_is_selectable(mcp_env, monkeypatch, tmp_path):
    """``memory`` is a real swap: the fixture DB has rows and the pool is empty."""
    monkeypatch.setenv("NAN_CANDIDATE_SOURCE", "memory")
    results, error = mcp_env.run_smart_search("worktree isolation", top_k=5)
    assert error is None
    assert results == []  # nothing was read from Engram, which holds three rows
    event = _events(tmp_path)[-1]
    assert event["source"] == "memory_store"
    assert event["n_candidates"] == 0


def test_mcp_caller_source_is_selectable(mcp_env, monkeypatch, tmp_path):
    """A registered pool feeds the tool without the transport being touched."""
    pool = [
        Candidate(id="c1", title="notes", content="worktree isolation notes"),
        Candidate(id="c2", title="other", content="unrelated jargon"),
    ]
    register_candidate_source("t16caller", lambda: CallerCandidateStore(pool))
    try:
        monkeypatch.setenv("NAN_CANDIDATE_SOURCE", "t16caller")
        results, error = mcp_env.run_smart_search("worktree isolation", top_k=5)
    finally:
        CANDIDATE_SOURCES.pop("t16caller", None)
    assert error is None
    assert [r["id"] for r in results] == ["c1"]
    # One point per (term, column): both terms hit the content, the title has none.
    assert results[0]["keyword_score"] == 2.0
    # The event names the adapter it used, not the registry alias it was
    # registered under: a row says which store read the pool.
    assert _events(tmp_path)[-1]["source"] == "caller_store"
    # The caller's list is untouched by the read.
    assert [c.id for c in pool] == ["c1", "c2"]


def test_mcp_unknown_candidate_source_fails_loudly_in_smart_search(mcp_env, monkeypatch):
    monkeypatch.setenv("NAN_CANDIDATE_SOURCE", "qdrant")
    with pytest.raises(ValueError) as exc:
        mcp_env.run_smart_search("worktree isolation", top_k=5)
    message = str(exc.value)
    assert "qdrant" in message
    assert "engram" in message and "memory" in message and "caller" in message


def test_mcp_unknown_candidate_source_fails_loudly_in_find_related(mcp_env, monkeypatch):
    """A typo must not be reported as a degraded read: it raises."""
    from providers import KeywordProvider
    from rhizoma_core import SmartRetrieval
    from stores import EmbeddingStore, RerankStore

    retriever = SmartRetrieval(
        provider=_FakeSemanticProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )
    assert not isinstance(retriever.provider, KeywordProvider)
    monkeypatch.setattr(mcp_env, "get_smart_retrieval", lambda: retriever)
    monkeypatch.setenv("NAN_CANDIDATE_SOURCE", "qdrant")
    with pytest.raises(ValueError) as exc:
        mcp_env.run_find_related(obs_id=1)
    assert "qdrant" in str(exc.value)


def test_mcp_find_related_pool_comes_from_the_selected_store(mcp_env, monkeypatch, tmp_path):
    """Default path: the observation and its pool are the same read as before."""
    from rhizoma_core import SmartRetrieval
    from stores import EmbeddingStore, RerankStore

    retriever = SmartRetrieval(
        provider=_FakeSemanticProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )
    monkeypatch.setattr(mcp_env, "get_smart_retrieval", lambda: retriever)
    results, error = mcp_env.run_find_related(obs_id=1)
    assert error is None
    assert [r["id"] for r in results][:2] == [2, 3]
    assert 1 not in [r["id"] for r in results]
    event = _events(tmp_path)[-1]
    assert event["tool"] == "find_related"
    assert event["source"] == "engram_db"
    assert event["n_candidates"] == 3


def test_mcp_never_writes_through_the_store(mcp_env, engram_db, tmp_path):
    """The transport reads: a run leaves the database's bytes untouched, and the
    read-only adapters it can build still refuse every write."""
    import candidate_store

    with open(engram_db, "rb") as fh:
        before = fh.read()
    results, error = mcp_env.run_smart_search("worktree isolation", top_k=5)
    assert error is None and results
    with open(engram_db, "rb") as fh:
        assert fh.read() == before

    stores = [
        mcp_env.get_candidate_store("engram"),
        mcp_env.get_candidate_store("caller"),
    ]
    assert [store.name for store in stores] == ["engram", "caller"]
    for store in stores:
        with pytest.raises(candidate_store.ReadOnlyCandidateStoreError):
            store.add([Candidate(id=99, content="worktree")])
        with pytest.raises(candidate_store.ReadOnlyCandidateStoreError):
            store.upsert([Candidate(id=99, content="worktree")])
        with pytest.raises(candidate_store.ReadOnlyCandidateStoreError):
            store.delete([1])
        assert store.last_error.startswith("read_only:")


def test_mcp_resolution_helper_names_the_store():
    import rhizoma_mcp as mcp

    assert mcp.resolve_candidate_source_name({}) == "engram"
    assert mcp.resolve_candidate_source_name({"NAN_CANDIDATE_SOURCE": ""}) == "engram"
    assert mcp.resolve_candidate_source_name({"NAN_CANDIDATE_SOURCE": " Memory "}) == "memory"
    with pytest.raises(ValueError):
        mcp.resolve_candidate_source_name({"NAN_CANDIDATE_SOURCE": "faiss"})
    assert mcp.get_candidate_store("memory").name == "memory"

