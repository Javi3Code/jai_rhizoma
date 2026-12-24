"""Opt-in per-agent scope-enforcement guard at the storage boundary (T48, S4).

Spec: ``odd/tasks/memory-os.md`` S4 -- scope filtering is caller-owned today;
this adds an opt-in enforcement wrapper around a candidate store so a host can
enforce caller-owned scope isolation at the storage boundary instead of
relying on every caller to pre-filter. Rules pinned here, and nothing else:

* ``enforce_scope(rows, caller_scope, *, allow_unscoped=False)`` is pure:
  it returns ``(allowed, denied)``, preserves order, never mutates the inputs,
  and denies a row whose scope is malformed instead of leaking it;
* a row without scope metadata is denied by default and visible only when
  ``allow_unscoped=True`` is explicit (the least-leaky default, pinned);
* an empty caller_scope, or one carrying no identity field (``agent``,
  ``project`` or ``user``), raises ``ValueError`` with the exact documented
  message -- an anonymous caller must not look like a working configuration;
* ``GuardedCandidateSource`` satisfies the structural ``CandidateStore``
  protocol over an underlying source: reads filter through the guard's scope
  and count ``GuardStats(returned, denied)``, the underlying store is only ever
  read once per search and never mutated by the guard;
* out-of-scope ``add``/``upsert`` items raise ``ScopeViolationError`` before
  anything reaches the underlying store (all-or-nothing); in-scope items pass
  through to a writable backing store; a read-only backing store keeps raising
  its own ``ReadOnlyCandidateStoreError`` unchanged; ``delete`` is refused
  outright because ids carry no scope the guard could verify;
* the guard mirrors the underlying source's ``last_error`` after every read;
* the module is stdlib-only, reads no environment variable, and no module in
  ``src/`` imports it: enforcement is opt-in and the default retrieval paths
  are inert without it;
* a measured, deterministic seeded multi-agent scenario: the raw store returns
  12/12 rows to a caller that does not pre-filter (the leak S4 names), the
  guarded store returns exactly 3/12 with 9 denied and zero leaks.

No test touches ``~/.engram``, opens a socket or writes outside ``tmp_path``.
"""

import ast
import copy
import os
import random
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
sys.path.append(SRC)

import candidate_store  # noqa: E402  (path setup must run first)
from candidate_store import (  # noqa: E402
    CallerCandidateStore,
    Candidate,
    CandidateStore,
    InMemoryCandidateStore,
    ReadOnlyCandidateStoreError,
)
from memory_scope_guard import (  # noqa: E402
    CALLER_SCOPE_ERROR_MESSAGE,
    DELETE_REFUSAL_MESSAGE,
    GuardStats,
    GuardedCandidateSource,
    ScopeViolationError,
    enforce_scope,
)

# --- fixtures: the row shapes the shipped scope tests already use -----------


def nested_row(rid, **scope_fields):
    """One candidate row, its scope nested under ``scope``."""
    r = {"id": rid, "title": "t%d" % rid, "content": "isolation notes",
         "keyword_score": 0.5}
    if scope_fields:
        r["scope"] = scope_fields
    return r


def flat_row(rid, **scope_fields):
    """The same row with the scope fields sitting directly on it."""
    r = {"id": rid, "title": "t%d" % rid, "content": "isolation notes"}
    r.update(scope_fields)
    return r


CALLER = {"agent": "agent-a1"}


def row_id(item):
    """The id of a row, whether it is a mapping or a ``Candidate``."""
    if isinstance(item, Candidate):
        return item.id
    return item["id"]


# --------------------------------------------------------------------------
# 1. enforce_scope: the pure helper.
# --------------------------------------------------------------------------


def test_enforce_scope_filters_flat_and_nested_scopes():
    rows = [
        nested_row(1, agent="agent-a1", project="p1", visibility="shared"),
        flat_row(2, agent="agent-a2", project="p1", visibility="shared"),
        Candidate(id=3, title="t3", content="isolation notes",
                  metadata={"scope": {"agent": "agent-a1", "project": "p2"}}),
        nested_row(4, agent="agent-a3", project="p1"),
    ]
    allowed, denied = enforce_scope(rows, CALLER)
    assert [row_id(item) for item in allowed] == [1, 3]
    assert [row_id(item) for item in denied] == [2, 4]


def test_enforce_scope_denies_unscoped_rows_by_default():
    rows = [nested_row(1, agent="agent-a1"), nested_row(2)]
    allowed, denied = enforce_scope(rows, CALLER)
    assert [row_id(item) for item in allowed] == [1]
    assert [row_id(item) for item in denied] == [2]


def test_enforce_scope_allow_unscoped_is_explicit_only():
    rows = [nested_row(1, agent="agent-a1"), nested_row(2), flat_row(3, project="p9")]
    allowed, denied = enforce_scope(rows, CALLER, allow_unscoped=True)
    # The unscoped row (2) is now visible; the out-of-scope row (3) still is not.
    assert [row_id(item) for item in allowed] == [1, 2]
    assert [row_id(item) for item in denied] == [3]


def test_enforce_scope_malformed_scope_never_leaks():
    rows = [
        nested_row(1, agent="agent-a1"),
        nested_row(2, kind="not-a-kind"),          # unknown kind
        nested_row(3, visibility="not-a-visibility"),  # unknown visibility
        {"id": 4, "title": "t4", "content": "x", "scope": "garbage"},  # not a mapping
    ]
    allowed, denied = enforce_scope(rows, CALLER)
    assert [row_id(item) for item in allowed] == [1]
    assert [row_id(item) for item in denied] == [2, 3, 4]


def test_enforce_scope_preserves_order_and_never_mutates_inputs():
    rows = [
        nested_row(1, agent="agent-a2"),
        nested_row(2, agent="agent-a1", visibility="private"),
        flat_row(3, agent="agent-a1"),
        nested_row(4),
    ]
    before = copy.deepcopy(rows)
    allowed, denied = enforce_scope(rows, CALLER)
    assert rows == before  # no input mutation, at all
    assert [row_id(item) for item in allowed] == [2, 3]  # store order preserved
    assert [row_id(item) for item in denied] == [1, 4]


def _caller_scope_error(value):
    with pytest.raises(ValueError) as excinfo:
        enforce_scope([nested_row(1, agent="agent-a1")], value)
    assert str(excinfo.value) == f"{CALLER_SCOPE_ERROR_MESSAGE}; got {value!r}"


def test_enforce_scope_requires_a_caller_identity():
    _caller_scope_error({})            # empty: anonymous would match everything
    _caller_scope_error(None)          # absent
    _caller_scope_error("agent-a1")    # not a mapping
    _caller_scope_error({"kind": "project"})  # a scope, but no identity field


# --------------------------------------------------------------------------
# 2. GuardedCandidateSource: reads.
# --------------------------------------------------------------------------


def make_store():
    return InMemoryCandidateStore([
        nested_row(1, agent="agent-a1", project="p1", visibility="shared"),
        nested_row(2, agent="agent-a2", project="p1", visibility="shared"),
        nested_row(3, agent="agent-a1", project="p1", visibility="private"),
        nested_row(4),
    ])


def test_guard_filters_reads_and_counts_exactly():
    store = make_store()
    guard = GuardedCandidateSource(store, CALLER)
    rows = guard.search("isolation")
    assert [row.id for row in rows] == [1, 3]
    assert guard.stats == GuardStats(returned=2, denied=2)
    assert guard.denied_count == 2
    # Cumulative across calls, still deterministic.
    guard.search("isolation")
    assert guard.stats == GuardStats(returned=4, denied=4)


def test_guard_never_mutates_or_extra_reads_the_underlying_store():
    store = make_store()
    guard = GuardedCandidateSource(store, CALLER)
    guard.search("isolation")
    guard.search("isolation")
    # The underlying store still holds exactly its own rows, in its own order.
    assert [row.id for row in store.candidates] == [1, 2, 3, 4]
    assert store.last_error is None


def test_guard_mirrors_the_underlying_last_error():
    class FailingStore:
        name = "failing"
        last_error = "engram_read_failed: boom"

        def is_available(self):
            return False

        def search(self, query, top_k=10):
            return []

        def add(self, candidates):
            raise ReadOnlyCandidateStoreError("read-only")

        def upsert(self, candidates):
            raise ReadOnlyCandidateStoreError("read-only")

        def delete(self, ids):
            raise ReadOnlyCandidateStoreError("read-only")

    guard = GuardedCandidateSource(FailingStore(), CALLER)
    assert guard.search("anything") == []
    assert guard.last_error == "engram_read_failed: boom"


def test_guard_denies_malformed_row_scopes_instead_of_leaking():
    store = InMemoryCandidateStore([
        nested_row(1, agent="agent-a1"),
        nested_row(2, kind="not-a-kind"),
    ])
    guard = GuardedCandidateSource(store, CALLER)
    rows = guard.search("isolation")
    assert [row.id for row in rows] == [1]
    assert guard.denied_count == 1


def test_guard_protocol_conformance():
    guard = GuardedCandidateSource(make_store(), CALLER)
    assert isinstance(guard, CandidateStore)
    assert guard.name == "memory"
    assert guard.is_available() is True
    assert guard.last_error is None


# --------------------------------------------------------------------------
# 3. GuardedCandidateSource: writes.
# --------------------------------------------------------------------------


def test_guard_refuses_out_of_scope_writes_before_touching_the_store():
    store = make_store()
    guard = GuardedCandidateSource(store, CALLER)
    before = [row.id for row in store.candidates]

    with pytest.raises(ScopeViolationError) as excinfo:
        guard.add([nested_row(9, agent="agent-a2", project="p1")])
    assert str(excinfo.value) == (
        "scope violation: item 9 is not allowed for caller scope; add refused"
    )
    assert guard.last_error == "scope_violation: add refused"
    with pytest.raises(ScopeViolationError):
        guard.upsert([nested_row(10, agent="agent-a3")])
    # All-or-nothing: the backing store saw nothing.
    assert [row.id for row in store.candidates] == before
    assert guard.last_error == "scope_violation: upsert refused"


def test_guard_refuses_unscoped_writes_unless_explicitly_allowed():
    store = make_store()
    guard = GuardedCandidateSource(store, CALLER)
    with pytest.raises(ScopeViolationError):
        guard.add([nested_row(9)])
    assert store.last_error is None

    permissive = GuardedCandidateSource(make_store(), CALLER, allow_unscoped=True)
    assert permissive.add([nested_row(9)]) == 1
    assert [row.id for row in permissive.source.candidates] == [1, 2, 3, 4, 9]


def test_guard_lets_in_scope_writes_pass_through_to_a_writable_store():
    guard = GuardedCandidateSource(make_store(), CALLER)
    assert guard.add([nested_row(5, agent="agent-a1", project="p1")]) == 1
    assert guard.upsert([nested_row(5, agent="agent-a1", project="p1", trust=0.9)]) == 1
    assert [row.id for row in guard.source.candidates] == [1, 2, 3, 4, 5]


def test_guard_preserves_a_read_only_backing_stores_own_refusal():
    read_only = CallerCandidateStore([nested_row(1, agent="agent-a1")])
    guard = GuardedCandidateSource(read_only, CALLER)
    with pytest.raises(ReadOnlyCandidateStoreError) as excinfo:
        guard.add([nested_row(5, agent="agent-a1")])
    # The backing store's own refusal, unchanged -- not rewritten by the guard.
    assert str(excinfo.value) == "caller candidate stores are read-only; add was refused"
    # But an out-of-scope write on a read-only store is still a scope violation:
    # the guard refuses it before the backing store is reached.
    with pytest.raises(ScopeViolationError):
        guard.add([nested_row(6, agent="agent-a2")])


def test_guard_refuses_delete_because_ids_carry_no_scope():
    store = make_store()
    guard = GuardedCandidateSource(store, CALLER)
    with pytest.raises(ScopeViolationError) as excinfo:
        guard.delete([1])
    assert str(excinfo.value) == DELETE_REFUSAL_MESSAGE
    assert [row.id for row in store.candidates] == [1, 2, 3, 4]


def test_guard_requires_a_caller_identity_at_construction():
    with pytest.raises(ValueError) as excinfo:
        GuardedCandidateSource(make_store(), {})
    assert str(excinfo.value) == f"{CALLER_SCOPE_ERROR_MESSAGE}; got {{}}"
    with pytest.raises(ValueError) as excinfo2:
        GuardedCandidateSource(make_store(), {"visibility": "public"})
    assert str(excinfo2.value) == (
        f"{CALLER_SCOPE_ERROR_MESSAGE}; got {{'visibility': 'public'}}"
    )


# --------------------------------------------------------------------------
# 4. The measured scenario: the leak S4 names, before and after.
# --------------------------------------------------------------------------


def test_measured_multi_agent_scenario():
    # Deterministic seeded corpus: 4 agents x 3 rows (2 shared + 1 private),
    # every row matching the query term, shuffled so order is not free.
    rng = random.Random(48)
    rows = []
    rid = 1
    for agent in ("agent-a1", "agent-a2", "agent-a3", "agent-a4"):
        for _ in range(2):
            rows.append(nested_row(rid, agent=agent, project="proj-x",
                                   visibility="shared"))
            rid += 1
        rows.append(nested_row(rid, agent=agent, project="proj-x",
                               visibility="private"))
        rid += 1
    rng.shuffle(rows)
    assert len(rows) == 12

    store = InMemoryCandidateStore(rows)

    # Without the guard (the caller-owned filtering today): every row reaches
    # every caller -- the leak, measured honestly.
    raw = store.search("isolation", top_k=100)
    assert len(raw) == 12

    # With the guard: caller agent-a1 sees exactly its own 3 rows.
    guard = GuardedCandidateSource(store, {"agent": "agent-a1"})
    allowed = guard.search("isolation", top_k=100)
    assert len(allowed) == 3
    assert guard.stats == GuardStats(returned=3, denied=9)
    assert all(row.metadata["scope"]["agent"] == "agent-a1" for row in allowed)
    # Order preserved from the underlying store's own order.
    store_order = [row.id for row in store.candidates]
    allowed_order = [row.id for row in allowed]
    assert allowed_order == [i for i in store_order if i in allowed_order]


# --------------------------------------------------------------------------
# 5. Opt-in, stdlib-only, inert by default.
# --------------------------------------------------------------------------


def test_no_src_module_imports_the_guard():
    offenders = []
    for name in sorted(os.listdir(SRC)):
        if not name.endswith(".py") or name == "memory_scope_guard.py":
            continue
        with open(os.path.join(SRC, name), encoding="utf-8") as fh:
            if "memory_scope_guard" in fh.read():
                offenders.append(name)
    assert not offenders, f"the guard must stay opt-in; imported by: {offenders}"


def test_guard_imports_stdlib_and_sibling_candidate_store_only():
    path = os.path.join(SRC, "rhizoma", "memory", "memory_scope_guard.py")
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    allowed = set(sys.stdlib_module_names) | {"rhizoma.core.candidate_store"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name in allowed, alias.name
        elif isinstance(node, ast.ImportFrom) and not node.level:
            assert (node.module or "") in allowed, node.module


def test_guard_reads_no_environment_variable():
    path = os.path.join(SRC, "rhizoma", "memory", "memory_scope_guard.py")
    with open(path, encoding="utf-8") as fh:
        source = fh.read()
    assert "os.environ" not in source
    assert "getenv" not in source
    assert "import os" not in source
