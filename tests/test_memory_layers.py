"""Focused contract tests for the shipped functional memory adapters (L0-L5).

Spec: ``odd/tasks/audit-improvements.md`` T4 (S1).

Rules pinned here, through the public interface only:

* ``FUNCTIONAL_LEVELS`` is the closed L0-L5 vocabulary and stays disjoint
  from ``LAYER_ORDER``; ``LAYER_ORDER`` itself is unchanged;
* every shipped adapter satisfies ``MemoryPort`` structurally and is found
  by ``resolve_adapter`` only after explicit registration -- importing the
  module registers nothing and leaves the default registry empty;
* working memory is bounded, evicts the least-recently-used entry first,
  marks reads as recent use, and lives only for the process lifetime;
* short-term memory evicts by TTL against an injectable clock and ``read``
  never returns an expired entry; an entry expires exactly at
  ``write_time + ttl_seconds``;
* long-term memory round-trips observations through a durable JSON file at
  an injectable path; the file is never created before the first write and a
  damaged file reads as empty state, never an error;
* knowledge is read-only: ``write`` refuses loudly, documents are served
  from an in-memory mapping or file paths, and the file view is live;
* episodic memory is append-only, stamps episode timestamps from the
  injectable clock (respecting a caller-set ``valid_from``) and reads
  newest-first;
* relational memory records relations between entity keys (never infers
  them) and reads them by entity;
* ``MemoryStack`` keeps the existing layer vocabulary: it composes
  ``LAYER_ORDER`` names only, functional adapters compose at ``l1``..``disk``
  like any other port.
"""

import os
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.memory.memory_stack as memory_stack  # noqa: E402
from memory_stack import (  # noqa: E402
    LAYER_ORDER,
    FUNCTIONAL_LEVELS,
    EpisodicMemoryAdapter,
    KnowledgeAdapter,
    LongTermMemoryAdapter,
    MemoryPort,
    MemoryStack,
    MemoryStackError,
    Observation,
    RelationalMemoryAdapter,
    ShortTermMemoryAdapter,
    WorkingMemoryAdapter,
    register_adapter,
    resolve_adapter,
)


# --- helpers --------------------------------------------------------------


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    """Every test starts from an empty adapter registry."""
    monkeypatch.setattr(memory_stack, "ADAPTERS", {})


class FakeClock:
    """A pinned clock: any zero-argument callable returning POSIX seconds."""

    def __init__(self, start: float = 0.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class PlainPort:
    """A minimal structural port standing in for a layer adapter."""

    name = "plain"

    def __init__(self):
        self.written = []

    def read(self, key):
        return ()

    def write(self, items):
        batch = tuple(items)
        self.written.extend(batch)
        return len(batch)


def obs(id_, *, title=None, content="c", source="", tags=(), valid_from=None):
    return Observation(
        id=id_,
        title=title if title is not None else f"title-{id_}",
        content=content,
        source=source,
        tags=tags,
        valid_from=valid_from,
    )


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def all_adapters(tmp_path):
    """One instance of every shipped adapter, with injected determinism."""
    clock = FakeClock(100.0)
    return {
        "working": WorkingMemoryAdapter(capacity=4),
        "short_term": ShortTermMemoryAdapter(ttl_seconds=60.0, clock=clock),
        "long_term": LongTermMemoryAdapter(path=tmp_path / "long.json"),
        "knowledge": KnowledgeAdapter(documents={"doc": "text"}),
        "episodic": EpisodicMemoryAdapter(clock=clock),
        "relational": RelationalMemoryAdapter(),
    }


# --- the functional vocabulary ---------------------------------------------


def test_functional_levels_is_the_closed_s1_vocabulary_and_stays_apart_from_layers():
    assert FUNCTIONAL_LEVELS == (
        "working",
        "short_term",
        "long_term",
        "knowledge",
        "episodic",
        "relational",
    )
    assert LAYER_ORDER == ("l1", "l2", "ram", "gpu", "disk")
    assert set(FUNCTIONAL_LEVELS).isdisjoint(LAYER_ORDER)


def test_every_shipped_adapter_satisfies_the_memory_port_protocol(tmp_path):
    adapters = all_adapters(tmp_path)
    assert tuple(adapters) == FUNCTIONAL_LEVELS
    for level, adapter in adapters.items():
        assert isinstance(adapter, MemoryPort)
        assert adapter.name == level
        assert callable(adapter.read) and callable(adapter.write)


# --- registry: explicit registration, default inertness --------------------


def test_registry_resolves_functional_names_after_explicit_registration():
    working = WorkingMemoryAdapter()
    assert register_adapter(" Working ", working) is None
    assert resolve_adapter("working") is working
    assert resolve_adapter("WORKING") is working
    # Existing layer names are untouched by functional registrations.
    plain = PlainPort()
    register_adapter("l1", plain)
    assert resolve_adapter("l1") is plain


def test_importing_the_module_registers_nothing_by_default():
    script = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import memory_stack as m\n"
        "assert m.ADAPTERS == {}, m.ADAPTERS\n"
        "assert m.configured_adapters({}) == ()\n"
        "try:\n"
        "    m.resolve_adapter('working')\n"
        "except ValueError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('working must not resolve before registration')\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, SRC],
        cwd=REPO,
        env={"PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_memory_stack_keeps_the_existing_layer_vocabulary():
    working = WorkingMemoryAdapter()
    with pytest.raises(ValueError, match=r"working"):
        MemoryStack({"working": working})
    # Any conforming port composes at a layer name, functional or not.
    stack = MemoryStack({"l1": working})
    assert stack.layers == ("l1",)
    assert stack.write("l1", [obs("a")]) == 1
    assert stack.read("l1", "a") == (obs("a"),)


# --- L0 working memory ------------------------------------------------------


def test_working_memory_evicts_the_least_recently_used_entry_first():
    store = WorkingMemoryAdapter(capacity=2)
    a = obs("a")
    b = obs("b")
    c = obs("c")
    assert store.write([a, b]) == 2
    assert store.read("a") == (a,)  # marks "a" as recently used
    assert store.write([c]) == 1
    assert store.read("b") == ()  # least recently used, evicted
    assert store.read("a") == (a,)
    assert store.read("c") == (c,)
    assert len(store) == 2


def test_working_memory_starts_empty_and_is_process_local():
    store = WorkingMemoryAdapter()
    assert len(store) == 0
    assert store.read("anything") == ()
    assert store.write([obs("x")]) == 1
    # A fresh instance is a fresh, empty working memory.
    fresh = WorkingMemoryAdapter()
    assert fresh.read("x") == ()


@pytest.mark.parametrize("bad_capacity", [0, -1, 2.5, "2", True, None])
def test_working_memory_rejects_an_invalid_capacity(bad_capacity):
    with pytest.raises(ValueError):
        WorkingMemoryAdapter(capacity=bad_capacity)


# --- L1 short-term memory ---------------------------------------------------


def test_short_term_hides_expired_entries_and_keeps_live_ones():
    clock = FakeClock(0.0)
    store = ShortTermMemoryAdapter(ttl_seconds=10.0, clock=clock)
    a = obs("a")
    b = obs("b")
    store.write([a])  # expires at t=10
    clock.advance(5.0)
    store.write([b])  # expires at t=15

    assert store.read("a") == (a,)  # t=5: live
    assert store.read("b") == (b,)
    clock.advance(4.0)  # t=9: still live
    assert store.read("a") == (a,)
    clock.advance(1.0)  # t=10: "a" expires exactly at write_time + ttl
    assert store.read("a") == ()
    assert store.read("b") == (b,)
    clock.advance(20.0)  # t=30: both expired
    assert store.read("a") == ()
    assert store.read("b") == ()
    assert store.read("never-written") == ()


@pytest.mark.parametrize("bad_ttl", [0, -5, "10", True, None])
def test_short_term_rejects_an_invalid_ttl(bad_ttl):
    with pytest.raises(ValueError):
        ShortTermMemoryAdapter(ttl_seconds=bad_ttl)


def test_short_term_rejects_a_non_callable_clock():
    with pytest.raises(ValueError):
        ShortTermMemoryAdapter(clock=5.0)


# --- L2 long-term memory ----------------------------------------------------


def test_long_term_round_trips_observations_across_instances(tmp_path):
    path = tmp_path / "mem.json"
    first = LongTermMemoryAdapter(path=path)
    assert not path.exists()  # inert: construction never touches the file
    a = obs("a", tags=("x", "y"), valid_from="2026-01-01")
    b = obs("b")
    assert first.write([a, b]) == 2
    assert path.exists()

    second = LongTermMemoryAdapter(path=path)
    assert second.read("a") == (a,)
    assert second.read("b") == (b,)
    assert second.read("missing") == ()


def test_long_term_reads_a_damaged_file_as_empty_state_without_raising(tmp_path):
    path = tmp_path / "mem.json"
    path.write_text("{not json at all", encoding="utf-8")
    adapter = LongTermMemoryAdapter(path=path)
    assert adapter.read("anything") == ()
    # The damaged file costs the long-term memory, never the caller:
    # a later write still lands and round-trips.
    assert adapter.write([obs("a")]) == 1
    again = LongTermMemoryAdapter(path=path)
    assert again.read("a") == (obs("a"),)


def test_long_term_rejects_a_blank_path():
    for bad in ("", "   ", None, 5):
        with pytest.raises(ValueError):
            LongTermMemoryAdapter(path=bad)


# --- L3 knowledge -----------------------------------------------------------


def test_knowledge_serves_documents_and_refuses_writes_loudly():
    knowledge = KnowledgeAdapter(documents={"doc": "alpha text"})
    served = knowledge.read("doc")
    assert len(served) == 1
    assert served[0].id == "doc"
    assert served[0].content == "alpha text"
    assert knowledge.read("missing") == ()
    with pytest.raises(MemoryStackError):
        knowledge.write([obs("x")])


def test_knowledge_serves_documents_from_paths_and_the_view_is_live(tmp_path):
    note = tmp_path / "note.md"
    note.write_text("beta content", encoding="utf-8")
    ghost = tmp_path / "ghost.md"  # listed but missing on disk
    knowledge = KnowledgeAdapter(paths=[note, ghost])
    served = knowledge.read("note")
    assert len(served) == 1
    assert served[0].content == "beta content"
    assert knowledge.read("ghost") == ()  # missing file reads as no document
    note.write_text("gamma content", encoding="utf-8")
    assert knowledge.read("note")[0].content == "gamma content"  # live view


def test_knowledge_without_sources_is_empty_and_still_read_only():
    knowledge = KnowledgeAdapter()
    assert knowledge.read("doc") == ()
    with pytest.raises(MemoryStackError):
        knowledge.write([obs("x")])


# --- L4 episodic memory -----------------------------------------------------


def test_episodic_log_is_append_only_and_reads_newest_first():
    clock = FakeClock(0.0)
    log = EpisodicMemoryAdapter(clock=clock)
    a = obs("a", source="run-1")
    assert log.write([a]) == 1  # t=0
    clock.advance(10.0)
    b = obs("b", source="run-1")
    assert log.write([b]) == 1  # t=10
    clock.advance(5.0)
    c = obs("c", source="run-2")
    assert log.write([c]) == 1  # t=15

    # Newest first within a source, stamped with the episode time; the
    # caller's own objects are never rewritten.
    assert log.read("run-1") == (
        replace(b, valid_from=iso(10.0)),
        replace(a, valid_from=iso(0.0)),
    )
    assert log.read("run-2") == (replace(c, valid_from=iso(15.0)),)
    assert log.read("run-3") == ()
    assert a.valid_from is None and b.valid_from is None and c.valid_from is None


def test_episodic_respects_a_caller_set_valid_from():
    clock = FakeClock(0.0)
    log = EpisodicMemoryAdapter(clock=clock)
    stamped = obs("a", source="run-1", valid_from="2020-01-01T00:00:00+00:00")
    assert log.write([stamped]) == 1
    assert log.read("run-1") == (stamped,)


def test_episodic_rejects_a_non_callable_clock():
    with pytest.raises(ValueError):
        EpisodicMemoryAdapter(clock="not a clock")


# --- L5 relational memory ----------------------------------------------------


def test_relational_records_relations_and_reads_them_by_entity():
    store = RelationalMemoryAdapter()
    store.link("alice", "works_at", "acme")
    store.link("bob", "works_at", "acme")

    at_acme = store.read("acme")
    assert len(at_acme) == 2  # recording order, both directions served
    assert {o.id for o in at_acme} == {"alice|works_at|acme", "bob|works_at|acme"}
    assert all(o.title == "works_at" for o in at_acme)
    assert {o.source for o in at_acme} == {"alice", "bob"}

    assert len(store.read("alice")) == 1
    assert len(store.read("bob")) == 1
    assert store.read("unknown") == ()
    assert set(store.entities()) >= {"alice", "bob", "acme"}


def test_relational_rejects_blank_link_parts():
    store = RelationalMemoryAdapter()
    with pytest.raises(ValueError):
        store.link("", "works_at", "acme")
    with pytest.raises(ValueError):
        store.link("alice", "   ", "acme")
    with pytest.raises(ValueError):
        store.link("alice", "works_at", None)
    assert store.entities() == ()
    assert store.read("alice") == ()


def test_relational_write_registers_entities_without_recording_relations():
    store = RelationalMemoryAdapter()
    assert store.write([obs("e1"), obs("e2")]) == 2
    assert set(store.entities()) >= {"e1", "e2"}
    assert store.read("e1") == ()
    store.link("e1", "relates_to", "e2")
    assert len(store.read("e1")) == 1
    assert len(store.read("e2")) == 1
