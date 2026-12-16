"""Focused contract tests for the Memory Manager lifecycle owner and consolidation.

Spec: ``odd/tasks/audit-improvements.md`` T9 (S7 memory manager: the owner of
what is kept, modified, removed and retained; S8 memory consolidation:
turning conversations and experiences into durable records).

Rules pinned here, through the public interface only:

* the manager composes the shipped functional adapters from
  ``memory_stack`` by explicit mapping or by resolving registered adapters by
  name, normalizes layer names, and refuses duplicates, non-adapters and
  unknown registries without touching anything;
* ``save`` validates records (non-empty id/key and content), refuses to
  silently overwrite an existing key (a clear error naming the key and
  pointing at ``update``), and a rejected save writes nothing;
* ``update`` replaces an existing record and errors clearly on a missing key,
  an id/key mismatch or an invalid record, leaving state untouched;
* ``delete`` removes an owned record and returns whether it existed; deleting
  a missing key returns ``False`` -- never a silent success as if it existed;
* ``read`` serves the manager's ownership ledger, so a deleted key reads as
  nothing and an append-oriented adapter never surfaces stale duplicates;
* every mutating operation appends one line to the decision log, and an
  injected ``log`` callable receives the same lines;
* ``consolidate`` promotes episode entries into a durable target layer
  (``long_term`` by default, from ``episodic`` by default) with provenance
  (source episode ids, earliest timestamp), merges multiple episodes for the
  same key deterministically (oldest first), is idempotent (the same episodes
  twice never duplicate records), rejects empty-content entries into a
  skipped report, and validates layers before touching any adapter;
* the module is stdlib-only, opens no socket, and is registered in
  ``pyproject.toml`` ``py-modules``.
"""

import os
import subprocess
import sys
from datetime import datetime, timezone

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import memory_stack  # noqa: E402
from memory_stack import (  # noqa: E402
    EpisodicMemoryAdapter,
    KnowledgeAdapter,
    LongTermMemoryAdapter,
    MemoryStackError,
    Observation,
    ShortTermMemoryAdapter,
    WorkingMemoryAdapter,
    register_adapter,
)

import memory_manager  # noqa: E402
from memory_manager import (  # noqa: E402
    DEFAULT_SOURCE_LAYER,
    DEFAULT_TARGET_LAYER,
    ConsolidationReport,
    MemoryManager,
    MemoryManagerError,
    SkippedEntry,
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


class SpyPort:
    """A minimal structural adapter that records reads and writes."""

    def __init__(self, name, data=None):
        self._name = name
        self.data = {key: tuple(items) for key, items in (data or {}).items()}
        self.read_calls = []
        self.write_calls = []

    @property
    def name(self):
        return self._name

    def read(self, key):
        self.read_calls.append(key)
        return tuple(self.data.get(key, ()))

    def write(self, items):
        batch = tuple(items)
        self.write_calls.append(batch)
        for observation in batch:
            self.data[observation.id] = (observation,)
        return len(batch)


class NamelessPort:
    """Reads and writes, but exposes no name: not a conforming adapter."""

    def read(self, key):
        return ()

    def write(self, items):
        return 0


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


def all_levels(tmp_path, clock=None):
    """One instance of every shipped functional adapter, with determinism."""
    clock = clock if clock is not None else FakeClock(100.0)
    return {
        "working": WorkingMemoryAdapter(),
        "short_term": ShortTermMemoryAdapter(ttl_seconds=60.0, clock=clock),
        "long_term": LongTermMemoryAdapter(path=tmp_path / "long.json"),
        "knowledge": KnowledgeAdapter(documents={"doc": "text"}),
        "episodic": EpisodicMemoryAdapter(clock=clock),
        "relational": None,  # filled by the caller that needs it
    }


# --- construction ----------------------------------------------------------


def test_manager_composes_explicit_functional_adapters_and_normalizes_names(tmp_path):
    adapters = {
        "Working": WorkingMemoryAdapter(),
        " short_term ": ShortTermMemoryAdapter(clock=FakeClock(0.0)),
        "long_term": LongTermMemoryAdapter(path=tmp_path / "lt.json"),
    }
    manager = MemoryManager(adapters)
    assert manager.layers == ("working", "short_term", "long_term")


def test_manager_resolves_registered_adapters_by_name_and_from_the_registry(tmp_path):
    working = WorkingMemoryAdapter()
    long_term = LongTermMemoryAdapter(path=tmp_path / "lt.json")
    register_adapter("working", working)
    register_adapter("long_term", long_term)

    by_name = MemoryManager({"long_term": "long_term", "working": "working"})
    assert by_name.layers == ("long_term", "working")

    from_registry = MemoryManager()
    assert from_registry.layers == ("working", "long_term")


def test_manager_without_adapters_needs_a_non_empty_registry():
    with pytest.raises(ValueError, match=r"registered"):
        MemoryManager()


@pytest.mark.parametrize(
    "bad",
    [
        {"working": object()},
        {"working": None},
        {"working": NamelessPort()},
        "not-a-mapping",
        5,
    ],
)
def test_manager_rejects_non_adapters(bad):
    with pytest.raises(ValueError):
        MemoryManager(bad)


def test_manager_rejects_a_layer_given_twice_under_different_spellings():
    with pytest.raises(ValueError, match=r"working"):
        MemoryManager({"working": WorkingMemoryAdapter(), "WORKING ": WorkingMemoryAdapter()})


def test_manager_rejects_an_unknown_registration_name():
    with pytest.raises(ValueError, match=r"gpu"):
        MemoryManager({"gpu": "gpu"})


@pytest.mark.parametrize("bad_clock", ["not a clock", 5.0, object()])
def test_manager_rejects_a_non_callable_clock(bad_clock):
    with pytest.raises(ValueError):
        MemoryManager({"working": WorkingMemoryAdapter()}, clock=bad_clock)


def test_manager_rejects_a_non_callable_log():
    with pytest.raises(ValueError):
        MemoryManager({"working": WorkingMemoryAdapter()}, log="not a log")


# --- save ------------------------------------------------------------------


def test_save_stores_validated_records_and_reports_the_count():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    a = obs("a")
    b = obs("b")
    assert manager.save("short_term", [a, b]) == 2
    assert target.write_calls == [(a, b)]
    assert manager.read("short_term", "a") == (a,)
    assert manager.read("short_term", "b") == (b,)
    # The shipped adapter still works exactly as it shipped: its own read sees
    # the same records the manager stored.
    assert target.read("a") == (a,)


def test_save_accepts_mapping_records_and_defaults_the_title_to_the_id():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    assert manager.save("short_term", [{"id": "m1", "content": "text"}]) == 1
    record = manager.read("short_term", "m1")[0]
    assert record.id == "m1"
    assert record.title == "m1"
    assert record.content == "text"
    assert record.source == ""
    assert record.tags == ()


@pytest.mark.parametrize(
    "bad_item",
    [
        obs("", content="x"),          # empty id
        obs("   ", content="x"),       # blank id
        obs("a", content=""),          # empty content
        obs("a", content="   \t"),     # blank content
        Observation(id=5, title="t", content="x"),  # non-string id
        42,                            # not a record at all
        {"content": "x"},              # mapping without an id
        {"id": "a"},                   # mapping without content
        {"id": "a", "content": 5},     # non-string content
        {"id": "a", "content": "x", "tags": "not-a-list"},
    ],
)
def test_save_rejects_invalid_records_and_writes_nothing(bad_item):
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    with pytest.raises(MemoryManagerError):
        manager.save("short_term", [obs("ok"), bad_item])
    # A rejected save is all-or-nothing: the valid record was not written.
    assert target.write_calls == []
    assert manager.read("short_term", "ok") == ()


def test_save_rejects_a_non_iterable_items_argument():
    manager = MemoryManager({"short_term": SpyPort("short_term")})
    with pytest.raises(MemoryManagerError):
        manager.save("short_term", 42)


def test_save_refuses_to_overwrite_an_existing_key_and_points_at_update():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    manager.save("short_term", [obs("a", content="first")])
    with pytest.raises(MemoryManagerError, match=r"'a'") as excinfo:
        manager.save("short_term", [obs("a", content="overwrite attempt")])
    assert "update" in str(excinfo.value)
    # The existing record is untouched and the adapter got only the first write.
    assert manager.read("short_term", "a")[0].content == "first"
    assert target.write_calls == [(obs("a", content="first"),)]


def test_save_rejects_a_duplicate_key_within_one_batch():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    with pytest.raises(MemoryManagerError, match=r"'a'"):
        manager.save("short_term", [obs("a"), obs("a", content="second")])
    assert target.write_calls == []


def test_save_rejects_an_unknown_layer_and_leaves_adapters_untouched():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    with pytest.raises(MemoryManagerError, match=r"gpu"):
        manager.save("gpu", [obs("a")])
    assert target.write_calls == []


def test_save_propagates_a_refused_adapter_write_unchanged():
    # The knowledge level is read-only by design; the manager never papers
    # over the shipped adapter's refusal, and stores nothing it cannot keep.
    manager = MemoryManager({"knowledge": KnowledgeAdapter(documents={"doc": "t"})})
    with pytest.raises(MemoryStackError):
        manager.save("knowledge", [obs("x")])
    assert manager.read("knowledge", "x") == ()


# --- update ----------------------------------------------------------------


def test_update_replaces_an_existing_record():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    manager.save("short_term", [obs("a", content="first")])
    updated = obs("a", content="second")
    returned = manager.update("short_term", "a", updated)
    assert returned == updated
    assert manager.read("short_term", "a") == (updated,)
    assert target.write_calls == [(obs("a", content="first"),), (updated,)]
    assert any("updated key 'a'" in line for line in manager.decisions)


def test_update_errors_clearly_when_the_key_does_not_exist():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    with pytest.raises(MemoryManagerError, match=r"'missing'") as excinfo:
        manager.update("short_term", "missing", obs("missing"))
    assert "save" in str(excinfo.value)
    assert target.write_calls == []


def test_update_rejects_an_id_that_does_not_match_the_key():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    manager.save("short_term", [obs("a")])
    with pytest.raises(MemoryManagerError, match=r"'b'"):
        manager.update("short_term", "a", obs("b"))
    assert manager.read("short_term", "a") == (obs("a"),)
    assert target.write_calls == [(obs("a"),)]


@pytest.mark.parametrize(
    "bad_item",
    [obs("a", content=""), 42, {"id": "a"}],
)
def test_update_rejects_invalid_records_and_leaves_state_untouched(bad_item):
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    manager.save("short_term", [obs("a", content="first")])
    with pytest.raises(MemoryManagerError):
        manager.update("short_term", "a", bad_item)
    assert manager.read("short_term", "a")[0].content == "first"
    assert target.write_calls == [(obs("a", content="first"),)]


def test_update_on_a_deleted_key_is_a_missing_key():
    manager = MemoryManager({"short_term": SpyPort("short_term")})
    manager.save("short_term", [obs("a")])
    assert manager.delete("short_term", "a") is True
    with pytest.raises(MemoryManagerError, match=r"'a'"):
        manager.update("short_term", "a", obs("a", content="x"))


# --- delete ----------------------------------------------------------------


def test_delete_removes_an_owned_record_and_reports_true():
    manager = MemoryManager({"short_term": SpyPort("short_term")})
    manager.save("short_term", [obs("a")])
    assert manager.delete("short_term", "a") is True
    assert manager.read("short_term", "a") == ()
    assert any("deleted key 'a'" in line for line in manager.decisions)


def test_delete_of_a_missing_key_returns_false_and_never_silently_succeeds():
    # The consistent choice: a missing key is not an error, but it is also
    # never reported as if something was removed.
    manager = MemoryManager({"short_term": SpyPort("short_term")})
    assert manager.delete("short_term", "never-saved") is False
    assert any("nothing to delete" in line for line in manager.decisions)


def test_a_deleted_key_can_be_saved_again():
    manager = MemoryManager({"short_term": SpyPort("short_term")})
    manager.save("short_term", [obs("a", content="first")])
    assert manager.delete("short_term", "a") is True
    assert manager.save("short_term", [obs("a", content="reborn")]) == 1
    assert manager.read("short_term", "a")[0].content == "reborn"


def test_delete_rejects_an_unknown_layer():
    manager = MemoryManager({"short_term": SpyPort("short_term")})
    with pytest.raises(MemoryManagerError, match=r"gpu"):
        manager.delete("gpu", "a")


# --- read ------------------------------------------------------------------


def test_read_serves_only_the_owners_ledger():
    manager = MemoryManager({"short_term": SpyPort("short_term")})
    a = obs("a")
    manager.save("short_term", [a])
    assert manager.read("short_term", "a") == (a,)
    assert manager.read("short_term", "missing") == ()
    manager.delete("short_term", "a")
    assert manager.read("short_term", "a") == ()


def test_read_rejects_a_non_string_layer():
    manager = MemoryManager({"short_term": SpyPort("short_term")})
    with pytest.raises(MemoryManagerError):
        manager.read(5, "a")


# --- decision reporting ----------------------------------------------------


def test_decisions_log_reports_every_mutating_operation():
    lines = []
    manager = MemoryManager(
        {"short_term": SpyPort("short_term")}, log=lines.append
    )
    manager.save("short_term", [obs("a")])
    manager.read("short_term", "a")  # a read is not a lifecycle decision
    manager.update("short_term", "a", obs("a", content="new"))
    manager.delete("short_term", "a")
    manager.delete("short_term", "a")  # nothing to delete
    assert manager.decisions == tuple(lines)
    assert len(manager.decisions) == 4
    assert "saved 1 record(s) to layer 'short_term'" in manager.decisions
    assert "updated key 'a' in layer 'short_term'" in manager.decisions
    assert "deleted key 'a' from layer 'short_term'" in manager.decisions
    assert "nothing to delete" in manager.decisions[-1]


# --- consolidate (S8) ------------------------------------------------------


def consolidation_fixture(tmp_path, clock=None):
    clock = clock if clock is not None else FakeClock(0.0)
    episodic = EpisodicMemoryAdapter(clock=clock)
    target = SpyPort("long_term")
    manager = MemoryManager(
        {"episodic": episodic, "long_term": target}, clock=clock
    )
    return clock, episodic, target, manager


def test_consolidate_promotes_episodes_with_provenance(tmp_path):
    clock, episodic, target, manager = consolidation_fixture(tmp_path)
    first = obs("e1", source="run-1", content="first")
    second = obs("e2", source="run-1", content="second")
    episodic.write([first])
    clock.advance(10.0)
    episodic.write([second])

    report = manager.consolidate(["run-1"])  # defaults: episodic -> long_term
    assert isinstance(report, ConsolidationReport)
    assert report.promoted == ("run-1",)
    assert report.merged == ()
    assert report.skipped == ()

    record = manager.read("long_term", "run-1")[0]
    assert record.id == "run-1"
    assert record.title == "run-1"
    assert record.source == "run-1"
    # Deterministic merge: oldest episode first, regardless of the adapter's
    # newest-first read order.
    assert record.content == "first\nsecond"
    assert record.valid_from == iso(0.0)
    assert record.tags[0] == "consolidated"
    assert set(record.tags) >= {"e1", "e2"}

    # Provenance: source episode ids with their timestamps.
    assert manager.provenance("long_term", "run-1") == (
        ("e1", iso(0.0)),
        ("e2", iso(10.0)),
    )
    assert len(target.write_calls) == 1
    assert target.write_calls[0] == (record,)


def test_consolidation_defaults_are_episodic_and_long_term():
    assert DEFAULT_SOURCE_LAYER == "episodic"
    assert DEFAULT_TARGET_LAYER == "long_term"


def test_consolidate_is_idempotent_and_dedupes_episode_keys(tmp_path):
    clock, episodic, target, manager = consolidation_fixture(tmp_path)
    episodic.write([obs("e1", source="run-1", content="first")])
    first_report = manager.consolidate(["run-1"])
    assert first_report.promoted == ("run-1",)
    record = manager.read("long_term", "run-1")

    # The same episodes again, twice in one call: nothing is duplicated and
    # the adapter is written exactly once in total.
    second_report = manager.consolidate(["run-1", "run-1"])
    assert second_report.promoted == ()
    assert second_report.merged == ()
    assert second_report.skipped == (SkippedEntry("run-1", "already-consolidated"),)
    assert len(target.write_calls) == 1
    assert manager.read("long_term", "run-1") == record


def test_consolidate_merges_new_episodes_into_an_existing_record(tmp_path):
    clock, episodic, target, manager = consolidation_fixture(tmp_path)
    episodic.write([obs("e1", source="run-1", content="first")])
    clock.advance(10.0)
    episodic.write([obs("e2", source="run-1", content="second")])
    manager.consolidate(["run-1"])

    clock.advance(10.0)
    episodic.write([obs("e3", source="run-1", content="third")])
    report = manager.consolidate(["run-1"])
    assert report.merged == ("run-1",)
    assert report.promoted == ()

    record = manager.read("long_term", "run-1")[0]
    assert record.content == "first\nsecond\nthird"
    assert record.valid_from == iso(0.0)  # earliest timestamp wins
    assert set(record.tags) >= {"e1", "e2", "e3"}
    assert len(target.write_calls) == 2
    assert manager.provenance("long_term", "run-1") == (
        ("e1", iso(0.0)),
        ("e2", iso(10.0)),
        ("e3", iso(20.0)),
    )


def test_consolidate_skips_empty_content_and_missing_episodes(tmp_path):
    clock, episodic, target, manager = consolidation_fixture(tmp_path)
    empty = obs("e4", source="run-2", content="")
    episodic.write([empty])

    report = manager.consolidate(["run-2", "run-3"])
    assert report.promoted == ()
    assert report.merged == ()
    assert SkippedEntry("e4", "empty-content") in report.skipped
    assert SkippedEntry("run-3", "no-episodes") in report.skipped
    assert target.write_calls == []


def test_consolidate_validates_layers_before_touching_any_adapter(tmp_path):
    source = SpyPort("episodic", {"run-1": (obs("e1", source="run-1"),)})
    manager = MemoryManager({"episodic": source})
    with pytest.raises(MemoryManagerError, match=r"long_term"):
        manager.consolidate(["run-1"])
    with pytest.raises(MemoryManagerError, match=r"nope"):
        manager.consolidate(["run-1"], source_layer="nope")
    with pytest.raises(MemoryManagerError, match=r"nope"):
        manager.consolidate(["run-1"], target_layer="nope")
    assert source.read_calls == []
    assert source.write_calls == []


def test_consolidate_rejects_blank_episode_keys(tmp_path):
    _, _, _, manager = consolidation_fixture(tmp_path)
    with pytest.raises(MemoryManagerError):
        manager.consolidate([""])
    with pytest.raises(MemoryManagerError):
        manager.consolidate([5])
    with pytest.raises(MemoryManagerError):
        manager.consolidate(42)


def test_consolidate_stamps_untimestamped_episodes_with_the_clock(tmp_path):
    clock = FakeClock(42.0)
    source = SpyPort(
        "episodic",
        {
            "run-1": (
                Observation(
                    id="e1", title="t", content="x", source="run-1", valid_from=None
                ),
            )
        },
    )
    manager = MemoryManager(
        {"episodic": source, "long_term": SpyPort("long_term")}, clock=clock
    )
    report = manager.consolidate(["run-1"])
    assert report.promoted == ("run-1",)
    record = manager.read("long_term", "run-1")[0]
    assert record.valid_from == iso(42.0)


def test_consolidate_records_a_decision_line(tmp_path):
    _, _, _, manager = consolidation_fixture(tmp_path)
    manager.consolidate(["run-9"])  # no episodes: still one honest decision
    assert any(
        "consolidated episodes into layer 'long_term'" in line
        for line in manager.decisions
    )


# --- module hygiene and packaging ------------------------------------------


FORBIDDEN_ROOTS = frozenset(
    {
        "engram",
        "gentle_engram",
        "neo4j",
        "letta",
        "mem0",
        "zep",
        "graphiti",
        "openai",
        "anthropic",
        "providers",
        "sources",
        "smart_retrieval",
        "candidate_store",
        "memory_graph",
        "requests",
        "httpx",
    }
)


def test_import_pulls_no_forbidden_dependency_and_opens_no_socket():
    script = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import memory_manager as m\n"
        "assert callable(m.MemoryManager)\n"
        "assert issubclass(m.MemoryManagerError, Exception)\n"
        "after = set(sys.modules)\n"
        "print('ok')\n"
        "print(','.join(sorted(after - before)))\n"
    )
    env = {"PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    lines = completed.stdout.splitlines()
    assert lines[0] == "ok"
    new_roots = {name.split(".")[0] for name in lines[1].split(",") if name}
    assert "memory_manager" in new_roots
    assert new_roots.isdisjoint(FORBIDDEN_ROOTS)


def test_pyproject_registers_the_memory_manager_module():
    with open(os.path.join(REPO, "pyproject.toml"), encoding="utf-8") as fh:
        content = fh.read()
    modules = content.split("py-modules = [", 1)[1].split("]", 1)[0]
    assert '"memory_manager"' in modules
    assert '"memory_stack"' in modules  # the adapters it builds on stay registered
    assert "dependencies = []" in content  # the stdlib-only contract is unchanged