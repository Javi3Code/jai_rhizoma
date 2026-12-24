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

import rhizoma.memory.memory_stack as memory_stack  # noqa: E402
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

import rhizoma.memory.memory_reflection as memory_reflection  # noqa: E402
from memory_reflection import (  # noqa: E402
    CandidateRecord,
    Record,
    ReflectionEntry,
    ReflectionReport,
    reflect as reflection_pass,
)

import rhizoma.memory.memory_manager as memory_manager  # noqa: E402
from memory_manager import (  # noqa: E402
    DEFAULT_SOURCE_LAYER,
    DEFAULT_TARGET_LAYER,
    ApplyReport,
    ConsolidationReport,
    MemoryManager,
    MemoryManagerError,
    SkippedEntry,
    SourceRecord,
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


# --- apply_reflection: reflection -> manager glue (T21, S7/S8/S13) ---------

TR = 1_700_000_000.0
TR1 = TR + 3600.0


def ref_episode(id_, observations):
    """One structured episode, as ``memory_reflection`` reads it."""
    return {"id": id_, "observations": observations}


def ref_obs(key, value, *, subject=None, timestamp=None, content=None):
    """One structured observation inside an episode."""
    item = {"key": key, "value": value}
    if subject is not None:
        item["subject"] = subject
    if timestamp is not None:
        item["timestamp"] = timestamp
    if content is not None:
        item["content"] = content
    return item


def test_apply_reflection_promotes_a_new_fact_through_the_save_rules():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    episodes = [
        ref_episode("e1", [ref_obs("model", "qwen", subject="inference", timestamp=TR)])
    ]
    report = reflection_pass(episodes, [], now=TR)
    assert len(report.promoted) == 1

    applied = manager.apply_reflection(report)
    assert isinstance(applied, ApplyReport)
    assert applied.counts == {
        "promoted": 1, "merged": 0, "superseded": 0, "skipped": 0, "flagged": 0,
    }
    assert applied.promoted == ("model",)
    record = manager.read("long_term", "model")[0]
    assert record.content == "qwen"
    assert record.source == "inference"
    assert record.valid_from == iso(TR)
    assert memory_reflection.REFLECTED_TAG in record.tags
    assert "e1" in record.tags  # provenance survives the manager's save
    assert target.write_calls == [(record,)]
    assert manager.history("long_term", "model") == ()
    assert any("applied reflection" in line for line in manager.decisions)


def test_apply_reflection_supersede_retains_the_old_record_and_writes_the_new():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    manager.save(
        "long_term",
        [{"id": "lenguaje", "content": "El usuario trabaja con Python."}],
    )
    current = [{
        "key": "lenguaje", "value": "Python",
        "content": "El usuario trabaja con Python.", "id": "lenguaje", "timestamp": TR,
    }]
    episodes = [ref_episode("e1", [ref_obs(
        "lenguaje", "TypeScript", timestamp=TR1,
        content="El usuario ha migrado a TypeScript.",
    )])]
    report = reflection_pass(episodes, current, now=TR1)
    assert len(report.superseded) == 1

    applied = manager.apply_reflection(report)
    assert applied.counts["superseded"] == 1
    assert applied.superseded == ("lenguaje",)

    # The ledger serves the new current record through the manager's update rule.
    record = manager.read("long_term", "lenguaje")[0]
    assert record.content == "El usuario ha migrado a TypeScript."
    assert "e1" in record.tags

    # The old record is closed and retained -- never physically deleted.
    history = manager.history("long_term", "lenguaje")
    assert len(history) == 1
    closed = history[0]
    assert closed.content == "El usuario trabaja con Python."
    assert closed.deprecated is True
    assert closed.superseded_by == "lenguaje"
    assert closed.invalid_at == TR1

    # The adapter saw exactly the original save and the update: nothing else.
    assert len(target.write_calls) == 2
    assert any("updated key 'lenguaje'" in line for line in manager.decisions)


def test_apply_reflection_merge_updates_the_anchor_and_preserves_both_facts():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    manager.save("long_term", [{
        "id": "ruta",
        "content": "El proyecto Alpha usa la ruta /srv/alpha/config.py.",
    }])
    current = [{
        "key": "ruta", "value": "/srv/alpha/config.py",
        "subject": "proyecto alpha",
        "content": "El proyecto Alpha usa la ruta /srv/alpha/config.py.",
        "timestamp": TR,
    }]
    episodes = [ref_episode("e1", [ref_obs(
        "ruta", "/srv/beta/config.py", subject="proyecto beta", timestamp=TR1,
        content="El proyecto Beta usa la ruta /srv/beta/config.py.",
    )])]
    report = reflection_pass(episodes, current, now=TR1)
    assert len(report.merged) == 1

    applied = manager.apply_reflection(report)
    assert applied.counts["merged"] == 1
    record = manager.read("long_term", "ruta")[0]
    # Both facts survive in the anchor record, and the provenance accumulates.
    assert "El proyecto Alpha usa la ruta /srv/alpha/config.py." in record.content
    assert "El proyecto Beta usa la ruta /srv/beta/config.py." in record.content
    assert "e1" in record.tags
    assert len(target.write_calls) == 2  # the original save and the update
    assert manager.history("long_term", "ruta") == ()


def test_apply_reflection_skips_duplicate_and_flagged_entries_without_writing():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    report = ReflectionReport(
        skipped=(ReflectionEntry(
            key="lenguaje",
            candidate=CandidateRecord(key="lenguaje", value="PYTHON"),
            reason="duplicate",
        ),),
        flagged=(ReflectionEntry(
            key="oficina",
            candidate=CandidateRecord(key="oficina", value="Barcelona"),
            reason="unknown",
        ),),
    )
    applied = manager.apply_reflection(report)
    assert applied.counts == {
        "promoted": 0, "merged": 0, "superseded": 0, "skipped": 1, "flagged": 1,
    }
    assert applied.skipped == (("lenguaje", "duplicate"),)
    assert applied.flagged == (("oficina", "unknown"),)
    assert target.write_calls == []
    assert manager.read("long_term", "lenguaje") == ()
    assert manager.history("long_term", "oficina") == ()


def test_apply_reflection_skips_a_duplicate_fact_reported_by_the_pass():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    current = [{
        "key": "lenguaje", "value": "Python",
        "content": "El usuario trabaja con Python.", "timestamp": TR,
    }]
    episodes = [ref_episode("e1", [ref_obs("lenguaje", "PYTHON", timestamp=TR1)])]
    report = reflection_pass(episodes, current, now=TR1)
    assert report.skipped and report.skipped[0].reason == "duplicate"
    applied = manager.apply_reflection(report)
    assert applied.counts["skipped"] == 1
    assert applied.skipped == (("lenguaje", "duplicate"),)
    assert target.write_calls == []


def test_apply_reflection_is_idempotent_when_the_same_report_is_applied_twice():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    manager.save("long_term", [{"id": "model", "content": "llama"}])
    current = [{"key": "model", "value": "llama", "id": "model", "timestamp": TR}]
    episodes = [
        ref_episode("e1", [ref_obs("model", "qwen", timestamp=TR1)]),
        ref_episode("e2", [ref_obs("cache", "redis", timestamp=TR1)]),
    ]
    report = reflection_pass(episodes, current, now=TR1)
    assert len(report.promoted) == 1 and len(report.superseded) == 1

    first = manager.apply_reflection(report)
    assert first.counts == {
        "promoted": 1, "merged": 0, "superseded": 1, "skipped": 0, "flagged": 0,
    }
    model_after_first = manager.read("long_term", "model")
    cache_after_first = manager.read("long_term", "cache")
    history_after_first = manager.history("long_term", "model")
    writes_after_first = len(target.write_calls)
    assert history_after_first  # the closed llama record is retained

    second = manager.apply_reflection(report)
    assert second.counts == {
        "promoted": 0, "merged": 0, "superseded": 0, "skipped": 2, "flagged": 0,
    }
    assert all(reason == "already-applied" for _, reason in second.skipped)
    assert manager.read("long_term", "model") == model_after_first
    assert manager.read("long_term", "cache") == cache_after_first
    assert manager.history("long_term", "model") == history_after_first
    assert len(target.write_calls) == writes_after_first


def test_apply_reflection_never_silently_overwrites_a_conflicting_key():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    manager.save("long_term", [{"id": "model", "content": "algo muy distinto"}])
    report = ReflectionReport(promoted=(ReflectionEntry(
        key="model",
        candidate=CandidateRecord(key="model", value="qwen"),
        record=Record(key="model", value="qwen", timestamp=TR),
    ),))
    with pytest.raises(MemoryManagerError, match=r"'model'"):
        manager.apply_reflection(report)
    # No silent overwrite: the existing record is untouched and no second write.
    assert manager.read("long_term", "model")[0].content == "algo muy distinto"
    assert len(target.write_calls) == 1


@pytest.mark.parametrize("bad", [42, None, "report", ConsolidationReport()])
def test_apply_reflection_rejects_anything_that_is_not_a_reflection_report(bad):
    manager = MemoryManager({"long_term": SpyPort("long_term")})
    with pytest.raises(MemoryManagerError):
        manager.apply_reflection(bad)


def test_apply_reflection_validates_the_layer_before_touching_any_adapter():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    with pytest.raises(MemoryManagerError, match=r"gpu"):
        manager.apply_reflection(ReflectionReport(), layer="gpu")
    assert target.write_calls == []


def test_manager_reflect_convenience_reflects_traces_and_applies_the_report():
    # A non-zero pinned clock: memory_reflection reads only positive epochs,
    # so an epoch-0 stamp would be "no instant" by its own rule.
    clock = FakeClock(TR)
    episodic = EpisodicMemoryAdapter(clock=clock)
    long_term = SpyPort("long_term")
    manager = MemoryManager(
        {"episodic": episodic, "long_term": long_term}, clock=clock
    )
    manager.save("episodic", [Observation(
        id="e1", title="trace", content="El usuario trabaja con Python.", source="run-1",
    )])

    report, applied = manager.reflect()
    assert isinstance(report, ReflectionReport)
    assert applied.counts["promoted"] == 1
    record = manager.read("long_term", "e1")[0]
    assert record.content == "El usuario trabaja con Python."
    assert memory_reflection.REFLECTED_TAG in record.tags
    assert len(long_term.write_calls) == 1
    assert manager.history("long_term", "e1") == ()

    # The same pass again: the episode is already reflected behind its key.
    report_again, applied_again = manager.reflect()
    assert applied_again.counts["promoted"] == 0
    assert applied_again.counts["skipped"] == 1
    assert applied_again.skipped == (("e1", "already-reflected"),)
    assert len(long_term.write_calls) == 1


def test_manager_reflect_convenience_accepts_explicit_episodes_and_a_target_layer():
    short = SpyPort("short_term")
    manager = MemoryManager({"short_term": short}, clock=FakeClock(5.0))
    episodes = [{"id": "x1", "key": "lang", "value": "rust"}]
    report, applied = manager.reflect(episodes, layer="short_term")
    assert applied.counts["promoted"] == 1
    record = manager.read("short_term", "lang")[0]
    assert record.content == "rust"
    assert record.valid_from == iso(5.0)  # the manager's clock stamps the instant
    with pytest.raises(MemoryManagerError, match=r"nope"):
        manager.reflect([], layer="nope")


# --- affective salience/valence metadata (T31, S1/S3/S5) -------------------


def test_save_read_and_update_preserve_salience_and_valence():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    record = Observation(
        id="a", title="ta", content="ca", salience=0.75, valence=-0.5
    )
    assert manager.save("short_term", [record]) == 1
    assert manager.read("short_term", "a")[0] == record
    updated = Observation(
        id="a", title="ta", content="ca2", salience=0.25, valence=0.5
    )
    returned = manager.update("short_term", "a", updated)
    assert returned == updated
    assert manager.read("short_term", "a")[0].valence == 0.5
    assert manager.read("short_term", "a")[0].salience == 0.25


def test_mapping_records_default_affective_fields_to_zero_and_carry_present_ones():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    manager.save(
        "short_term",
        [
            {"id": "m1", "content": "text"},
            {"id": "m2", "content": "text", "salience": 0.5, "valence": -0.25},
        ],
    )
    plain = manager.read("short_term", "m1")[0]
    assert (plain.salience, plain.valence) == (0.0, 0.0)
    valued = manager.read("short_term", "m2")[0]
    assert (valued.salience, valued.valence) == (0.5, -0.25)


@pytest.mark.parametrize(
    "bad_item,expected",
    [
        ({"id": "a", "content": "x", "salience": 5}, r"salience must be within"),
        ({"id": "a", "content": "x", "salience": -0.5}, r"salience must be within"),
        ({"id": "a", "content": "x", "valence": 2}, r"valence must be within"),
        ({"id": "a", "content": "x", "salience": "0.5"}, r"salience must be a finite number"),
        ({"id": "a", "content": "x", "valence": float("nan")}, r"valence must be a finite number"),
    ],
)
def test_save_rejects_invalid_affective_metadata_and_writes_nothing(bad_item, expected):
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    with pytest.raises(MemoryManagerError, match=expected):
        manager.save("short_term", [obs("ok"), bad_item])
    assert target.write_calls == []
    assert manager.read("short_term", "ok") == ()


def test_consolidate_aggregates_salience_and_valence_with_the_documented_rule(tmp_path):
    clock, episodic, target, manager = consolidation_fixture(tmp_path)
    # Seeded nonzero affective values, all exact in binary floating point.
    first = Observation(
        id="e1", title="t", content="first", source="run-1",
        salience=0.25, valence=0.5,
    )
    second = Observation(
        id="e2", title="t", content="second", source="run-1",
        salience=0.9, valence=0.25,
    )
    third = Observation(
        id="e3", title="t", content="third", source="run-1",
        salience=0.4, valence=0.0,
    )
    episodic.write([first, second, third])

    report = manager.consolidate(["run-1"])
    assert report.promoted == ("run-1",)
    record = manager.read("long_term", "run-1")[0]
    # The documented rule: salience = max of contributing episodes,
    # valence = mean of contributing episodes' valences.
    assert record.salience == 0.9
    assert record.valence == (0.5 + 0.25 + 0.0) / 3
    # Provenance, tags and valid_from semantics are unchanged.
    assert record.valid_from == iso(0.0)
    assert record.tags[0] == "consolidated"
    assert set(record.tags) >= {"e1", "e2", "e3"}
    assert manager.provenance("long_term", "run-1") == (
        ("e1", iso(0.0)),
        ("e2", iso(0.0)),
        ("e3", iso(0.0)),
    )

    # Idempotence: the same episodes again write nothing and change nothing.
    second_report = manager.consolidate(["run-1"])
    assert second_report.skipped == (SkippedEntry("run-1", "already-consolidated"),)
    assert len(target.write_calls) == 1
    assert manager.read("long_term", "run-1") == (record,)

    # A merge aggregates over every contributing episode: max stays, mean covers all.
    clock.advance(10.0)
    fourth = Observation(
        id="e4", title="t", content="fourth", source="run-1",
        salience=0.1, valence=-0.5,
    )
    episodic.write([fourth])
    merge_report = manager.consolidate(["run-1"])
    assert merge_report.merged == ("run-1",)
    merged = manager.read("long_term", "run-1")[0]
    assert merged.salience == 0.9
    assert merged.valence == (0.5 + 0.25 + 0.0 + (-0.5)) / 4
    assert len(target.write_calls) == 2
    assert manager.provenance("long_term", "run-1") == (
        ("e1", iso(0.0)),
        ("e2", iso(0.0)),
        ("e3", iso(0.0)),
        ("e4", iso(10.0)),
    )


def test_consolidate_defaults_affective_metadata_to_zero_without_episodes_fields(tmp_path):
    # PRESERVE: episodes without the fields aggregate to the zero defaults,
    # exactly as before the fields existed.
    clock, episodic, target, manager = consolidation_fixture(tmp_path)
    episodic.write([obs("e1", source="run-1", content="first")])
    manager.consolidate(["run-1"])
    record = manager.read("long_term", "run-1")[0]
    assert (record.salience, record.valence) == (0.0, 0.0)


def test_apply_reflection_carries_candidate_affective_metadata():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})

    def extractor(item):
        return [CandidateRecord(key="tone", value="warm", salience=0.75, valence=-0.25)]

    report = reflection_pass([{"id": "e1"}], [], extractor=extractor, now=TR)
    assert report.promoted[0].record.salience == 0.75
    assert report.promoted[0].record.valence == -0.25
    applied = manager.apply_reflection(report)
    assert applied.promoted == ("tone",)
    record = manager.read("long_term", "tone")[0]
    assert (record.salience, record.valence) == (0.75, -0.25)


def test_apply_reflection_merge_aggregates_affective_metadata():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    manager.save("long_term", [{
        "id": "ruta",
        "content": "El proyecto Alpha usa la ruta /srv/alpha/config.py.",
    }])
    current = [{
        "key": "ruta", "value": "/srv/alpha/config.py",
        "subject": "proyecto alpha",
        "content": "El proyecto Alpha usa la ruta /srv/alpha/config.py.",
        "timestamp": TR,
        "salience": 0.25, "valence": -0.25,
    }]
    episodes = [ref_episode("e1", [ref_obs(
        "ruta", "/srv/beta/config.py", subject="proyecto beta", timestamp=TR1,
        content="El proyecto Beta usa la ruta /srv/beta/config.py.",
    )])]
    # The episode observation carries its own affective metadata; the default
    # extractor reads the explicit fields and the pass aggregates them.
    episodes[0]["observations"][0]["salience"] = 0.75
    episodes[0]["observations"][0]["valence"] = 0.5
    report = reflection_pass(episodes, current, now=TR1)
    assert len(report.merged) == 1
    assert report.merged[0].record.salience == 0.75
    assert report.merged[0].record.valence == (-0.25 + 0.5) / 2
    manager.apply_reflection(report)
    record = manager.read("long_term", "ruta")[0]
    assert record.salience == 0.75
    assert record.valence == (-0.25 + 0.5) / 2


def test_apply_reflection_supersession_carries_candidate_values_and_retains_old():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    manager.save("long_term", [{"id": "lenguaje", "content": "El usuario trabaja con Python."}])
    current = [{
        "key": "lenguaje", "value": "Python",
        "content": "El usuario trabaja con Python.", "timestamp": TR,
        "salience": 0.9, "valence": 0.5,
    }]
    episodes = [ref_episode("e1", [ref_obs(
        "lenguaje", "TypeScript", timestamp=TR1,
        content="El usuario ha migrado a TypeScript.",
    )])]
    episodes[0]["observations"][0]["salience"] = 0.2
    episodes[0]["observations"][0]["valence"] = -0.5
    report = reflection_pass(episodes, current, now=TR1)
    assert len(report.superseded) == 1
    assert report.superseded[0].record.salience == 0.2
    assert report.superseded[0].record.valence == -0.5
    assert report.superseded[0].superseded.salience == 0.9
    assert report.superseded[0].superseded.valence == 0.5

    manager.apply_reflection(report)
    record = manager.read("long_term", "lenguaje")[0]
    assert (record.salience, record.valence) == (0.2, -0.5)
    closed = manager.history("long_term", "lenguaje")[0]
    assert (closed.salience, closed.valence) == (0.9, 0.5)


# --- source-monitoring provenance query (T39, S12) ---------------------------


def sources_fixture(tmp_path, clock=None):
    clock = clock if clock is not None else FakeClock(0.0)
    episodic = EpisodicMemoryAdapter(clock=clock)
    target = SpyPort("long_term")
    manager = MemoryManager(
        {"episodic": episodic, "long_term": target}, clock=clock
    )
    return clock, episodic, target, manager


def test_sources_for_reports_the_current_record_of_a_saved_key():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    record = obs("a", content="first")
    manager.save("short_term", [record])
    assert manager.sources_for("short_term", "a") == (
        SourceRecord(
            source="owner-ledger",  # the record carries no source of its own
            action="current",
            at=None,
            item_id="a",
            valid_from=None,
        ),
    )


def test_sources_for_carries_the_current_records_own_source_and_valid_from():
    target = SpyPort("short_term")
    manager = MemoryManager({"short_term": target})
    record = Observation(
        id="a", title="ta", content="ca", source="run-1",
        valid_from="2026-01-01T00:00:00+00:00",
    )
    manager.save("short_term", [record])
    assert manager.sources_for("short_term", "a") == (
        SourceRecord(
            source="run-1",
            action="current",
            at="2026-01-01T00:00:00+00:00",
            item_id="a",
            valid_from="2026-01-01T00:00:00+00:00",
        ),
    )


def test_sources_for_lists_consolidated_contributions_before_the_current_record(tmp_path):
    clock, episodic, target, manager = sources_fixture(tmp_path)
    episodic.write([obs("e1", source="run-1", content="first")])
    clock.advance(10.0)
    episodic.write([obs("e2", source="run-1", content="second")])
    manager.consolidate(["run-1"])
    record = manager.read("long_term", "run-1")[0]
    assert manager.sources_for("long_term", "run-1") == (
        SourceRecord(
            source="run-1", action="consolidated", at=iso(0.0),
            item_id="e1", valid_from=iso(0.0),
        ),
        SourceRecord(
            source="run-1", action="consolidated", at=iso(10.0),
            item_id="e2", valid_from=iso(10.0),
        ),
        SourceRecord(
            source="run-1", action="current", at=record.valid_from,
            item_id="run-1", valid_from=record.valid_from,
        ),
    )
    # The existing provenance() contract is untouched by the new query.
    assert manager.provenance("long_term", "run-1") == (
        ("e1", iso(0.0)),
        ("e2", iso(10.0)),
    )


def test_sources_for_puts_retained_superseded_records_first():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    manager.save("long_term", [{"id": "k", "content": "first"}])
    closed = Record(
        key="old-k", value="first", subject="run-1", timestamp=TR,
        deprecated=True, superseded_by="k", invalid_at=TR1,
    )
    new_record = Record(key="k", value="second", timestamp=TR1)
    report = ReflectionReport(superseded=(ReflectionEntry(
        key="k",
        candidate=CandidateRecord(key="k", value="second"),
        record=new_record,
        superseded=closed,
    ),))
    manager.apply_reflection(report)
    current = manager.read("long_term", "k")[0]
    assert manager.sources_for("long_term", "k") == (
        SourceRecord(
            source="run-1", action="superseded", at=iso(TR1),
            item_id="k", valid_from=iso(TR),
        ),
        SourceRecord(
            source=current.source or "owner-ledger", action="current",
            at=current.valid_from, item_id="k", valid_from=current.valid_from,
        ),
    )
    # The retained closed record is still served by the untouched history().
    assert manager.history("long_term", "k") == (closed,)


def test_sources_for_is_read_only_and_never_mutates(tmp_path):
    clock, episodic, target, manager = sources_fixture(tmp_path)
    episodic.write([obs("e1", source="run-1", content="first")])
    manager.consolidate(["run-1"])
    decisions_before = manager.decisions
    writes_before = list(target.write_calls)
    first = manager.sources_for("long_term", "run-1")
    second = manager.sources_for("long_term", "run-1")
    assert first == second
    assert manager.decisions == decisions_before
    assert target.write_calls == writes_before
    assert manager.read("long_term", "run-1") == manager.read("long_term", "run-1")


def test_sources_for_rejects_unknown_layers_and_keys_loudly():
    manager = MemoryManager({"short_term": SpyPort("short_term")})
    with pytest.raises(MemoryManagerError, match=r"gpu"):
        manager.sources_for("gpu", "a")
    with pytest.raises(MemoryManagerError, match=r"'missing'"):
        manager.sources_for("short_term", "missing")


def test_origin_chain_names_the_superseded_keys_then_the_current_key():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    manager.save("long_term", [{"id": "k", "content": "first"}])
    closed = Record(
        key="old-k", value="first", timestamp=TR,
        deprecated=True, superseded_by="k", invalid_at=TR1,
    )
    new_record = Record(key="k", value="second", timestamp=TR1)
    report = ReflectionReport(superseded=(ReflectionEntry(
        key="k",
        candidate=CandidateRecord(key="k", value="second"),
        record=new_record,
        superseded=closed,
    ),))
    manager.apply_reflection(report)
    assert manager.origin_chain("long_term", "k") == ("old-k", "k")
    # A key with no history chains to itself alone.
    manager.save("long_term", [{"id": "fresh", "content": "x"}])
    assert manager.origin_chain("long_term", "fresh") == ("fresh",)


def test_origin_chain_survives_a_delete_and_rejects_unknown_layers_and_keys():
    target = SpyPort("long_term")
    manager = MemoryManager({"long_term": target})
    manager.save("long_term", [{"id": "k", "content": "first"}])
    closed = Record(
        key="old-k", value="first", timestamp=TR,
        deprecated=True, superseded_by="k", invalid_at=TR1,
    )
    new_record = Record(key="k", value="second", timestamp=TR1)
    report = ReflectionReport(superseded=(ReflectionEntry(
        key="k",
        candidate=CandidateRecord(key="k", value="second"),
        record=new_record,
        superseded=closed,
    ),))
    manager.apply_reflection(report)
    assert manager.delete("long_term", "k") is True
    # The retained history still chains, even though the ledger owns nothing.
    assert manager.origin_chain("long_term", "k") == ("old-k",)
    assert manager.sources_for("long_term", "k")[0].action == "superseded"
    with pytest.raises(MemoryManagerError, match=r"gpu"):
        manager.origin_chain("gpu", "k")
    with pytest.raises(MemoryManagerError, match=r"'missing'"):
        manager.origin_chain("long_term", "missing")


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