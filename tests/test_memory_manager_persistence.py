"""Focused contract tests for the durable MemoryManager ledger (T46, S2).

Spec: ``odd/tasks/memory-os.md`` S2 -- the memory manager's ledger (records
ownership, history, provenance, decisions) survives restarts through an
explicit opt-in path, and is inert when no path is given.

Rules pinned here, through the public interface only:

* a manager without a path never creates a file and its behaviour is exactly
  the in-memory behaviour the existing suite pins (PRESERVE);
* with a path, the ledger state (records, history, provenance, decisions)
  loads at init from a versioned JSON document and persists atomically
  (temp file + ``os.replace``) after every mutating operation;
* a missing file starts an empty manager and the file is created on the first
  write (create-on-write): a read-only manager writes nothing;
* a corrupt file, an unknown version or a wrong shape raises a loud
  ``MemoryManagerError`` naming the file and the reason -- never a silent
  empty start that would lose data;
* restart fidelity: a new manager on the same path sees identical ``read``,
  ``history``, ``provenance``, ``sources_for``/``origin_chain``, ``decisions``,
  and consolidation/reflection idempotence holds across the restart because
  the already-recorded provenance survives;
* serialization is deterministic: two identical runs produce identical file
  bytes; the atomic write leaves no temp debris; inputs are never mutated and
  mapping-input parity is preserved.
"""

import json
import os
import sys
from datetime import datetime, timezone

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.memory.memory_stack as memory_stack  # noqa: E402
from memory_stack import EpisodicMemoryAdapter, Observation  # noqa: E402

import rhizoma.memory.memory_reflection as memory_reflection  # noqa: E402
from memory_reflection import (  # noqa: E402
    CandidateRecord,
    Record,
    ReflectionEntry,
    ReflectionReport,
    reflect as reflection_pass,
)

from memory_manager import (  # noqa: E402
    MemoryManager,
    MemoryManagerError,
    SkippedEntry,
)

TR = 1_700_000_000.0
TR1 = TR + 3600.0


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


def obs(id_, *, title=None, content="c", source="", tags=(), valid_from=None,
        salience=0.0, valence=0.0):
    return Observation(
        id=id_,
        title=title if title is not None else f"title-{id_}",
        content=content,
        source=source,
        tags=tags,
        valid_from=valid_from,
        salience=salience,
        valence=valence,
    )


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def ref_episode(id_, observations):
    return {"id": id_, "observations": observations}


def ref_obs(key, value, *, subject=None, timestamp=None, content=None):
    item = {"key": key, "value": value}
    if subject is not None:
        item["subject"] = subject
    if timestamp is not None:
        item["timestamp"] = timestamp
    if content is not None:
        item["content"] = content
    return item


def durable_manager(tmp_path, *, name="ledger.json", adapters=None, clock=None):
    """A manager with the opt-in ledger path under *tmp_path*."""
    path = tmp_path / name
    return MemoryManager(
        adapters if adapters is not None else {"short_term": SpyPort("short_term")},
        clock=clock,
        path=path,
    )


# --- inert without a path (PRESERVE) ---------------------------------------


def test_no_path_never_creates_a_file_and_behaviour_is_unchanged(tmp_path):
    # PRESERVE: the in-memory behaviour the existing suite pins holds exactly,
    # and a manager without a path drops no surprise file in the caller's dir.
    lines = []
    manager = MemoryManager(
        {"short_term": SpyPort("short_term")}, log=lines.append
    )
    assert manager.save("short_term", [obs("a", content="first")]) == 1
    manager.update("short_term", "a", obs("a", content="second"))
    assert manager.delete("short_term", "a") is True
    assert manager.delete("short_term", "a") is False
    assert manager.read("short_term", "a") == ()
    assert len(manager.decisions) == 4
    assert manager.decisions == tuple(lines)
    # Nothing anywhere in the caller's directory: no ledger, no temp file.
    assert list(tmp_path.iterdir()) == []


# --- construction and path validation --------------------------------------


@pytest.mark.parametrize("bad_path", ["", "   ", 5, object()])
def test_rejects_a_non_string_or_blank_ledger_path(bad_path):
    with pytest.raises(ValueError):
        MemoryManager({"short_term": SpyPort("short_term")}, path=bad_path)


def test_missing_file_starts_empty_and_the_file_is_created_on_first_write(tmp_path):
    manager = durable_manager(tmp_path)
    assert manager.layers == ("short_term",)
    assert manager.decisions == ()
    assert manager.read("short_term", "a") == ()
    # Create-on-write: constructing on a missing path writes nothing.
    assert not (tmp_path / "ledger.json").exists()
    manager.save("short_term", [obs("a")])
    assert (tmp_path / "ledger.json").exists()


# --- restart fidelity -------------------------------------------------------


def test_save_reload_restores_records_ownership_and_decisions(tmp_path):
    manager = durable_manager(tmp_path)
    record = obs(
        "a", source="run-1", tags=("t1", "t2"), valid_from="2026-01-01T00:00:00+00:00",
        salience=0.75, valence=-0.25,
    )
    manager.save("short_term", [record])
    decisions_before = manager.decisions

    reopened = durable_manager(tmp_path)
    assert reopened.read("short_term", "a") == manager.read("short_term", "a")
    restored = reopened.read("short_term", "a")[0]
    assert restored.salience == 0.75
    assert restored.valence == -0.25
    assert restored.source == "run-1"
    assert restored.tags == ("t1", "t2")
    assert restored.valid_from == "2026-01-01T00:00:00+00:00"
    assert reopened.decisions == decisions_before


def test_update_persists_across_restart(tmp_path):
    manager = durable_manager(tmp_path)
    manager.save("short_term", [obs("a", content="first")])
    manager.update("short_term", "a", obs("a", content="second", salience=0.25))
    decisions_before = manager.decisions

    reopened = durable_manager(tmp_path)
    restored = reopened.read("short_term", "a")[0]
    assert restored.content == "second"
    assert restored.salience == 0.25
    assert reopened.decisions == decisions_before


def test_delete_persists_across_restart(tmp_path):
    manager = durable_manager(tmp_path)
    manager.save("short_term", [obs("a"), obs("b")])
    assert manager.delete("short_term", "a") is True
    decisions_before = manager.decisions

    reopened = durable_manager(tmp_path)
    assert reopened.read("short_term", "a") == ()
    assert reopened.read("short_term", "b") == manager.read("short_term", "b")
    assert reopened.decisions == decisions_before
    # The deleted key can be saved again on the reopened ledger.
    assert reopened.save("short_term", [obs("a", content="reborn")]) == 1
    assert reopened.read("short_term", "a")[0].content == "reborn"


def test_consolidation_provenance_survives_restart_and_stays_idempotent(tmp_path):
    clock = FakeClock(0.0)
    source = EpisodicMemoryAdapter(clock=clock)
    target = SpyPort("long_term")
    manager = MemoryManager(
        {"episodic": source, "long_term": target}, clock=clock,
        path=tmp_path / "ledger.json",
    )
    source.write([obs("e1", source="run-1", content="first")])
    clock.advance(10.0)
    source.write([obs("e2", source="run-1", content="second")])
    first = manager.consolidate(["run-1"])
    assert first.promoted == ("run-1",)
    record = manager.read("long_term", "run-1")[0]
    provenance = manager.provenance("long_term", "run-1")
    assert provenance == (("e1", iso(0.0)), ("e2", iso(10.0)))
    decisions_before = manager.decisions

    # Restart: the episodic source is re-seeded with the same episodes (its
    # own durability is T47's job); the ledger's provenance must survive.
    source2_clock = FakeClock(0.0)
    source2 = EpisodicMemoryAdapter(clock=source2_clock)
    target2 = SpyPort("long_term")
    reopened = MemoryManager(
        {"episodic": source2, "long_term": target2}, clock=clock,
        path=tmp_path / "ledger.json",
    )
    source2.write([obs("e1", source="run-1", content="first")])
    source2_clock.advance(10.0)
    source2.write([obs("e2", source="run-1", content="second")])
    assert reopened.read("long_term", "run-1") == (record,)
    assert reopened.provenance("long_term", "run-1") == provenance
    assert reopened.decisions == decisions_before

    second = reopened.consolidate(["run-1"])
    assert second.promoted == ()
    assert second.merged == ()
    assert second.skipped == (SkippedEntry("run-1", "already-consolidated"),)
    assert target2.write_calls == []  # re-consolidating never duplicates
    assert reopened.read("long_term", "run-1") == (record,)
    assert reopened.sources_for("long_term", "run-1") == manager.sources_for(
        "long_term", "run-1"
    )


def test_apply_reflection_history_survives_restart_and_stays_idempotent(tmp_path):
    manager = durable_manager(
        tmp_path, adapters={"long_term": SpyPort("long_term")}
    )
    manager.save("long_term", [{"id": "model", "content": "llama"}])
    current = [{"key": "model", "value": "llama", "id": "model", "timestamp": TR}]
    episodes = [
        ref_episode("e1", [ref_obs("model", "qwen", timestamp=TR1)]),
        ref_episode("e2", [ref_obs("cache", "redis", timestamp=TR1)]),
    ]
    report = reflection_pass(episodes, current, now=TR1)
    assert len(report.promoted) == 1 and len(report.superseded) == 1

    first = manager.apply_reflection(report)
    assert first.counts["superseded"] == 1
    history_before = manager.history("long_term", "model")
    assert history_before  # the closed llama record is retained
    record_before = manager.read("long_term", "model")
    chain_before = manager.origin_chain("long_term", "model")

    reopened = durable_manager(
        tmp_path, adapters={"long_term": SpyPort("long_term")}
    )
    assert reopened.history("long_term", "model") == history_before
    assert reopened.read("long_term", "model") == record_before
    assert reopened.origin_chain("long_term", "model") == chain_before

    second = reopened.apply_reflection(report)
    assert second.counts == {
        "promoted": 0, "merged": 0, "superseded": 0, "skipped": 2, "flagged": 0,
    }
    assert all(reason == "already-applied" for _, reason in second.skipped)
    assert reopened.read("long_term", "model") == record_before
    assert reopened.history("long_term", "model") == history_before


def test_reflect_convenience_persists_across_restart(tmp_path):
    clock = FakeClock(TR)  # memory_reflection reads only positive epochs
    manager = MemoryManager(
        {"episodic": SpyPort("episodic"), "long_term": SpyPort("long_term")},
        clock=clock,
        path=tmp_path / "ledger.json",
    )
    manager.save("episodic", [obs(
        "e1", title="trace", content="El usuario trabaja con Python.", source="run-1",
    )])
    report, applied = manager.reflect()
    assert applied.counts["promoted"] == 1
    record_before = manager.read("long_term", "e1")

    reopened = MemoryManager(
        {"episodic": SpyPort("episodic"), "long_term": SpyPort("long_term")},
        clock=clock,
        path=tmp_path / "ledger.json",
    )
    assert reopened.read("long_term", "e1") == record_before
    # The episodic ledger record and the reflected tags both survived, so the
    # second pass recognises its own episode and skips it.
    report_again, applied_again = reopened.reflect()
    assert applied_again.counts["promoted"] == 0
    assert applied_again.counts["skipped"] == 1
    assert applied_again.skipped == (("e1", "already-reflected"),)
    assert reopened.read("long_term", "e1") == record_before


# --- loud failures: corrupt, unknown version, wrong shape -------------------


def write_raw(tmp_path, text):
    path = tmp_path / "ledger.json"
    path.write_text(text, encoding="utf-8")
    return path


def test_corrupt_json_raises_loudly_naming_file_and_reason(tmp_path):
    path = write_raw(tmp_path, "{ this is not json")
    with pytest.raises(MemoryManagerError) as excinfo:
        durable_manager(tmp_path)
    message = str(excinfo.value)
    assert message.startswith(
        f"memory ledger file {str(path)!r} is not valid JSON"
    )


def test_unknown_version_raises_loudly_naming_file_and_version(tmp_path):
    path = write_raw(tmp_path, json.dumps({
        "version": 2, "records": {}, "history": {}, "provenance": [],
        "decisions": [],
    }))
    with pytest.raises(MemoryManagerError) as excinfo:
        durable_manager(tmp_path)
    message = str(excinfo.value)
    assert message.startswith(
        f"memory ledger file {str(path)!r} has unsupported version 2"
    )
    assert "version 1" in message


@pytest.mark.parametrize(
    "payload",
    [
        {"version": 1, "history": {}, "provenance": [], "decisions": []},  # no records
        {"version": 1, "records": {}, "provenance": [], "decisions": []},  # no history
        {"version": 1, "records": {}, "history": {}, "decisions": []},  # no provenance
        {"version": 1, "records": {}, "history": {}, "provenance": []},  # no decisions
        {"version": 1, "records": [], "history": {}, "provenance": [], "decisions": []},
        {"version": 1, "records": {}, "history": "nope", "provenance": [], "decisions": []},
        {"version": 1, "records": {}, "history": {}, "provenance": "nope", "decisions": []},
        {"version": 1, "records": {}, "history": {}, "provenance": [], "decisions": "nope"},
        {"version": 1, "records": {"short_term": "nope"}, "history": {},
         "provenance": [], "decisions": []},
        {"version": 1, "records": {"short_term": {"a": "not-a-row"}}, "history": {},
         "provenance": [], "decisions": []},
        {"version": 1, "records": {"short_term": {"a": {"id": "b", "title": "t",
         "content": "c"}}}, "history": {}, "provenance": [], "decisions": []},
        {"version": 1, "records": {}, "history": {"short_term": {"a": "nope"}},
         "provenance": [], "decisions": []},
        {"version": 1, "records": {}, "history": {"short_term": {"a": [{"key": 5}]}},
         "provenance": [], "decisions": []},
        {"version": 1, "records": {}, "history": {}, "provenance": ["nope"],
         "decisions": []},
        {"version": 1, "records": {}, "history": {}, "provenance": [["a", "b", "c"]],
         "decisions": []},
        {"version": 1, "records": {}, "history": {}, "provenance": [[5, "b", []]],
         "decisions": []},
        {"version": 1, "records": {}, "history": {}, "provenance": [],
         "decisions": ["ok", 5]},
    ],
)
def test_wrong_shape_raises_loudly_naming_file_and_reason(tmp_path, payload):
    path = write_raw(tmp_path, json.dumps(payload))
    with pytest.raises(MemoryManagerError) as excinfo:
        durable_manager(tmp_path)
    message = str(excinfo.value)
    assert message.startswith(f"memory ledger file {str(path)!r}")
    assert "shape" in message or "unusable" in message or "holds state" in message


def test_ledger_for_an_uncomposed_layer_raises_loudly(tmp_path):
    manager = durable_manager(
        tmp_path, adapters={"short_term": SpyPort("short_term")}
    )
    manager.save("short_term", [obs("a")])
    # A manager that does not compose the layer the ledger holds must refuse
    # loudly instead of silently starting empty.
    with pytest.raises(MemoryManagerError) as excinfo:
        MemoryManager(
            {"working": SpyPort("working")}, path=tmp_path / "ledger.json"
        )
    assert "short_term" in str(excinfo.value)


# --- read-only operations write nothing --------------------------------------


def test_read_only_operations_never_write(tmp_path):
    path = tmp_path / "ledger.json"
    manager = MemoryManager(
        {"short_term": SpyPort("short_term")}, path=path
    )
    manager.save("short_term", [obs("a", source="run-1")])
    bytes_after_write = path.read_bytes()

    # Every read-only surface: no byte changes, no new file, no temp debris.
    manager.read("short_term", "a")
    manager.read("short_term", "missing")
    manager.history("short_term", "a")
    manager.provenance("short_term", "a")
    manager.sources_for("short_term", "a")
    manager.origin_chain("short_term", "a")
    _ = manager.layers
    _ = manager.decisions
    assert path.read_bytes() == bytes_after_write
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ledger.json"]

    # A read-only manager on a missing path writes nothing at all.
    empty = MemoryManager({"short_term": SpyPort("short_term")}, path=tmp_path / "other.json")
    empty.read("short_term", "a")
    empty.history("short_term", "a")
    empty.provenance("short_term", "a")
    assert not (tmp_path / "other.json").exists()


# --- determinism and atomicity ----------------------------------------------


def test_two_identical_runs_produce_identical_file_bytes(tmp_path):
    def run(dir_path):
        manager = MemoryManager(
            {"short_term": SpyPort("short_term")},
            path=dir_path / "ledger.json",
        )
        manager.save("short_term", [obs("b", salience=0.5), obs("a", valence=-0.5)])
        manager.update("short_term", "a", obs("a", valence=0.25))
        manager.delete("short_term", "missing")
        return (dir_path / "ledger.json").read_bytes()

    first = run(tmp_path / "run-one")
    second = run(tmp_path / "run-two")
    assert first == second
    assert json.loads(first)["version"] == 1


def test_the_document_carries_the_versioned_ledger_sections(tmp_path):
    manager = durable_manager(tmp_path)
    manager.save("short_term", [obs("a")])
    document = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert document["version"] == 1
    assert set(document) == {"version", "records", "history", "provenance", "decisions"}
    assert document["records"]["short_term"]["a"]["id"] == "a"
    assert document["decisions"] == list(manager.decisions)


def test_the_atomic_write_leaves_no_temp_debris(tmp_path):
    manager = durable_manager(tmp_path)
    manager.save("short_term", [obs("a")])
    manager.update("short_term", "a", obs("a", content="x"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ledger.json"]


# --- input hygiene ------------------------------------------------------------


def test_save_never_mutates_its_inputs(tmp_path):
    manager = durable_manager(tmp_path)
    records = [obs("a"), obs("b")]
    snapshot = list(records)
    manager.save("short_term", records)
    assert records == snapshot
    assert all(original is kept for original, kept in zip(snapshot, records))

    mapping = {"id": "m1", "content": "text", "tags": ["t1"]}
    mapping_snapshot = dict(mapping)
    manager.save("short_term", [mapping])
    assert mapping == mapping_snapshot
    record = manager.read("short_term", "m1")[0]
    assert record.tags == ("t1",)  # the stored record is a separate value


def test_mapping_input_parity_survives_restart(tmp_path):
    manager = durable_manager(tmp_path)
    manager.save("short_term", [{"id": "m1", "content": "text", "salience": 0.5}])
    before = manager.read("short_term", "m1")[0]

    reopened = durable_manager(tmp_path)
    after = reopened.read("short_term", "m1")[0]
    assert after == before
    assert (after.id, after.title, after.content) == ("m1", "m1", "text")
    assert after.salience == 0.5