"""Focused contract tests for episodic persistence and restart handoff (T47, S3).

Spec: ``odd/tasks/memory-os.md`` S3 -- episodic persistence and handoff so
consolidation survives restarts: the episodic adapter can opt into a durable
versioned JSON document at an explicit path, inert (no file ever created) when
no path is given, so ``MemoryManager(consolidate)`` works across a process
restart without manually re-seeding episodes.

Rules pinned here, through the public interface only:

* without a path the adapter is exactly the in-memory adapter it was before:
  no file is ever created and every existing behaviour is byte-identical
  (PRESERVE);
* with a path, episodes persist as a versioned JSON document
  (``{"version": 1, "episodes": [...]}``), serialized deterministically
  (sorted keys, stable order) and written atomically (temp file plus
  ``os.replace``), created only on a non-empty write (create-on-write: a
  read-only construct writes nothing);
* load replaces the in-memory log with exactly the document's episodes, in
  document order; new writes append after them and entries are never deleted
  (append-only union/order rule);
* a missing file starts an empty adapter; a corrupt file, an unknown version
  or a wrong shape raises a loud ``ValueError`` naming the file and the
  reason -- never a silent empty start that would lose episodes;
* loaded observations follow the same validation rules as live writes;
* restart handoff: a path-backed episodic adapter plus a path-backed manager
  ledger produce the same consolidation result after a restart as before --
  no duplicate records, provenance idempotence holds, target writes match --
  without re-seeding episodes.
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

from memory_stack import (  # noqa: E402
    EpisodicMemoryAdapter,
    Observation,
)

from memory_manager import (  # noqa: E402
    MemoryManager,
    SkippedEntry,
)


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


def write_raw(tmp_path, payload, *, name="episodes.json"):
    path = tmp_path / name
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# --- inert without a path (PRESERVE) ---------------------------------------


def test_episodic_without_a_path_never_creates_a_file(tmp_path):
    # PRESERVE: the in-memory behaviour the existing suite pins holds exactly,
    # and an adapter without a path drops no surprise file in the caller's dir.
    clock = FakeClock(0.0)
    episodic = EpisodicMemoryAdapter(clock=clock)
    assert episodic.path is None
    episodic.write([obs("e1", source="run-1", content="first")])
    clock.advance(10.0)
    episodic.write([obs("e2", source="run-1", content="second")])
    assert [e.id for e in episodic.read("run-1")] == ["e2", "e1"]
    assert list(tmp_path.iterdir()) == []


def test_episodic_in_memory_behaviour_is_unchanged(tmp_path):
    # PRESERVE: every documented in-memory rule holds with no path -- the
    # clock stamps untampered episodes, an explicit valid_from is kept, reads
    # are newest-first per source, a non-string key is a loud ValueError, the
    # write count is the batch size, and the name is the adapter's own.
    clock = FakeClock(5.0)
    episodic = EpisodicMemoryAdapter(clock=clock)
    assert episodic.name == "episodic"
    stamped = obs("e1", source="run-1", content="stamped")
    explicit = obs(
        "e2", source="run-1", content="explicit",
        valid_from="2026-01-01T00:00:00+00:00",
    )
    assert episodic.write([stamped, explicit]) == 2
    read = episodic.read("run-1")
    assert [e.id for e in read] == ["e2", "e1"]  # newest-first
    assert read[1].valid_from == iso(5.0)  # the clock stamped the untampered one
    assert read[0].valid_from == "2026-01-01T00:00:00+00:00"  # kept its own
    assert episodic.write([]) == 0
    with pytest.raises(ValueError, match=r"episodic read needs a string key"):
        episodic.read(5)
    # Positional and keyword construction stay compatible.
    assert EpisodicMemoryAdapter("mem").name == "mem"
    assert EpisodicMemoryAdapter(clock=FakeClock(1.0)).name == "episodic"
    with pytest.raises(ValueError, match=r"episodic memory clock must be a callable"):
        EpisodicMemoryAdapter(clock=42)
    assert list(tmp_path.iterdir()) == []


# --- construction and path validation --------------------------------------


@pytest.mark.parametrize("bad_path", ["", "   ", 5, object()])
def test_rejects_a_non_string_or_blank_episodic_path(bad_path):
    with pytest.raises(ValueError):
        EpisodicMemoryAdapter(path=bad_path)


def test_missing_file_starts_empty_and_the_file_is_created_on_first_write(tmp_path):
    path = tmp_path / "episodes.json"
    episodic = EpisodicMemoryAdapter(path=path)
    assert episodic.path == path
    assert episodic.read("run-1") == ()
    # Create-on-write: constructing on a missing path writes nothing, and an
    # empty write batch writes nothing either.
    assert not path.exists()
    assert episodic.write([]) == 0
    assert not path.exists()
    episodic.write([obs("e1", source="run-1")])
    assert path.exists()


# --- restart fidelity -------------------------------------------------------


def test_round_trip_restores_every_observation_field(tmp_path):
    path = tmp_path / "episodes.json"
    clock = FakeClock(0.0)
    writer = EpisodicMemoryAdapter(clock=clock, path=path)
    rich = obs(
        "e1", title="Trace", content="El usuario trabaja con Python.",
        source="run-1", tags=("t1", "t2"),
        valid_from="2026-01-01T00:00:00+00:00", salience=0.75, valence=-0.25,
    )
    writer.write([rich])
    clock.advance(10.0)
    writer.write([obs("e2", source="run-1", content="second")])
    before = writer.read("run-1")  # newest-first: e2, e1

    reopened = EpisodicMemoryAdapter(clock=FakeClock(999.0), path=path)
    after = reopened.read("run-1")
    assert after == before
    assert len(after) == 2
    # Every Observation field round-trips exactly, including the stamped one.
    e2, e1 = after
    assert (e1.id, e1.title, e1.content) == ("e1", "Trace", "El usuario trabaja con Python.")
    assert e1.source == "run-1"
    assert e1.tags == ("t1", "t2")
    assert e1.valid_from == "2026-01-01T00:00:00+00:00"
    assert e1.salience == 0.75
    assert e1.valence == -0.25
    assert (e2.id, e2.content, e2.source) == ("e2", "second", "run-1")
    assert e2.valid_from == iso(10.0)  # the clock stamp survived, not re-stamped


def test_append_only_order_and_stamping_survive_restart(tmp_path):
    path = tmp_path / "episodes.json"
    clock = FakeClock(0.0)
    writer = EpisodicMemoryAdapter(clock=clock, path=path)
    writer.write([obs("e1", source="run-1", content="first")])
    clock.advance(10.0)
    writer.write([obs("e2", source="run-1", content="second")])

    # Restart: the reopened adapter loads the log and keeps appending after it.
    reopened = EpisodicMemoryAdapter(clock=FakeClock(20.0), path=path)
    assert reopened.write([obs("e3", source="run-1", content="third")]) == 1
    read = reopened.read("run-1")
    assert [e.id for e in read] == ["e3", "e2", "e1"]  # newest-first
    assert [e.valid_from for e in read] == [iso(20.0), iso(10.0), iso(0.0)]
    # Append-only: the document holds every episode, never a deleted one.
    document = json.loads(path.read_text(encoding="utf-8"))
    assert [row["id"] for row in document["episodes"]] == ["e1", "e2", "e3"]


# --- loud failures: corrupt, unknown version, wrong shape -------------------


def test_corrupt_json_raises_loudly_naming_file_and_reason(tmp_path):
    path = write_raw(tmp_path, "{ this is not json")
    with pytest.raises(ValueError) as excinfo:
        EpisodicMemoryAdapter(path=path)
    assert str(excinfo.value).startswith(
        f"episodic memory file {str(path)!r} is not valid JSON"
    )


def test_unknown_version_raises_loudly_naming_file_and_version(tmp_path):
    path = write_raw(tmp_path, {"version": 2, "episodes": []})
    with pytest.raises(ValueError) as excinfo:
        EpisodicMemoryAdapter(path=path)
    message = str(excinfo.value)
    assert message.startswith(
        f"episodic memory file {str(path)!r} has unsupported version 2"
    )
    assert "version 1" in message


@pytest.mark.parametrize(
    "payload",
    [
        [],  # top level not an object
        "nope",  # top level a string
        {"version": 1},  # missing episodes section
        {"version": 1, "episodes": {}},  # episodes not an array
        {"version": 1, "episodes": "nope"},
        {"version": 1, "episodes": ["not-a-row"]},  # unusable episode row
        {"version": 1, "episodes": [{"id": "e1", "title": "t"}]},  # no content
        {"version": 1, "episodes": [{"id": 5, "title": "t", "content": "c"}]},
        {"version": 1, "episodes": [{"id": "e1", "title": "t", "content": "c",
         "salience": 1.5}]},  # affective out of range, as live writes refuse
        {"version": 1, "episodes": [{"id": "e1", "title": "t", "content": "c",
         "salience": "0.5"}]},  # affective not a number
        {"version": 1, "episodes": [{"id": "e1", "title": "t", "content": "c",
         "tags": "nope"}]},  # tags not a list
    ],
)
def test_wrong_shape_raises_loudly_never_silently_empty(tmp_path, payload):
    path = write_raw(tmp_path, payload)
    with pytest.raises(ValueError) as excinfo:
        EpisodicMemoryAdapter(path=path)
    message = str(excinfo.value)
    assert message.startswith(f"episodic memory file {str(path)!r}")
    assert "shape" in message or "unusable" in message


def test_validation_on_load_follows_the_live_write_rules(tmp_path):
    # The one interpretation of the ranges: an out-of-range salience that a
    # live write refuses is refused on load too, with the same rule.
    with pytest.raises(ValueError, match=r"Observation salience must be within"):
        EpisodicMemoryAdapter().write([obs("e1", source="run-1", salience=1.5)])
    path = write_raw(tmp_path, {
        "version": 1,
        "episodes": [{"id": "e1", "title": "t", "content": "c", "source": "run-1",
                      "tags": [], "valid_from": None, "salience": 1.5,
                      "valence": 0.0}],
    })
    with pytest.raises(ValueError) as excinfo:
        EpisodicMemoryAdapter(path=path)
    assert str(excinfo.value).startswith(f"episodic memory file {str(path)!r}")
    assert "unusable" in str(excinfo.value)


# --- determinism, atomicity and the document shape --------------------------


def test_two_identical_runs_produce_identical_file_bytes(tmp_path):
    def run(dir_path):
        path = dir_path / "episodes.json"
        clock = FakeClock(0.0)
        episodic = EpisodicMemoryAdapter(clock=clock, path=path)
        episodic.write([obs("b", source="run-1", salience=0.5),
                        obs("a", source="run-1", valence=-0.5)])
        clock.advance(10.0)
        episodic.write([obs("c", source="run-2")])
        return path.read_bytes()

    first = run(tmp_path / "run-one")
    second = run(tmp_path / "run-two")
    assert first == second
    assert json.loads(first)["version"] == 1


def test_the_atomic_write_leaves_no_temp_debris(tmp_path):
    path = tmp_path / "episodes.json"
    clock = FakeClock(0.0)
    episodic = EpisodicMemoryAdapter(clock=clock, path=path)
    for index in range(5):
        clock.advance(1.0)
        episodic.write([obs(f"e{index}", source="run-1")])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["episodes.json"]


def test_the_document_carries_the_versioned_shape(tmp_path):
    path = tmp_path / "episodes.json"
    episodic = EpisodicMemoryAdapter(clock=FakeClock(3.0), path=path)
    episodic.write([obs("e1", source="run-1", tags=("t1",))])
    document = json.loads(path.read_text(encoding="utf-8"))
    assert set(document) == {"version", "episodes"}
    assert document["version"] == 1
    (row,) = document["episodes"]
    assert set(row) == {
        "id", "title", "content", "source", "tags", "valid_from",
        "salience", "valence",
    }
    assert row["id"] == "e1"
    assert row["tags"] == ["t1"]
    assert row["valid_from"] == iso(3.0)


# --- integration: consolidation survives a restart (S3 handoff) ------------


def test_consolidation_survives_a_restart_without_re_seeding(tmp_path):
    episodes_path = tmp_path / "episodes.json"
    ledger_path = tmp_path / "ledger.json"
    clock = FakeClock(0.0)
    episodic = EpisodicMemoryAdapter(clock=clock, path=episodes_path)
    target = SpyPort("long_term")
    manager = MemoryManager(
        {"episodic": episodic, "long_term": target}, clock=clock,
        path=ledger_path,
    )
    episodic.write([obs("e1", source="run-1", content="first")])
    clock.advance(10.0)
    episodic.write([obs("e2", source="run-1", content="second")])
    first = manager.consolidate(["run-1"])
    assert first.promoted == ("run-1",)
    record = manager.read("long_term", "run-1")[0]
    provenance = manager.provenance("long_term", "run-1")
    assert provenance == (("e1", iso(0.0)), ("e2", iso(10.0)))
    decisions_before = manager.decisions
    sources_before = manager.sources_for("long_term", "run-1")
    episodes_before = episodic.read("run-1")

    # Restart: a brand-new episodic adapter and a brand-new manager on the
    # same paths, WITHOUT re-seeding any episode.
    clock2 = FakeClock(0.0)
    episodic2 = EpisodicMemoryAdapter(clock=clock2, path=episodes_path)
    target2 = SpyPort("long_term")
    reopened = MemoryManager(
        {"episodic": episodic2, "long_term": target2}, clock=clock2,
        path=ledger_path,
    )
    # Episode handoff: the log survives verbatim, newest-first.
    assert episodic2.read("run-1") == episodes_before
    # Ledger handoff: record, provenance, decisions and source evidence match.
    assert reopened.read("long_term", "run-1") == (record,)
    assert reopened.provenance("long_term", "run-1") == provenance
    assert reopened.decisions == decisions_before
    assert reopened.sources_for("long_term", "run-1") == sources_before

    # Provenance idempotence across the restart: consolidating the same
    # episodes again duplicates nothing and writes nothing to the target.
    second = reopened.consolidate(["run-1"])
    assert second.promoted == ()
    assert second.merged == ()
    assert second.skipped == (SkippedEntry("run-1", "already-consolidated"),)
    assert target2.write_calls == []  # duplicate consolidation count: 0
    assert reopened.read("long_term", "run-1") == (record,)

    # And the handoff keeps working forward: a new episode after the restart
    # merges into the surviving record, oldest first, with the earliest stamp.
    episodic2.write([obs("e3", source="run-1", content="third")])
    third = reopened.consolidate(["run-1"])
    assert third.promoted == ()
    assert third.merged == ("run-1",)
    merged = reopened.read("long_term", "run-1")[0]
    assert merged.content == "first\nsecond\nthird"
    assert merged.valid_from == iso(0.0)
    assert set(merged.tags) >= {"e1", "e2", "e3"}
    assert len(target2.write_calls) == 1
    assert reopened.provenance("long_term", "run-1") == (
        ("e1", iso(0.0)), ("e2", iso(10.0)), ("e3", iso(0.0)),
    )