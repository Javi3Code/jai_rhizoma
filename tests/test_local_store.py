"""Focused contract tests for the opt-in local persistence piece (E9, S18).

Spec: ``odd/tasks/product-evolution.md`` E9 (S18, S15, S23(e), S7) -- Rhizoma
offers its own opt-in local persistence adapter shaped as the shipped
structural ``MemoryPort`` (stdlib ``sqlite3``, no dependency, inert by
default), so Engram stays the system of record for every non-opting host.

Rules pinned here, through the public interface only:

* ``LocalStore`` is a structural ``MemoryPort``: ``name``, ``read(key) ->
  tuple``, ``write(items) -> int``, no base class, and it registers through
  ``memory_stack.register_adapter`` like any other adapter;
* importing the module and constructing the store registers nothing and
  writes nothing: the default registry stays empty, no file is created on
  import, on construction or on an empty write (create-on-write);
* observations round-trip through one sqlite database at an explicit path,
  with the schema version in ``PRAGMA user_version``; opening a file with an
  unknown version refuses loudly with the documented exact message;
* writes are idempotent: an item whose key already exists updates it
  deterministically (``created_at`` preserved, ``updated_at`` from the
  injectable clock), ``write`` returns the accepted count and ``read`` a
  tuple; input items are never mutated;
* metadata is stored as canonical JSON (sorted keys, deterministic bytes)
  regardless of the input key order, and provenance fields ride along as
  metadata;
* a numeric vector is stored as a compact float32 little-endian ``struct``
  blob (S23(e)), round-trips exact to float32 precision and is smaller than
  the JSON encoding of the same vector;
* ``stats``/``verify``/``compact``/``backup``/``reset`` mirror the shipped
  maintenance surfaces: structured results on a healthy store, read-only ops
  never write, ``backup`` copies through the sqlite3 backup API without
  mutating the source, ``reset`` is destructive only after an explicit
  ``confirm=True``;
* ``restore`` is the counterpart of ``backup`` (S3): it validates the backup
  first -- exists, readable sqlite, ``SCHEMA_VERSION`` in ``PRAGMA
  user_version``, the ``observations`` table, ``integrity_check`` -- replaces
  the store contents atomically (temp sibling + ``os.replace``), drops the
  stale WAL/SHM siblings, and refuses a missing, corrupt or unknown/older
  version backup loudly, leaving the store untouched; stats/verify still
  work after a restore;
* ``delete(key)`` is the per-key mutator (S2, the remember-undo primitive):
  it removes the row(s) stored under one key, a missing key is a safe no-op
  (``removed=0``, never a raise), a missing store file creates nothing, and
  the loud version gate applies like every other mutator;
* two stores on different paths never interfere.
"""

import contextlib
import json
import os
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import local_store  # noqa: E402
import rhizoma.memory.memory_stack as memory_stack  # noqa: E402
from local_store import (  # noqa: E402
    RESET_REFUSAL_MESSAGE,
    SCHEMA_VERSION,
    LocalStore,
)
from memory_stack import (  # noqa: E402
    MemoryPort,
    Observation,
    register_adapter,
    resolve_adapter,
)


# --- helpers --------------------------------------------------------------


class FakeClock:
    """A pinned clock: any zero-argument callable returning POSIX seconds."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


OBS = Observation(
    id="alpha",
    title="Alpha",
    content="first memory",
    source="test",
    tags=("x", "y"),
    valid_from="2026-12-19T00:00:00+00:00",
    salience=0.75,
    valence=-0.5,
)


@contextlib.contextmanager
def _open_ro(path):
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        yield conn
    finally:
        conn.close()


def _dump_rows(path):
    """Every stored row, in key order -- the determinism evidence."""
    with _open_ro(path) as conn:
        return conn.execute(
            "SELECT * FROM observations ORDER BY key"
        ).fetchall()


def _column(path, key, column):
    with _open_ro(path) as conn:
        row = conn.execute(
            "SELECT {} FROM observations WHERE key = ?".format(column), (key,)
        ).fetchone()
    return row[0]


# --- structural MemoryPort conformance ------------------------------------


def test_local_store_is_a_structural_memory_port():
    store = LocalStore("/tmp/unused-pin-only")
    assert isinstance(store, MemoryPort)
    assert store.name == "local"
    assert store.path == Path("/tmp/unused-pin-only")
    # The port contract's return shapes, exactly as the shipped adapters:
    # write returns the accepted count, read returns a tuple.
    assert store.read("missing") == ()
    assert isinstance(store.read("missing"), tuple)


def test_local_store_registers_through_the_shipped_registry(monkeypatch):
    # An isolated registry: the pin must not leak "local" into other suites'
    # registry expectations.
    monkeypatch.setattr(memory_stack, "ADAPTERS", {})
    store = LocalStore("/tmp/unused-pin-only")
    assert register_adapter("local", store) is None
    assert resolve_adapter("local") is store
    # The registry normalizes names, exactly like every other adapter.
    assert resolve_adapter(" LOCAL ") is store
    with pytest.raises(ValueError, match=r"local"):
        register_adapter("local", LocalStore("/tmp/unused-pin-only-2"))


# --- import and construction inertness ------------------------------------


def test_importing_local_store_leaves_the_default_registry_empty_and_writes_nothing(tmp_path):
    script = (
        "import sys\n"
        "import memory_stack, local_store\n"
        "assert memory_stack.ADAPTERS == {}, memory_stack.ADAPTERS\n"
        "assert 'local' not in memory_stack.ADAPTERS\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env={"PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
    assert completed.stderr == ""
    # Importing wrote nothing at all into the working directory.
    assert list(tmp_path.iterdir()) == []


def test_construction_and_empty_write_create_nothing(tmp_path):
    target = tmp_path / "store.sqlite3"
    store = LocalStore(target)
    assert store.read("k") == ()
    assert not target.exists()
    assert store.write([]) == 0
    assert not target.exists()
    # Maintenance reads on a missing store never create the file either.
    stats = store.stats()
    assert stats.present is False
    assert stats.rows == 0
    assert not target.exists()
    verify = store.verify()
    assert verify.valid is True
    assert verify.rows == 0
    assert not target.exists()


# --- round-trip and the port contract --------------------------------------


def test_write_round_trips_every_observation_field(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    assert store.write([OBS]) == 1
    (observed,) = store.read("alpha")
    assert observed == OBS
    assert observed.tags == ("x", "y")
    assert (observed.salience, observed.valence) == (0.75, -0.5)
    # A second store on the same path reads the same record back.
    reopened = LocalStore(tmp_path / "store.sqlite3")
    assert reopened.read("alpha") == (OBS,)


def test_write_returns_the_accepted_count_and_empty_writes_are_noops(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    store.write([OBS])
    store2 = LocalStore(tmp_path / "store2.sqlite3")
    assert store2.write([]) == 0
    assert not (tmp_path / "store2.sqlite3").exists()
    assert store2.write([OBS]) == 1
    assert store2.write([OBS]) == 1  # idempotent: same count, same single row
    assert store2.stats().rows == 1


def test_duplicate_keys_in_one_batch_are_refused_and_touch_nothing(tmp_path):
    target = tmp_path / "store.sqlite3"
    store = LocalStore(target)
    variant = Observation(id="alpha", title="Alpha", content="other")
    with pytest.raises(ValueError, match=r"duplicate key 'alpha'"):
        store.write([OBS, variant])
    assert not target.exists()
    store.write([OBS])
    with pytest.raises(ValueError, match=r"duplicate key 'alpha'"):
        store.write([OBS, variant])
    assert store.stats().rows == 1


def test_idempotent_write_updates_in_place_with_clock_derived_timestamps(tmp_path):
    clock = FakeClock(1000.0)
    store = LocalStore(tmp_path / "store.sqlite3", clock=clock)
    store.write([OBS])
    created_first = _column(tmp_path / "store.sqlite3", "alpha", "created_at")
    updated_first = _column(tmp_path / "store.sqlite3", "alpha", "updated_at")
    assert created_first == updated_first
    updated = Observation(id="alpha", title="Alpha", content="second version")
    clock.advance(60.0)
    assert store.write([updated]) == 1
    path = tmp_path / "store.sqlite3"
    assert _column(path, "alpha", "created_at") == created_first  # preserved
    assert _column(path, "alpha", "updated_at") != updated_first  # advanced
    assert store.stats().rows == 1
    (observed,) = store.read("alpha")
    assert observed.content == "second version"
    assert observed.id == "alpha"


def test_input_items_are_never_mutated(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    mapping = {
        "id": "beta",
        "title": "Beta",
        "content": "mapping item",
        "source": "test",
        "tags": ["t"],
        "valid_from": None,
        "salience": 0.5,
        "valence": 0.0,
        "vector": [0.5, -0.5],
        "provenance": {"origin": "unit-test"},
    }
    snapshot = json.loads(json.dumps({k: v for k, v in mapping.items() if k != "vector"}))
    before = dict(mapping)
    store.write([mapping])
    assert mapping == before  # the caller's mapping is untouched
    (observed,) = store.read("beta")
    assert observed.id == "beta"
    assert observed.title == "Beta"
    assert observed.tags == ("t",)
    assert mapping["provenance"] == {"origin": "unit-test"}


# --- validation refusals (all-or-nothing) -----------------------------------


def test_write_rejects_bad_items_loudly_and_a_rejected_batch_writes_nothing(tmp_path):
    target = tmp_path / "store.sqlite3"
    store = LocalStore(target)
    with pytest.raises(ValueError, match=r"Observation or a mapping"):
        store.write([42])
    with pytest.raises(ValueError, match=r"record id must be a non-empty string"):
        store.write([{"id": "", "title": "t", "content": "c"}])
    with pytest.raises(ValueError, match=r"record content must be a non-empty string"):
        store.write([{"id": "x", "title": "t", "content": "  "}])
    with pytest.raises(ValueError, match=r"tags must be a list or tuple"):
        store.write([{"id": "x", "title": "t", "content": "c", "tags": "not-a-list"}])
    with pytest.raises(ValueError, match=r"vector for key 'x' must be a non-empty"):
        store.write([{"id": "x", "title": "t", "content": "c", "vector": []}])
    with pytest.raises(ValueError, match=r"vector for key 'x' must be a non-empty"):
        store.write([{"id": "x", "title": "t", "content": "c", "vector": [0.5, True]}])
    with pytest.raises(ValueError, match=r"Observation salience must be"):
        store.write([{"id": "x", "title": "t", "content": "c", "salience": 5.0}])
    with pytest.raises(ValueError, match=r"metadata for key 'x' must be JSON-serializable"):
        store.write([{"id": "x", "title": "t", "content": "c", "extra": object()}])
    # Every rejection happened before any write: the store was never created.
    assert not target.exists()
    assert store.read("x") == ()


def test_read_needs_a_string_key(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    store.write([OBS])
    with pytest.raises(ValueError, match=r"read needs a string key"):
        store.read(5)


def test_path_must_be_a_non_empty_string_or_path():
    with pytest.raises(ValueError, match=r"non-empty string or Path"):
        LocalStore("")
    with pytest.raises(ValueError, match=r"non-empty string or Path"):
        LocalStore("   ")
    with pytest.raises(ValueError, match=r"non-empty string or Path"):
        LocalStore(5)


# --- metadata canonical JSON -------------------------------------------------


def test_metadata_is_canonical_json_regardless_of_input_key_order(tmp_path):
    path = tmp_path / "store.sqlite3"
    first = LocalStore(path, clock=FakeClock(1.0))
    second = LocalStore(tmp_path / "store2.sqlite3", clock=FakeClock(1.0))
    item_a = {
        "id": "k",
        "title": "t",
        "content": "c",
        "provenance": {"b": 2, "a": 1},
        "layer": "long_term",
    }
    item_b = {
        "id": "k",
        "title": "t",
        "content": "c",
        "layer": "long_term",
        "provenance": {"a": 1, "b": 2},
    }
    first.write([item_a])
    second.write([item_b])
    assert _column(path, "k", "metadata") == _column(
        tmp_path / "store2.sqlite3", "k", "metadata"
    )
    stored = json.loads(_column(path, "k", "metadata"))
    assert stored == {"layer": "long_term", "provenance": {"a": 1, "b": 2}}
    # The canonical bytes list the keys in sorted order.
    raw = _column(path, "k", "metadata")
    assert raw.index('"layer"') < raw.index('"provenance"')
    assert first.metadata("k") == {"layer": "long_term", "provenance": {"a": 1, "b": 2}}
    # An Observation item carries no extra metadata: the canonical empty object.
    first.write([OBS])
    assert first.metadata("alpha") == {}


# --- determinism ---------------------------------------------------------------


def test_identical_inputs_with_a_fixed_clock_produce_identical_rows(tmp_path):
    clock_a = FakeClock(5000.0)
    clock_b = FakeClock(5000.0)
    store_a = LocalStore(tmp_path / "a.sqlite3", clock=clock_a)
    store_b = LocalStore(tmp_path / "b.sqlite3", clock=clock_b)
    batch = [
        OBS,
        {"id": "beta", "title": "Beta", "content": "b", "vector": [0.25, -0.75], "note": "z"},
        {"id": "gamma", "title": "Gamma", "content": "g"},
    ]
    assert store_a.write(batch) == 3
    assert store_b.write(batch) == 3
    assert _dump_rows(tmp_path / "a.sqlite3") == _dump_rows(tmp_path / "b.sqlite3")
    assert store_a.read("alpha") == store_b.read("alpha")
    assert store_a.read("beta") == store_b.read("beta")
    assert store_a.vector("beta") == store_b.vector("beta")


# --- the float32 vector column (S23(e)) ----------------------------------------


VECTOR = (0.1, -0.25, 3.141592653589793, 1e-8, 123456.75, -0.0)


def test_vector_round_trips_exact_to_float32_precision(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    store.write([{"id": "v", "title": "v", "content": "c", "vector": list(VECTOR)}])
    expected = struct.unpack("<6f", struct.pack("<6f", *VECTOR))
    assert store.vector("v") == expected
    # A record without a vector stores NULL and reads back as None.
    store.write([OBS])
    assert store.vector("alpha") is None
    # The vector column is replaced, never merged: an update without a vector
    # clears it.
    store.write([{"id": "v", "title": "v", "content": "c2"}])
    assert store.vector("v") is None


def test_vector_blob_is_smaller_than_the_json_encoding(tmp_path):
    dims = 384
    vector = [i * 0.001 for i in range(dims)]
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([{"id": "v", "title": "v", "content": "c", "vector": vector}])
    blob = _column(path, "v", "vector")
    assert isinstance(blob, bytes)
    assert len(blob) == 4 * dims  # one float32 per dimension, little-endian
    json_bytes = json.dumps(vector).encode("utf-8")
    assert len(blob) < len(json_bytes)
    assert store.vector("v") == tuple(
        struct.unpack("<384f", struct.pack("<384f", *vector))
    )


# --- schema version refusal -----------------------------------------------------


def test_opening_a_file_with_an_unknown_version_refuses_loudly(tmp_path):
    path = tmp_path / "store.sqlite3"
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA user_version = 99")
    conn.execute("CREATE TABLE observations (key TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()
    store = LocalStore(path)
    expected = (
        f"local store file {str(path)!r} has unsupported version 99; "
        f"this build reads version {SCHEMA_VERSION}"
    )
    with pytest.raises(ValueError) as excinfo:
        store.read("k")
    assert str(excinfo.value) == expected
    with pytest.raises(ValueError) as excinfo:
        store.write([OBS])
    assert str(excinfo.value) == expected
    with pytest.raises(ValueError) as excinfo:
        store.stats()
    assert str(excinfo.value) == expected
    # The refusal happened before any mutation: the foreign file is untouched.
    conn = sqlite3.connect(str(path))
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 99
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0
    conn.close()


def test_an_existing_file_without_a_written_schema_is_refused(tmp_path):
    # An existing file at user_version 0 was not written by this store:
    # refusing loudly is the honest answer, never a silent empty start.
    path = tmp_path / "store.sqlite3"
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE unrelated (x INTEGER)")
    conn.commit()
    conn.close()
    store = LocalStore(path)
    with pytest.raises(ValueError, match=r"unsupported version 0"):
        store.read("k")


# --- stats / verify / compact ------------------------------------------------------


def test_stats_reports_a_healthy_store_and_never_writes_when_missing(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([OBS, {"id": "v", "title": "v", "content": "c", "vector": [1.0, 2.0]}])
    stats = store.stats()
    assert stats.present is True
    assert stats.schema_version == SCHEMA_VERSION
    assert stats.journal_mode == "wal"
    assert stats.foreign_keys == 1
    assert stats.rows == 2
    assert stats.vector_rows == 1
    assert stats.size_bytes > 0
    assert stats.path == str(path)


def test_verify_reports_a_healthy_store_and_never_swallows_a_failure(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([OBS, {"id": "v", "title": "v", "content": "c", "vector": [1.0, 2.0]}])
    report = store.verify()
    assert report.valid is True
    assert report.integrity == "ok"
    assert report.rows == 2
    assert report.errors == ()
    assert report.key_id_mismatches == 0
    assert report.bad_vectors == 0
    # A damaged store never verifies as valid: either sqlite raises loudly or
    # the report carries the failure. It is never silently ok. Close the
    # store first so the WAL is folded away and the main file holds everything
    # the corruption then hits.
    store.close()
    data = path.read_bytes()
    path.write_bytes(data[: max(1, len(data) // 2)])
    damaged = LocalStore(path)
    try:
        damaged_report = damaged.verify()
    except sqlite3.Error:
        pass  # loud refusal is an acceptable failure mode
    else:
        assert damaged_report.valid is False
        assert damaged_report.errors


def test_compact_checkpoints_the_wal_and_vacuums_without_losing_rows(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([OBS])
    for index in range(50):
        store.write(
            [
                {
                    "id": f"row-{index:03d}",
                    "title": f"row {index}",
                    "content": "x" * 200,
                }
            ]
        )
    rows_before = store.stats().rows
    report = store.compact()
    assert report.no_op is False
    assert report.reason is None
    assert report.rows == rows_before
    assert isinstance(report.wal_checkpointed, int)
    assert isinstance(report.bytes_before, int)
    assert isinstance(report.bytes_after, int)
    assert store.stats().rows == rows_before
    (observed,) = store.read("alpha")
    assert observed == OBS
    # The WAL is folded away: no -wal file with content remains.
    wal = path.with_name(path.name + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0


def test_compact_on_a_missing_store_is_a_documented_noop(tmp_path):
    store = LocalStore(tmp_path / "missing.sqlite3")
    report = store.compact()
    assert report.no_op is True
    assert report.rows == 0
    assert not (tmp_path / "missing.sqlite3").exists()


# --- backup -------------------------------------------------------------------------


def test_backup_copies_without_mutating_the_source_and_restores_in_a_fresh_store(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([OBS, {"id": "v", "title": "v", "content": "c", "vector": [0.5, 0.25]}])
    before_bytes = path.read_bytes()
    before_rows = _dump_rows(path)
    dest = store.backup(tmp_path / "copy.sqlite3")
    assert dest == tmp_path / "copy.sqlite3"
    assert dest.is_file()
    # The source is untouched: same bytes, same rows.
    assert path.read_bytes() == before_bytes
    assert _dump_rows(path) == before_rows
    # The copy restores in a fresh store: same records, same vectors.
    restored = LocalStore(dest)
    assert restored.read("alpha") == (OBS,)
    assert restored.vector("v") == store.vector("v")
    assert restored.stats().rows == 2
    assert restored.stats().schema_version == SCHEMA_VERSION


def test_backup_requires_an_existing_source(tmp_path):
    store = LocalStore(tmp_path / "missing.sqlite3")
    with pytest.raises(ValueError, match=r"backup needs an existing store file"):
        store.backup(tmp_path / "copy.sqlite3")
    assert not (tmp_path / "copy.sqlite3").exists()


# --- restore (S3: the standalone LocalStore backup/restore path) --------------


def _make_foreign_backup(tmp_path, *, version, with_table=True, name="foreign.sqlite3"):
    """A hand-built sqlite file standing in for an unknown-version backup."""
    path = tmp_path / name
    conn = sqlite3.connect(str(path))
    conn.execute(f"PRAGMA user_version = {version}")
    if with_table:
        conn.execute(
            "CREATE TABLE observations (key TEXT PRIMARY KEY, id TEXT, "
            "title TEXT, content TEXT, source TEXT, tags TEXT, valid_from TEXT, "
            "salience REAL, valence REAL, metadata TEXT, vector BLOB, "
            "created_at TEXT, updated_at TEXT)"
        )
    conn.commit()
    conn.close()
    return path


def _tamper_backup_version(backup, version):
    conn = sqlite3.connect(str(backup))
    conn.execute(f"PRAGMA user_version = {version}")
    conn.commit()
    conn.close()


def test_restore_round_trips_write_backup_restore_verify(tmp_path):
    """write -> backup -> restore -> verify round-trips vectors and metadata."""
    store = LocalStore(tmp_path / "store.sqlite3")
    batch = [
        OBS,
        {
            "id": "beta",
            "title": "Beta",
            "content": "mapping item",
            "source": "test",
            "tags": ["t"],
            "valid_from": None,
            "salience": 0.5,
            "valence": -0.25,
            "vector": [0.25, -0.75, 123456.75],
            "provenance": {"origin": "unit-test"},
        },
    ]
    assert store.write(batch) == 2
    backup = store.backup(tmp_path / "backup.sqlite3")
    # Mutate the live store after the backup: the restore must bring the
    # backup contents back, not the current ones.
    store.write([{"id": "gamma", "title": "Gamma", "content": "g"}])
    assert store.stats().rows == 3
    report = store.restore(backup)
    assert report.path == str(tmp_path / "store.sqlite3")
    assert report.schema_version == SCHEMA_VERSION
    assert report.rows == 2
    # The data round-trips faithfully: observations, vectors, metadata.
    assert store.read("alpha") == (OBS,)
    assert store.read("gamma") == ()
    expected_vector = tuple(
        struct.unpack("<3f", struct.pack("<3f", 0.25, -0.75, 123456.75))
    )
    assert store.vector("beta") == expected_vector
    assert store.metadata("beta") == {"provenance": {"origin": "unit-test"}}
    # stats and verify still work after the restore.
    stats = store.stats()
    assert stats.present is True
    assert stats.rows == 2
    assert stats.vector_rows == 1
    assert stats.schema_version == SCHEMA_VERSION
    verify = store.verify()
    assert verify.valid is True
    assert verify.integrity == "ok"
    assert verify.rows == 2
    assert verify.errors == ()
    # A fresh store on the same path reads the restored contents back.
    reopened = LocalStore(tmp_path / "store.sqlite3")
    assert reopened.read("alpha") == (OBS,)
    assert reopened.vector("beta") == expected_vector
    assert reopened.metadata("beta") == {"provenance": {"origin": "unit-test"}}


def test_restore_replaces_the_contents_at_a_different_path(tmp_path):
    source_store = LocalStore(tmp_path / "source.sqlite3")
    source_store.write([OBS])
    backup = source_store.backup(tmp_path / "backup.sqlite3")
    target = LocalStore(tmp_path / "elsewhere" / "target.sqlite3")
    assert not target.path.exists()
    report = target.restore(backup)
    assert report.rows == 1
    assert report.schema_version == SCHEMA_VERSION
    assert target.read("alpha") == (OBS,)
    assert target.verify().valid is True
    assert target.stats().rows == 1


def test_restore_refuses_an_unknown_version_backup_loudly_and_keeps_the_store(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    store.write([OBS])
    backup = store.backup(tmp_path / "backup.sqlite3")
    before = _dump_rows(tmp_path / "store.sqlite3")
    _tamper_backup_version(backup, 99)
    expected = (
        f"local store backup {str(backup)!r} has unsupported version 99; "
        f"this build reads version {SCHEMA_VERSION}"
    )
    with pytest.raises(ValueError) as excinfo:
        store.restore(backup)
    assert str(excinfo.value) == expected
    # The store is untouched: same rows, still readable.
    assert _dump_rows(tmp_path / "store.sqlite3") == before
    assert store.read("alpha") == (OBS,)


def test_restore_refuses_an_older_than_supported_version_backup(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    store.write([OBS])
    backup = store.backup(tmp_path / "backup.sqlite3")
    _tamper_backup_version(backup, 0)
    with pytest.raises(ValueError, match=r"unsupported version 0"):
        store.restore(backup)
    assert store.read("alpha") == (OBS,)


def test_restore_refuses_a_missing_backup(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    store.write([OBS])
    with pytest.raises(ValueError, match=r"restore needs an existing backup file"):
        store.restore(tmp_path / "gone.sqlite3")
    assert store.read("alpha") == (OBS,)


def test_restore_refuses_a_non_sqlite_backup(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    store.write([OBS])
    junk = tmp_path / "junk.sqlite3"
    junk.write_bytes(b"this is not a sqlite database at all")
    with pytest.raises(ValueError, match=r"not a readable local store backup"):
        store.restore(junk)
    assert store.read("alpha") == (OBS,)


def test_restore_refuses_a_backup_without_the_observations_table(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    store.write([OBS])
    foreign = _make_foreign_backup(
        tmp_path, version=SCHEMA_VERSION, with_table=False
    )
    with pytest.raises(ValueError, match=r"has no 'observations' table"):
        store.restore(foreign)
    assert store.read("alpha") == (OBS,)


def test_restore_refuses_a_corrupt_backup(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    store.write([OBS])
    backup = store.backup(tmp_path / "backup.sqlite3")
    data = backup.read_bytes()
    backup.write_bytes(data[: max(1, len(data) // 2)])
    with pytest.raises(ValueError, match=r"local store backup"):
        store.restore(backup)
    assert store.read("alpha") == (OBS,)


def test_restore_drops_the_stale_wal_and_shm_siblings(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([OBS])
    backup = store.backup(tmp_path / "backup.sqlite3")
    # A live write keeps a WAL sibling next to the store.
    store.write([{"id": "gamma", "title": "Gamma", "content": "g"}])
    wal = path.with_name(path.name + "-wal")
    shm = path.with_name(path.name + "-shm")
    store.restore(backup)
    # The old WAL/SHM siblings are gone before any new connection opens.
    assert not wal.exists() or wal.stat().st_size == 0
    assert not shm.exists() or shm.stat().st_size == 0
    # The restored store is consistent and readable.
    assert store.read("alpha") == (OBS,)
    assert store.read("gamma") == ()
    assert store.verify().valid is True


# --- delete (S2: the per-key delete primitive, remember-undo) -------------------


def test_delete_removes_an_existing_key_and_reports_it(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([OBS, {"id": "beta", "title": "Beta", "content": "b"}])
    report = store.delete("alpha")
    assert report.path == str(path)
    assert report.key == "alpha"
    assert report.removed == 1
    assert report.schema_version == SCHEMA_VERSION
    # Honest truthiness for duck-typed callers (gaia does bool(deleter(key))).
    assert bool(report) is True
    # The delete is reflected in every read surface.
    assert store.read("alpha") == ()
    assert [obs.id for obs in store.observations()] == ["beta"]
    assert store.stats().rows == 1
    # The other key is untouched.
    (beta,) = store.read("beta")
    assert beta.id == "beta"
    # A fresh store on the same path agrees.
    reopened = LocalStore(path)
    assert reopened.read("alpha") == ()
    assert reopened.read("beta") == (beta,)


def test_delete_of_a_missing_key_is_a_safe_noop(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([OBS])
    report = store.delete("ghost")
    assert report.removed == 0
    assert bool(report) is False  # a no-op delete is falsy, never a silent True
    assert report.key == "ghost"
    assert report.schema_version == SCHEMA_VERSION
    # Nothing changed: the store is exactly as it was.
    assert store.stats().rows == 1
    assert store.read("alpha") == (OBS,)


def test_delete_on_a_missing_store_is_a_noop_and_creates_nothing(tmp_path):
    target = tmp_path / "missing.sqlite3"
    store = LocalStore(target)
    report = store.delete("alpha")
    assert report.removed == 0
    assert report.key == "alpha"
    assert report.schema_version is None
    assert not target.exists()


def test_delete_respects_the_version_gate(tmp_path):
    path = tmp_path / "store.sqlite3"
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA user_version = 99")
    conn.execute("CREATE TABLE observations (key TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()
    store = LocalStore(path)
    expected = (
        f"local store file {str(path)!r} has unsupported version 99; "
        f"this build reads version {SCHEMA_VERSION}"
    )
    with pytest.raises(ValueError) as excinfo:
        store.delete("k")
    assert str(excinfo.value) == expected
    # The refusal happened before any mutation: the foreign file is untouched.
    conn = sqlite3.connect(str(path))
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 99
    conn.close()


def test_delete_needs_a_string_key(tmp_path):
    store = LocalStore(tmp_path / "store.sqlite3")
    store.write([OBS])
    with pytest.raises(ValueError, match=r"delete needs a string key"):
        store.delete(5)
    assert store.read("alpha") == (OBS,)


def test_delete_then_rewrite_starts_a_fresh_row(tmp_path):
    clock = FakeClock(1000.0)
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path, clock=clock)
    store.write([OBS])
    first_created = _column(path, "alpha", "created_at")
    store.delete("alpha")
    clock.advance(60.0)
    assert store.write([OBS]) == 1
    # The re-write is a fresh insert, not an update of a deleted row.
    assert _column(path, "alpha", "created_at") != first_created
    assert store.read("alpha") == (OBS,)


def test_delete_works_after_close(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([OBS])
    store.close()
    report = store.delete("alpha")
    assert report.removed == 1
    assert store.read("alpha") == ()


# --- reset ------------------------------------------------------------------------------


def test_reset_requires_the_explicit_confirm_flag(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([OBS])
    with pytest.raises(ValueError) as excinfo:
        store.reset()
    assert str(excinfo.value) == RESET_REFUSAL_MESSAGE
    # The rows survive an unconfirmed reset.
    assert store.stats().rows == 1
    assert store.read("alpha") == (OBS,)


def test_reset_purges_the_derived_rows_after_confirm_and_keeps_the_schema(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([OBS, {"id": "v", "title": "v", "content": "c", "vector": [1.0]}])
    report = store.reset(confirm=True)
    assert report.rows_removed == 2
    assert report.schema_version == SCHEMA_VERSION
    assert store.read("alpha") == ()
    assert store.stats().rows == 0
    # The schema survives: the store is usable again immediately.
    assert store.write([OBS]) == 1
    assert store.read("alpha") == (OBS,)


def test_reset_on_a_missing_store_refuses_loudly(tmp_path):
    store = LocalStore(tmp_path / "missing.sqlite3")
    with pytest.raises(ValueError, match=r"no local store file to reset"):
        store.reset(confirm=True)


# --- isolation ----------------------------------------------------------------------------


def test_two_stores_on_different_paths_never_interfere(tmp_path):
    first = LocalStore(tmp_path / "first.sqlite3")
    second = LocalStore(tmp_path / "second.sqlite3")
    first.write([OBS])
    assert second.read("alpha") == ()
    assert second.stats().rows == 0
    second.write([{"id": "beta", "title": "Beta", "content": "b"}])
    assert first.read("beta") == ()
    assert first.stats().rows == 1
    assert second.stats().rows == 1


# --- module hygiene --------------------------------------------------------------------------


def test_local_store_never_enables_extension_loading():
    with open(os.path.join(SRC, "rhizoma", "core", "local_store.py"), encoding="utf-8") as fh:
        source = fh.read()
    # The call form never appears anywhere: extension loading is not enabled
    # (sqlite-vec stays rejected as a dependency, S23(e)); the prose may name
    # it, the code may not call it.
    assert "enable_load_extension(" not in source