"""Concurrent first-creation race of ``LocalStore`` (T13, follow-up of T5/S6).

Spec: `odd/tasks/consolidation-guarantees.md`, T13 -- the follow-up T5's
author noted at L5: ``tests/test_multiprocess_wal.py`` pins concurrent WRITES
to an EXISTING store; concurrent FIRST-CREATION (schema stamp + derived-table
seeding) is a separate single-writer concern. These tests OBSERVE that race
and pin the safe invariants that hold through it.

What was observed (spawn-based probe series, up to 300 trials x 8
barrier-synchronized creators against the same fresh path, run before and
while this test was written):

* the creation path in ``LocalStore._rw_connection`` is a TOCTOU:
  ``existed = self._path.is_file()`` decides between "stamp + create schema"
  and "version-check the existing file", but the file appears between the
  check and the stamp commit. Four loud failure modes result, all observed
  across a 300-trial x 8-creator probe (2400 creators) and the repeat runs
  of this test:

  1. ``sqlite3.OperationalError: database is locked`` -- write-lock
     contention inside the creation transaction (the dominant mode);
  2. ``ValueError: ... has unsupported version 0`` -- the second creator
     sees the file via ``is_file()`` before the first creator committed its
     ``PRAGMA user_version`` stamp, so the loud version gate refuses it;
  3. ``sqlite3.OperationalError: no such table: observations`` -- a losing
     creator's connection sees the committed version stamp but not the
     committed schema (a WAL schema-visibility race in the creation window);
     it surfaces at the derived-table backfill (``local_store.py:720``) or
     at the upsert itself (``local_store.py:806``);
  4. ``sqlite3.IntegrityError: UNIQUE constraint failed: meta.id`` -- two
     creators both seed the derived ``meta`` table (both read the counter as
     absent before either committed) and the second insert collides on the
     primary key (``local_store.py:741``).
* RARE worst case (observed once in 26 trials): EVERY creator fails and the
  path is left with a version-0 file -- a sqlite header with no committed
  schema stamp -- which every subsequent open refuses. That is a real bug
  (concurrent first-creation can permanently brick the path until the file
  is removed); the fix lives in ``src/local_store.py`` and is NOT this
  task's surface, so it is reported here, not patched.

What these tests pin -- the safe invariants that held in EVERY observed
trial, through the public interface only:

* concurrent first-creation never corrupts: every creator either succeeds or
  fails LOUDLY -- the exception is a ``sqlite3.Error`` or a ``ValueError``
  with a non-empty message (the four concrete shapes above are the observed
  instances; the exact contention text is load-dependent, so the pin is the
  family, not the string); no other error family, no silent success, no
  hang;
* when at least one creator succeeds, the store ends healthy and exact:
  ``verify`` reports ``integrity_check`` ok, ``schema_version`` is
  ``SCHEMA_VERSION``, ``journal_mode`` is ``wal``, the row count AND the
  write counter both equal the number of successful creators (each committed
  write counted exactly once -- the derived ``meta`` table seeded exactly
  once), the stored key set is exactly the successful creators' keys (a
  refused creator leaves no partial row), and every successful row reads back
  with its own content. This held in ALL 300 probe trials, including the
  trials where the rare modes 3 and 4 fired;
* the version-0 remnant an interrupted creation can leave is refused loudly
  by EVERY surface (``read`` / ``stats`` / ``verify`` / ``write``) with the
  shipped unknown-version message -- the refusal convention is what makes the
  race's failure mode loud and safe instead of silent and corrupting.

Stdlib only (``multiprocessing``, ``sqlite3``), offline, deterministic:
bounded creators (8), bounded trials (8), a spawn barrier so the creators
genuinely overlap, explicit join timeouts. Nothing reads ``~/.engram``: every
database is a synthetic file inside ``tmp_path``.
"""

import multiprocessing
import sqlite3
import sys
from pathlib import Path
from queue import Empty

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from _offline_env import OFFLINE_RETRIEVER_ENV  # noqa: E402
from local_store import SCHEMA_VERSION, LocalStore  # noqa: E402
from memory_stack import Observation  # noqa: E402

# The bounded shape: 8 creator processes racing on the SAME fresh path per
# trial, 8 trials. More creators than the WAL test's writers on purpose: the
# race only shows itself under real write-lock contention, and 8 barrier-
# synchronized creators produced every observed failure mode in the probe.
CREATORS = 8
TRIALS = 8

# Every process join is bounded: a hung creator fails the test with a message
# instead of hanging the suite.
JOIN_TIMEOUT = 120

# The spawn start method: each child re-imports this module and builds its
# own store/connection -- no inherited sqlite file descriptors, no fork
# thread-safety concerns, and the workers are plain top-level functions.
_CTX = multiprocessing.get_context("spawn")


@pytest.fixture(autouse=True)
def offline_env(monkeypatch):
    """Scrub the shared offline env list for every test in this module.

    The scrub list is the single source ``tests/_offline_env.py``; these
    tests need no extra knob (every store path is passed explicitly), so the
    tuple is iterated as-is.
    """
    for name in OFFLINE_RETRIEVER_ENV:
        monkeypatch.delenv(name, raising=False)


# --- helpers ----------------------------------------------------------------


def drain(queue) -> list:
    """Every item a joined process left in the queue, in arrival order."""
    items = []
    while True:
        try:
            items.append(queue.get_nowait())
        except Empty:
            return items


def join_within(process, name):
    """Join *process* within the bounded timeout, assert it ended."""
    process.join(timeout=JOIN_TIMEOUT)
    assert not process.is_alive(), f"{name} did not finish within {JOIN_TIMEOUT}s"


# --- the worker process (top-level: spawn pickles it by reference) -----------


def _creator_worker(path, worker_id, barrier, queue):
    """One process creating the store at *path* for the FIRST time.

    Every creator waits on the barrier, then they all hit the same fresh path
    at once -- the genuine first-creation race: schema stamp
    (``PRAGMA user_version``) + derived-table seeding
    (``tags`` / ``meta``) against a file that does not exist yet. The result
    rides the queue: ``("ok", id, accepted)`` on success,
    ``("error", id, type_name, message, is_sqlite_error, is_value_error)``
    on any failure, so a crash inside a worker is reported as test evidence,
    never swallowed. The two classification flags let the parent pin the
    loud-failure FAMILY (``sqlite3.Error`` or ``ValueError``) without
    pinning the load-dependent contention text.
    """
    barrier.wait()
    try:
        store = LocalStore(path)
        try:
            accepted = store.write([
                Observation(
                    id=f"c{worker_id}",
                    title=f"c{worker_id}",
                    content=f"content {worker_id}",
                    source="test",
                ),
            ])
        finally:
            store.close()
        queue.put(("ok", worker_id, accepted))
    except BaseException as exc:  # noqa: BLE001 -- reported, never swallowed
        queue.put((
            "error",
            worker_id,
            type(exc).__name__,
            str(exc),
            isinstance(exc, sqlite3.Error),
            isinstance(exc, ValueError),
        ))


# --- 1. the race itself: loud failures, never corruption ---------------------


def test_concurrent_first_creation_is_loud_and_never_corrupts(tmp_path):
    """Eight processes create the SAME fresh ``LocalStore`` path at once,
    ``TRIALS`` times: every creator either succeeds or fails loudly (a
    ``sqlite3.Error`` or ``ValueError`` with a non-empty message -- the four
    observed race shapes); whenever at least one creator succeeds the store
    ends healthy and exact -- row count and write counter equal the number of
    successes, the key set is exactly the successes' (a refused creator
    leaves no partial row), and every row reads back intact."""
    for trial in range(TRIALS):
        db = str(tmp_path / f"store-race-{trial}.db")

        queue = _CTX.Queue()
        barrier = _CTX.Barrier(CREATORS)
        creators = [
            _CTX.Process(
                target=_creator_worker,
                args=(db, w, barrier, queue),
                name=f"creator-{trial}-{w}",
            )
            for w in range(CREATORS)
        ]
        for creator in creators:
            creator.start()
        for creator in creators:
            join_within(creator, creator.name)

        messages = drain(queue)
        assert len(messages) == CREATORS, (
            f"trial {trial}: expected {CREATORS} creator results, got "
            f"{len(messages)}: {messages}"
        )
        oks = [m for m in messages if m[0] == "ok"]
        errors = [m for m in messages if m[0] == "error"]

        # --- every failure is loud: sqlite3.Error or ValueError, never silent
        # (the four observed shapes -- lock contention, version-0 refusal,
        # no-such-table in the creation window, meta seed collision -- are all
        # instances of this family; the exact contention text is
        # load-dependent, so the family is the pin, not the string) --------
        for _, worker_id, etype, msg, is_sqlite_error, is_value_error in errors:
            assert is_sqlite_error or is_value_error, (
                f"trial {trial}: creator {worker_id} failed with an error "
                f"outside the loud-failure family (neither sqlite3.Error nor "
                f"ValueError): {etype}: {msg}"
            )
            assert msg.strip(), (
                f"trial {trial}: creator {worker_id} raised an empty error"
            )
        for _, worker_id, accepted in oks:
            assert accepted == 1, (
                f"trial {trial}: creator {worker_id} accepted {accepted} "
                "of 1 row"
            )

        # --- the store itself: healthy and exact, or safely refused --------
        if oks:
            store = LocalStore(db)
            try:
                verify = store.verify()
                assert verify.valid, (
                    f"trial {trial}: the store must verify healthy after a "
                    f"successful concurrent creation: {verify.errors}"
                )
                assert verify.integrity == "ok"

                stats = store.stats()
                assert stats.present is True
                assert stats.schema_version == SCHEMA_VERSION, (
                    f"trial {trial}: the store must carry the documented "
                    f"schema version: {stats.schema_version}"
                )
                assert stats.journal_mode == "wal", (
                    "the store must be in WAL mode"
                )

                # Each committed write counted exactly once: the derived
                # ``meta`` table was seeded exactly once and every successful
                # creator's batch bumped it exactly once.
                assert verify.rows == len(oks), (
                    f"trial {trial}: expected {len(oks)} row(s) (one per "
                    f"successful creator), got {verify.rows}"
                )
                fingerprint = store.content_fingerprint()
                assert fingerprint == len(oks), (
                    f"trial {trial}: the write counter must equal the number "
                    f"of successful creators: expected {len(oks)}, got "
                    f"{fingerprint}"
                )
                assert store.content_fingerprint() == fingerprint, (
                    "the fingerprint is stable while the store is unchanged"
                )

                # No lost writes, no partial rows: the stored key set is
                # exactly the successful creators' keys, and every row reads
                # back with its own content.
                expected_keys = sorted(f"c{wid}" for _, wid, _ in oks)
                stored_keys = sorted(obs.id for obs in store.observations())
                assert stored_keys == expected_keys, (
                    f"trial {trial}: the stored keys must be exactly the "
                    f"successful creators' keys: expected {expected_keys}, "
                    f"got {stored_keys}"
                )
                for _, worker_id, _ in oks:
                    key = f"c{worker_id}"
                    rows = store.read(key)
                    assert len(rows) == 1, f"trial {trial}: key {key!r} is missing"
                    assert rows[0].content == f"content {worker_id}", (
                        f"trial {trial}: key {key!r} lost its content"
                    )

                # The derived facet table exists and is complete (the creators
                # wrote no tags, so it is empty -- never a partial index).
                assert store.tag_index() == {}
            finally:
                store.close()
        else:
            # The rare all-refused interleaving: the path is either absent,
            # or a version-0 remnant every open refuses loudly, or a healthy
            # EMPTY store (a creator committed the schema but lost its write).
            # Never a store that looks usable while carrying damage.
            if Path(db).exists():
                try:
                    store = LocalStore(db)
                    try:
                        verify = store.verify()
                        assert verify.valid, (
                            f"trial {trial}: an all-refused creation must "
                            f"not leave a damaged store: {verify.errors}"
                        )
                        assert verify.rows == 0, (
                            f"trial {trial}: an all-refused creation must "
                            f"not leave rows behind"
                        )
                    finally:
                        store.close()
                except ValueError as exc:
                    assert "unsupported version" in str(exc), (
                        f"trial {trial}: the remnant must be refused by the "
                        f"shipped version gate, got: {exc}"
                    )


# --- 2. the safe failure mode: the version-0 remnant is refused loudly -------


def test_version_zero_remnant_is_loudly_refused_by_every_open(tmp_path):
    """The invariant that makes the race's failure mode safe: a store file
    whose schema stamp never committed -- the version-0 remnant an
    interrupted concurrent creation can leave behind -- is refused loudly by
    EVERY surface (``read`` / ``stats`` / ``verify`` / ``write``) with the
    shipped unknown-version message. A refused creator never leaves a store
    that looks usable, and the refusal is the same loud convention the race's
    second creator hits (``_rw_connection``'s ``is_file()`` check sees the
    file before the first creator committed its ``PRAGMA user_version``)."""
    db = tmp_path / "remnant.db"

    # Simulate the remnant exactly: a sqlite file created (the header lands
    # on disk) but never schema-stamped -- what an interrupted first creator
    # leaves behind. ``user_version`` stays 0, which this build refuses.
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    finally:
        conn.close()
    assert db.is_file(), "the remnant fixture must leave a file on disk"
    probe = sqlite3.connect(str(db))
    try:
        assert probe.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        probe.close()

    store = LocalStore(db)
    try:
        with pytest.raises(ValueError, match="unsupported version"):
            store.read("k")
        with pytest.raises(ValueError, match="unsupported version"):
            store.stats()
        with pytest.raises(ValueError, match="unsupported version"):
            store.verify()
        with pytest.raises(ValueError, match="unsupported version"):
            store.write([Observation(id="k", title="k", content="c")])
    finally:
        store.close()