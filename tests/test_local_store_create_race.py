"""Concurrent first-creation of ``LocalStore`` is atomic (T17, fix of T13).

Spec: `odd/tasks/consolidation-guarantees.md`, T17 -- the fix for the race
T13 pinned and reported. T13 (``dae6492``) OBSERVED the concurrent
first-creation race and pinned its loud-failure family; this module now pins
the SAFE CONTRACT the fix must deliver, and the version-0 remnant refusal
convention that stays.

The bug T13 reported (all observed across a 300-trial x 8-creator probe):
``LocalStore._rw_connection`` decided between "stamp + create schema" and
"version-check the existing file" with ``existed = self._path.is_file()``,
but the file appeared between the check and the ``PRAGMA user_version``
commit -- a TOCTOU. Four loud failure modes resulted (write-lock contention,
``unsupported version 0``, ``no such table: observations`` in the creation
window, ``UNIQUE constraint failed: meta.id``), and the RARE worst case
(observed once in 26 trials) bricked the path: EVERY creator failed and the
file was left at version 0, which every subsequent open refused -- permanently
unusable until the file was removed.

The fix (``src/local_store.py``): creation is ONE atomic step. The schema
stamp, the schema and the derived-table seeding land in a single
``BEGIN IMMEDIATE`` transaction, so concurrent first-creators serialize on the
write lock and can never interleave -- a creator either wins the whole
creation or finds the store already stamped and proceeds through the version
gate. A version-0 file on the writable path is treated as "creation in
progress": the open waits for the stamp within a bounded deadline instead of
refusing it forever; a version-0 file still unstamped when the deadline
passes is a remnant of an interrupted creation and refuses loudly (the
convention below).

What these tests pin -- the safe contract, through the public interface only:

* ``CREATORS`` barrier-synchronized processes create the SAME fresh path at
  once, ``TRIALS`` times: EVERY creator succeeds. A creator that hits a
  transient creation-race failure cleanly retries within a bounded deadline
  (the retry loop below is the contract's "or cleanly retry" allowance; after
  the fix the atomic creation means creators succeed on the first attempt and
  the retry loop is a safety net that never fires);
* the store ends healthy and exact: ``verify`` reports ``integrity_check``
  ok, ``schema_version`` is ``SCHEMA_VERSION``, ``journal_mode`` is ``wal``,
  the row count AND the write counter both equal the number of creators (each
  committed write counted exactly once -- the derived ``meta`` table seeded
  exactly once), the stored key set is exactly the creators' keys, every row
  reads back with its own content, and the derived facet table is complete;
* NO version-0 remnant is ever left behind: after the race the path carries
  the stamped schema (``PRAGMA user_version == SCHEMA_VERSION``), never a
  version-0 file that every open would refuse;
* the version-0 remnant refusal convention STAYS: a hand-made version-0 file
  (a store whose schema stamp never committed -- what an interrupted creation
  leaves) is still refused loudly by EVERY surface (``read`` / ``stats`` /
  ``verify`` / ``write``) with the shipped unknown-version message. The race
  no longer produces such a remnant, but the refusal convention that made the
  race's old failure mode loud and safe is unchanged.

Stdlib only (``multiprocessing``, ``sqlite3``), offline, deterministic:
bounded creators (8), bounded trials, a spawn barrier so the creators
genuinely overlap, explicit join timeouts and a bounded per-creator retry
deadline. Nothing reads ``~/.engram``: every database is a synthetic file
inside ``tmp_path``.
"""

import multiprocessing
import sqlite3
import sys
import time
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
# trial. More creators than the WAL test's writers on purpose: the race only
# showed itself under real write-lock contention, and 8 barrier-synchronized
# creators produced every observed failure mode in the T13 probe.
CREATORS = 8

# More trials than T13's 8: the race's worst case (the version-0 brick) is
# rare per trial, so a longer series makes the safe contract -- and, against
# an unfixed store, the bug -- show up reliably. Each trial is cheap (the
# creators are bounded and the store is tiny).
TRIALS = 24

# Every process join is bounded: a hung creator fails the test with a message
# instead of hanging the suite.
JOIN_TIMEOUT = 120

# The bounded per-creator retry deadline (the contract's "or cleanly retry"
# allowance). A creator that hits a transient creation-race failure retries
# within this deadline; only a failure that survives the whole deadline is
# reported as an error. After the atomic-creation fix the deadline is never
# reached -- creation commits in milliseconds -- so it only bounds the wait
# for a store that is genuinely broken.
CREATOR_RETRY_DEADLINE = 10.0

# The retry poll interval inside the deadline.
RETRY_SLEEP = 0.01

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
    at once -- the genuine first-creation race. The creator retries within a
    bounded deadline: a transient creation-race failure (write-lock contention,
    the version gate seeing an in-progress creation) is retried, because the
    contract allows a creator to "cleanly retry" and the atomic creation makes
    the store healthy within milliseconds. Only a failure that survives the
    whole deadline is reported as an error, so the parent can pin "every
    creator succeeds" without pinning the load-dependent transient text.

    The result rides the queue: ``("ok", id, accepted, attempts, errors_seen)``
    on success, ``("error", id, type_name, message, is_sqlite_error,
    is_value_error, attempts, errors_seen)`` on a failure that outlived the
    deadline. ``errors_seen`` is up to five distinct ``"Type: message"``
    strings the creator hit across its retries -- the failure-mode evidence,
    reported rather than swallowed, so a crash inside a worker is test
    evidence and never silent.
    """
    barrier.wait()
    deadline = time.monotonic() + CREATOR_RETRY_DEADLINE
    attempts = 0
    errors_seen = []
    while True:
        attempts += 1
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
            queue.put(("ok", worker_id, accepted, attempts, tuple(errors_seen)))
            return
        except BaseException as exc:  # noqa: BLE001 -- reported, never swallowed
            note = f"{type(exc).__name__}: {str(exc)[:200]}"
            if note not in errors_seen and len(errors_seen) < 5:
                errors_seen.append(note)
            transient = isinstance(exc, (sqlite3.Error, ValueError))
            if transient and time.monotonic() < deadline:
                time.sleep(RETRY_SLEEP)
                continue
            queue.put((
                "error",
                worker_id,
                type(exc).__name__,
                str(exc),
                isinstance(exc, sqlite3.Error),
                isinstance(exc, ValueError),
                attempts,
                tuple(errors_seen),
            ))
            return


# --- 1. the safe contract: every creator succeeds, the store is exact ---------


def test_concurrent_first_creation_every_creator_succeeds_and_store_is_exact(tmp_path):
    """Eight processes create the SAME fresh ``LocalStore`` path at once,
    ``TRIALS`` times: EVERY creator succeeds (a creator that hits a transient
    creation-race failure cleanly retries within its bounded deadline -- the
    atomic creation leaves no interleaving to fail), and the store ends
    healthy and exact: ``verify`` ok, ``schema_version == SCHEMA_VERSION``,
    ``journal_mode == wal``, row count AND write counter both equal the number
    of creators, the key set is exactly the creators', every row reads back
    with its own content, and NO version-0 remnant is ever left behind."""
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

        # --- EVERY creator succeeds: the atomic creation leaves no failure
        # for the bounded retry to give up on. A creator that outlived its
        # retry deadline is the bug showing through (the old race's loud
        # failure modes, or the version-0 brick). --------------------------
        assert not errors, (
            f"trial {trial}: every creator must succeed (cleanly retrying "
            f"transient race failures within the bounded deadline), but "
            f"{len(errors)} failed: {errors}"
        )
        assert len(oks) == CREATORS
        for _, worker_id, accepted, attempts, _ in oks:
            assert accepted == 1, (
                f"trial {trial}: creator {worker_id} accepted {accepted} "
                "of 1 row"
            )

        # --- the store itself: healthy and exact ---------------------------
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
            # ``meta`` table was seeded exactly once and every creator's
            # batch bumped it exactly once.
            assert verify.rows == CREATORS, (
                f"trial {trial}: expected {CREATORS} row(s) (one per "
                f"creator), got {verify.rows}"
            )
            fingerprint = store.content_fingerprint()
            assert fingerprint == CREATORS, (
                f"trial {trial}: the write counter must equal the number of "
                f"creators: expected {CREATORS}, got {fingerprint}"
            )
            assert store.content_fingerprint() == fingerprint, (
                "the fingerprint is stable while the store is unchanged"
            )

            # No lost writes, no partial rows: the stored key set is exactly
            # the creators' keys, and every row reads back with its content.
            expected_keys = sorted(f"c{w}" for w in range(CREATORS))
            stored_keys = sorted(obs.id for obs in store.observations())
            assert stored_keys == expected_keys, (
                f"trial {trial}: the stored keys must be exactly the "
                f"creators' keys: expected {expected_keys}, got {stored_keys}"
            )
            for w in range(CREATORS):
                key = f"c{w}"
                rows = store.read(key)
                assert len(rows) == 1, f"trial {trial}: key {key!r} is missing"
                assert rows[0].content == f"content {w}", (
                    f"trial {trial}: key {key!r} lost its content"
                )

            # The derived facet table exists and is complete (the creators
            # wrote no tags, so it is empty -- never a partial index).
            assert store.tag_index() == {}
        finally:
            store.close()

        # --- NO version-0 remnant ever: the path carries the stamped schema.
        # The old race could leave a version-0 file that every open refused;
        # the atomic creation commits the stamp with the schema, so the path
        # is never left unstamped. ------------------------------------------
        probe = sqlite3.connect(db)
        try:
            stamped = probe.execute("PRAGMA user_version").fetchone()[0]
        finally:
            probe.close()
        assert stamped == SCHEMA_VERSION, (
            f"trial {trial}: the path must carry the stamped schema after "
            f"the race, never a version-0 remnant: got version {stamped!r}"
        )


# --- 2. the convention that stays: a version-0 remnant is refused loudly -------


def test_version_zero_remnant_is_loudly_refused_by_every_open(tmp_path):
    """The refusal convention is unchanged by the fix: a store file whose
    schema stamp never committed -- a version-0 remnant, what an interrupted
    creation leaves -- is refused loudly by EVERY surface (``read`` /
    ``stats`` / ``verify`` / ``write``) with the shipped unknown-version
    message. The atomic creation means the race no longer PRODUCES such a
    remnant, but a hand-made one is still refused: a refused creator never
    leaves a store that looks usable, and the writable path waits only a
    bounded deadline for an in-progress creation before refusing."""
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