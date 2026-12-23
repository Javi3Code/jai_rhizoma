"""Multiprocess SQLite/WAL tests (T5 / S6).

Spec: `odd/tasks/consolidation-guarantees.md`, T5 / S6 -- «Pruebas
multiproceso sobre SQLite y WAL.»

What these tests pin, through the public interface only:

* concurrent writers: several processes writing to the SAME ``LocalStore``
  path concurrently (each worker its own store instance, its own connection,
  one committed batch) -- every row lands (no lost writes beyond the
  documented semantics), the store stays healthy (``verify`` reports
  ``integrity_check`` ok), the write counter reflects every committed batch,
  and a concurrent reader only ever sees consistent snapshots: each worker's
  batch is all-or-nothing in every snapshot it reads, never a partial batch;
* WAL invalidation of the Engram-bound fingerprint, multiprocess leg: a
  committed write from ANOTHER process lands in the ``-wal`` file without
  touching the main file's stat (the audit S2 blind spot), the bound's
  fingerprint -- which carries the ``-wal`` stat leg (exists, ``mtime_ns``,
  size) -- changes, the cached index rebuilds exactly once and the new row is
  seen immediately;
* a checkpoint from another process does not leave a stale cache: the WAL is
  folded back into the main file, the fingerprint changes again, the index
  rebuilds once and then stabilizes;
* ``LocalStore.content_fingerprint()`` across processes: a committed write
  from another process (landing in the WAL) changes the fingerprint, and a
  checkpoint (``compact``) moves the WAL into the main file without changing
  the content -- so the fingerprint must not go stale back to its old value.

``tests/test_engram_bound.py`` pins the single-process WAL behavior; these
tests add the multiprocess leg. Stdlib only (``multiprocessing``,
``sqlite3``), offline, deterministic: bounded workers (4), bounded rows
(25 per worker), bounded reader iterations, explicit join timeouts. Nothing
reads ``~/.engram``: every database is a synthetic file inside ``tmp_path``.
"""

import multiprocessing
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from _offline_env import OFFLINE_RETRIEVER_ENV  # noqa: E402
from local_store import LocalStore  # noqa: E402
from memory_stack import Observation  # noqa: E402
from sources import EngramSource  # noqa: E402

# The bounded shape: 4 writer processes x 25 rows each = 100 rows, one
# committed batch per worker. Small enough to stay fast, large enough that
# the writer transactions genuinely overlap in time.
WORKERS = 4
ROWS_PER_WORKER = 25
TOTAL_ROWS = WORKERS * ROWS_PER_WORKER

# Every process join is bounded: a hung writer/reader/checkpointer fails the
# test with a message instead of hanging the suite.
JOIN_TIMEOUT = 120

# The spawn start method: each child re-imports this module and builds its
# own store/connection -- no inherited sqlite file descriptors, no fork
# thread-safety concerns, and the workers are plain top-level functions.
_CTX = multiprocessing.get_context("spawn")


@pytest.fixture(autouse=True)
def offline_env(monkeypatch):
    """Scrub the shared offline env list for every test in this module.

    The scrub list is the single source ``tests/_offline_env.py``; these
    tests need no extra knob (every store path and the bound flag are passed
    explicitly), so the tuple is iterated as-is.
    """
    for name in OFFLINE_RETRIEVER_ENV:
        monkeypatch.delenv(name, raising=False)


# --- helpers ----------------------------------------------------------------


def iso(seconds: int) -> str:
    """The ISO-8601 text form Engram stores, one second apart per call."""
    moment = datetime.fromtimestamp(1_700_000_000 + seconds, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def writer_keys(worker_id: int) -> set:
    """The exact key set worker *worker_id* writes: disjoint per worker."""
    return {f"w{worker_id}-{i:04d}" for i in range(ROWS_PER_WORKER)}


def drain(queue) -> list:
    """Every item a joined process left in the queue, in arrival order."""
    items = []
    while True:
        try:
            items.append(queue.get_nowait())
        except Empty:
            return items


def make_wal_db(tmp_path, rows):
    """Build a synthetic WAL-mode ``observations`` table and return its path.

    The same shape ``tests/test_engram_bound.py`` builds: the real Engram
    schema is not ours. ``wal=True`` is the mode the audit (S2) found the
    stat fingerprint blind to: a committed write can sit in the ``-wal`` file
    without changing the main file's size or mtime.
    """
    path = tmp_path / "engram.db"
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE observations ("
            "id INTEGER PRIMARY KEY, title TEXT, content TEXT, "
            "created_at TEXT, deleted_at TEXT)"
        )
        conn.executemany(
            "INSERT INTO observations (id, title, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return str(path)


# --- the worker processes (top-level: spawn pickles them by reference) ------


def _writer_worker(path, worker_id, queue):
    """One process writing ONE committed batch of its own rows.

    Each worker builds its own ``LocalStore`` (its own connection) and writes
    its disjoint key set as a single ``write_batch`` -- the store's documented
    all-or-nothing transaction. The result rides the queue: ``("ok", id,
    accepted)`` on success, ``("error", id, detail)`` on any failure, so a
    crash inside a worker is reported as test evidence, never swallowed.
    """
    try:
        store = LocalStore(path)
        try:
            items = [
                Observation(
                    id=f"w{worker_id}-{i:04d}",
                    title=f"token{worker_id} record {i}",
                    content=f"content {worker_id} {i} multiprocess wal",
                    source="test",
                    tags=(f"w{worker_id}", "shared"),
                )
                for i in range(ROWS_PER_WORKER)
            ]
            accepted = store.write_batch(items)
        finally:
            store.close()
        queue.put(("ok", worker_id, accepted))
    except BaseException as exc:  # noqa: BLE001 -- reported, never swallowed
        queue.put(("error", worker_id, f"{type(exc).__name__}: {exc}"))


def _reader_worker(path, batch_keys, stop_event, queue, max_reads=1000):
    """A concurrent reader checking snapshot consistency while writers run.

    Every read is a WAL snapshot: a committed transaction is atomic, so each
    worker's batch key set must appear WHOLE or not at all in every snapshot
    the reader sees -- a partial batch would be a torn write (corruption).
    The loop is bounded (``max_reads`` plus the stop event the parent sets
    after the writers joined), and the final read after the stop must carry
    every row. Results ride the queue as one dict.
    """
    violations = []
    errors = []
    reads = 0
    final = None
    store = LocalStore(path)
    try:
        while not stop_event.is_set() and reads < max_reads:
            try:
                keys = {obs.id for obs in store.observations()}
            except BaseException as exc:  # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")
                break
            reads += 1
            for wkeys in batch_keys:
                overlap = keys & wkeys
                if overlap and overlap != wkeys:
                    violations.append(sorted(overlap))
            time.sleep(0.001)
        try:
            final = sorted(obs.id for obs in store.observations())
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        store.close()
    queue.put({
        "reads": reads,
        "violations": violations,
        "errors": errors,
        "final": final,
    })


def _engram_writer(db_path, row):
    """One process committing one row to the Engram-shaped WAL database."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO observations (id, title, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            row,
        )
        conn.commit()
    finally:
        conn.close()


def _engram_checkpointer(db_path):
    """One process checkpointing the WAL (``TRUNCATE``) into the main file."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.commit()
    finally:
        conn.close()


def _localstore_writer(path, worker_id, queue):
    """One process writing one row through its own ``LocalStore`` instance."""
    try:
        store = LocalStore(path)
        try:
            accepted = store.write([
                Observation(
                    id=f"w{worker_id}-0000",
                    title=f"record {worker_id}",
                    content=f"content {worker_id} 0 multiprocess wal",
                    source="test",
                ),
            ])
        finally:
            store.close()
        queue.put(("ok", worker_id, accepted))
    except BaseException as exc:  # noqa: BLE001
        queue.put(("error", worker_id, f"{type(exc).__name__}: {exc}"))


def join_within(process, name):
    """Join *process* within the bounded timeout, assert it ended."""
    process.join(timeout=JOIN_TIMEOUT)
    assert not process.is_alive(), f"{name} did not finish within {JOIN_TIMEOUT}s"


# --- 1. concurrent writers: no corruption, no lost writes, consistent reads --


def test_concurrent_writers_land_every_row_and_readers_stay_consistent(tmp_path):
    """Four processes write to the SAME ``LocalStore`` path concurrently while
    a fifth reads: every row lands, the store verifies healthy, the write
    counter reflects every committed batch, and every snapshot the reader saw
    carried each worker's batch whole or not at all -- never a torn write."""
    db = str(tmp_path / "store.db")

    # The store is pre-seeded in the parent: the guarantee under test is
    # concurrent WRITES to an existing store, and the first-creation path
    # (schema stamp + derived-table seeding) is a separate, single-writer
    # concern. The seed also pins the counter baseline at 1.
    seed = LocalStore(db)
    try:
        assert seed.write([
            Observation(id="seed", title="seed", content="seed row"),
        ]) == 1
    finally:
        seed.close()

    result_queue = _CTX.Queue()
    reader_queue = _CTX.Queue()
    stop_event = _CTX.Event()
    batch_keys = [writer_keys(w) for w in range(WORKERS)]

    reader = _CTX.Process(
        target=_reader_worker,
        args=(db, batch_keys, stop_event, reader_queue),
        name="reader",
    )
    writers = [
        _CTX.Process(
            target=_writer_worker, args=(db, w, result_queue), name=f"writer-{w}"
        )
        for w in range(WORKERS)
    ]

    reader.start()
    for writer in writers:
        writer.start()
    for writer in writers:
        join_within(writer, writer.name)
    # The writers are all joined: every snapshot from here on is complete.
    stop_event.set()
    join_within(reader, reader.name)

    # --- the writers: every batch committed in full, nothing raised ---------
    messages = drain(result_queue)
    errors = [m for m in messages if m[0] == "error"]
    assert not errors, f"a writer process failed: {errors}"
    accepted = {m[1]: m[2] for m in messages if m[0] == "ok"}
    assert len(accepted) == WORKERS, f"missing writer results: {messages}"
    for worker_id in range(WORKERS):
        assert accepted[worker_id] == ROWS_PER_WORKER, (
            f"writer {worker_id} accepted {accepted[worker_id]} of "
            f"{ROWS_PER_WORKER} rows -- a lost write"
        )

    # --- the reader: consistent snapshots, complete final state -------------
    reader_reports = drain(reader_queue)
    assert len(reader_reports) == 1, f"missing reader report: {reader_reports}"
    report = reader_reports[0]
    assert report["errors"] == [], f"the reader hit a store error: {report['errors']}"
    assert report["violations"] == [], (
        "a reader snapshot carried a PARTIAL worker batch -- a torn write "
        f"(corruption): {report['violations']}"
    )
    assert report["reads"] >= 1, "the reader must have read while writers ran"
    expected_final = sorted(
        {"seed"} | set().union(*batch_keys)
    )
    assert report["final"] == expected_final, (
        "the reader's final snapshot (after every writer joined) must carry "
        "every row"
    )

    # --- the store itself: healthy, complete, counter exact ----------------
    store = LocalStore(db)
    try:
        verify = store.verify()
        assert verify.valid, f"the store must verify healthy: {verify.errors}"
        assert verify.integrity == "ok"
        assert verify.rows == TOTAL_ROWS + 1

        stats = store.stats()
        assert stats.present is True
        assert stats.rows == TOTAL_ROWS + 1
        assert stats.journal_mode == "wal", "the store must be in WAL mode"

        # The write counter: the seed batch plus one batch per worker, each
        # committed exactly once -- the O(1) fingerprint is exact.
        fingerprint = store.content_fingerprint()
        assert fingerprint == WORKERS + 1, (
            f"the write counter must reflect every committed batch: "
            f"expected {WORKERS + 1}, got {fingerprint}"
        )
        assert store.content_fingerprint() == fingerprint, (
            "the fingerprint is stable while the store is unchanged"
        )

        # No lost writes: every key reads back with its own content.
        for worker_id in range(WORKERS):
            for i in range(ROWS_PER_WORKER):
                key = f"w{worker_id}-{i:04d}"
                rows = store.read(key)
                assert len(rows) == 1, f"key {key!r} is missing -- a lost write"
                assert rows[0].content == f"content {worker_id} {i} multiprocess wal"
    finally:
        store.close()


# --- 2. WAL invalidation: the fingerprint carries the -wal stat leg ---------


def test_multiprocess_wal_commit_invalidates_the_cached_bound(tmp_path):
    """The multiprocess leg of the audit S2 case: process B commits a row
    that lands in the ``-wal`` file WITHOUT touching the main file's stat;
    process A's bound fingerprint -- which carries the ``-wal`` stat leg
    (exists, ``mtime_ns``, size) -- changes, the cached index rebuilds
    exactly once, and A's next query sees B's row immediately."""
    rows = [
        (1, "q0000 alpha", "q0000 alpha", iso(0)),
        (2, "q0000 beta", "ftok001", iso(1)),
    ]
    db = make_wal_db(tmp_path, rows)
    source = EngramSource(db_path=db, bound=True)
    first = source.candidates("q0000", top_k=10)
    assert source._bound_last_used is True
    assert first, "the fixture must give the bound something to find"
    cached = source._bound_cache
    assert cached is not None
    fingerprint_before = source._bound_fingerprint()
    main_stat_before = os.stat(db)

    # Process B: a separate connection commits a newer two-point row. In WAL
    # mode the commit lands in the -wal file; the main file's stat is
    # unchanged -- exactly the blind spot the audit found.
    writer = _CTX.Process(
        target=_engram_writer,
        args=(db, (50, "q0000 nuevo", "q0000 nuevo", iso(900))),
    )
    writer.start()
    join_within(writer, "engram-writer")

    # The write is committed and visible to a fresh reader, yet the main
    # file's stat did not change: only the -wal file did.
    wal_path = db + "-wal"
    assert os.path.exists(wal_path), "the WAL-mode commit must leave a -wal file"
    main_stat_after = os.stat(db)
    assert (main_stat_after.st_mtime_ns, main_stat_after.st_size) == (
        main_stat_before.st_mtime_ns, main_stat_before.st_size
    ), "the WAL-mode commit must not touch the main file's stat"
    fresh = EngramSource(db_path=db)
    assert any(r["id"] == 50 for r in fresh.candidates("q0000", top_k=10)), \
        "the committed row must be visible to a fresh reader"

    # Process A's next query: the fingerprint changed (the -wal stat leg),
    # so the index rebuilds and the new record is seen immediately.
    after = source.candidates("q0000", top_k=10)
    assert source._bound_last_used is True
    assert source._bound_cache is not cached, \
        "a WAL-committed write must invalidate the cached index"
    assert any(r["id"] == 50 for r in after), \
        "the next query must see the WAL-committed record immediately"
    # The default path, reading the same store, agrees byte for byte.
    assert after == fresh.candidates("q0000", top_k=10)

    # The fingerprint itself: it changed, and while the WAL exists it carries
    # the -wal stat leg (exists, mtime_ns, size) -- the leg that caught this.
    fingerprint_after = source._bound_fingerprint()
    assert fingerprint_after != fingerprint_before, \
        "the -wal stat leg must change the fingerprint"
    assert fingerprint_after[2] is not None, \
        "the fingerprint must carry the -wal stat while the WAL file exists"

    # The rebuild happened once: the next query reuses the new entry.
    rebuilt = source._bound_cache
    source.candidates("q0000", top_k=10)
    assert source._bound_cache is rebuilt


def test_multiprocess_checkpoint_does_not_leave_a_stale_bound_cache(tmp_path):
    """The mirror leg: a checkpoint from ANOTHER process folds the WAL back
    into the main file and removes (or truncates) the ``-wal`` file. The
    fingerprint changes again, the index rebuilds exactly once, the rebuilt
    entry still sees the committed row, and the cache then stabilizes -- the
    checkpoint leaves no stale cache and no perpetual rebuild."""
    rows = [
        (1, "q0000 alpha", "q0000 alpha", iso(0)),
        (2, "q0000 beta", "ftok001", iso(1)),
    ]
    db = make_wal_db(tmp_path, rows)
    source = EngramSource(db_path=db, bound=True)
    source.candidates("q0000", top_k=10)
    assert source._bound_cache is not None

    # Process B commits, then process C checkpoints: the row lands in the WAL
    # and is then folded back into the main file.
    writer = _CTX.Process(
        target=_engram_writer,
        args=(db, (50, "q0000 nuevo", "q0000 nuevo", iso(900))),
    )
    writer.start()
    join_within(writer, "engram-writer")
    source.candidates("q0000", top_k=10)  # rebuild after the WAL commit
    cached_after_commit = source._bound_cache
    assert cached_after_commit is not None
    fingerprint_before = source._bound_fingerprint()
    main_stat_before = os.stat(db)

    checkpointer = _CTX.Process(target=_engram_checkpointer, args=(db,))
    checkpointer.start()
    join_within(checkpointer, "engram-checkpointer")

    # The checkpoint folded the WAL back: the -wal file is gone or empty, and
    # the main file's stat changed (the data moved into it).
    wal_path = db + "-wal"
    assert (not os.path.exists(wal_path)) or os.path.getsize(wal_path) == 0, \
        "the checkpoint must empty or remove the -wal file"
    main_stat_after = os.stat(db)
    assert (main_stat_after.st_mtime_ns, main_stat_after.st_size) != (
        main_stat_before.st_mtime_ns, main_stat_before.st_size
    ), "the checkpoint must change the main file's stat"

    # Process A's next query: the fingerprint changed, the index rebuilds,
    # and the committed row is still there -- no stale cache.
    after = source.candidates("q0000", top_k=10)
    assert source._bound_last_used is True
    assert source._bound_cache is not cached_after_commit, \
        "a checkpoint must invalidate the cached index"
    assert any(r["id"] == 50 for r in after), \
        "the committed row must survive the checkpoint"
    fingerprint_after = source._bound_fingerprint()
    assert fingerprint_after != fingerprint_before, \
        "the checkpoint must change the fingerprint (main stat and -wal leg)"

    # The cache then stabilizes: the next query reuses the rebuilt entry --
    # the checkpoint did not leave the cache stale OR permanently rebuilding.
    stable = source._bound_cache
    source.candidates("q0000", top_k=10)
    assert source._bound_cache is stable


def test_multiprocess_wal_write_changes_content_fingerprint_and_checkpoint_keeps_it(
    tmp_path,
):
    """``LocalStore.content_fingerprint()`` across processes: a committed
    write from another process -- landing in the WAL while the parent's
    connection is still open -- changes the fingerprint and is visible to the
    parent's store; a checkpoint (``compact``) folds the WAL into the main
    file without changing the content, so the fingerprint must NOT go stale
    back to its old value."""
    db = str(tmp_path / "store.db")
    store = LocalStore(db)
    try:
        assert store.write([
            Observation(id="seed", title="seed", content="seed row"),
        ]) == 1
        fingerprint_before = store.content_fingerprint()
        assert fingerprint_before == 1

        # Process B: its own LocalStore instance commits one row. The parent's
        # writable connection is still open, so the commit sits in the -wal
        # file -- the WAL leg of the story.
        queue = _CTX.Queue()
        writer = _CTX.Process(
            target=_localstore_writer, args=(db, 0, queue)
        )
        writer.start()
        join_within(writer, "localstore-writer")
        messages = drain(queue)
        assert messages == [("ok", 0, 1)], f"the child writer failed: {messages}"

        # The committed write landed in the WAL (the parent's connection keeps
        # it alive) and changed the fingerprint -- the O(1) signal caught a
        # write it did not make itself.
        wal_path = db + "-wal"
        assert os.path.exists(wal_path), \
            "the child's committed write must sit in the -wal file"
        fingerprint_after = store.content_fingerprint()
        assert fingerprint_after == fingerprint_before + 1, (
            "a committed write from another process must change the "
            f"fingerprint: expected {fingerprint_before + 1}, got "
            f"{fingerprint_after}"
        )

        # Cross-process visibility: the parent's store reads the child's row.
        rows = store.read("w0-0000")
        assert len(rows) == 1, "the child's committed row must be visible"
        assert rows[0].content == "content 0 0 multiprocess wal"
        assert len(store.observations()) == 2

        # The checkpoint: the WAL is folded into the main file. The content
        # did not change, so the fingerprint must not go stale -- it keeps
        # reflecting the committed content, never the pre-write value.
        report = store.compact()
        assert report.no_op is False
        assert report.rows == 2
        assert (not os.path.exists(wal_path)) or os.path.getsize(wal_path) == 0, \
            "the checkpoint must empty or remove the -wal file"
        fingerprint_compacted = store.content_fingerprint()
        assert fingerprint_compacted == fingerprint_after, (
            "a checkpoint moves the WAL into the main file without changing "
            "the content: the fingerprint must not go stale"
        )
        assert fingerprint_compacted != fingerprint_before

        # The store is still healthy and complete after the checkpoint.
        assert store.verify().valid
        assert len(store.observations()) == 2
    finally:
        store.close()