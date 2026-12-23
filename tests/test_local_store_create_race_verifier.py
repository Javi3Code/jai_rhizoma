"""Verifier probes for T17: first-attempt race success and the remnant
refusal's byte-identity / bounded-wait invariants."""
import hashlib
import multiprocessing
import sqlite3
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from local_store import SCHEMA_VERSION, LocalStore  # noqa: E402
from memory_stack import Observation  # noqa: E402

CREATORS = 8


def _creator(path, wid, barrier, queue):
    barrier.wait()
    try:
        store = LocalStore(path)
        try:
            accepted = store.write([Observation(id=f"c{wid}", title=f"c{wid}",
                                                content=f"content {wid}", source="probe")])
        finally:
            store.close()
        queue.put(("ok", wid, accepted))
    except BaseException as exc:  # reported, never swallowed
        queue.put(("error", wid, type(exc).__name__, str(exc)[:200]))


def test_first_attempt_success_without_retry(tmp_path):
    """8 barrier-synchronized creators x 4 trials, NO retry loop: every
    creator succeeds on the first attempt and the store ends stamped."""
    for trial in range(4):
        db = str(tmp_path / f"first-attempt-{trial}.db")
        queue, barrier = multiprocessing.Queue(), multiprocessing.Barrier(CREATORS)
        procs = [multiprocessing.Process(target=_creator, args=(db, w, barrier, queue))
                 for w in range(CREATORS)]
        for p in procs:
            p.start()
        msgs = [queue.get(timeout=90) for _ in range(CREATORS)]
        for p in procs:
            p.join(timeout=30)
        errors = [m for m in msgs if m[0] == "error"]
        assert not errors, f"trial {trial}: first-attempt failures: {errors}"
        store = LocalStore(db)
        try:
            verify, stats = store.verify(), store.stats()
            assert verify.valid and verify.integrity == "ok"
            assert stats.schema_version == SCHEMA_VERSION
            assert stats.journal_mode == "wal"
            assert verify.rows == CREATORS
            assert store.content_fingerprint() == CREATORS
        finally:
            store.close()
        probe = sqlite3.connect(db)
        try:
            assert probe.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        finally:
            probe.close()


def test_remnant_refusal_is_loud_bounded_and_byte_identical(tmp_path):
    """A hand-made version-0 remnant is refused loudly by every surface;
    the refused file stays byte-identical and unstamped; the writable-path
    refusal is bounded (the creation wait), not immediate and not endless."""
    db = tmp_path / "remnant.db"
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    finally:
        conn.close()
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    store = LocalStore(db)
    try:
        for surface in (lambda: store.read("k"), store.stats, store.verify,
                        lambda: store.write([Observation(id="k", title="k", content="c")])):
            started = time.monotonic()
            with pytest.raises(ValueError, match="unsupported version"):
                surface()
            assert time.monotonic() - started < 30  # bounded, not endless
    finally:
        store.close()
    after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert before == after, "a refused open must not touch the file bytes"
    probe = sqlite3.connect(db)
    try:
        assert probe.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        probe.close()