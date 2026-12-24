"""Dynamic-chunk parallel scoring (E15 / S25) — the rules pinned here, and nothing else.

Feature ``odd/tasks/product-evolution.md`` task E15, spec S25: parallelism only
where it pays. ``src/parallel_scoring.py`` is a generic dynamic-chunk work
scheduler over an ordered sequence of work units: bounded chunks, workers claim
the next free chunk dynamically, one result per item **in declaration order**
whatever order chunks completed in, deterministic for identical input, and a
sequential plain loop (no thread, no queue, no executor) whenever there is
nothing to steal. ``src/rhizoma_core.py`` hooks the semantic scoring loop
(cosine over the candidate pool) behind ``RHIZOMA_PARALLEL_SCORING``, default
unset/1 = sequential path byte-identical; a bad value warns on stderr and stays
sequential; the process executor is never enabled by default.

The vocabulary (``timeout`` / ``cancelled`` / declaration-order identity /
deadline-for-the-whole-call) mirrors ``src/parallel.py``'s shipped rules and
reuses its status constants.

Stdlib only; every provider is a deterministic fake; no test opens a socket or
touches ``~/.engram`` (caches are ``cache_path=None``).
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = str(REPO / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import parallel  # noqa: E402  (the shipped vocabulary this module mirrors)
import parallel_scoring  # noqa: E402
from parallel_scoring import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    DEFAULT_WORKERS,
    MIN_PARALLEL_ITEMS,
    PARALLEL_SCORING_ENV,
    ChunkVerdict,
    normalize_parallel_workers,
    parallel_map_chunks,
    resolve_parallel_workers,
)
from providers import Provider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402


# --------------------------------------------------------------------------
# Module-level helpers (picklable by reference for the process-executor test)
# --------------------------------------------------------------------------

def _picklable_square(x):
    return x * x


class _RecordingFn:
    """A callable that records the declaration order in which chunks ran."""

    def __init__(self, sleep_by_chunk=None, value_fn=None):
        self.sleep_by_chunk = sleep_by_chunk or {}
        self.value_fn = value_fn or (lambda item: item)
        self._lock = threading.Lock()
        self.completion_order = []
        self.calls = 0

    def __call__(self, item):
        with self._lock:
            self.calls += 1
        chunk = item // 3  # the tests below use chunk_size=3 for this helper
        delay = self.sleep_by_chunk.get(chunk, 0.0)
        if delay:
            time.sleep(delay)
        value = self.value_fn(item)
        with self._lock:
            self.completion_order.append(chunk)
        return value


class _StubSemanticProvider(Provider):
    """Deterministic 4-dim embed over a character-statistic of the text.

    Every text with a different statistic gets a different vector, so the
    cosine scores differ per candidate and the ranking is the same on every
    machine. ``rerank`` returns nothing (the established offline stub).
    """

    def embed(self, texts, *, role="document"):
        out = []
        for t in texts:
            base = sum(ord(c) for c in t)
            out.append([
                float((base >> 3) % 5),
                float((base >> 7) % 7),
                float(base % 3) + 0.5,
                float((base >> 11) % 11) + 0.25,
            ])
        return out

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "stub-semantic"


def make_retrieval():
    """A retriever with in-memory caches: no I/O at all."""
    return SmartRetrieval(
        provider=_StubSemanticProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        strict=False,
    )


def big_pool(n=600):
    """A candidate pool large enough to engage the parallel path (>= MIN_PARALLEL_ITEMS)."""
    return [
        {
            "id": i,
            "title": "t%d" % i,
            "content": "document number %d with filler text %d" % (i, i * 7 % 13),
            "keyword_score": 0.1 + (i % 97) * 0.001,
        }
        for i in range(n)
    ]


QUERY = "filler text document"


# --------------------------------------------------------------------------
# The scheduler: sequential path, declaration order, errors, timeouts
# --------------------------------------------------------------------------

def test_workers_one_is_the_plain_list_comprehension():
    """workers=1 returns exactly what [fn(x) for x in items] returns — same objects."""
    items = list(range(100))
    expected = [object() for _ in items]  # distinct objects: identity, not equality

    def fn(x):
        return expected[x]

    threads_before = threading.active_count()
    results = parallel_map_chunks(items, fn, workers=1)
    assert len(results) == len(items)
    for got, want in zip(results, expected):
        assert got is want  # same object, not merely an equal one

    # The sequential path creates no thread at all (a delta, so threads other
    # tests left running cannot fail this).
    assert threading.active_count() == threads_before


def test_workers_one_below_the_minimum_chunk_size_is_sequential_too():
    """Fewer items than the documented minimum chunk size: plain loop, no thread."""
    items = list(range(DEFAULT_CHUNK_SIZE - 1))  # one chunk at the default size
    threads_before = threading.active_count()
    results = parallel_map_chunks(items, lambda x: x * 2, workers=8)
    assert results == [x * 2 for x in items]
    assert threading.active_count() == threads_before


def test_declaration_order_is_independent_of_completion_order():
    """A slow chunk that finishes last still holds its declared positions."""
    items = list(range(12))  # 4 chunks of 3
    fn = _RecordingFn(sleep_by_chunk={0: 0.20, 1: 0.01, 2: 0.05, 3: 0.02})
    results = parallel_map_chunks(items, fn, workers=4, chunk_size=3)
    assert results == items  # declaration order, whatever order they finished in
    assert fn.calls == 12  # every item exactly once
    assert fn.completion_order != [0, 1, 2, 3]  # completion really differed
    assert fn.completion_order[-1] == 0  # the slow chunk finished last


def test_work_stealing_does_not_change_the_chunk_count():
    """The chunk count stays ceil(n/chunk_size); stealing changes who runs it, not how many."""
    items = list(range(100))
    seen_chunks = set()
    calls = []

    def fn(x):
        seen_chunks.add(x // 32)
        calls.append(x)
        return x

    results = parallel_map_chunks(items, fn, workers=4, chunk_size=32)
    assert len(results) == 100
    assert sorted(calls) == items  # every item once, no duplicates, none lost
    assert seen_chunks == {0, 1, 2, 3}  # ceil(100/32) == 4 chunks, all ran

    # The chunk geometry is exposed so the bound itself is testable.
    from parallel_scoring import chunk_bounds
    assert chunk_bounds(100, 32) == [(0, 32), (32, 64), (64, 96), (96, 100)]
    assert chunk_bounds(0, 32) == []
    assert len(chunk_bounds(10, 3)) == 4  # ceil(10/3)


def test_a_chunk_error_propagates_the_first_error_in_declaration_order():
    """Chunk 2 raises first (fast), chunk 0 raises last (slow): chunk 0's error wins."""

    def fn(x):
        chunk = x // 2
        if chunk == 0:
            time.sleep(0.10)
            raise RuntimeError("boom-chunk-0")
        if chunk == 2:
            raise ValueError("boom-chunk-2")
        time.sleep(0.05)
        return x

    with pytest.raises(RuntimeError, match="boom-chunk-0"):
        parallel_map_chunks(list(range(6)), fn, workers=3, chunk_size=2)


def test_timeout_and_cancelled_verdicts_are_deterministic():
    """Expired: running chunks are ``timeout``, never-started ones ``cancelled``.

    Workers=2, 8 chunks of 4, deadline 0.15 s. Chunk 0 sleeps 0.5 s (starts at
    once, overruns), chunks 1-2 are fast (2 ms), chunk 3 sleeps 0.3 s (the
    second worker reaches it at ~4 ms and is still inside it at the deadline),
    chunks 4-7 are never started. The verdict pattern is the same on every run.
    """
    items = list(range(32))
    slow = {0: 0.5, 3: 0.3}

    def fn(x):
        delay = slow.get(x // 4, 0.002)
        time.sleep(delay)
        return x * 10

    def run():
        statuses = {}
        results = parallel_map_chunks(
            items, fn, workers=2, chunk_size=4, timeout_seconds=0.15
        )
        for position, value in enumerate(results):
            chunk = position // 4
            if isinstance(value, ChunkVerdict):
                assert value.status in (parallel.STATUS_TIMEOUT, parallel.STATUS_CANCELLED)
                assert value.chunk_index == chunk
                assert value.item_index == position
                statuses[chunk] = value.status
            else:
                assert value == (position * 10)
                statuses[chunk] = parallel.STATUS_OK
        return statuses

    first = run()
    second = run()
    assert first == second  # deterministic per chunk, run over run
    expected = {
        0: parallel.STATUS_TIMEOUT,    # started, overran the shared deadline
        1: parallel.STATUS_OK,
        2: parallel.STATUS_OK,
        3: parallel.STATUS_TIMEOUT,    # started by the second worker, overran
        4: parallel.STATUS_CANCELLED,  # never started
        5: parallel.STATUS_CANCELLED,
        6: parallel.STATUS_CANCELLED,
        7: parallel.STATUS_CANCELLED,
    }
    assert first == expected


def test_a_timeout_with_workers_one_still_goes_through_the_pool():
    """The shipped parallel.py rule: a deadline a plain loop cannot honour is not a lie."""
    items = list(range(50))
    results = parallel_map_chunks(items, lambda x: x + 1, workers=1, timeout_seconds=5.0)
    assert results == [x + 1 for x in items]
    assert all(not isinstance(v, ChunkVerdict) for v in results)


def test_empty_items_return_empty_list_without_any_executor():
    assert parallel_map_chunks([], lambda x: x, workers=4) == []
    assert parallel_map_chunks([], lambda x: x, workers=4, timeout_seconds=1.0) == []


def test_explicit_bad_chunk_size_raises():
    """An explicit bad argument raises, like parallel.py's explicit-value rule."""
    with pytest.raises(ValueError):
        parallel_map_chunks([1], lambda x: x, workers=2, chunk_size=0)
    with pytest.raises(ValueError):
        parallel_map_chunks([1], lambda x: x, workers=2, chunk_size=-5)
    with pytest.raises(ValueError):
        parallel_map_chunks([1], lambda x: x, workers=2, chunk_size=True)


def test_process_executor_returns_declaration_order():
    """executor='process' (stdlib ProcessPoolExecutor) keeps the same contract."""
    items = list(range(16))
    results = parallel_map_chunks(
        items, _picklable_square, workers=2, chunk_size=8, executor="process"
    )
    assert results == [x * x for x in items]


def test_unknown_executor_raises():
    with pytest.raises(ValueError):
        parallel_map_chunks([1], lambda x: x, workers=2, executor="asyncio")


# --------------------------------------------------------------------------
# The env switch: resolution rules
# --------------------------------------------------------------------------

def test_resolve_parallel_workers_env_rules():
    """Unset/blank = sequential default; a positive integer is the worker count."""
    assert resolve_parallel_workers({}) == DEFAULT_WORKERS == 1
    assert resolve_parallel_workers({PARALLEL_SCORING_ENV: ""}) == 1
    assert resolve_parallel_workers({PARALLEL_SCORING_ENV: "   "}) == 1
    assert resolve_parallel_workers({PARALLEL_SCORING_ENV: "3"}) == 3
    assert resolve_parallel_workers({PARALLEL_SCORING_ENV: " 2 "}) == 2


def test_resolve_parallel_workers_bad_value_warns_and_stays_sequential():
    """A typo must not fail a search and must not look like the parallel arm either."""
    with pytest.warns(RuntimeWarning) as caught:
        value = resolve_parallel_workers({PARALLEL_SCORING_ENV: "banana"})
    assert value == 1
    message = str(caught[0].message)
    assert PARALLEL_SCORING_ENV in message
    assert "banana" in message
    with pytest.warns(RuntimeWarning):
        assert resolve_parallel_workers({PARALLEL_SCORING_ENV: "0"}) == 1


def test_normalize_parallel_workers_rejects_bad_explicit_values():
    """An explicit bad argument raises; a bool is a mistake, not a configuration."""
    assert normalize_parallel_workers("4") == 4
    assert normalize_parallel_workers(4) == 4
    for bad in (True, False, 0, -1, "x", None, 2.5):
        with pytest.raises(ValueError):
            normalize_parallel_workers(bad)


def test_import_is_inert():
    """Importing the module creates no thread, reads no env, prints nothing."""
    code = (
        "import sys, threading; sys.path.insert(0, %r); "
        "before = threading.active_count(); "
        "import parallel_scoring; "
        "assert threading.active_count() == before, 'import created threads'; "
        "assert parallel_scoring.PARALLEL_SCORING_ENV == 'RHIZOMA_PARALLEL_SCORING'; "
        "assert parallel_scoring.DEFAULT_WORKERS == 1; "
        "assert parallel_scoring.MIN_PARALLEL_ITEMS >= parallel_scoring.DEFAULT_CHUNK_SIZE; "
        "print('ok')" % SRC
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO)
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
    assert completed.stderr == ""


# --------------------------------------------------------------------------
# The rhizoma_core hook: byte-identical default path, opt-in threads
# --------------------------------------------------------------------------

def test_smart_search_is_byte_identical_with_the_switch_off_and_on(monkeypatch):
    """The numbers and the ordering must not move when threads take the scoring loop."""
    pool = big_pool(600)  # >= MIN_PARALLEL_ITEMS so the switch on really engages

    monkeypatch.delenv(PARALLEL_SCORING_ENV, raising=False)
    baseline = make_retrieval().smart_search(QUERY, keyword_results=pool, top_k=10)

    calls = []
    real = parallel_scoring.parallel_map_chunks

    def spy(items, fn, **kwargs):
        calls.append(kwargs)
        return real(items, fn, **kwargs)

    import rhizoma.core.rhizoma_core as rhizoma_core
    monkeypatch.setattr(rhizoma_core, "parallel_map_chunks", spy)
    monkeypatch.setenv(PARALLEL_SCORING_ENV, "4")
    parallel_on = make_retrieval().smart_search(QUERY, keyword_results=pool, top_k=10)

    # The parallel path actually engaged (otherwise this proves nothing).
    assert len(calls) == 1
    assert calls[0]["workers"] == 4

    # Byte-identical: same values, same order, same key order in the JSON.
    assert json.dumps(baseline) == json.dumps(parallel_on)
    for a, b in zip(baseline, parallel_on):
        assert a == b
        assert a["semantic_score"] == b["semantic_score"]


def test_smart_search_bad_switch_value_warns_and_stays_sequential(monkeypatch):
    """A bad RHIZOMA_PARALLEL_SCORING warns on stderr and keeps the shipped path."""
    pool = big_pool(600)

    monkeypatch.delenv(PARALLEL_SCORING_ENV, raising=False)
    baseline = make_retrieval().smart_search(QUERY, keyword_results=pool, top_k=10)

    import rhizoma.core.rhizoma_core as rhizoma_core
    calls = []
    real = parallel_scoring.parallel_map_chunks

    def spy(items, fn, **kwargs):
        calls.append(kwargs)
        return real(items, fn, **kwargs)

    monkeypatch.setattr(rhizoma_core, "parallel_map_chunks", spy)
    monkeypatch.setenv(PARALLEL_SCORING_ENV, "yes-please")
    with pytest.warns(RuntimeWarning) as caught:
        result = make_retrieval().smart_search(QUERY, keyword_results=pool, top_k=10)

    assert PARALLEL_SCORING_ENV in str(caught[0].message)
    assert calls == []  # the parallel scheduler never ran
    assert json.dumps(baseline) == json.dumps(result)


def test_smart_search_small_pool_stays_sequential_even_with_the_switch_on(monkeypatch):
    """Below the minimum the thread handoff does not pay: plain loop, no scheduler call."""
    pool = big_pool(64)  # < MIN_PARALLEL_ITEMS

    monkeypatch.delenv(PARALLEL_SCORING_ENV, raising=False)
    baseline = make_retrieval().smart_search(QUERY, keyword_results=pool, top_k=10)

    import rhizoma.core.rhizoma_core as rhizoma_core
    calls = []
    real = parallel_scoring.parallel_map_chunks

    def spy(items, fn, **kwargs):
        calls.append(kwargs)
        return real(items, fn, **kwargs)

    monkeypatch.setattr(rhizoma_core, "parallel_map_chunks", spy)
    monkeypatch.setenv(PARALLEL_SCORING_ENV, "8")
    result = make_retrieval().smart_search(QUERY, keyword_results=pool, top_k=10)

    assert calls == []
    assert json.dumps(baseline) == json.dumps(result)


def test_packaging_lists_the_module(monkeypatch):
    """S7: every shipped src/ module appears in py-modules; dependencies stay []."""
    import tomllib
    with open(REPO / "pyproject.toml", "rb") as handle:
        data = tomllib.load(handle)
    assert "parallel_scoring" in data["tool"]["setuptools"]["py-modules"]
    assert data["project"]["dependencies"] == []