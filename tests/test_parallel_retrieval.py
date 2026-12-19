"""Parallel source fan-out: order independence, deterministic cancellation, error isolation.

Spec: ``odd/tasks/advanced-retrieval.md`` T18 and
``docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md`` card P2-17
(``IMPLEMENTATION_ROADMAP.md`` §6 names the same unit and the knob). The card's
rule is the shape of this file:

* ``NAN_PARALLEL_SOURCES`` defaults to ``1``, and ``1`` is *sequential*: no
  thread is created, sources run one after another in declaration order, and the
  returned list is exactly what a plain loop returns;
* a value above ``1`` fans the sources out and the returned list is still in
  **declaration order**, never completion order -- a fast source that finishes
  first does not move up;
* a shared deadline cancels deterministically: what timed out and what was
  cancelled before it started is the same on every run, and the fan-out never
  waits for a source that overran the budget;
* one source that raises, or that reports through ``last_error``, keeps its own
  slot and its own diagnosis, and does not cancel, reorder or empty the others;
* empty is empty: no sources, no candidates, an empty query -- a result per
  source with ``status="ok"`` and ``error=None``, never a raise;
* an invalid value in the environment falls back to the sequential default
  *loudly* (a ``RuntimeWarning`` naming the variable, the value and the
  default), while a bad explicit argument raises -- a typo must not look like a
  measurement of the parallel arm;
* the module is standard library only (``threading`` / ``concurrent.futures``),
  registered in ``pyproject.toml``, and ``dependencies`` stays empty.

Everything here is synthetic scheduling: fake sources with controlled sleeps and
no network, no provider and no Engram read. No timing assertion in this file is a
retrieval-quality or latency claim.
"""

import os
import subprocess
import sys
import threading
import time
import tomllib

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import parallel  # noqa: E402  (path setup must run first)
from candidate_store import Candidate  # noqa: E402

# One lock for every journal write: the parallel runs below append from several
# threads, and a torn journal would make the completion order unreadable.
_JOURNAL_LOCK = threading.Lock()


def _candidate(identifier):
    return Candidate(id=identifier, title=f"t{identifier}", content=f"c{identifier}", score=1.0)


def _note(journal, event, name):
    if journal is None:
        return
    with _JOURNAL_LOCK:
        journal.append((event, name, time.monotonic()))


class FakeSource:
    """A ``CandidateStore``-shaped source whose timing and failure the test owns.

    ``search`` records ``start``/``end`` in the shared *journal*, sleeps for
    *delay* seconds (the controlled scheduling order this file depends on), and
    either returns the candidates, raises *raises*, or leaves ``last_error`` set
    the way a real adapter reports a failed read.
    """

    def __init__(self, name, candidates=(), delay=0.0, raises=None, last_error=None, journal=None):
        self.name = name
        self._candidates = list(candidates)
        self._delay = delay
        self._raises = raises
        self._last_error = last_error
        self._journal = journal
        self.calls = []

    @property
    def last_error(self):
        return self._last_error

    def is_available(self):
        return True

    def search(self, query, top_k=10):
        self.calls.append((query, top_k))
        _note(self._journal, "start", self.name)
        try:
            if self._delay:
                time.sleep(self._delay)
            if self._raises is not None:
                raise self._raises
            return list(self._candidates)[:top_k]
        finally:
            _note(self._journal, "end", self.name)


def _completion_order(journal):
    return [name for event, name, _ in journal if event == "end"]


def _window(journal, name):
    start = next(t for event, who, t in journal if event == "start" and who == name)
    end = next(t for event, who, t in journal if event == "end" and who == name)
    return (start, end)


def _overlaps(journal, first, second):
    a_start, a_end = _window(journal, first)
    b_start, b_end = _window(journal, second)
    return a_start < b_end and b_start < a_end


# --- the default is one, and one is the sequential path -------------------


def test_default_is_one_and_that_path_is_sequential():
    assert parallel.PARALLEL_SOURCES_ENV == "NAN_PARALLEL_SOURCES"
    assert parallel.resolve_parallel_sources({}) == 1
    assert parallel.resolve_parallel_sources({"NAN_PARALLEL_SOURCES": ""}) == 1
    assert parallel.resolve_parallel_sources({"NAN_PARALLEL_SOURCES": "   "}) == 1
    assert parallel.resolve_parallel_sources({"NAN_PARALLEL_SOURCES": "3"}) == 3
    assert parallel.resolve_parallel_sources({"NAN_PARALLEL_SOURCES": " 2 "}) == 2

    journal = []
    sources = [
        FakeSource("alpha", [_candidate(1), _candidate(2)], delay=0.12, journal=journal),
        FakeSource("beta", [_candidate(3)], delay=0.02, journal=journal),
    ]
    results = parallel.parallel_search(sources, "isolation", top_k=5, environ={})

    assert [r.name for r in results] == ["alpha", "beta"]
    assert [r.status for r in results] == ["ok", "ok"]
    assert [c.id for c in results[0].candidates] == [1, 2]
    assert [c.id for c in results[1].candidates] == [3]
    assert [r.error for r in results] == [None, None]
    # The whole point of the default: nothing ran at the same time, and the
    # order the sources ran in is the order they were declared in.
    assert not _overlaps(journal, "alpha", "beta")
    assert _completion_order(journal) == ["alpha", "beta"]
    assert sources[0].calls == [("isolation", 5)]
    assert sources[1].calls == [("isolation", 5)]


# --- parallel: declaration order, whatever the completion order is --------


def test_parallel_keeps_declaration_order_when_completion_order_differs():
    journal = []
    sources = [
        FakeSource("slow", [_candidate(10), _candidate(11)], delay=0.20, journal=journal),
        FakeSource("fast", [_candidate(20)], delay=0.01, journal=journal),
        FakeSource("mid", [_candidate(30), _candidate(31)], delay=0.10, journal=journal),
    ]
    results = parallel.parallel_search(sources, "isolation", top_k=5, max_workers=3)

    # Returned order is the declaration order ...
    assert [r.name for r in results] == ["slow", "fast", "mid"]
    assert [c.id for r in results for c in r.candidates] == [10, 11, 20, 30, 31]
    assert [r.status for r in results] == ["ok", "ok", "ok"]
    # ... while the completion order really was the other way round, so the two
    # cannot have coincided by accident.
    assert _completion_order(journal) == ["fast", "mid", "slow"]
    # ... and the fast source overlapped the slow one, so this was concurrent.
    assert _overlaps(journal, "slow", "fast")

    reference_journal = []
    reference = parallel.parallel_search(
        [
            FakeSource("slow", [_candidate(10), _candidate(11)], delay=0.20, journal=reference_journal),
            FakeSource("fast", [_candidate(20)], delay=0.01, journal=reference_journal),
            FakeSource("mid", [_candidate(30), _candidate(31)], delay=0.10, journal=reference_journal),
        ],
        "isolation",
        top_k=5,
        max_workers=1,
    )
    shape = [(r.name, r.status, [c.id for c in r.candidates], r.error) for r in results]
    assert shape == [(r.name, r.status, [c.id for c in r.candidates], r.error) for r in reference]
    assert _completion_order(reference_journal) == ["slow", "fast", "mid"]


# --- the shared deadline: deterministic timeout and cancellation ----------


def _timed_run(max_workers):
    journal = []
    sources = [
        FakeSource("slow", [_candidate(1)], delay=0.60, journal=journal),
        FakeSource("fast", [_candidate(2)], delay=0.01, journal=journal),
    ]
    started = time.monotonic()
    results = parallel.parallel_search(
        sources, "isolation", top_k=3, max_workers=max_workers, timeout=0.15
    )
    return results, time.monotonic() - started, sources


def test_timeout_cancels_deterministically_and_never_waits_for_the_overrun():
    first, elapsed, sources = _timed_run(max_workers=2)

    # The budget is the fan-out's, not the slowest source's: 0.60s would be
    # waited for if the deadline did not exist.
    assert elapsed < 0.60
    assert [r.name for r in first] == ["slow", "fast"]
    assert [r.status for r in first] == ["timeout", "ok"]
    assert first[0].candidates == ()
    assert "0.15" in first[0].error
    assert [c.id for c in first[1].candidates] == [2]
    assert first[1].error is None

    # Same inputs, same verdict: the cancellation is not a race.
    second, _, _ = _timed_run(max_workers=2)
    assert [(r.name, r.status, r.error, r.candidates) for r in second] == [
        (r.name, r.status, r.error, r.candidates) for r in first
    ]

    # With one worker the second source never starts, and that is reported as a
    # cancellation rather than as a timeout it did not earn.
    starved_journal = []
    starved = [
        FakeSource("slow", [_candidate(1)], delay=0.60, journal=starved_journal),
        FakeSource("never-started", [_candidate(2)], delay=0.01, journal=starved_journal),
    ]
    results = parallel.parallel_search(
        starved, "isolation", top_k=3, max_workers=1, timeout=0.15
    )
    assert [r.name for r in results] == ["slow", "never-started"]
    assert [r.status for r in results] == ["timeout", "cancelled"]
    assert starved[1].calls == []


# --- one failing source is one failing source ----------------------------


def test_one_failing_source_neither_corrupts_nor_cancels_the_others():
    boom = RuntimeError("source exploded")
    sources = [
        FakeSource("ok-one", [_candidate(1), _candidate(2)], delay=0.05),
        FakeSource("broken", [], raises=boom),
        FakeSource("ok-two", [_candidate(3)], delay=0.01),
    ]
    results = parallel.parallel_search(sources, "isolation", top_k=4, max_workers=3)

    assert [r.name for r in results] == ["ok-one", "broken", "ok-two"]
    assert [r.status for r in results] == ["ok", "error", "ok"]
    assert "RuntimeError" in results[1].error and "source exploded" in results[1].error
    assert results[1].candidates == ()
    assert [c.id for c in results[0].candidates] == [1, 2]
    assert [c.id for c in results[2].candidates] == [3]

    # A store that reports through ``last_error`` instead of raising is not
    # silent either, and the rows it did read are not thrown away.
    reporting = [FakeSource("reporter", [_candidate(9)], last_error="database is locked")]
    results = parallel.parallel_search(reporting, "isolation", top_k=4)
    assert results[0].status == "error"
    assert "database is locked" in results[0].error
    assert [c.id for c in results[0].candidates] == [9]
    assert results[0].name == "reporter"


# --- empty means empty, never an error -----------------------------------


def test_empty_candidates_are_empty_results_and_not_errors():
    results = parallel.parallel_search(
        [FakeSource("empty-a"), FakeSource("empty-b")], "isolation", top_k=5, max_workers=2
    )
    assert [(r.name, r.status, r.candidates, r.error) for r in results] == [
        ("empty-a", "ok", (), None),
        ("empty-b", "ok", (), None),
    ]

    assert parallel.parallel_search([], "isolation") == []

    # An empty query is the store's business: the adapter passes it through
    # untouched and does not decide that nothing can be read.
    source = FakeSource("empty-query", [_candidate(1)])
    results = parallel.parallel_search([source], "", top_k=5)
    assert results[0].status == "ok"
    assert source.calls == [("", 5)]


# --- a configuration error is loud ---------------------------------------


@pytest.mark.parametrize("value", ["two", "0", "-3", "1.5", "3 sources", "None"])
def test_invalid_env_value_falls_back_to_the_default_loudly(value):
    with pytest.warns(RuntimeWarning) as record:
        assert parallel.resolve_parallel_sources({"NAN_PARALLEL_SOURCES": value}) == 1
    message = str(record[0].message)
    assert "NAN_PARALLEL_SOURCES" in message
    assert repr(value) in message or value in message
    assert "1" in message


def test_an_invalid_env_value_runs_the_sequential_path():
    journal = []
    sources = [
        FakeSource("alpha", [_candidate(1)], delay=0.12, journal=journal),
        FakeSource("beta", [_candidate(2)], delay=0.02, journal=journal),
    ]
    with pytest.warns(RuntimeWarning):
        results = parallel.parallel_search(
            sources, "isolation", top_k=3, environ={"NAN_PARALLEL_SOURCES": "many"}
        )
    assert [r.name for r in results] == ["alpha", "beta"]
    assert [c.id for r in results for c in r.candidates] == [1, 2]
    assert not _overlaps(journal, "alpha", "beta")


def test_explicit_max_workers_is_validated_instead_of_silently_falling_back():
    assert parallel.normalize_parallel_sources(2) == 2
    assert parallel.normalize_parallel_sources("2") == 2
    for bad in (0, -1, "two", 1.5):
        with pytest.raises(ValueError, match="NAN_PARALLEL_SOURCES"):
            parallel.normalize_parallel_sources(bad)
        with pytest.raises(ValueError):
            parallel.parallel_search([FakeSource("only")], "isolation", max_workers=bad)


# --- registration and the stdlib-only promise ----------------------------


def test_the_pool_is_never_wider_than_the_work():
    assert parallel.schedule_source_count(8, 2) == 2
    assert parallel.schedule_source_count(1, 3) == 1
    assert parallel.schedule_source_count(4, 4) == 4
    assert parallel.schedule_source_count(4, 0) == 0


def test_the_module_is_registered_and_keeps_no_dependency():
    with open(os.path.join(REPO, "pyproject.toml"), "rb") as handle:
        data = tomllib.load(handle)
    assert "parallel" in data["tool"]["setuptools"]["py-modules"]
    assert data["project"]["dependencies"] == []


def test_the_module_imports_with_only_the_standard_library():
    code = (
        "import sys; sys.path.insert(0, %r); import parallel; "
        "print(parallel.PARALLEL_SOURCES_ENV)" % SRC
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "NAN_PARALLEL_SOURCES"
