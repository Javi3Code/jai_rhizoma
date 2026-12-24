"""Parallel source fan-out over ``CandidateStore`` sources: threads, stdlib, off by default.

Spec: ``odd/tasks/advanced-retrieval.md`` T18 and
``docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md`` card P2-17
(``IMPLEMENTATION_ROADMAP.md`` §6 spells the same unit out as "paraleliza las
fuentes existentes con ``NAN_PARALLEL_SOURCES`` (default 1 = secuencial), orden
independiente de la finalización y cancelación determinista").

The seam this module parallelises is the one T16 opened: a source is anything
that satisfies ``candidate_store.CandidateStore`` -- ``name``, ``search(query,
top_k)``, ``last_error``. ``parallel_search`` fans those calls out and returns
**one result per source, in declaration order**, whatever order they finished
in. It deliberately does not merge anything: ``candidate_store`` states that a
store's score is a local signal and is not comparable across stores, so fusing
two sources' rows here would invent a number the caller never asked for. The
caller gets its per-source pools back and fuses them with the fusion it already
chose.

Why threads and not ``asyncio``: every blocking step in this package is a
synchronous ``requests`` call inside ``Provider``/``CandidateStore``, and the
card allows ``threading``/``concurrent.futures`` while the goal stays "zero
required dependencies". Wrapping blocking I/O in coroutines would add a colour
to the whole pipeline without buying one millisecond, so the fan-out is threads
and the pipelining of stages is left alone -- which is exactly what the card
says the parallel arm is worth ("con un proveedor el paralelismo no compensa; el
p95 lo domina el rerank, no la espera entre fuentes").

The rules, in the order they can bite:

* ``NAN_PARALLEL_SOURCES`` defaults to ``1``. ``1`` is the **sequential** path:
  a plain loop, no thread, no executor, no pool -- the returned list is what a
  loop over the same sources returns, byte for byte. It stays a plain loop only
  while no deadline is asked for: a ``timeout`` sends even a one-at-a-time
  fan-out through the pool, because a plain loop cannot abandon an overrun and
  pretending otherwise would make ``timeout`` a silent lie.
* Above ``1`` at most ``min(requested, len(sources))`` worker threads run at
  once. The default creates no thread at all.
* The returned list is in declaration order, never completion order. A fast
  source that finishes first does not move up, and a slow one does not move
  down: position is identity, not timing.
* ``timeout`` is a deadline for the **whole fan-out**, not per source, so a slow
  source cannot multiply the wall time by the number of sources. Sources still
  running when it expires are reported as ``timeout``; sources the pool never
  started are reported as ``cancelled``. Both verdicts, and the shared
  cancellation order (declaration order), are deterministic for sources whose
  duration is not within scheduling noise of the deadline.
* A source that raises, or that reports through ``last_error``, keeps its own
  slot with ``status="error"`` and its own diagnosis. The others keep their
  candidates, their order and their status: a failed read is data, never a
  cancelled fan-out, and never a silently empty pool.
* Empty is empty: no sources returns ``[]``, a source with no candidates returns
  ``status="ok"`` with ``candidates=()`` and ``error=None``, and the query and
  ``top_k`` are passed through untouched -- deciding what an empty query means
  is the store's job, not the adapter's.
* A bad value in the environment is loud and harmless: ``RuntimeWarning``
  naming the variable, the value and the default, then the sequential path. A
  bad **explicit** argument raises instead, because a caller that passed the
  number is running an experiment and must not mistake a typo for the parallel
  arm. That split is the same one ``gating``/``late_interaction`` make between a
  knob and an argument.

What it is not:

* not a quality claim and not a latency result. Nothing here was measured
  against an endpoint: the evidence in ``.scratch/evidence/T18`` is a synthetic
  scheduling demonstration with fake sources and controlled sleeps, and the
  README says so;
* not a cancellation of running work. A Python thread cannot be interrupted, so
  a source that is already executing is *abandoned*: its result is discarded,
  it never affects the returned order, and its own timeout and failure handling
  still apply inside the store. Only a future the pool has not started is really
  cancelled, and that is the ``cancelled`` status, kept distinct from
  ``timeout`` so the two are never confused;
* not a change to the result contract or to any tool. It returns
  ``SourceResult`` objects to a caller that asked for them; ``smart_search``,
  ``find_related`` and the MCP tools do not call it, so their output and their
  keys are exactly what they were.
"""

import os
import warnings
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from rhizoma.core.candidate_store import CandidateStore


# The knob the card names. ``1`` is the shipped behaviour: sequential, no
# thread, and every source runs in declaration order.
PARALLEL_SOURCES_ENV: str = "NAN_PARALLEL_SOURCES"
DEFAULT_PARALLEL_SOURCES: int = 1

# One status per outcome, so a caller never has to read an error string to know
# what happened. ``cancelled`` and ``timeout`` are deliberately distinct: the
# first never ran, the second ran and overran the shared deadline.
STATUS_OK: str = "ok"
STATUS_ERROR: str = "error"
STATUS_TIMEOUT: str = "timeout"
STATUS_CANCELLED: str = "cancelled"

STATUSES: Tuple[str, ...] = (STATUS_OK, STATUS_ERROR, STATUS_TIMEOUT, STATUS_CANCELLED)


@dataclass(frozen=True)
class SourceResult:
    """One source's outcome, in the position that source was declared in.

    ``index`` is the position in the caller's sequence, so two sources that
    happen to share a ``name`` are still distinguishable. ``candidates`` is a
    tuple because a result is a value: an executor thread has finished with it
    by the time the caller sees it, and mutating one must not be able to reach
    back into the fan-out. All four keys come from the ``candidate_store``
    protocol; a failed read keeps whatever rows it did return rather than
    dropping them.
    """

    name: str
    index: int
    status: str
    candidates: Tuple[Any, ...] = field(default_factory=tuple)
    error: Optional[str] = None


def normalize_parallel_sources(
    value: Any, variable: str = PARALLEL_SOURCES_ENV
) -> int:
    """One accepted worker count, or a loud ``ValueError`` naming the knob.

    The same rule as ``gating.normalize_strategy`` and
    ``late_interaction.normalize_reranker`` for an explicit value: a silent
    fallback would make an experiment report the wrong arm. A bool is rejected
    even though ``int(True) == 1``, because ``True`` as a worker count is a
    mistake, not a configuration.
    """
    number: Optional[int] = None
    if not isinstance(value, bool):
        try:
            number = int(str(value).strip())
        except (TypeError, ValueError):
            number = None
    if number is None or number < DEFAULT_PARALLEL_SOURCES:
        raise ValueError(
            f"{variable}={value!r} is not a positive integer; expected "
            f"{DEFAULT_PARALLEL_SOURCES} (sequential, the default) or more to "
            "fan the sources out"
        )
    return number


def resolve_parallel_sources(
    env: Optional[Mapping[str, str]] = None,
    variable: str = PARALLEL_SOURCES_ENV,
) -> int:
    """The worker count the environment asks for; unset is the sequential default.

    Unset and blank count as unset, so a variable exported empty keeps today's
    path instead of failing a search. Anything else that is not a positive
    integer is a ``RuntimeWarning`` naming the variable, the value and the
    default, and then the default: a typo must not fail a query, and it must not
    silently look like the parallel arm either -- the search still runs, and the
    warning is the record that nothing was parallelised.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    raw = source.get(variable)
    if raw is None or not str(raw).strip():
        return DEFAULT_PARALLEL_SOURCES
    try:
        return normalize_parallel_sources(raw, variable=variable)
    except ValueError:
        warnings.warn(
            f"{variable}={str(raw)!r} is not a positive integer; falling back to "
            f"{DEFAULT_PARALLEL_SOURCES} (sequential). Set {variable}=1 to silence "
            "this, or a larger integer to fan the sources out.",
            RuntimeWarning,
            stacklevel=3,
        )
        return DEFAULT_PARALLEL_SOURCES


def schedule_source_count(requested: int, n_sources: int) -> int:
    """How many worker threads the fan-out actually needs: never more than sources.

    A pool wider than the work would only create threads that cannot be given
    anything, so the request is clamped rather than obeyed. Kept public and
    tested so the clamp cannot drift from the executor it explains.
    """
    return max(0, min(int(requested), int(n_sources)))


def _source_name(source: Any) -> str:
    """The source's own ``name``, or its type when it has none worth printing."""
    name = getattr(source, "name", None)
    if isinstance(name, str) and name:
        return name
    return type(source).__name__


def _run_one(index: int, name: str, source: CandidateStore, query: str, top_k: int) -> SourceResult:
    """One source's whole call, failures included, turned into a value.

    Exceptions become ``status="error"`` here rather than escaping into the
    executor, because a future that raised would be able to fail the collection
    of the *other* sources' results -- the exact corruption the card forbids.
    """
    try:
        rows = source.search(query, top_k=top_k)
    except Exception as exc:  # a source's failure is data, never the caller's crash
        return SourceResult(
            name=name,
            index=index,
            status=STATUS_ERROR,
            candidates=(),
            error=f"{type(exc).__name__}: {exc}",
        )
    candidates = tuple(rows or ())
    # ``CandidateStore`` reports a failed read through ``last_error`` without
    # raising, so an adapter that failed is not allowed to look like an empty
    # one. Its rows survive: a partial read is not a swallowed one.
    reported = getattr(source, "last_error", None)
    if reported:
        return SourceResult(
            name=name,
            index=index,
            status=STATUS_ERROR,
            candidates=candidates,
            error=f"last_error: {reported}",
        )
    return SourceResult(
        name=name, index=index, status=STATUS_OK, candidates=candidates, error=None
    )


def parallel_search(
    sources: Sequence[CandidateStore],
    query: str,
    top_k: int = 10,
    *,
    max_workers: Optional[int] = None,
    timeout: Optional[float] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> List[SourceResult]:
    """Call every source, return one result per source in the declared order.

    ``max_workers`` is the fan-out width; ``None`` means "ask
    ``NAN_PARALLEL_SOURCES``", whose default of ``1`` runs the plain sequential
    loop and creates no thread. An explicit ``max_workers`` is validated instead
    of falling back -- see ``normalize_parallel_sources``.

    ``timeout`` is a deadline for the whole fan-out in seconds; ``None`` waits
    for every source, and the default of both arguments together is the only
    configuration that never creates a thread. When it expires, sources still
    running are ``timeout`` and sources the pool never started are
    ``cancelled``, both decided in declaration order so two runs of the same
    fan-out agree.

    ``environ`` is the mapping the knob is read from, defaulting to
    ``os.environ``; tests pass theirs, so nothing here reads mutable global
    state except that one lookup.
    """
    ordered = list(sources)
    if not ordered:
        return []
    requested = (
        resolve_parallel_sources(environ)
        if max_workers is None
        else normalize_parallel_sources(max_workers)
    )
    names = [_source_name(source) for source in ordered]
    width = schedule_source_count(requested, len(ordered))
    if width <= 1 and timeout is None:
        # The shipped path: one loop, in declaration order, no executor at all.
        return [
            _run_one(index, names[index], source, query, top_k)
            for index, source in enumerate(ordered)
        ]

    futures = []
    executor = ThreadPoolExecutor(
        max_workers=max(1, width), thread_name_prefix="nan-parallel-source"
    )
    try:
        futures = [
            executor.submit(_run_one, index, names[index], source, query, top_k)
            for index, source in enumerate(ordered)
        ]
        done, _pending = wait(futures, timeout=timeout)
        finished = set(done)
        results: List[SourceResult] = []
        for index, future in enumerate(futures):
            if future in finished:
                try:
                    results.append(future.result())
                except Exception as exc:  # defensive: _run_one already catches
                    results.append(
                        SourceResult(
                            name=names[index],
                            index=index,
                            status=STATUS_ERROR,
                            candidates=(),
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
                continue
            # Declaration order decides which source a shared budget starves, and
            # ``cancel()`` only succeeds for a future the pool never started, so
            # the two verdicts are not guesses.
            cancelled = future.cancel()
            if cancelled:
                results.append(
                    SourceResult(
                        name=names[index],
                        index=index,
                        status=STATUS_CANCELLED,
                        candidates=(),
                        error=(
                            "cancelled before it started: the shared deadline of "
                            f"{timeout}s expired while another source was running"
                        ),
                    )
                )
            else:
                results.append(
                    SourceResult(
                        name=names[index],
                        index=index,
                        status=STATUS_TIMEOUT,
                        candidates=(),
                        error=(
                            f"timed out after {timeout}s: the shared deadline of "
                            "the fan-out expired, and the rows it would have "
                            "returned are discarded rather than waited for"
                        ),
                    )
                )
        return results
    finally:
        # Pending work is cancelled in declaration order, and a source already
        # running is abandoned instead of joined: waiting for it would put the
        # overrun straight back into the wall time the deadline exists to cap.
        for future in futures:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)


__all__ = [
    "DEFAULT_PARALLEL_SOURCES",
    "PARALLEL_SOURCES_ENV",
    "STATUSES",
    "STATUS_CANCELLED",
    "STATUS_ERROR",
    "STATUS_OK",
    "STATUS_TIMEOUT",
    "SourceResult",
    "normalize_parallel_sources",
    "parallel_search",
    "resolve_parallel_sources",
    "schedule_source_count",
]
