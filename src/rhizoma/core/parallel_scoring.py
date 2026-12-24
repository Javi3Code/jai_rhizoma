"""Dynamic-chunk parallel scoring: work stealing over an ordered sequence, stdlib, off by default.

Spec: ``odd/tasks/product-evolution.md`` E15 (S25 — parallelism only where it
pays, measured; S7 — ``dependencies = []``, stdlib-only, inert by default).
The shipped ``src/parallel.py`` seam is the pattern this module reuses:
declaration order as identity, deterministic merge independent of completion
order, off by default, sequential path byte-identical, and the same
``timeout``/``cancelled`` vocabulary (the status constants are imported from
``parallel``, not re-invented).

What it is: a generic **dynamic-chunk work scheduler** over an ordered sequence
of work units. ``parallel_map_chunks`` splits the items into bounded chunks
(``ceil(n / chunk_size)`` of them), workers claim the next free chunk from the
executor's shared work queue dynamically — so a slow chunk occupies one worker
and never stalls the others — and the call returns **one result per item, in
declaration order**, whatever order the chunks completed in. Identical input
produces an identical output list, independent of scheduling: position is
identity, not timing.

The rules, in the order they can bite:

* ``workers <= 1`` -- or at most one chunk (fewer items than the documented
  minimum chunk size ``DEFAULT_CHUNK_SIZE``, or an explicit ``chunk_size`` that
  leaves ``ceil(n / chunk_size) <= 1``) -- runs the **plain sequential loop**:
  no thread, no queue, no executor, and the return value is exactly what
  ``[fn(x) for x in items]`` returns, same objects. It stays a plain loop only
  while no deadline is asked for: a ``timeout_seconds`` sends even a
  one-at-a-time fan-out through the pool, because a plain loop cannot abandon
  an overrun and pretending otherwise would make the deadline a silent lie
  (the shipped ``parallel.py`` rule, mirrored).
* The chunk count is bounded by ``ceil(n / chunk_size)``; work stealing changes
  *who* runs a chunk, never *how many* chunks exist.
* ``timeout_seconds`` is a deadline for the **whole call**, not per chunk, so a
  slow chunk cannot multiply the wall time by the chunk count. Chunks still
  running when it expires are reported as ``timeout``; chunks the pool never
  started are reported as ``cancelled``; both verdicts are deterministic per
  chunk for durations that are not within scheduling noise of the deadline
  (the same honesty caveat ``parallel.py`` states). A verdict slot holds a
  ``ChunkVerdict`` instead of a result; the rest of the list is unaffected.
* A chunk that raises: the **first error in declaration order** propagates,
  never a race-dependent exception. If several chunks raise, the one with the
  smallest chunk index raises, whatever order they finished in. Timeout and
  cancelled verdicts are reported only when no chunk raised -- an error ends
  the call, verdicts describe a completed-but-starved one.
* ``executor="thread"`` (the default) uses ``ThreadPoolExecutor``: right for
  the shipped cosine loop, which holds the GIL anyway (see
  ``bench/parallel_scoring_bench.py`` for the measured honest verdict).
  ``executor="process"`` uses ``concurrent.futures.ProcessPoolExecutor`` and
  is never enabled by default; its honest note: ``fn`` must then be a
  module-level picklable callable and every item and result must pickle
  cleanly, because the chunks travel between interpreters.
* Empty is empty: no items returns ``[]`` without creating anything.
* The env switch (``RHIZOMA_PARALLEL_SCORING``, the repo's chain convention)
  is resolved by ``resolve_parallel_workers``: unset and blank count as unset
  (the sequential default ``1``); a bad value is a ``RuntimeWarning`` naming
  the variable, the value and the default, then the default -- a typo must not
  fail a search and must not silently look like the parallel arm either. An
  explicit bad argument (``normalize_parallel_workers``) raises instead, the
  same split ``parallel.py``/``gating``/``late_interaction`` make between a
  knob and an argument.

What it is not:

* not a quality claim and not a latency result -- the measured numbers live in
  ``bench/parallel_scoring_bench.py`` and ``docs/benchmark.md`` §34;
* not a cancellation of running work: a Python thread cannot be interrupted,
  so a chunk already executing is *abandoned* (its verdict is discarded); only
  a chunk the pool has not started is really cancelled (``cancelled``, kept
  distinct from ``timeout``);
* not a change to any result contract: the module is inert until a caller
  calls it, and ``rhizoma_core`` only reaches it behind the env switch.
"""

import os
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

# The shipped vocabulary, reused rather than re-invented (S25: "reuse its
# vocabulary"). ``parallel.py`` exports the status constants; importing them
# keeps one source of truth for what ``timeout``/``cancelled`` mean.
from rhizoma.core.parallel import (  # noqa: F401  (re-exported below)
    STATUS_CANCELLED,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_TIMEOUT,
    STATUSES,
)

# The knob: the repo's env-chain head (``RHIZOMA_*``). ``1`` is the shipped
# behaviour: sequential, no thread, byte-identical output.
PARALLEL_SCORING_ENV: str = "RHIZOMA_PARALLEL_SCORING"
DEFAULT_WORKERS: int = 1

# The documented minimum chunk size: with the default, a pool below this is at
# most one chunk -- there is nothing to claim, so the plain loop runs. Callers
# with an explicit ``chunk_size`` get the rule from ``ceil(n / chunk_size)``.
DEFAULT_CHUNK_SIZE: int = 256
MIN_PARALLEL_ITEMS: int = DEFAULT_CHUNK_SIZE

EXECUTOR_THREAD: str = "thread"
EXECUTOR_PROCESS: str = "process"
EXECUTORS: Tuple[str, ...] = (EXECUTOR_THREAD, EXECUTOR_PROCESS)


@dataclass(frozen=True)
class ChunkVerdict:
    """A chunk's outcome when the call's deadline expired before it finished.

    One verdict per *item* of a non-completed chunk, so the returned list keeps
    one entry per item in declaration order either way. ``status`` is
    ``STATUS_TIMEOUT`` (the chunk was running and overran the shared deadline;
    its result is discarded, never waited for) or ``STATUS_CANCELLED`` (the
    pool never started it). ``chunk_index`` and ``item_index`` locate the slot
    exactly, so two runs of the same fan-out agree verdict for verdict.
    """

    status: str
    chunk_index: int
    item_index: int
    reason: str


def chunk_bounds(n: int, chunk_size: int) -> List[Tuple[int, int]]:
    """The bounded chunk geometry: ``ceil(n / chunk_size)`` half-open slices.

    Public and tested so the chunk-count bound cannot drift from the scheduler
    that claims it: work stealing changes who runs a chunk, never how many
    chunks exist.
    """
    if n <= 0:
        return []
    return [(start, min(start + chunk_size, n)) for start in range(0, n, chunk_size)]


def normalize_parallel_workers(value: Any, variable: str = PARALLEL_SCORING_ENV) -> int:
    """One accepted worker count, or a loud ``ValueError`` naming the knob.

    The same rule as ``parallel.normalize_parallel_sources`` for an explicit
    value: a silent fallback would make an experiment report the wrong arm. A
    bool is rejected even though ``int(True) == 1``, because ``True`` as a
    worker count is a mistake, not a configuration.
    """
    number: Optional[int] = None
    if not isinstance(value, bool):
        try:
            number = int(str(value).strip())
        except (TypeError, ValueError):
            number = None
    if number is None or number < DEFAULT_WORKERS:
        raise ValueError(
            f"{variable}={value!r} is not a positive integer; expected "
            f"{DEFAULT_WORKERS} (sequential, the default) or more to fan the "
            "scoring chunks out"
        )
    return number


def resolve_parallel_workers(
    env: Optional[Mapping[str, str]] = None,
    variable: str = PARALLEL_SCORING_ENV,
) -> int:
    """The worker count the environment asks for; unset is the sequential default.

    Unset and blank count as unset, so a variable exported empty keeps today's
    byte-identical path instead of failing a search. Anything else that is not
    a positive integer is a ``RuntimeWarning`` naming the variable, the value
    and the default, and then the default: a typo must not fail a search, and
    it must not silently look like the parallel arm either -- the search still
    runs sequentially, and the warning is the record that nothing was
    parallelised.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    raw = source.get(variable)
    if raw is None or not str(raw).strip():
        return DEFAULT_WORKERS
    try:
        return normalize_parallel_workers(raw, variable=variable)
    except ValueError:
        warnings.warn(
            f"{variable}={str(raw)!r} is not a positive integer; falling back to "
            f"{DEFAULT_WORKERS} (sequential). Set {variable}=1 to silence this, "
            "or a larger integer to fan the scoring chunks out.",
            RuntimeWarning,
            stacklevel=3,
        )
        return DEFAULT_WORKERS


def _map_chunk(fn: Callable[[Any], Any], chunk: Sequence[Any]) -> List[Any]:
    """One chunk's whole work: ``fn`` per item, in the chunk's declared order.

    Module-level and picklable so ``executor="process"`` can ship it and its
    arguments between interpreters (``fn`` itself must then be picklable too --
    the documented note of the process path). Exceptions stay inside the
    future here: the collection decision (first error in declaration order) is
    made by the caller, never by whichever chunk happened to raise first.
    """
    return [fn(item) for item in chunk]


def parallel_map_chunks(
    items: Sequence[Any],
    fn: Callable[[Any], Any],
    *,
    workers: int = DEFAULT_WORKERS,
    chunk_size: Optional[int] = None,
    executor: str = EXECUTOR_THREAD,
    timeout_seconds: Optional[float] = None,
) -> List[Any]:
    """Map ``fn`` over ``items`` through dynamically claimed chunks.

    Returns **one result per item, in declaration order**, whatever order the
    chunks completed in. ``workers`` is the fan-out width; ``<= 1`` is the
    sequential path (see the module docstring for the exact rule, deadline
    included). ``chunk_size`` is the bounded chunk size; ``None`` is
    ``DEFAULT_CHUNK_SIZE``. ``executor`` is ``"thread"`` (default) or
    ``"process"`` (``fn`` and every item/result must then pickle).
    ``timeout_seconds`` is the deadline for the whole call: chunks still
    running at expiry hold a ``ChunkVerdict`` with ``status="timeout"``, chunks
    the pool never started hold ``status="cancelled"``; when any chunk raised,
    the first error in declaration order propagates instead.

    Deterministic: identical input produces an identical output list,
    independent of scheduling, for durations not within scheduling noise of
    the deadline (the ``parallel.py`` caveat, mirrored).
    """
    ordered = list(items)
    if not ordered:
        return []

    if isinstance(workers, bool) or not isinstance(workers, int):
        # An explicit bad argument raises (the experiment rule); the env knob
        # never reaches here with a bad value -- resolve_parallel_workers
        # already warned and fell back to 1.
        raise ValueError(
            f"workers={workers!r} is not an integer; {DEFAULT_WORKERS} is the "
            "sequential default"
        )
    if chunk_size is None:
        chunk_size = DEFAULT_CHUNK_SIZE
    elif isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(
            f"chunk_size={chunk_size!r} is not a positive integer; "
            f"{DEFAULT_CHUNK_SIZE} is the default"
        )
    if executor not in EXECUTORS:
        raise ValueError(
            f"executor={executor!r} is not one of {EXECUTORS}; "
            f"{EXECUTOR_THREAD} is the default"
        )

    bounds = chunk_bounds(len(ordered), chunk_size)
    if (workers <= 1 or len(bounds) <= 1) and timeout_seconds is None:
        # The shipped path: one plain loop, declaration order, no executor at
        # all. The return value is exactly what [fn(x) for x in items] is.
        return [fn(item) for item in ordered]

    # At most min(workers, chunks) run at once; a pool wider than the work
    # would only create workers with nothing to claim (the parallel.py clamp).
    width = max(1, min(workers, len(bounds)))
    executor_cls = ThreadPoolExecutor if executor == EXECUTOR_THREAD else ProcessPoolExecutor
    if executor_cls is ThreadPoolExecutor:
        pool = executor_cls(max_workers=width, thread_name_prefix="rhizoma-parallel-scoring")
    else:
        # ProcessPoolExecutor takes no thread_name_prefix (the honest note of
        # the process path: it is a different executor with different rules).
        pool = executor_cls(max_workers=width)
    futures = []
    try:
        futures = [pool.submit(_map_chunk, fn, ordered[start:end]) for start, end in bounds]
        done, _pending = wait(futures, timeout=timeout_seconds)
        finished = set(done)

        results: List[Any] = []
        first_error: Optional[BaseException] = None
        for chunk_index, (start, end) in enumerate(bounds):
            future = futures[chunk_index]
            if future in finished:
                try:
                    results.extend(future.result())
                except Exception as exc:
                    # Declaration order decides which error propagates: the
                    # scan runs in ascending chunk index, so the first
                    # exception found is the smallest chunk index, whatever
                    # order the chunks finished in.
                    if first_error is None:
                        first_error = exc
                continue
            # Declaration order decides which chunk a shared budget starves,
            # and ``cancel()`` only succeeds for a future the pool never
            # started, so the two verdicts are not guesses.
            if future.cancel():
                verdict_status = STATUS_CANCELLED
                reason = (
                    "cancelled before it started: the shared deadline of "
                    f"{timeout_seconds}s expired while other chunks were running"
                )
            else:
                verdict_status = STATUS_TIMEOUT
                reason = (
                    f"timed out after {timeout_seconds}s: the shared deadline "
                    "of the call expired, and the scores it would have "
                    "returned are discarded rather than waited for"
                )
            for position in range(start, end):
                results.append(
                    ChunkVerdict(
                        status=verdict_status,
                        chunk_index=chunk_index,
                        item_index=position,
                        reason=reason,
                    )
                )

        if first_error is not None:
            raise first_error
        return results
    finally:
        # Pending work is cancelled in declaration order, and a chunk already
        # running is abandoned instead of joined: waiting for it would put the
        # overrun straight back into the wall time the deadline exists to cap.
        for future in futures:
            future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_WORKERS",
    "EXECUTOR_PROCESS",
    "EXECUTOR_THREAD",
    "EXECUTORS",
    "MIN_PARALLEL_ITEMS",
    "PARALLEL_SCORING_ENV",
    "STATUS_CANCELLED",
    "STATUS_ERROR",
    "STATUS_OK",
    "STATUS_TIMEOUT",
    "STATUSES",
    "ChunkVerdict",
    "chunk_bounds",
    "normalize_parallel_workers",
    "parallel_map_chunks",
    "resolve_parallel_workers",
]