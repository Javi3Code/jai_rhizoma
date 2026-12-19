"""Procedural memory: procedure records with ordered steps and success feedback.

Spec: ``odd/tasks/brain-memory.md`` T34 (S7 procedural memory -- procedure
records with ordered steps and success feedback, deterministic, explicit
curation only; S2 zero dependency, inert by default).

What this is: the "how to do it" surface -- the procedures a being has learned,
each an ordered list of steps and a running record of how often it worked. It
is a pure-data module: two frozen records and a handful of pure functions over
tuples of the procedure record. The standard library is the entire dependency
list, ``dependencies`` stays ``[]``, and nothing here is imported by any
default retrieval path -- this module is explicit curation only, and an unset
environment changes nothing because it reads no environment knob at all.

The records. A ``Step`` is a frozen dataclass:

* ``order`` -- an explicit integer, the step's position inside its procedure
  (the documented approach: ``order`` is a field, never a position derived
  from the tuple -- construction validates uniqueness and never reorders);
* ``instruction`` -- a non-empty string;
* ``tool`` -- an optional non-empty tool/skill name.

A ``Procedure`` is a frozen dataclass:

* ``id``, ``name`` -- non-empty strings;
* ``steps`` -- a non-empty tuple of ``Step`` with unique ``order`` values, kept
  in the tuple the caller wrote;
* ``tags`` -- an optional tuple of non-empty strings;
* ``created_at`` -- an optional timezone-aware ISO-8601 instant;
* ``successes``, ``failures`` -- non-negative integer counters (a ``bool`` is
  not an integer here);
* ``last_outcome_at`` -- an optional timezone-aware ISO-8601 instant stamped by
  the most recent recorded trial.

Every violation raises ``ValueError`` with the exact message pinned by
``tests/test_memory_procedural.py``; nothing is silently coerced.

The clock is always injected. ``record_outcome`` takes ``now`` as a
timezone-aware ISO-8601 instant string and validates it loudly; no function
reads the system time, and no function reads the process environment.

The functions (all tuple-in / tuple-out, never mutating their input):

* ``record_outcome(procedures, procedure_id, *, success, now)`` -- the
  success-feedback surface: bumps ``successes`` or ``failures`` by exactly one
  and stamps ``last_outcome_at`` with the caller's ``now`` verbatim. Not
  idempotent -- every call is one trial, so recording the same outcome twice
  counts two. An unknown id, a duplicate id in the input and a non-string id
  each raise ``ValueError`` naming the id, so feedback never lands on an
  ambiguous target;
* ``success_rate(procedure)`` -- ``successes / (successes + failures)``, and
  exactly ``0.0`` when there are no trials: an untried procedure is not a
  perfect one;
* ``rank_procedures(procedures, *, query=None, limit=None)`` -- deterministic
  relevance: a procedure's score is the number of distinct query tokens that
  appear in its name, tags and step instructions (tokenisation follows the
  bench keyword baseline's convention -- lowercase ``[a-z0-9_]+`` tokens minus
  a small stopword list, stdlib ``re`` only, no external scorer). The total
  order is overlap count desc, then ``success_rate`` desc, then ``id`` asc, so
  two insertion orders cannot disagree; zero-overlap procedures are never
  filtered out, the ranking is total. ``query=None`` ranks purely by the
  tie-breaks; ``limit`` truncates the ranked tuple.

``ProcedureMemory`` is a small immutable container over a tuple of procedures
-- the S7 curation surface in object form. ``add`` returns a new container and
refuses duplicate ids; ``record_outcome`` returns a new container through the
pure function; ``rank`` and ``best`` delegate to ``rank_procedures``. The pure
functions also accept a ``ProcedureMemory`` directly. Nothing is ever deleted:
curation changes a counter, and the container keeps every procedure it was
given.
"""

from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime, timezone
import re
from typing import Optional, Tuple

__all__ = [
    "Procedure",
    "ProcedureMemory",
    "Step",
    "rank_procedures",
    "record_outcome",
    "success_rate",
]

# The tokenisation convention, matching the bench keyword baseline
# (bench/run_benchmark.py): lowercase alphanumeric tokens minus a small
# stopword list. Deliberately ordinary -- the same class of scorer the
# KeywordProvider fallback uses -- and stdlib-only.
_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_STOPWORDS = frozenset(
    """the a an and or of to in on for with without how what why when
    is are was were be been it its this that these those from by as at
    de la el los las un una unos unas y o que como para con sin por
    en al del se su sus es son fue era""".split()
)


def _tokens(text: str) -> list:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def _require_instant(value: object, *, message: str) -> datetime:
    """One validation for every instant this module accepts.

    A string that parses as ISO-8601 and carries a timezone; anything else --
    a non-string, an unparseable string, a naive instant, a date alone -- is a
    loud ``ValueError`` with the caller's exact message. No silent coercion:
    a naive instant would silently reorder against an aware one at comparison
    time, so it is refused at construction instead.
    """
    if not isinstance(value, str):
        raise ValueError(message)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(message) from None
    if parsed.tzinfo is None:
        raise ValueError(message)
    return parsed


def _now_instant(now: object) -> datetime:
    """The one validation of the injected ``now`` every time-aware call pays."""
    return _require_instant(
        now, message=f"now must be a timezone-aware ISO-8601 instant, got {now!r}"
    )


def _require_count(value: object, *, message: str) -> None:
    """A non-negative integer counter; a ``bool`` is not one."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(message)


@dataclass(frozen=True)
class Step:
    """One ordered step of a procedure: position, instruction, optional tool.

    Frozen so a procedure record hands the same value between callers without
    one rewriting it behind another's back. ``order`` is the documented
    explicit-position approach: an integer field, never derived from the
    tuple, and unique within its procedure (validated at ``Procedure``
    construction).
    """

    order: int
    instruction: str
    tool: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.order, bool) or not isinstance(self.order, int):
            raise ValueError(
                f"Step order must be an integer, got {self.order!r}"
            )
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError(
                f"Step instruction must be a non-empty string, "
                f"got {self.instruction!r}"
            )
        if self.tool is not None and (
            not isinstance(self.tool, str) or not self.tool.strip()
        ):
            raise ValueError(
                f"Step tool must be a non-empty string or None, "
                f"got {self.tool!r}"
            )


@dataclass(frozen=True)
class Procedure:
    """One procedure record: identity, ordered steps, success feedback.

    Frozen so curation hands the same value between callers without one
    rewriting it behind another's back. Every field is validated in
    ``__post_init__`` with the exact messages pinned by the contract tests:
    non-empty ``id``/``name``; a non-empty tuple of ``Step`` with unique
    ``order`` values; ``tags`` a tuple of non-empty strings; ``created_at`` and
    ``last_outcome_at`` timezone-aware ISO-8601 when present; ``successes``
    and ``failures`` non-negative integers (a ``bool`` is refused).
    """

    id: str
    name: str
    steps: Tuple[Step, ...]
    tags: Tuple[str, ...] = ()
    created_at: Optional[str] = None
    successes: int = 0
    failures: int = 0
    last_outcome_at: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(
                f"Procedure id must be a non-empty string, got {self.id!r}"
            )
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(
                f"Procedure name must be a non-empty string, "
                f"got {self.name!r}"
            )
        if not isinstance(self.steps, tuple):
            raise ValueError(
                "Procedure steps must be a non-empty tuple of Step, "
                f"got {self.steps!r}"
            )
        if not self.steps:
            raise ValueError(
                "Procedure steps must be a non-empty tuple of Step, "
                f"got {self.steps!r}"
            )
        seen_orders = set()
        for position, step in enumerate(self.steps):
            if not isinstance(step, Step):
                raise ValueError(
                    f"Procedure steps must be Step values, "
                    f"got {type(step).__name__} at position {position}"
                )
            if step.order in seen_orders:
                raise ValueError(
                    "Procedure steps must have unique order values, "
                    f"got duplicate order {step.order!r}"
                )
            seen_orders.add(step.order)
        if not isinstance(self.tags, tuple) or any(
            not isinstance(tag, str) or not tag.strip() for tag in self.tags
        ):
            raise ValueError(
                "Procedure tags must be a tuple of non-empty strings, "
                f"got {self.tags!r}"
            )
        if self.created_at is not None:
            _require_instant(
                self.created_at,
                message=(
                    "Procedure created_at must be a timezone-aware ISO-8601 "
                    f"instant, got {self.created_at!r}"
                ),
            )
        _require_count(
            self.successes,
            message=(
                "Procedure successes must be a non-negative integer, "
                f"got {self.successes!r}"
            ),
        )
        _require_count(
            self.failures,
            message=(
                "Procedure failures must be a non-negative integer, "
                f"got {self.failures!r}"
            ),
        )
        if self.last_outcome_at is not None:
            _require_instant(
                self.last_outcome_at,
                message=(
                    "Procedure last_outcome_at must be a timezone-aware "
                    f"ISO-8601 instant, got {self.last_outcome_at!r}"
                ),
            )


def _as_procedures(procedures: object, *, context: str) -> Tuple[Procedure, ...]:
    """The input as a validated tuple: a ``ProcedureMemory`` or any iterable.

    Every element must be a ``Procedure`` -- a foreign element is refused
    loudly with its position instead of being coerced or skipped, and a
    non-iterable input is refused with its own message.
    """
    if isinstance(procedures, ProcedureMemory):
        procedures = procedures.procedures
    try:
        items = tuple(procedures)
    except TypeError as exc:
        raise ValueError(
            f"{context} needs an iterable of Procedure, got {procedures!r}"
        ) from exc
    for position, item in enumerate(items):
        if not isinstance(item, Procedure):
            raise ValueError(
                f"{context} needs Procedure values, got {type(item).__name__} "
                f"at position {position}"
            )
    return items


def _resolve(
    items: Tuple[Procedure, ...],
    procedure_id: object,
    *,
    context: str,
) -> Procedure:
    """The unique procedure carrying *procedure_id*, or a loud refusal.

    An unknown id, a duplicate id in the input and a non-string id each raise
    ``ValueError`` naming the id, so feedback never acts on an ambiguous
    target.
    """
    if not isinstance(procedure_id, str) or not procedure_id.strip():
        raise ValueError(
            f"{context}: procedure_id must be a non-empty string, "
            f"got {procedure_id!r}"
        )
    matches = [item for item in items if item.id == procedure_id]
    if not matches:
        raise ValueError(f"{context}: unknown procedure id {procedure_id!r}")
    if len(matches) > 1:
        raise ValueError(
            f"{context}: duplicate procedure id {procedure_id!r}; "
            "procedure ids must be unique"
        )
    return matches[0]


def record_outcome(
    procedures: object, procedure_id: str, *, success: bool, now: str
) -> Tuple[Procedure, ...]:
    """Record one trial: bump the counter and stamp ``last_outcome_at``.

    The success-feedback surface of S7. ``success`` must be a ``bool``: a
    success bumps ``successes`` by exactly one, a failure bumps ``failures`` by
    exactly one, and ``last_outcome_at`` takes the caller's ``now`` verbatim.
    Not idempotent -- every call is one trial, so recording the same outcome
    twice counts two and the stamp is the latest trial's. The input is never
    mutated and the result is always a new tuple with every other procedure
    kept by identity and position.
    """
    items = _as_procedures(procedures, context="record_outcome")
    _now_instant(now)
    if not isinstance(success, bool):
        raise ValueError(f"record_outcome: success must be a bool, got {success!r}")
    target = _resolve(items, procedure_id, context="record_outcome")
    if success:
        updated = dataclass_replace(
            target, successes=target.successes + 1, last_outcome_at=now
        )
    else:
        updated = dataclass_replace(
            target, failures=target.failures + 1, last_outcome_at=now
        )
    return tuple(updated if item is target else item for item in items)


def success_rate(procedure: Procedure) -> float:
    """``successes / (successes + failures)``, and exactly ``0.0`` with no trials.

    An untried procedure is not a perfect one: the boundary is documented as
    0.0, never as 1.0 or ``None``, so a ranking tie-break can compare it
    without a special case.
    """
    if not isinstance(procedure, Procedure):
        raise ValueError(
            f"success_rate needs a Procedure, got {type(procedure).__name__}"
        )
    trials = procedure.successes + procedure.failures
    if trials == 0:
        return 0.0
    return procedure.successes / trials


def _procedure_tokens(procedure: Procedure) -> frozenset:
    """The distinct tokens of a procedure's matchable text: name, tags, steps."""
    parts = [procedure.name, *procedure.tags]
    parts.extend(step.instruction for step in procedure.steps)
    return frozenset(token for part in parts for token in _tokens(part))


def rank_procedures(
    procedures: object, *, query: Optional[str] = None, limit: Optional[int] = None
) -> Tuple[Procedure, ...]:
    """Deterministic relevance over keyword overlap, by one total order.

    A procedure's score is the number of distinct query tokens appearing in its
    name, tags and step instructions (tokenisation: lowercase ``[a-z0-9_]+``
    minus the documented stopword list, stdlib ``re`` only). The total order is
    overlap count desc, then ``success_rate`` desc, then ``id`` asc -- so two
    insertion orders cannot disagree. Zero-overlap procedures are never
    filtered out: the ranking is total, and ``query=None`` ranks purely by the
    tie-breaks. ``limit`` truncates the ranked tuple; a negative or non-integer
    limit is refused loudly.
    """
    items = _as_procedures(procedures, context="rank_procedures")
    if query is not None and (not isinstance(query, str) or not query.strip()):
        raise ValueError(
            f"rank_procedures needs a non-empty query string or None, "
            f"got {query!r}"
        )
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
    ):
        raise ValueError(
            f"rank_procedures limit must be a non-negative integer or None, "
            f"got {limit!r}"
        )
    query_tokens = set(_tokens(query)) if query is not None else set()
    scored = []
    for item in items:
        overlap = (
            len(query_tokens & _procedure_tokens(item)) if query_tokens else 0
        )
        # Descending overlap and success_rate, ascending id: negate the
        # descending keys so one plain sort gives the documented total order.
        scored.append((-overlap, -success_rate(item), item.id, item))
    scored.sort(key=lambda row: row[:3])
    ranked = tuple(row[3] for row in scored)
    return ranked[:limit] if limit is not None else ranked


@dataclass(frozen=True)
class ProcedureMemory:
    """An immutable container of procedures: the S7 curation surface in object form.

    A small convenience over the pure functions -- ``add`` returns a new
    container and refuses duplicate ids, ``record_outcome`` returns a new
    container through the pure function, and ``rank``/``best`` delegate to
    ``rank_procedures``. The constructor refuses duplicate ids too, because an
    ambiguous id is exactly what the feedback surface refuses to act on.
    Nothing is ever deleted: curation changes a counter, and the container
    keeps every procedure it was given.
    """

    procedures: Tuple[Procedure, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "procedures", tuple(self.procedures))
        seen = set()
        for item in self.procedures:
            if not isinstance(item, Procedure):
                raise ValueError(
                    f"ProcedureMemory needs Procedure values, "
                    f"got {type(item).__name__}"
                )
            if item.id in seen:
                raise ValueError(
                    f"duplicate procedure id {item.id!r}; "
                    "procedure ids must be unique"
                )
            seen.add(item.id)

    def __len__(self) -> int:
        return len(self.procedures)

    def add(self, procedure: Procedure) -> "ProcedureMemory":
        """A new container with *procedure* appended; duplicate ids refuse."""
        if not isinstance(procedure, Procedure):
            raise ValueError(f"add needs a Procedure, got {type(procedure).__name__}")
        for item in self.procedures:
            if item.id == procedure.id:
                raise ValueError(
                    f"duplicate procedure id {procedure.id!r}; "
                    "procedure ids must be unique"
                )
        return dataclass_replace(
            self, procedures=self.procedures + (procedure,)
        )

    def record_outcome(
        self, procedure_id: str, *, success: bool, now: str
    ) -> "ProcedureMemory":
        """A new container with one trial recorded through the pure function."""
        return dataclass_replace(
            self,
            procedures=record_outcome(
                self.procedures, procedure_id, success=success, now=now
            ),
        )

    def rank(
        self, *, query: Optional[str] = None, limit: Optional[int] = None
    ) -> Tuple[Procedure, ...]:
        """The relevance surface: the documented total order over the procedures."""
        return rank_procedures(self.procedures, query=query, limit=limit)

    def best(self, *, query: Optional[str] = None) -> Optional[Procedure]:
        """The top of the ranking, or ``None`` when the container is empty."""
        ranked = rank_procedures(self.procedures, query=query, limit=1)
        return ranked[0] if ranked else None