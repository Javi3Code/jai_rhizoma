"""Prospective memory: intentions with time or event triggers.

Spec: ``odd/tasks/brain-memory.md`` T33 (S6 prospective memory -- intentions
with time or event triggers, a ``due()`` query, an injectable clock, explicit
curation only; S2 zero dependency, inert by default).

What this is: the "remembering to remember" surface -- the intentions a being
holds for later, each fired by a time trigger or an event trigger. It is a
pure-data module: one frozen record and a handful of pure functions over
tuples of that record. The standard library is the entire dependency list,
``dependencies`` stays ``[]``, and nothing here is imported by any default
retrieval path -- this module is explicit curation only, and an unset
environment changes nothing because it reads no environment knob at all.

The record. An ``Intention`` is a frozen dataclass:

* ``id``, ``content`` -- non-empty strings;
* ``trigger_kind`` -- a closed vocabulary of two: ``"at"`` (a time trigger,
  carried by ``due_at``) and ``"event"`` (an event trigger, carried by
  ``event``). The trigger shape must match the kind: ``"at"`` requires a
  ``due_at`` and forbids an ``event``; ``"event"`` requires a non-empty
  ``event`` name and forbids a ``due_at``;
* ``status`` -- a closed vocabulary: ``"pending"``, ``"done"``,
  ``"cancelled"``;
* ``scope`` -- an optional non-empty string;
* ``created_at``, ``completed_at``, ``due_at`` -- optional instants, always
  timezone-aware ISO-8601 strings (``datetime.fromisoformat`` parses them, the
  ``Z`` suffix included on Python 3.11+);
* the status/completed_at invariant: ``"done"`` requires a ``completed_at``
  instant, every other status forbids one.

Every violation raises ``ValueError`` with the exact message pinned by
``tests/test_memory_prospective.py``; nothing is silently coerced.

The clock is always injected. Every time-aware function takes ``now`` as a
timezone-aware ISO-8601 instant string and validates it loudly; no function
reads the system time, and no function reads the process environment.

The functions (all tuple-in / tuple-out, never mutating their input):

* ``due_intentions(intentions, *, now)`` -- the time surface: pending
  ``"at"`` intentions whose ``due_at <= now``. The boundary is inclusive: an
  intention due exactly at ``now`` is due. Event-triggered intentions never
  appear here -- the two surfaces are separate and an event intention cannot
  carry a ``due_at`` anyway;
* ``trigger_event(intentions, event, *, now)`` -- the event surface: pending
  ``"event"`` intentions whose ``event`` equals *event* exactly (no case
  folding, no stripping). ``now`` is validated for interface consistency but
  event matching is time-independent;
* ``complete_intention(intentions, intention_id, *, now)`` -- moves a pending
  intention to ``"done"`` and stamps ``completed_at`` with the caller's
  ``now`` verbatim. Idempotent: completing an already-done intention returns
  an equivalent tuple and preserves the original ``completed_at``; completing
  a cancelled intention refuses loudly;
* ``cancel_intention(intentions, intention_id, *, now)`` -- moves a pending
  intention to ``"cancelled"`` without stamping ``completed_at`` (cancelling
  is not completing). Idempotent: cancelling an already-cancelled intention
  returns an equivalent tuple; cancelling a done intention refuses loudly;
* ``pending_intentions(intentions)`` -- every pending intention;
* ``upcoming_intentions(intentions, *, now)`` -- pending ``"at"`` intentions
  whose ``due_at`` is strictly after ``now``.

``complete_intention`` and ``cancel_intention`` resolve the id loudly: an
unknown id and a duplicate id in the input each raise ``ValueError`` naming
the id. The read-only functions tolerate duplicates and simply return them.

One documented total order for every result, so two runs -- or two insertion
orders -- cannot disagree: time-triggered intentions first, ordered by their
due instant; then event-triggered intentions, ordered by ``created_at`` (a
missing stamp sorts as earliest); ties broken by ``id``. Instants compare as
parsed values, never as strings, so a mixed offset form cannot reorder
anything.

``ProspectiveMemory`` is a small immutable container over a tuple of
intentions -- the S6 ``due()`` query surface in object form. ``add`` returns a
new container and refuses duplicate ids; ``complete``/``cancel`` return new
containers through the pure functions above; ``due``, ``triggered``,
``pending`` and ``upcoming`` delegate to the pure functions. The pure
functions also accept a ``ProspectiveMemory`` directly.
"""

from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime, timezone
from typing import Optional, Tuple

__all__ = [
    "STATUSES",
    "TRIGGER_KINDS",
    "Intention",
    "ProspectiveMemory",
    "cancel_intention",
    "complete_intention",
    "due_intentions",
    "pending_intentions",
    "trigger_event",
    "upcoming_intentions",
]

# The closed trigger vocabulary: "at" is a time trigger carried by ``due_at``,
# "event" is an event trigger carried by ``event``. Nothing else fires an
# intention, and no shape crosses between the two.
TRIGGER_KINDS: Tuple[str, ...] = ("at", "event")

# The closed status vocabulary: pending is the only firing status; done and
# cancelled are terminal and refuse each other's curation verbs.
STATUSES: Tuple[str, ...] = ("pending", "done", "cancelled")

# The earliest possible instant, the documented stand-in for a missing stamp
# in the total order.
_MIN_INSTANT = datetime(1, 1, 1, tzinfo=timezone.utc)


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


def _instant_of(value: str) -> datetime:
    """Parse an instant already validated by ``Intention`` construction."""
    return datetime.fromisoformat(value)


def _now_instant(now: object) -> datetime:
    """The one validation of the injected ``now`` every time-aware call pays."""
    return _require_instant(
        now, message=f"now must be a timezone-aware ISO-8601 instant, got {now!r}"
    )


@dataclass(frozen=True)
class Intention:
    """One prospective intention: identity, content, trigger, status, stamps.

    Frozen so a curation pass hands the same value between callers without one
    rewriting it behind another's back. Every field is validated in
    ``__post_init__`` with the exact messages pinned by the contract tests:
    non-empty ``id``/``content``; ``trigger_kind`` inside ``TRIGGER_KINDS``
    with the matching trigger shape; ``status`` inside ``STATUSES``;
    ``due_at``/``created_at``/``completed_at`` timezone-aware ISO-8601 when
    present; ``done`` requires ``completed_at``, every other status forbids
    it; ``scope`` a non-empty string or ``None``.
    """

    id: str
    content: str
    trigger_kind: str
    due_at: Optional[str] = None
    event: Optional[str] = None
    status: str = "pending"
    scope: Optional[str] = None
    created_at: Optional[str] = None
    completed_at: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(
                f"Intention id must be a non-empty string, got {self.id!r}"
            )
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError(
                f"Intention content must be a non-empty string, "
                f"got {self.content!r}"
            )
        if self.trigger_kind not in TRIGGER_KINDS:
            raise ValueError(
                f"Intention trigger_kind must be 'at' or 'event', "
                f"got {self.trigger_kind!r}"
            )
        if self.trigger_kind == "at":
            if self.event is not None:
                raise ValueError(
                    f"Intention 'at' trigger must not carry an event, "
                    f"got {self.event!r}"
                )
            if self.due_at is None:
                raise ValueError(
                    "Intention 'at' trigger needs a due_at instant, got None"
                )
            _require_instant(
                self.due_at,
                message=(
                    "Intention due_at must be a timezone-aware ISO-8601 "
                    f"instant, got {self.due_at!r}"
                ),
            )
        else:  # "event"
            if not isinstance(self.event, str) or not self.event.strip():
                raise ValueError(
                    f"Intention 'event' trigger needs a non-empty event name, "
                    f"got {self.event!r}"
                )
            if self.due_at is not None:
                raise ValueError(
                    f"Intention 'event' trigger must not carry a due_at, "
                    f"got {self.due_at!r}"
                )
        if self.status not in STATUSES:
            raise ValueError(
                f"Intention status must be 'pending', 'done' or 'cancelled', "
                f"got {self.status!r}"
            )
        if self.status == "done":
            _require_instant(
                self.completed_at,
                message=(
                    "Intention completed_at must be a timezone-aware ISO-8601 "
                    f"instant when status is 'done', got {self.completed_at!r}"
                ),
            )
        elif self.completed_at is not None:
            raise ValueError(
                "Intention completed_at must be None unless status is 'done', "
                f"got {self.completed_at!r}"
            )
        if self.scope is not None and (
            not isinstance(self.scope, str) or not self.scope.strip()
        ):
            raise ValueError(
                f"Intention scope must be a non-empty string or None, "
                f"got {self.scope!r}"
            )
        if self.created_at is not None:
            _require_instant(
                self.created_at,
                message=(
                    "Intention created_at must be a timezone-aware ISO-8601 "
                    f"instant, got {self.created_at!r}"
                ),
            )


def _order_key(intention: Intention) -> Tuple[bool, datetime, datetime, str]:
    """The one documented total order, defined once for every result.

    ``(due_at is None, due_instant, created_instant, id)``: time-triggered
    intentions come first ordered by their due instant; event-triggered ones
    follow ordered by ``created_at`` (a missing stamp sorts as earliest);
    every tie breaks by ``id``. Instants compare as parsed values, so a mixed
    offset form cannot reorder anything, and two insertion orders of the same
    intentions always produce the same sequence.
    """
    due = _instant_of(intention.due_at) if intention.due_at else _MIN_INSTANT
    created = (
        _instant_of(intention.created_at) if intention.created_at else _MIN_INSTANT
    )
    return (intention.due_at is None, due, created, intention.id)


def _as_intentions(intentions: object, *, context: str) -> Tuple[Intention, ...]:
    """The input as a validated tuple: a ``ProspectiveMemory`` or any iterable.

    Every element must be an ``Intention`` -- a foreign element is refused
    loudly with its position instead of being coerced or skipped, and a
    non-iterable input is refused with its own message.
    """
    if isinstance(intentions, ProspectiveMemory):
        intentions = intentions.intentions
    try:
        items = tuple(intentions)
    except TypeError as exc:
        raise ValueError(
            f"{context} needs an iterable of Intention, got {intentions!r}"
        ) from exc
    for position, item in enumerate(items):
        if not isinstance(item, Intention):
            raise ValueError(
                f"{context} needs Intention values, got {type(item).__name__} "
                f"at position {position}"
            )
    return items


def due_intentions(intentions: object, *, now: str) -> Tuple[Intention, ...]:
    """Pending time-triggered intentions whose ``due_at <= now``.

    The time surface of S6, in its query form: the boundary is inclusive (an
    intention due exactly at ``now`` is due), event-triggered intentions and
    non-pending intentions never appear, and the result follows the module's
    documented total order regardless of the input order. ``now`` is the
    injected clock -- a timezone-aware ISO-8601 instant, validated loudly.
    """
    items = _as_intentions(intentions, context="due_intentions")
    instant = _now_instant(now)
    matched = [
        item
        for item in items
        if item.status == "pending"
        and item.trigger_kind == "at"
        and _instant_of(item.due_at) <= instant
    ]
    return tuple(sorted(matched, key=_order_key))


def trigger_event(intentions: object, event: str, *, now: str) -> Tuple[Intention, ...]:
    """Pending event-triggered intentions whose ``event`` equals *event*.

    The event surface of S6, separate from ``due_intentions`` by construction
    (an event intention cannot carry a ``due_at`` and never appears there).
    Matching is exact string equality -- no case folding, no stripping.
    ``now`` is validated for interface consistency; event matching is
    time-independent.
    """
    items = _as_intentions(intentions, context="trigger_event")
    _now_instant(now)
    if not isinstance(event, str) or not event.strip():
        raise ValueError(
            f"trigger_event needs a non-empty event name, got {event!r}"
        )
    matched = [
        item
        for item in items
        if item.status == "pending"
        and item.trigger_kind == "event"
        and item.event == event
    ]
    return tuple(sorted(matched, key=_order_key))


def _resolve(
    items: Tuple[Intention, ...],
    intention_id: object,
    *,
    context: str,
) -> Intention:
    """The unique intention carrying *intention_id*, or a loud refusal.

    An unknown id, a duplicate id in the input and a non-string id each raise
    ``ValueError`` naming the id, so curation never acts on an ambiguous
    target.
    """
    if not isinstance(intention_id, str) or not intention_id.strip():
        raise ValueError(
            f"{context}: intention_id must be a non-empty string, "
            f"got {intention_id!r}"
        )
    matches = [item for item in items if item.id == intention_id]
    if not matches:
        raise ValueError(f"{context}: unknown intention id {intention_id!r}")
    if len(matches) > 1:
        raise ValueError(
            f"{context}: duplicate intention id {intention_id!r}; "
            "intention ids must be unique"
        )
    return matches[0]


def _curate(
    items: Tuple[Intention, ...],
    target: Intention,
    **changes: Optional[str],
) -> Tuple[Intention, ...]:
    """The input tuple with *target* replaced by its curated copy, position kept."""
    updated = dataclass_replace(target, **changes)
    return tuple(updated if item is target else item for item in items)


def complete_intention(
    intentions: object, intention_id: str, *, now: str
) -> Tuple[Intention, ...]:
    """Mark one intention done, stamping ``completed_at`` with *now* verbatim.

    Idempotent: completing an already-done intention returns an equivalent
    tuple and preserves the original ``completed_at`` -- the first completion
    stamp is the fact, a second call restates it. Completing a cancelled
    intention refuses loudly: cancellation is terminal. The input is never
    mutated and the result is always a new tuple.
    """
    items = _as_intentions(intentions, context="complete_intention")
    _now_instant(now)
    target = _resolve(items, intention_id, context="complete_intention")
    if target.status == "cancelled":
        raise ValueError(
            "complete_intention: intention "
            f"{intention_id!r} is cancelled and cannot be completed"
        )
    if target.status == "done":
        return items
    return _curate(items, target, status="done", completed_at=now)


def cancel_intention(
    intentions: object, intention_id: str, *, now: str
) -> Tuple[Intention, ...]:
    """Cancel one pending intention; ``completed_at`` stays ``None``.

    Cancelling is not completing: the intention is retired, not fulfilled, so
    no ``completed_at`` stamp is written and ``now`` only serves the injected
    clock contract. Idempotent: cancelling an already-cancelled intention
    returns an equivalent tuple. Cancelling a done intention refuses loudly:
    completion is terminal.
    """
    items = _as_intentions(intentions, context="cancel_intention")
    _now_instant(now)
    target = _resolve(items, intention_id, context="cancel_intention")
    if target.status == "done":
        raise ValueError(
            "cancel_intention: intention "
            f"{intention_id!r} is done and cannot be cancelled"
        )
    if target.status == "cancelled":
        return items
    return _curate(items, target, status="cancelled")


def pending_intentions(intentions: object) -> Tuple[Intention, ...]:
    """Every pending intention, in the module's documented total order."""
    items = _as_intentions(intentions, context="pending_intentions")
    matched = [item for item in items if item.status == "pending"]
    return tuple(sorted(matched, key=_order_key))


def upcoming_intentions(intentions: object, *, now: str) -> Tuple[Intention, ...]:
    """Pending time-triggered intentions whose ``due_at`` is strictly after *now*.

    The complement of ``due_intentions`` inside the pending time surface: what
    is not due yet, in the same documented total order.
    """
    items = _as_intentions(intentions, context="upcoming_intentions")
    instant = _now_instant(now)
    matched = [
        item
        for item in items
        if item.status == "pending"
        and item.trigger_kind == "at"
        and _instant_of(item.due_at) > instant
    ]
    return tuple(sorted(matched, key=_order_key))


@dataclass(frozen=True)
class ProspectiveMemory:
    """An immutable container of intentions: the S6 ``due()`` surface in object form.

    A small convenience over the pure functions -- ``add`` returns a new
    container and refuses duplicate ids, ``complete``/``cancel`` return new
    containers through the pure functions, and ``due``, ``triggered``,
    ``pending`` and ``upcoming`` delegate to the pure functions. The
    constructor refuses duplicate ids too, because an ambiguous id is exactly
    what the curation verbs refuse to act on. Nothing is ever deleted:
    curation changes a status, and the container keeps every intention it was
    given.
    """

    intentions: Tuple[Intention, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "intentions", tuple(self.intentions))
        seen = set()
        for item in self.intentions:
            if not isinstance(item, Intention):
                raise ValueError(
                    f"ProspectiveMemory needs Intention values, "
                    f"got {type(item).__name__}"
                )
            if item.id in seen:
                raise ValueError(
                    f"duplicate intention id {item.id!r}; "
                    "intention ids must be unique"
                )
            seen.add(item.id)

    def __len__(self) -> int:
        return len(self.intentions)

    def add(self, intention: Intention) -> "ProspectiveMemory":
        """A new container with *intention* appended; duplicate ids refuse."""
        if not isinstance(intention, Intention):
            raise ValueError(f"add needs an Intention, got {type(intention).__name__}")
        for item in self.intentions:
            if item.id == intention.id:
                raise ValueError(
                    f"duplicate intention id {intention.id!r}; "
                    "intention ids must be unique"
                )
        return dataclass_replace(self, intentions=self.intentions + (intention,))

    def complete(self, intention_id: str, *, now: str) -> "ProspectiveMemory":
        """A new container with *intention_id* completed through the pure function."""
        return dataclass_replace(
            self,
            intentions=complete_intention(self.intentions, intention_id, now=now),
        )

    def cancel(self, intention_id: str, *, now: str) -> "ProspectiveMemory":
        """A new container with *intention_id* cancelled through the pure function."""
        return dataclass_replace(
            self,
            intentions=cancel_intention(self.intentions, intention_id, now=now),
        )

    def due(self, *, now: str) -> Tuple[Intention, ...]:
        """The time surface: pending time-triggered intentions due at ``now``."""
        return due_intentions(self.intentions, now=now)

    def triggered(self, event: str, *, now: str) -> Tuple[Intention, ...]:
        """The event surface: pending event-triggered intentions matching *event*."""
        return trigger_event(self.intentions, event, now=now)

    def pending(self) -> Tuple[Intention, ...]:
        """Every pending intention, in the documented total order."""
        return pending_intentions(self.intentions)

    def upcoming(self, *, now: str) -> Tuple[Intention, ...]:
        """Pending time-triggered intentions due strictly after ``now``."""
        return upcoming_intentions(self.intentions, now=now)