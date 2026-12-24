"""Retention/forgetting: append-only archival and validity policy.

Spec: ``odd/tasks/brain-memory.md`` T35 (S8 adaptive forgetting/retention --
append-only archival/validity, never physical deletion; depends on recency,
access count, salience and invalidation; S2 zero dependency, inert by default).

What this is: the "what to let go of" surface -- a deterministic policy that
ranks every memory by how well it is still evidenced and archives the weakly
evidenced ones. **Physical deletion is never performed anywhere in this
module.** Forgetting here is archival and validity only, the same
append-only/bitemporal rule the repo's contradiction layer already enforces:
an invalidated memory is scored ``0.0`` and stays in the pool for the audit
(``src/contradiction.py``), and an archived memory keeps every field it had --
only the ``archived_at`` stamp is added. Nothing is dropped, edited or removed;
a policy pass returns a new tuple and the original records stay citable.

It is a pure-data module: one frozen record and a handful of pure functions
over tuples of that record. The standard library is the entire dependency
list, ``dependencies`` stays ``[]``, and nothing here is imported by any
default retrieval path -- this module is explicit curation only, and an unset
environment changes nothing because it reads no environment knob at all.

The record. A ``RetentionItem`` is a frozen dataclass:

* ``id``, ``content`` -- non-empty strings;
* ``created_at``, ``last_accessed_at`` -- optional instants, always
  timezone-aware ISO-8601 strings when present (the ``Z`` suffix included on
  Python 3.11+);
* ``access_count`` -- a non-negative integer (a ``bool`` is not one);
* ``salience`` -- a finite number within ``[0.0, 1.0]``, default ``0.0``
  (the same range and the same two error shapes ``memory_stack.Observation``
  validates for its salience field);
* ``invalidated`` -- a ``bool``, default ``False``: the validity flag the
  contradiction layer's invalidation would set;
* ``archived_at`` -- an optional instant: the archival stamp, ``None`` while
  the item is active;
* ``scope`` -- an optional non-empty string.

Every violation raises ``ValueError`` with the exact message pinned by
``tests/test_memory_retention.py``; nothing is silently coerced (a malformed
instant is refused at construction, so no scoring function ever meets an
unparseable stamp).

The clock is always injected. Every time-aware function takes ``now`` as a
timezone-aware ISO-8601 instant string and validates it loudly; no function
reads the system time, and no function reads the process environment.

The functions (all tuple-in / tuple-out, never mutating their input):

* ``retention_score(item, *, now, half_life_days=30.0, access_boost=0.05,
  salience_boost=0.25) -> float`` in ``[0.0, 1.0]``: an Ebbinghaus-style
  exponential decay from the last evidence instant -- ``last_accessed_at``
  when present, else ``created_at`` -- halving every ``half_life_days``, plus
  the retrieval-practice boost ``access_boost * access_count`` (each past
  retrieval keeps the memory stronger) and the salience boost
  ``salience_boost * salience``, clamped into the unit interval. An
  invalidated item scores exactly ``0.0`` whatever its other evidence. A
  missing instant is handled deterministically and never raises: an item with
  no evidence instant at all decays fully (decay ``0.0`` -- an unobserved
  existence is forgotten) and the boosts still apply on top; an evidence
  instant after ``now`` is clamped to no decay. The three boost constants are
  stated priors chosen for the documented shape of the curve, not fitted to
  any dataset;
* ``active_items(items)`` / ``archived_items(items)`` -- the split by
  ``archived_at``, each in the documented total order (``id`` asc), so two
  insertion orders cannot disagree;
* ``classify_retention(items, *, now, threshold)`` -- the policy decision over
  the **active** items (archived items are excluded: the forgetting already
  happened and a passthrough keeps its original stamp): score ``>= threshold``
  retains, the rest are archive candidates. Each group is ordered by score
  desc then ``id`` asc -- one documented total order, tie-break included;
* ``archive_items(items, ids, *, now)`` -- the forgetting mechanism, and the
  append-only guarantee in action: a new tuple with ``archived_at = now`` set
  on exactly the given ids, every other field preserved verbatim
  (``content``, ``created_at``, ``last_accessed_at``, ``access_count``,
  ``salience``, ``invalidated``, ``scope``), no id ever dropped and the input
  order kept. Idempotent: archiving an already-archived id keeps the original
  ``archived_at`` -- the first stamp is the fact. An unknown id (or an id
  duplicated in the input, or a non-tuple ``ids``) raises loudly;
* ``record_access(items, item_id, *, now)`` -- the retrieval-practice effect
  the score reads: ``access_count`` bumped by exactly one and
  ``last_accessed_at`` stamped with the caller's ``now`` verbatim. An unknown
  or duplicate id raises loudly naming the id.

One documented total order for every ranked result -- score desc, then ``id``
asc -- and ``id`` asc for the filter results, so two runs or two insertion
orders cannot disagree.
"""

from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime
import math
from typing import Optional, Tuple

__all__ = [
    "DEFAULT_ACCESS_BOOST",
    "DEFAULT_HALF_LIFE_DAYS",
    "DEFAULT_SALIENCE_BOOST",
    "RetentionItem",
    "active_items",
    "archive_items",
    "archived_items",
    "classify_retention",
    "record_access",
    "retention_score",
]

# The stated priors of the retention curve. These are documented defaults that
# give the curve its shape -- a 30-day half-life, a small per-access boost and
# a quarter-point salience ceiling -- not parameters fitted to any dataset.
DEFAULT_HALF_LIFE_DAYS: float = 30.0
DEFAULT_ACCESS_BOOST: float = 0.05
DEFAULT_SALIENCE_BOOST: float = 0.25

_SECONDS_PER_DAY = 86400.0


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
    """Parse an instant already validated by ``RetentionItem`` construction."""
    return datetime.fromisoformat(value)


def _now_instant(now: object) -> datetime:
    """The one validation of the injected ``now`` every time-aware call pays."""
    return _require_instant(
        now, message=f"now must be a timezone-aware ISO-8601 instant, got {now!r}"
    )


def _validate_salience(value: object) -> float:
    """The salience validation, in ``memory_stack.Observation``'s own shape.

    Finite numbers only (``bool`` refused), within ``[0.0, 1.0]``; the exact
    error texts mirror the ones ``Observation`` pins, so the two surfaces read
    the same range the same way.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"RetentionItem salience must be a finite number, got {value!r}"
        )
    number = float(value)
    if number < 0.0 or number > 1.0:
        raise ValueError(
            f"RetentionItem salience must be within [0.0, 1.0], got {value!r}"
        )
    return number


@dataclass(frozen=True)
class RetentionItem:
    """One memory under the retention policy: identity, evidence, validity.

    Frozen so a policy pass hands the same value between callers without one
    rewriting it behind another's back. Every field is validated in
    ``__post_init__`` with the exact messages pinned by the contract tests:
    non-empty ``id``/``content``; ``created_at``/``last_accessed_at``/
    ``archived_at`` timezone-aware ISO-8601 when present; ``access_count`` a
    non-negative integer (a ``bool`` is refused); ``salience`` a finite number
    within ``[0.0, 1.0]``; ``invalidated`` a ``bool``; ``scope`` a non-empty
    string or ``None``.
    """

    id: str
    content: str
    created_at: Optional[str] = None
    last_accessed_at: Optional[str] = None
    access_count: int = 0
    salience: float = 0.0
    invalidated: bool = False
    archived_at: Optional[str] = None
    scope: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(
                f"RetentionItem id must be a non-empty string, got {self.id!r}"
            )
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError(
                f"RetentionItem content must be a non-empty string, "
                f"got {self.content!r}"
            )
        if self.created_at is not None:
            _require_instant(
                self.created_at,
                message=(
                    "RetentionItem created_at must be a timezone-aware "
                    f"ISO-8601 instant or None, got {self.created_at!r}"
                ),
            )
        if self.last_accessed_at is not None:
            _require_instant(
                self.last_accessed_at,
                message=(
                    "RetentionItem last_accessed_at must be a timezone-aware "
                    f"ISO-8601 instant or None, got {self.last_accessed_at!r}"
                ),
            )
        if isinstance(self.access_count, bool) or not isinstance(
            self.access_count, int
        ) or self.access_count < 0:
            raise ValueError(
                "RetentionItem access_count must be a non-negative integer, "
                f"got {self.access_count!r}"
            )
        object.__setattr__(self, "salience", _validate_salience(self.salience))
        if not isinstance(self.invalidated, bool):
            raise ValueError(
                f"RetentionItem invalidated must be a bool, "
                f"got {self.invalidated!r}"
            )
        if self.archived_at is not None:
            _require_instant(
                self.archived_at,
                message=(
                    "RetentionItem archived_at must be a timezone-aware "
                    f"ISO-8601 instant or None, got {self.archived_at!r}"
                ),
            )
        if self.scope is not None and (
            not isinstance(self.scope, str) or not self.scope.strip()
        ):
            raise ValueError(
                f"RetentionItem scope must be a non-empty string or None, "
                f"got {self.scope!r}"
            )


def _as_items(items: object, *, context: str) -> Tuple[RetentionItem, ...]:
    """The input as a validated tuple of ``RetentionItem``.

    Every element must be a ``RetentionItem`` -- a foreign element is refused
    loudly with its position instead of being coerced or skipped -- and a
    non-iterable input (a string included) is refused with its own message.
    """
    if isinstance(items, (str, bytes)) or not hasattr(items, "__iter__"):
        raise ValueError(
            f"{context} needs an iterable of RetentionItem, got {items!r}"
        )
    try:
        values = tuple(items)
    except TypeError as exc:
        raise ValueError(
            f"{context} needs an iterable of RetentionItem, got {items!r}"
        ) from exc
    for position, item in enumerate(values):
        if not isinstance(item, RetentionItem):
            raise ValueError(
                f"{context} needs RetentionItem values, "
                f"got {type(item).__name__} at position {position}"
            )
    return values


def retention_score(
    item: object,
    *,
    now: str,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    access_boost: float = DEFAULT_ACCESS_BOOST,
    salience_boost: float = DEFAULT_SALIENCE_BOOST,
) -> float:
    """The Ebbinghaus-style retention score of one item, in ``[0.0, 1.0]``.

    The decay runs from the last evidence instant -- ``last_accessed_at`` when
    present, else ``created_at`` -- halving every ``half_life_days``; the
    retrieval-practice boost ``access_boost * access_count`` and the salience
    boost ``salience_boost * salience`` are added on top, and the result is
    clamped into the unit interval. An invalidated item scores exactly ``0.0``
    whatever its other evidence (the contradiction layer's rule: scored 0.0,
    not deleted). A missing instant never raises: an item with no evidence
    instant at all decays fully (decay ``0.0`` -- an unobserved existence is
    forgotten) and the boosts still apply; an evidence instant after ``now``
    is clamped to no decay. The three knobs are stated priors, not fitted
    parameters; ``half_life_days`` must be a positive finite number and the
    boosts finite numbers, all validated loudly.
    """
    if not isinstance(item, RetentionItem):
        raise ValueError(
            f"retention_score needs a RetentionItem, got {type(item).__name__}"
        )
    instant = _now_instant(now)
    if (
        isinstance(half_life_days, bool)
        or not isinstance(half_life_days, (int, float))
        or not math.isfinite(half_life_days)
        or half_life_days <= 0.0
    ):
        raise ValueError(
            "retention_score half_life_days must be a positive finite "
            f"number, got {half_life_days!r}"
        )
    if (
        isinstance(access_boost, bool)
        or not isinstance(access_boost, (int, float))
        or not math.isfinite(access_boost)
    ):
        raise ValueError(
            f"retention_score access_boost must be a finite number, "
            f"got {access_boost!r}"
        )
    if (
        isinstance(salience_boost, bool)
        or not isinstance(salience_boost, (int, float))
        or not math.isfinite(salience_boost)
    ):
        raise ValueError(
            f"retention_score salience_boost must be a finite number, "
            f"got {salience_boost!r}"
        )
    if item.invalidated:
        return 0.0
    evidence = (
        item.last_accessed_at if item.last_accessed_at is not None
        else item.created_at
    )
    if evidence is None:
        # No evidence instant at all: the documented deterministic handling --
        # an unobserved existence decays fully, and the boosts still apply.
        decay = 0.0
    else:
        age_days = (
            instant - _instant_of(evidence)
        ).total_seconds() / _SECONDS_PER_DAY
        if age_days < 0.0:
            age_days = 0.0  # an evidence instant after now: no decay
        decay = 0.5 ** (age_days / half_life_days)
    score = decay + access_boost * item.access_count + salience_boost * item.salience
    return min(1.0, max(0.0, score))


def active_items(items: object) -> Tuple[RetentionItem, ...]:
    """Every item not yet archived, in the documented total order (``id`` asc)."""
    values = _as_items(items, context="active_items")
    matched = [item for item in values if item.archived_at is None]
    return tuple(sorted(matched, key=lambda item: item.id))


def archived_items(items: object) -> Tuple[RetentionItem, ...]:
    """Every item carrying an ``archived_at`` stamp, in ``id`` asc order."""
    values = _as_items(items, context="archived_items")
    matched = [item for item in values if item.archived_at is not None]
    return tuple(sorted(matched, key=lambda item: item.id))


def classify_retention(
    items: object, *, now: str, threshold: float
) -> Tuple[Tuple[RetentionItem, ...], Tuple[RetentionItem, ...]]:
    """The policy split over the active items: retain vs archive candidates.

    Archived items are excluded -- the forgetting already happened, and a
    passthrough keeps its original ``archived_at`` stamp. An active item
    retains when its ``retention_score`` (the documented default priors) is
    ``>= threshold``; the rest are archive candidates. Each group is ordered
    by score desc then ``id`` asc -- one documented total order, tie-break
    included -- so two insertion orders cannot disagree. ``threshold`` must be
    a finite number within ``[0.0, 1.0]``. Returns ``(retained,
    archive_candidates)``; physical deletion is never performed -- the archive
    candidates are only candidates until ``archive_items`` stamps them.
    """
    values = _as_items(items, context="classify_retention")
    _now_instant(now)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or threshold < 0.0
        or threshold > 1.0
    ):
        raise ValueError(
            "classify_retention threshold must be a finite number within "
            f"[0.0, 1.0], got {threshold!r}"
        )
    scored = [
        (retention_score(item, now=now), item)
        for item in values
        if item.archived_at is None
    ]
    retained = [row for row in scored if row[0] >= threshold]
    archive_candidates = [row for row in scored if row[0] < threshold]
    # Descending score, ascending id: negate the score so one plain sort gives
    # the documented total order.
    retained.sort(key=lambda row: (-row[0], row[1].id))
    archive_candidates.sort(key=lambda row: (-row[0], row[1].id))
    return (
        tuple(row[1] for row in retained),
        tuple(row[1] for row in archive_candidates),
    )


def archive_items(
    items: object, ids: Tuple[str, ...], *, now: str
) -> Tuple[RetentionItem, ...]:
    """Stamp ``archived_at = now`` on exactly the given ids -- append-only.

    The forgetting mechanism of S8, and the reason nothing is ever physically
    deleted here: a new tuple in which the named items carry ``archived_at``
    and every other field -- ``content``, ``created_at``,
    ``last_accessed_at``, ``access_count``, ``salience``, ``invalidated``,
    ``scope`` -- is preserved verbatim, no id is dropped and the input order
    is kept. Idempotent: archiving an already-archived id keeps the original
    ``archived_at`` -- the first stamp is the fact, a second call restates it.
    An unknown id, an id duplicated in the input, a non-string id inside
    ``ids`` and a non-tuple ``ids`` each raise ``ValueError`` loudly; an empty
    ``ids`` tuple is a documented no-op. The input is never mutated.
    """
    values = _as_items(items, context="archive_items")
    _now_instant(now)
    if not isinstance(ids, tuple) or any(
        not isinstance(item_id, str) or not item_id.strip() for item_id in ids
    ):
        raise ValueError(
            f"archive_items ids must be a tuple of non-empty strings, got {ids!r}"
        )
    targets = set()
    for item_id in ids:
        matches = [item for item in values if item.id == item_id]
        if not matches:
            raise ValueError(f"archive_items: unknown item id {item_id!r}")
        if len(matches) > 1:
            raise ValueError(
                f"archive_items: duplicate item id {item_id!r}; "
                "item ids must be unique"
            )
        targets.add(item_id)
    updated = tuple(
        dataclass_replace(item, archived_at=now)
        if item.id in targets and item.archived_at is None
        else item
        for item in values
    )
    return updated


def record_access(items: object, item_id: str, *, now: str) -> Tuple[RetentionItem, ...]:
    """Record one retrieval: bump ``access_count`` and stamp ``last_accessed_at``.

    The retrieval-practice effect the retention formula reads: ``access_count``
    is bumped by exactly one and ``last_accessed_at`` takes the caller's
    ``now`` verbatim, so the next ``retention_score`` decays from this access
    instead of from the creation instant. Not idempotent -- every call is one
    retrieval. An unknown id, an id duplicated in the input and a non-string
    id each raise ``ValueError`` naming the id. The input is never mutated and
    the result is always a new tuple with every other item kept by identity.
    """
    values = _as_items(items, context="record_access")
    _now_instant(now)
    if not isinstance(item_id, str) or not item_id.strip():
        raise ValueError(
            f"record_access: item_id must be a non-empty string, got {item_id!r}"
        )
    matches = [item for item in values if item.id == item_id]
    if not matches:
        raise ValueError(f"record_access: unknown item id {item_id!r}")
    if len(matches) > 1:
        raise ValueError(
            f"record_access: duplicate item id {item_id!r}; "
            "item ids must be unique"
        )
    target = matches[0]
    updated = dataclass_replace(
        target,
        access_count=target.access_count + 1,
        last_accessed_at=now,
    )
    return tuple(updated if item is target else item for item in values)