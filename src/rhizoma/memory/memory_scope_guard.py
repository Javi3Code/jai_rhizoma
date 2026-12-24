"""Opt-in per-agent scope-enforcement guard at the storage boundary (T48, S4).

Spec: ``odd/tasks/memory-os.md`` S4 -- scope filtering is caller-owned today,
so every caller has to pre-filter or a scope leak is one forgotten call away.
This module adds the enforcement the audit named: a wrapper around a candidate
store that filters reads through the repository's own scope semantics and
refuses out-of-scope writes, so a host that trusts its storage boundary can
enforce caller-owned isolation in one place.

What it is not, documented loudly:

* **not an auth or identity system.** ``caller_scope`` must be supplied by a
  trusted host layer -- the guard believes what it is told and cannot verify
  who is calling;
* **not a hide.** It guards the storage boundary it wraps; a caller who holds
  the underlying source bypasses it entirely;
* **not wired by default.** Nothing in the retrieval paths imports this module
  (``tests/test_memory_scope_guard.py`` pins that with a grep): enforcement is
  opt-in, and the default paths are byte-for-byte unchanged without it.

Scope semantics are reused, never duplicated: rows are read through
``candidate_store.normalize_scope`` / ``candidate_store.scope_matches`` -- the
same taxonomy the shipped scope tests use -- so flat scope fields, a nested
``scope`` mapping, ``metadata.scope``, and ``Candidate`` objects all behave
exactly as they do elsewhere in the repository.

Policy, pinned:

* a row without scope metadata (its normalized scope carries no field at all)
  is **denied by default** -- the least-leaky default -- and visible to every
  caller only when ``allow_unscoped=True`` is explicit;
* a row whose scope is malformed (unknown kind/visibility, a non-mapping
  scope) is denied and counted, never leaked and never raised;
* an empty ``caller_scope``, or one carrying no identity field (``agent``,
  ``project`` or ``user``), raises ``ValueError`` with the exact message
  ``CALLER_SCOPE_ERROR_MESSAGE``: an anonymous caller must not look like a
  working configuration;
* ``add``/``upsert`` validate every item before anything reaches the
  underlying store (all-or-nothing, like ``InMemoryCandidateStore``); an
  item outside the caller's scope raises ``ScopeViolationError``. A read-only
  backing store keeps raising its own ``ReadOnlyCandidateStoreError``
  unchanged. ``delete`` is refused outright: ids carry no scope, so ownership
  cannot be verified at the boundary -- a silent pass-through would be the
  leak this module exists to prevent.

Stdlib only (plus the sibling ``candidate_store``), no environment variable,
``dependencies = []`` unchanged.
"""

from dataclasses import dataclass
from typing import Any, Iterable, List, Mapping, Optional, Tuple

from rhizoma.core.candidate_store import (
    Candidate,
    CandidateStore,
    CandidateStoreError,
    normalize_scope,
    scope_matches,
)

__all__ = [
    "CALLER_IDENTITY_FIELDS",
    "CALLER_SCOPE_ERROR_MESSAGE",
    "DELETE_REFUSAL_MESSAGE",
    "GuardStats",
    "GuardedCandidateSource",
    "ScopeViolationError",
    "enforce_scope",
]

# The scope identity fields a caller_scope must carry at least one of: the
# per-agent isolation the guard exists for. ``visibility`` alone is a
# permission, not an identity, and would make an anonymous caller match.
CALLER_IDENTITY_FIELDS: Tuple[str, ...] = ("agent", "project", "user")

# The exact refusal for a caller_scope that is empty, absent, not a mapping,
# or carries no identity field. Callers get ``f"{message}; got {value!r}"``.
CALLER_SCOPE_ERROR_MESSAGE: str = (
    "caller_scope must be a non-empty mapping carrying at least one "
    "identity field ('agent', 'project' or 'user')"
)

# The exact refusal for ``delete``: ids carry no scope the guard could check.
DELETE_REFUSAL_MESSAGE: str = (
    "scope violation: delete refused on a guarded candidate store: "
    "ids carry no scope, so ownership cannot be verified at the boundary"
)


class ScopeViolationError(CandidateStoreError):
    """An item or operation the caller's scope does not allow was refused.

    A subclass of ``CandidateStoreError`` so a caller that already catches the
    store family's errors keeps working; reads never raise it -- only the
    write paths of ``GuardedCandidateSource`` do.
    """


@dataclass(frozen=True)
class GuardStats:
    """What the guard has done so far, as read-only data.

    ``returned`` is the number of rows that passed the caller's scope across
    all searches of this guard; ``denied`` the number the scope refused
    (malformed scopes included -- a denied row is a row the guard did not
    leak). Deterministic: the same sequence of calls gives the same counts.
    """

    returned: int
    denied: int


def _require_caller_scope(caller_scope: Any) -> None:
    """The one validation for a caller_scope: a mapping with an identity.

    Loud on every shape that would leave the caller anonymous -- absent,
    empty, not a mapping, or carrying no ``agent``/``project``/``user`` --
    because an empty filter matches plain items and would hand every unscoped
    row to every caller. An unknown ``kind``/``visibility`` in the mapping is
    refused by ``normalize_scope`` itself, with its own exact message.
    """
    if isinstance(caller_scope, Mapping):
        try:
            normalized = normalize_scope(caller_scope)
        except ValueError:
            normalized = None
        if normalized is not None and any(
            normalized.get(field) for field in CALLER_IDENTITY_FIELDS
        ):
            return
    raise ValueError(f"{CALLER_SCOPE_ERROR_MESSAGE}; got {caller_scope!r}")


def _row_allowed(item: Any, caller_scope: Mapping[str, Any], allow_unscoped: bool) -> bool:
    """Whether one row passes the caller's scope. Never raises, never leaks.

    A row whose scope cannot be read (``normalize_scope``/``scope_matches``
    refuse an unknown kind/visibility or a non-mapping scope) is denied: a
    malformed scope must never become a pass. A row with no scope metadata at
    all follows the documented default -- denied unless ``allow_unscoped``.
    """
    try:
        scope = normalize_scope(item)
    except (TypeError, ValueError):
        return False
    if all(value is None for value in scope.values()):
        # No scope field carried: the least-leaky default applies.
        return bool(allow_unscoped)
    try:
        return scope_matches(item, caller_scope)
    except (TypeError, ValueError):
        return False


def enforce_scope(
    rows: Iterable[Any],
    caller_scope: Mapping[str, Any],
    *,
    allow_unscoped: bool = False,
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
    """Split *rows* into ``(allowed, denied)`` for *caller_scope*, pure.

    Order is preserved in both results, the inputs are never mutated and the
    rows themselves are returned unchanged (the same objects, filtered).
    Deterministic: the same rows and scope always split the same way. See the
    module docstring for the unscoped and malformed-scope policies; the exact
    ``CALLER_SCOPE_ERROR_MESSAGE`` refusal applies to an anonymous scope.
    """
    _require_caller_scope(caller_scope)
    allowed: List[Any] = []
    denied: List[Any] = []
    for item in rows:
        if _row_allowed(item, caller_scope, allow_unscoped):
            allowed.append(item)
        else:
            denied.append(item)
    return tuple(allowed), tuple(denied)


def _write_item_id(item: Any) -> str:
    """The id of a write item for the refusal message, or ``<unknown>``."""
    if isinstance(item, Candidate):
        return repr(item.id)
    if isinstance(item, Mapping) and "id" in item:
        return repr(item["id"])
    return "<unknown>"


class GuardedCandidateSource:
    """A ``CandidateStore`` over an underlying source, enforced by scope.

    Satisfies the structural ``CandidateStore`` protocol -- ``name``,
    ``last_error``, ``is_available``, ``search``, ``add``, ``upsert``,
    ``delete`` -- and delegates every read to the underlying source once, then
    filters its rows through the caller's scope (``enforce_scope``). The
    underlying store is never mutated by the guard: it sees one read per
    ``search`` and only the writes that passed validation.

    ``caller_scope`` is validated at construction with the exact documented
    refusal and must come from a trusted host layer -- this is a boundary
    guard, not an identity system, and it cannot hide anything from a caller
    who bypasses the wrapper. ``name`` keeps the underlying store's identity;
    ``last_error`` mirrors the underlying source's read diagnosis (and records
    a scope-violation refusal, the way the shipped read-only adapters record
    theirs); ``stats``/``denied_count`` are the cumulative enforcement data.

    Writes: every item is validated before anything reaches the underlying
    store, so a batch with one out-of-scope item writes nothing (all-or-nothing,
    matching ``InMemoryCandidateStore``). An out-of-scope item raises
    ``ScopeViolationError``; an in-scope item passes through, and a read-only
    backing store keeps raising its own ``ReadOnlyCandidateStoreError``
    unchanged. ``delete`` is refused outright -- ids carry no scope the guard
    could verify (``DELETE_REFUSAL_MESSAGE``).
    """

    def __init__(
        self,
        source: CandidateStore,
        caller_scope: Mapping[str, Any],
        *,
        allow_unscoped: bool = False,
    ) -> None:
        _require_caller_scope(caller_scope)
        self._source = source
        # A copy: the caller mutating its mapping afterwards must not change
        # enforcement mid-flight, and the guard never mutates the mapping.
        self._caller_scope: Mapping[str, Any] = dict(caller_scope)
        self._allow_unscoped = bool(allow_unscoped)
        self._returned = 0
        self._denied = 0
        self._last_error: Optional[str] = None

    @property
    def source(self) -> CandidateStore:
        """The underlying store, for a caller that wants to audit it."""
        return self._source

    @property
    def name(self) -> str:
        """The underlying store's own identity, kept."""
        return self._source.name

    @property
    def last_error(self) -> Optional[str]:
        """The mirrored read diagnosis, or the last scope-violation refusal."""
        return self._last_error

    @property
    def stats(self) -> GuardStats:
        """Cumulative ``(returned, denied)`` counts, as read-only data."""
        return GuardStats(returned=self._returned, denied=self._denied)

    @property
    def denied_count(self) -> int:
        """How many rows the scope has refused so far."""
        return self._denied

    def is_available(self) -> bool:
        """The underlying store's own answer. Never raises."""
        try:
            return bool(self._source.is_available())
        except Exception:
            return False

    def search(self, query: str, top_k: int = 10) -> List[Candidate]:
        """One underlying read, then the scope filter. Never raises.

        ``top_k`` stays the underlying store's limit -- the guard filters what
        the store returned and does not re-decide its query policy -- so a
        filtered search can return fewer than ``top_k`` rows; that is the
        boundary doing its job, not a quota.
        """
        rows = self._source.search(query, top_k)
        # Mirror, not hide: the source's own diagnosis is the only way to tell
        # "no matches" from "broken", exactly as the shipped adapters do.
        self._last_error = self._source.last_error
        allowed, denied = enforce_scope(
            rows, self._caller_scope, allow_unscoped=self._allow_unscoped
        )
        self._returned += len(allowed)
        self._denied += len(denied)
        return list(allowed)

    def _validate_write(self, operation: str, items: List[Any]) -> None:
        """Every item checked before anything is delegated: all-or-nothing."""
        for item in items:
            if not _row_allowed(item, self._caller_scope, self._allow_unscoped):
                self._last_error = f"scope_violation: {operation} refused"
                raise ScopeViolationError(
                    f"scope violation: item {_write_item_id(item)} is not "
                    f"allowed for caller scope; {operation} refused"
                )

    def add(self, candidates: Iterable[Candidate]) -> int:
        items = list(candidates)
        self._validate_write("add", items)
        return self._source.add(items)

    def upsert(self, candidates: Iterable[Candidate]) -> int:
        items = list(candidates)
        self._validate_write("upsert", items)
        return self._source.upsert(items)

    def delete(self, ids: Iterable[Any]) -> int:
        # Refused, not passed through: an id carries no scope, so the guard
        # cannot verify ownership at the boundary. A silent pass would be the
        # exact leak this module exists to prevent.
        self._last_error = "scope_violation: delete refused"
        raise ScopeViolationError(DELETE_REFUSAL_MESSAGE)
