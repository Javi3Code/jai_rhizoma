"""Canonical entity identity for the memory stack: keys, aliases, resolution.

Spec: ``odd/tasks/identity-ontology.md`` T2 (S2).

This module is the identity layer of the layered memory stack. Its job is
narrow and deterministic: turn any entity surface form into one canonical
key (``canonical_key``), keep the aliases that belong to each entity
(``EntityIdentity`` and ``IdentityRegistry``), and resolve any surface form
back to its canonical key without ever silently rebinding one entity onto
another (``IdentityConflictError``).

Inert by default. Importing this module registers nothing: it never imports
``memory_stack`` at runtime, never touches a file, an environment variable
or the network, and leaves the default ``memory_stack`` registry empty. The
layer joins the stack only when a caller registers it explicitly through
``memory_stack.register_adapter``.

Structural ``MemoryPort`` conformance: ``IdentityLayerAdapter`` satisfies
the ``memory_stack`` port protocol -- a ``name``, ``read(key) -> tuple of
observations`` and ``write(items) -> int`` -- by having those members: no
base class, no import of ``memory_stack`` needed, nothing inherited.
Identity records travel as ``Observation`` records through the layer stack
exactly like any other port's records, and the adapter is in-memory only.

The standard library is the entire dependency list -- ``unicodedata``,
``dataclasses`` and ``typing`` -- so ``dependencies = []`` stays.
"""

import unicodedata
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Dict,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
)

if TYPE_CHECKING:  # annotations only: this module never imports memory_stack
    from memory_stack import Observation


def canonical_key(text: str) -> str:
    """The deterministic canonical entity key of *text*.

    The exact rule, in order:

    1. Unicode NFKC normalization (``unicodedata.normalize("NFKC", text)``);
    2. ``str.casefold`` (so ``"SS"`` and ``"ß"`` fold to the same key);
    3. whitespace trimming and collapse: leading/trailing whitespace is
       trimmed and every internal whitespace run becomes a single space
       separator (any Unicode whitespace counts; NFKC already maps NBSP to a
       plain space).

    The result is idempotent -- ``canonical_key(canonical_key(x)) ==
    canonical_key(x)`` for every valid input -- and deterministic: the same
    input always produces the same key in every run, on every platform, with
    no clock, locale or network involved.

    Loud refusals: a non-string raises ``ValueError`` with the exact text
    ``"canonical_key needs a string, got <type>"``; a string that is blank
    (empty, or whitespace-only after normalization) raises ``ValueError``
    with the exact text ``"canonical_key needs a non-blank string"``.
    """
    if not isinstance(text, str):
        raise ValueError(f"canonical_key needs a string, got {type(text).__name__}")
    folded = unicodedata.normalize("NFKC", text).casefold()
    key = " ".join(folded.split())
    if not key:
        raise ValueError("canonical_key needs a non-blank string")
    return key


@dataclass(frozen=True)
class EntityIdentity:
    """One entity: its canonical key plus its sorted, deduplicated aliases.

    Field names: ``canonical`` is the entity's canonical key (always the
    output of ``canonical_key``) and ``aliases`` is the tuple of its aliases,
    each canonicalized the same way, sorted lexicographically and
    deduplicated. An alias that canonicalizes to the canonical key itself is
    dropped -- an entity is never its own alias. Both fields are validated
    and normalized in ``__post_init__``, so a stored identity is always
    canonical, and the dataclass is frozen: a held identity can never be
    mutated behind a caller's back.

    Loud refusals: a non-string or blank canonical or alias raises
    ``ValueError`` -- ``canonical_key``'s messages for the canonical and for
    blank aliases, and ``"EntityIdentity aliases need strings, got <type>"``
    for a non-string alias.
    """

    canonical: str
    aliases: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.aliases, tuple):
            object.__setattr__(self, "aliases", tuple(self.aliases))
        canonical = canonical_key(self.canonical)
        normalized: List[str] = []
        seen: Set[str] = set()
        for alias in self.aliases:
            if not isinstance(alias, str):
                raise ValueError(
                    f"EntityIdentity aliases need strings, got {type(alias).__name__}"
                )
            normalized_alias = canonical_key(alias)
            if normalized_alias == canonical or normalized_alias in seen:
                continue
            seen.add(normalized_alias)
            normalized.append(normalized_alias)
        object.__setattr__(self, "canonical", canonical)
        object.__setattr__(self, "aliases", tuple(sorted(normalized)))


class IdentityConflictError(Exception):
    """A binding would silently rebind an alias or canonical to another key.

    Raised before any mutation: a rejected ``register`` or ``merge`` leaves
    the registry exactly as it was. The message names the surface form, the
    canonical it is (or would be) bound to, and the refused target.
    """


class IdentityRegistry:
    """Deterministic canonical-key registry and resolver for one process.

    The state is two plain dicts: ``_bindings`` maps every known surface form
    (a canonical key or an alias, always already canonicalized) to the
    canonical key it belongs to -- a canonical key maps to itself -- and
    ``_identities`` holds the ``EntityIdentity`` per canonical key. Every
    operation validates fully before mutating anything, so a rejected call
    leaves the registry exactly as it was.

    * ``register(canonical, aliases=())`` binds a canonical key with optional
      aliases and returns the resulting ``EntityIdentity``. Registering an
      existing canonical is additive: its alias set only grows. An alias, or
      a canonical, whose binding would silently rebind to a different
      canonical key raises ``IdentityConflictError``.
    * ``resolve(name)`` returns the canonical key *name* belongs to, or
      ``None`` -- the documented not-found result, consistently, for any
      unknown name. Blank or non-str input is still a loud ``ValueError``
      (``canonical_key``'s messages).
    * ``aliases_of(canonical)`` returns the sorted, deduplicated aliases of
      a canonical key (``()`` when it has none); an unknown canonical raises
      ``ValueError`` (``"identity registry aliases_of: unknown canonical ..."``).
    * ``merge(winner, loser)`` deterministically folds the loser's canonical
      key and aliases into the winner and returns the winner's new identity:
      the loser stops being a canonical, and every later resolution of the
      loser's canonical or of any of its aliases returns the winner. Unknown
      merge targets raise ``ValueError``; a fold that would rebind a surface
      form onto a canonical other than the winner raises
      ``IdentityConflictError``; ``merge(winner, winner)`` is a documented
      no-op returning the winner's current identity.
    """

    def __init__(self) -> None:
        self._bindings: Dict[str, str] = {}
        self._identities: Dict[str, EntityIdentity] = {}

    @property
    def canonicals(self) -> Tuple[str, ...]:
        """The known canonical keys, sorted (deterministic introspection)."""
        return tuple(sorted(self._identities))

    def register(self, canonical: str, aliases: Iterable[str] = ()) -> EntityIdentity:
        """Bind *canonical* with optional *aliases*; additive for a known key.

        Both sides are canonicalized with ``canonical_key`` before anything is
        stored. Registering an existing canonical only grows its alias set.
        Every conflict check runs before the first mutation, so a refused
        registration stores nothing:

        * an alias already bound to a different canonical key raises
          ``IdentityConflictError`` (``"identity registry: alias ... is bound
          to canonical ...; refusing to rebind it to ..."``);
        * a canonical that is currently an alias of another canonical raises
          ``IdentityConflictError`` (``"identity registry: canonical ... is
          bound as an alias of ...; refusing to rebind it"``) -- promoting an
          alias must never silently rebind it.

        A single string passed as *aliases* is refused loudly instead of being
        iterated character by character.
        """
        if isinstance(aliases, str):
            raise ValueError(
                "identity registry register: aliases must be an iterable of "
                f"strings, not a single string {aliases!r}"
            )
        try:
            batch = tuple(aliases)
        except TypeError:
            raise ValueError(
                "identity registry register: aliases must be an iterable of strings"
            ) from None
        key = canonical_key(canonical)
        normalized: List[str] = []
        for alias in batch:
            if not isinstance(alias, str):
                raise ValueError(
                    f"identity registry register: aliases need strings, "
                    f"got {type(alias).__name__}"
                )
            normalized.append(canonical_key(alias))
        existing = self._bindings.get(key)
        if existing is not None and key not in self._identities:
            raise IdentityConflictError(
                f"identity registry: canonical {key!r} is bound as an alias of "
                f"{existing!r}; refusing to rebind it"
            )
        for normalized_alias in normalized:
            if normalized_alias == key:
                continue
            bound = self._bindings.get(normalized_alias)
            if bound is not None and bound != key:
                raise IdentityConflictError(
                    f"identity registry: alias {normalized_alias!r} is bound to "
                    f"canonical {bound!r}; refusing to rebind it to {key!r}"
                )
        # All validation passed: mutate.
        if key not in self._identities:
            self._identities[key] = EntityIdentity(key, tuple(normalized))
            self._bindings[key] = key
        else:
            merged = tuple(
                sorted(set(self._identities[key].aliases) | set(normalized))
            )
            self._identities[key] = EntityIdentity(key, merged)
        for normalized_alias in normalized:
            if normalized_alias != key:
                self._bindings[normalized_alias] = key
        return self._identities[key]

    def resolve(self, name: str) -> Optional[str]:
        """The canonical key *name* belongs to, or ``None`` when unknown.

        *name* may be any surface form: a canonical key or an alias, in any
        case and any Unicode spelling ``canonical_key`` normalizes the same
        way. The not-found result is always ``None`` -- resolve never raises
        for an unknown name; blank or non-str input is a loud ``ValueError``
        from ``canonical_key``.
        """
        key = canonical_key(name)
        return self._bindings.get(key)

    def aliases_of(self, canonical: str) -> Tuple[str, ...]:
        """The sorted, deduplicated aliases of canonical key *canonical*.

        A canonical with no aliases returns ``()``. An unknown canonical is a
        loud ``ValueError`` (``"identity registry aliases_of: unknown
        canonical ..."``); blank or non-str input raises from
        ``canonical_key``.
        """
        key = canonical_key(canonical)
        if key not in self._identities:
            raise ValueError(
                f"identity registry aliases_of: unknown canonical {key!r}"
            )
        return self._identities[key].aliases

    def merge(self, winner: str, loser: str) -> EntityIdentity:
        """Deterministically fold *loser* into *winner*; return the winner.

        The loser's canonical key and all of its aliases become surface forms
        of the winner: the loser stops being a canonical, and every later
        resolution of the loser's canonical or of any of its aliases returns
        the winner. The winner keeps its canonical key and gains the loser's
        surface forms as aliases, sorted and deduplicated.

        Loud refusals, all before any mutation: an unknown winner or loser
        (not a current canonical key) raises ``ValueError``
        (``"identity registry merge: unknown canonical ..."``); a fold that
        would rebind a surface form onto a canonical other than the winner
        raises ``IdentityConflictError``. ``merge(winner, winner)`` is a
        documented no-op returning the winner's current identity.
        """
        winner_key = canonical_key(winner)
        loser_key = canonical_key(loser)
        if winner_key not in self._identities:
            raise ValueError(
                f"identity registry merge: unknown canonical {winner_key!r}"
            )
        if loser_key not in self._identities:
            raise ValueError(
                f"identity registry merge: unknown canonical {loser_key!r}"
            )
        if winner_key == loser_key:
            return self._identities[winner_key]
        loser_identity = self._identities[loser_key]
        forms = (loser_key,) + loser_identity.aliases
        # Validate before mutating: every surface form of the loser must still
        # be bound to the loser itself (the fold replaces those bindings); any
        # other binding would be a silent rebind to a different canonical.
        for form in forms:
            bound = self._bindings.get(form)
            if bound is not None and bound != loser_key and form != winner_key:
                raise IdentityConflictError(
                    f"identity registry merge: surface form {form!r} is bound "
                    f"to {bound!r}; refusing to fold it into {winner_key!r}"
                )
        winner_aliases = set(self._identities[winner_key].aliases)
        for form in forms:
            if form == winner_key:
                continue  # the winner's own canonical never becomes its alias
            self._bindings[form] = winner_key
            winner_aliases.add(form)
        del self._identities[loser_key]
        identity = EntityIdentity(winner_key, tuple(sorted(winner_aliases)))
        self._identities[winner_key] = identity
        return identity


class IdentityLayerAdapter:
    """In-memory ``MemoryPort`` carrying identity records; inert until registered.

    Structural conformance with the ``memory_stack`` port protocol: a ``name``
    property (``"identity"`` by default), ``read(key) -> tuple of
    observations`` and ``write(items) -> int`` -- satisfied by having those
    members, with no import of ``memory_stack`` and nothing inherited. The
    module never registers this adapter anywhere: it joins the layer stack
    only when a caller calls ``memory_stack.register_adapter`` explicitly, so
    importing ``memory_identity`` leaves the default registry empty.

    In-memory only: no file, no environment variable, no network. Records
    travel as ``Observation`` instances (``memory_stack.Observation``); the
    adapter stores them addressed by their exact ``id`` -- use
    ``canonical_key`` when you want canonical addressing -- with last write
    winning per id. ``write`` validates every item before storing any (an
    item must carry a non-empty string ``id``), so a rejected batch leaves the
    store untouched. The adapter owns a fresh ``IdentityRegistry`` unless one
    is injected, and exposes it via ``registry`` so callers can register and
    resolve identities alongside the records that travel through the port.
    """

    def __init__(
        self,
        name: str = "identity",
        *,
        registry: Optional[IdentityRegistry] = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "identity layer adapter needs a non-empty string name"
            )
        self._name = name
        self._registry = IdentityRegistry() if registry is None else registry
        self._records: Dict[str, "Observation"] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def registry(self) -> IdentityRegistry:
        """The identity registry this adapter resolves identities with."""
        return self._registry

    def read(self, key: str) -> Tuple["Observation", ...]:
        """The record stored under *key*, or ``()`` when there is none."""
        if not isinstance(key, str):
            raise ValueError("identity layer read needs a string key")
        record = self._records.get(key)
        return (record,) if record is not None else ()

    def write(self, items: Iterable["Observation"]) -> int:
        """Store every item under its ``id`` (last write wins); return the count.

        Validation runs over the whole batch before the first store, so a
        rejected batch leaves the store exactly as it was.
        """
        batch = tuple(items)
        for item in batch:
            item_id = getattr(item, "id", None)
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError(
                    "identity layer write needs items with a non-empty string "
                    f"id, got {item_id!r}"
                )
        for item in batch:
            self._records[item.id] = item
        return len(batch)