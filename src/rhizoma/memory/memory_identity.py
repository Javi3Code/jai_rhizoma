"""Canonical entity identity for the memory stack: keys, aliases, resolution.

Spec: ``odd/tasks/identity-ontology.md`` T2 (S2); canonicalization wiring:
``odd/tasks/identity-ontology-wiring.md`` W3 (S3); graph-boundary decorator:
``odd/tasks/identity-graph-port.md`` T1 (S2).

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

Identity canonicalization of entity fields (W3) builds on the registry
without weakening any invariant above:

* ``canonicalize_key(entity_key, registry)`` resolves a registered surface
  form to its registered canonical key; an unknown surface form is returned
  canonicalized and is never registered -- the registry is never mutated and
  no identity is invented;
* ``canonicalize_relation_record(record, registry)`` returns a new record
  with canonical entity keys for the relation-record shape ``memory_stack``'s
  ``RelationalMemoryAdapter`` writes -- an ``id`` of
  ``subject|predicate|object`` -- leaving the input record untouched;
* ``IdentityLayerAdapter`` canonicalizes relation records on ``write`` only
  when a registry is injected explicitly; with no injected registry it
  stores whatever it gets, unchanged.

Canonicalization is read-only: it never registers, merges or mutates a
registry, so it can never silently rebind a surface form --
``IdentityConflictError`` on ``register``/``merge``, raised before any
mutation, remains the only conflict enforcement. The shipped ``Observation``
carries no metadata mapping and its exact field set is a shape invariant of
the stack, so canonicalization records no resolution provenance on a record:
the canonicalized record is indistinguishable from one written with canonical
keys from the start, and alias provenance lives in the registry
(``resolve``/``aliases_of``). Loud refusals are documented per function:
``canonical_key``'s exact messages for blank or non-string keys, and shape
messages naming the offending id for relation records.

Identity at the graph boundary (``IdentityGraphPort``, feature
``odd/tasks/identity-graph-port.md`` T1, S2) is an opt-in structural decorator
that canonicalizes node ids at any ``GraphPort`` boundary: query inputs (the
``neighbours`` node and the ``traverse`` start) resolve to their canonical key
through the injected ``IdentityRegistry``; returned ``GraphEdge`` endpoints and
reached node ids are canonicalized the same way; edge ``kind`` and ``weight``
travel exactly, in new edge objects built with ``dataclasses.replace`` so the
wrapped port's objects are never mutated. Unknown surface forms follow the
shipped ``canonicalize_key`` rule -- normalized, never registered, never
refused -- and blank or non-string query inputs keep ``canonical_key``'s exact
loud refusals. Non-string endpoint ids pass through unchanged: ``GraphEdge``
endpoints are ``Any`` and ``canonical_key`` requires a string, so coercion or
refusal would either lose data or break integer-id graphs.

The decorator imports ``graph_ports`` nowhere at runtime -- the wrapped port is
structural (any object with ``name``, ``neighbours`` and ``traverse``) and the
``DEFAULT_MIN_WEIGHT`` default is duplicated locally on purpose, the same way
``graph_ports`` duplicates ``RELATION_KINDS`` locally -- so the stdlib-only
discipline and ``dependencies = []`` stay. Constructing the decorator is the
opt-in: importing this module registers nothing, performs no I/O and never
calls a write verb on the wrapped port; the registry is resolve-only.

Structural ``MemoryPort`` conformance: ``IdentityLayerAdapter`` satisfies
the ``memory_stack`` port protocol -- a ``name``, ``read(key) -> tuple of
observations`` and ``write(items) -> int`` -- by having those members: no
base class, no import of ``memory_stack`` needed, nothing inherited.
Identity records travel as ``Observation`` records through the layer stack
exactly like any other port's records, and the adapter is in-memory only.

The standard library is the entire dependency list -- ``unicodedata``,
``functools``, ``dataclasses`` and ``typing`` -- so ``dependencies = []`` stays.
"""

import unicodedata
from dataclasses import dataclass, replace as dataclass_replace
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
)

if TYPE_CHECKING:  # annotations only: this module never imports memory_stack
    from rhizoma.memory.memory_stack import Observation

# The bound of the ``canonical_key`` normalization memo (efficiency-pass E2,
# S2). The memo is a ``functools.lru_cache``: when it holds
# ``CANONICAL_KEY_CACHE_SIZE`` entries, the least-recently-used entry is
# evicted and re-normalized on its next call, so memory stays bounded. The
# rule is a pure function of its input, so eviction never changes any result,
# error message, determinism guarantee or inertness property -- an evicted
# entry recomputes to the same key.
CANONICAL_KEY_CACHE_SIZE = 4096


@lru_cache(maxsize=CANONICAL_KEY_CACHE_SIZE)
def _normalize(text: str) -> str:
    """The pure normalization core of ``canonical_key``, memoized.

    NFKC normalization, ``str.casefold`` and whitespace trim/collapse -- the
    whole rule except the input validation and the blank refusal, which stay
    in ``canonical_key`` so the cache never sees an error input: the loud
    ``ValueError``s are raised on every call and never cached as values, and
    an unhashable input never reaches the cache machinery. Repeated surface
    forms therefore normalize exactly once; the result is idempotent and
    deterministic like the rule itself.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(folded.split())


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

    Repeated calls with the same string are O(1): the pure normalization core
    is memoized in a bounded LRU cache (``CANONICAL_KEY_CACHE_SIZE``; the
    least-recently-used entry is evicted past the bound). The memo changes no
    result, error message, determinism or inertness property -- validation
    and the blank refusal run outside the cache, so error inputs keep raising
    the exact messages above and are never cached as values.
    """
    if not isinstance(text, str):
        raise ValueError(f"canonical_key needs a string, got {type(text).__name__}")
    key = _normalize(text)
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


def canonicalize_key(entity_key: str, registry: IdentityRegistry) -> str:
    """The canonical key *entity_key* belongs to in *registry*, canonicalized when unknown.

    Resolution goes through ``registry.resolve``: a registered surface form
    -- a canonical key or an alias, in any spelling ``canonical_key``
    normalizes the same way -- returns its registered canonical key. An
    unknown surface form is never registered and never refused: it is
    normalized by the ``canonical_key`` rule and returned as-is, so the
    registry is never mutated and no identity is invented. Canonicalizing
    the same unknown key always yields the same canonical-form key.

    Loud refusals are ``canonical_key``'s, exactly: a non-string raises
    ``ValueError("canonical_key needs a string, got <type>")`` and a blank
    string raises ``ValueError("canonical_key needs a non-blank string")``.
    """
    key = canonical_key(entity_key)
    resolved = registry.resolve(key)
    return key if resolved is None else resolved


def canonicalize_relation_record(
    record: "Observation", registry: IdentityRegistry
) -> "Observation":
    """A new relation record with every entity key canonicalized through *registry*.

    The supported record shape is exactly the one ``memory_stack``'s
    ``RelationalMemoryAdapter`` writes: an ``id`` of
    ``"subject|predicate|object"`` (its ``(source, relation, target)``
    triple), ``title`` the predicate, ``content`` ``"subject predicate
    object"`` and ``source`` the subject. The shipped shape has no
    ``subject``/``object`` fields and no list fields, and ``Observation``
    carries no metadata mapping, so canonicalization supports exactly that
    triple and records no resolution provenance on the record: the
    canonicalized record is indistinguishable from one written with canonical
    keys from the start. Alias provenance lives in the registry
    (``resolve``/``aliases_of``), which canonicalization never mutates.

    The input record is never mutated. The returned record carries canonical
    entity keys in ``id``, ``content`` and ``source``; the predicate (``title``
    and the middle ``id`` segment) travels verbatim -- predicates are not
    entity keys -- and every other field (``tags``, ``valid_from``,
    ``salience``, ``valence``) is copied as-is. Canonicalization is
    deterministic and idempotent: canonicalizing an already-canonical record
    returns an equal record.

    Entity keys are canonicalized with ``canonicalize_key``: a registered
    surface form resolves to its registered canonical, an unknown one is
    normalized and passes through without being registered. Loud refusals:
    a non-string ``id``, or an ``id`` that is not exactly
    ``"subject|predicate|object"``, raises ``ValueError`` naming the
    offending id; a blank entity key raises ``canonical_key``'s exact blank
    message. A refusal happens before any mutation, and the registry is never
    mutated by canonicalization -- it only resolves, so it can never silently
    rebind a surface form.
    """
    record_id = record.id
    if not isinstance(record_id, str):
        raise ValueError(
            f"identity relation canonicalization: record id must be a string, "
            f"got {type(record_id).__name__}"
        )
    parts = record_id.split("|")
    if len(parts) != 3:
        raise ValueError(
            "identity relation canonicalization: record id must have the shape "
            f"'subject|predicate|object', got {record_id!r}"
        )
    subject = canonicalize_key(parts[0], registry)
    predicate = parts[1]
    object_key = canonicalize_key(parts[2], registry)
    return dataclass_replace(
        record,
        id=f"{subject}|{predicate}|{object_key}",
        content=f"{subject} {predicate} {object_key}",
        source=subject,
    )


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

    Canonicalization on write is opt-in and explicit: when an
    ``IdentityRegistry`` is injected, ``write`` canonicalizes the entity keys
    of every relation-shaped record (an ``id`` of exactly
    ``subject|predicate|object``) through ``canonicalize_relation_record``
    and stores the result under its canonical ``id``; every other record is
    stored unchanged, addressed by its exact ``id``. With no injected
    registry the adapter owns a fresh one and ``write`` stores whatever it
    gets, unchanged -- the contract every caller without canonicalization
    needs.

    Canonicalization only resolves: it never registers, merges or mutates the
    registry, so it can never silently rebind a surface form, and a refused
    canonicalization (a blank entity key) stores nothing and leaves both the
    store and the registry exactly as they were. The registry's loud
    ``IdentityConflictError`` on explicit ``register``/``merge`` -- which runs
    before any mutation -- remains the only conflict enforcement; this adapter
    adds no path that bypasses it. Two records canonicalizing to the same id
    collide under the documented last-write-wins rule.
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
        # Canonicalization on write is opt-in and explicit: it engages only
        # when a registry is injected. An adapter that owns a fresh registry
        # stores whatever it gets, unchanged.
        self._canonicalizes_on_write = registry is not None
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
        rejected batch leaves the store exactly as it was. When an
        ``IdentityRegistry`` was injected explicitly, every relation-shaped
        record (an ``id`` of exactly ``subject|predicate|object``) is
        canonicalized through ``canonicalize_relation_record`` before storing
        and stored under its canonical ``id``; every other record is stored
        unchanged, addressed by its exact ``id``. Canonicalization only
        resolves -- it never mutates the registry -- and a refused
        canonicalization (a blank entity key) stores nothing.
        """
        batch = tuple(items)
        for item in batch:
            item_id = getattr(item, "id", None)
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError(
                    "identity layer write needs items with a non-empty string "
                    f"id, got {item_id!r}"
                )
        if self._canonicalizes_on_write:
            batch = tuple(
                canonicalize_relation_record(item, self._registry)
                if len(item.id.split("|")) == 3
                else item
                for item in batch
            )
        for item in batch:
            self._records[item.id] = item
        return len(batch)


# ``graph_ports.DEFAULT_MIN_WEIGHT`` is 0.5; this module never imports
# ``graph_ports`` at runtime, so the protocol default is duplicated here on
# purpose -- the same way ``graph_ports`` duplicates ``RELATION_KINDS`` locally
# to stay standalone. Keep the two in sync when either changes.
DEFAULT_MIN_WEIGHT: float = 0.5


class IdentityGraphPort:
    """Opt-in structural decorator: canonical node ids at a ``GraphPort`` boundary.

    Spec: ``odd/tasks/identity-graph-port.md`` T1 (S2). The decorator wraps
    any structural ``GraphPort`` -- an object with a ``name``,
    ``neighbours(node, *, min_weight=...)`` and
    ``traverse(start, *, depth, budget, min_weight=...)`` -- plus an
    ``IdentityRegistry``, and answers the same protocol with canonical entity
    ids at the boundary:

    * query inputs: the ``neighbours`` node and the ``traverse`` start go
      through ``canonicalize_key`` against the registry -- a registered
      surface form (canonical or alias) resolves to its canonical key, an
      unknown surface form is normalized by the ``canonical_key`` rule and is
      never registered or refused, and a blank or non-string input keeps
      ``canonical_key``'s exact loud refusals;
    * returned data: every ``GraphEdge`` endpoint (``src_id``/``dst_id``) and
      every reached node id is canonicalized the same way -- string ids resolve
      or normalize, and non-string ids pass through unchanged because
      ``GraphEdge.src_id``/``dst_id`` are ``Any`` and ``canonical_key``
      requires a string, so coercion or refusal would lose data or break
      integer-id graphs;
    * edge shape: ``kind`` and ``weight`` travel exactly; replacement edges are
      new objects built with ``dataclasses.replace`` from the wrapped port's
      own edge objects (the ``GraphEdge`` dataclass shape the protocol names),
      which are never mutated -- a non-dataclass edge object is outside the
      protocol and raises loudly from ``dataclasses.replace``;
    * no mutation: the registry is resolve-only (never registered, merged or
      changed), no write verb (``add``/``write``/...) is ever called on the
      wrapped port, and the wrapped port receives only the canonicalized input
      arguments.

    Structural conformance: the decorator satisfies ``GraphPort`` by having
    ``name``, ``neighbours`` and ``traverse`` -- no base class, and
    ``graph_ports`` is never imported at runtime (the module stays stdlib-only;
    ``DEFAULT_MIN_WEIGHT`` is duplicated locally on purpose). ``GraphPort`` is
    ``@runtime_checkable``, so
    ``isinstance(IdentityGraphPort(port, registry), GraphPort)`` holds.

    Inert by default: constructing the decorator is the opt-in. Importing this
    module registers nothing, performs no I/O and never calls a write verb; the
    decorator joins a caller's graph path only when the caller injects it
    explicitly.
    """

    def __init__(self, port: Any, registry: IdentityRegistry) -> None:
        self._port = port
        self._registry = registry

    @property
    def name(self) -> str:
        """The wrapped port's stable name, delegated unchanged."""
        return self._port.name

    def _canonical_endpoint(self, value: Any) -> Any:
        """One returned id: strings canonicalize, non-strings pass through.

        The documented non-str rule: ``GraphEdge.src_id``/``dst_id`` and
        ``traverse`` results are ``Any``, and ``canonical_key`` requires a
        string, so a non-string endpoint travels unchanged instead of raising
        or being coerced.
        """
        if not isinstance(value, str):
            return value
        return canonicalize_key(value, self._registry)

    def neighbours(
        self, node: Any, *, min_weight: float = DEFAULT_MIN_WEIGHT
    ) -> Tuple[Any, ...]:
        """The wrapped port's edges for *node*, with canonical endpoint ids.

        *node* is canonicalized through the registry (loud ``canonical_key``
        refusals for blank or non-string input); the wrapped port is called
        with the canonical node and *min_weight*, and every returned edge is a
        new object with canonical ``src_id``/``dst_id`` -- ``kind`` and
        ``weight`` exact, the wrapped port's edge objects never mutated.
        Elements are ``GraphEdge``-shaped; the tuple is returned even when the
        wrapped port yields any other iterable.
        """
        canonical_node = canonicalize_key(node, self._registry)
        edges = self._port.neighbours(canonical_node, min_weight=min_weight)
        return tuple(
            dataclass_replace(
                edge,
                src_id=self._canonical_endpoint(edge.src_id),
                dst_id=self._canonical_endpoint(edge.dst_id),
            )
            for edge in edges
        )

    def traverse(
        self,
        start: Any,
        *,
        depth: int,
        budget: int,
        min_weight: float = DEFAULT_MIN_WEIGHT,
    ) -> Tuple[Any, ...]:
        """The wrapped port's reached node ids, with canonical ids.

        *start* is canonicalized through the registry (loud ``canonical_key``
        refusals for blank or non-string input); the wrapped port is called
        with the canonical start and the keyword-only ``depth``/``budget``/
        ``min_weight``, and every returned node id is canonicalized the same
        way as an edge endpoint: strings resolve or normalize, non-strings
        pass through unchanged.
        """
        canonical_start = canonicalize_key(start, self._registry)
        reached = self._port.traverse(
            canonical_start, depth=depth, budget=budget, min_weight=min_weight
        )
        return tuple(self._canonical_endpoint(item) for item in reached)