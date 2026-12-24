"""Typed ontology for the memory stack: concept types, relation predicates, schema validation.

Spec: ``odd/tasks/identity-ontology.md`` T3 (S2); typed relation records per
``odd/tasks/identity-ontology-wiring.md`` W2 (S3).

This module is the ontology layer of the layered memory stack. Its job is
narrow and deterministic: hold a validated schema of concept types with a
subtype hierarchy (``OntologySchema.register_type`` / ``is_subtype``),
relation predicates with domain/range typing and documented flags
(``register_predicate``), loud relation validation against that schema
(``validate_relation``), a deterministic snapshot/export of the schema
(``to_dict`` / ``from_dict``), and typed relation records carried and
validated by the layer (``build_relation_record`` / ``RelationRecord`` /
``read_relation_record``).

Inert by default. Importing this module registers nothing: it never imports
``memory_stack`` at runtime, never touches a file, an environment variable
or the network, and leaves the default ``memory_stack`` registry empty. The
layer joins the stack only when a caller registers it explicitly through
``memory_stack.register_adapter``.

Structural ``MemoryPort`` conformance: ``OntologyLayerAdapter`` satisfies the
``memory_stack`` port protocol -- a ``name``, ``read(key) -> tuple of
observations`` and ``write(items) -> int`` -- by having those members: no
base class, no import of ``memory_stack`` needed, nothing inherited. Ontology
records travel as ``Observation`` records through the layer stack exactly
like any other port's records, and the adapter is in-memory only.

Composition over inheritance: the ontology validates relation records by
composition -- a caller composes a relation from a subject type, a predicate
and an object type and validates the triple against the schema -- and it
never patches, subclasses or modifies ``RelationalMemoryAdapter`` or
``memory_graph``; those layers keep working exactly as they shipped, and the
ontology is an optional schema surface beside them.

Typed relation records (W2, S3): ``build_relation_record`` builds a
``RelationRecord`` -- a frozen, JSON-safe record that carries the
``Observation`` contract by value (``id``, ``title``, ``content``,
``source``, ``tags``, ``valid_from``) plus the typed payload
(``subject_key``, ``subject_type``, ``predicate``, ``object_key``,
``object_type``) and JSON-safe ``metadata``. The module keeps its zero
runtime coupling to ``memory_stack``: the builder generates the
Observation-contract fields by value instead of constructing an
``Observation``, so ``RelationRecord`` is not an instance of
``memory_stack.Observation`` but carries the same contract field for
field, and building or validating a record never imports ``memory_stack``
(not even lazily; pinned in ``tests/test_memory_ontology.py``). The choice
is the module's own documented contract -- this module, like
``memory_identity``, never imports ``memory_stack`` at runtime -- and the
``TYPE_CHECKING`` import above stays annotations-only. ``read_relation_record``
is the documented reader: the record itself when the given object is a
typed relation record, ``None`` otherwise -- the same documented-not-found
family as ``IdentityRegistry.resolve`` and ``OntologyLayerAdapter.read``.
``RelationRecord.to_dict`` exports one record as a JSON-safe payload.

Concept types and the predicate are normalized (trimmed + casefolded) at
construction; entity keys (``subject_key`` / ``object_key``) are stored
exactly as given -- canonicalizing them is the identity layer's job, never
this one. Generated ``id`` / ``title`` / ``content`` mirror the shape
``RelationalMemoryAdapter._relation_observation`` uses
(``"<subject>|<predicate>|<object>"``, the predicate, the triple spelled
out); ``source`` defaults to ``"ontology"`` (provenance, never an entity
key).

Layer contract for ``OntologyLayerAdapter.write``: a ``RelationRecord`` is
validated through ``OntologySchema.validate_relation`` -- an invalid triple
raises ``OntologyValidationError`` carrying the exact schema message --
while any other record passes through untouched after the non-blank ``id``
check (the documented pass-through rule: the layer validates typed relation
records, it never polices arbitrary records). Validation runs over the
whole batch before the first store: a refused batch stores nothing,
whatever the record kinds in the batch. Malformed record shapes are refused
loudly at construction (``ValueError``s with the exact messages pinned in
the tests); schema-level refusals stay ``OntologyValidationError``.

The standard library is the entire dependency list -- ``collections.abc``,
``dataclasses``, ``json``, ``types`` and ``typing`` -- so
``dependencies = []`` stays.

Key normalization: every name this module accepts (types, predicates,
inverse predicates, relation sides) is trimmed and casefolded --
``value.strip().casefold()`` -- the same deterministic rule the stack uses
for layer names, with ``casefold`` instead of ``lower`` for stronger Unicode
folding (consistent with ``memory_identity.canonical_key``). Internal
characters are preserved: a name is one logical token.

Error split: argument-format problems (a non-string or blank name, a single
string where an iterable of strings belongs) raise ``ValueError``; every
schema-level refusal (an unknown type or predicate reference, a cycle, a
self-inverse, a redefinition conflict, a non-boolean flag, a relation that
violates the schema, a malformed snapshot) raises the dedicated
``OntologyValidationError``. Every message below is exact and pinned in
``tests/test_memory_ontology.py``.
"""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Dict,
    FrozenSet,
    List,
    Optional,
    Set,
    Tuple,
)

if TYPE_CHECKING:  # annotations only: this module never imports memory_stack
    from rhizoma.memory.memory_stack import Observation


class OntologyValidationError(Exception):
    """A schema-level refusal: every ontology validation failure, loudly.

    Raised for unknown type or predicate references, type cycles, self-inverse
    predicates, redefinition conflicts, non-boolean predicate flags, relation
    triples that violate the schema, and malformed snapshot payloads. Raised
    before any mutation of the target schema, so a rejected call leaves the
    schema exactly as it was. Argument-format problems (blank or non-string
    names) are ``ValueError``s instead; see the module docstring.
    """


def _name_key(value: object, *, context: str) -> str:
    """One normalization for every name this module accepts.

    Trimmed and casefolded (the module's documented rule). A non-string
    raises ``ValueError`` with the exact text
    ``"<context> needs a string, got <type>"``; a string that is blank (empty
    or whitespace-only) raises ``ValueError`` with ``"<context> needs a
    non-blank string"``.
    """
    if not isinstance(value, str):
        raise ValueError(f"{context} needs a string, got {type(value).__name__}")
    key = value.strip().casefold()
    if not key:
        raise ValueError(f"{context} needs a non-blank string")
    return key


def _would_create_cycle(
    types: Dict[str, "ConceptType"], key: str, parents: Tuple[str, ...]
) -> bool:
    """True when *key* is already an ancestor of any type in *parents*.

    Setting ``key``'s parents to *parents* under that condition would close a
    cycle ``key -> parent -> ... -> key``. The graph handed in is acyclic by
    construction (registration and ``from_dict`` both validate before
    mutating), so walking the parents of each candidate is enough.
    """
    for parent in parents:
        if parent not in types:
            continue  # unknown parents are caught separately, before this
        seen: Set[str] = {parent}
        stack = list(types[parent].parents)
        while stack:
            current = stack.pop()
            if current == key:
                return True
            if current not in seen:
                seen.add(current)
                stack.extend(types[current].parents)
    return False


@dataclass(frozen=True)
class ConceptType:
    """One concept type: its normalized key plus its sorted parent keys.

    ``name`` is always the output of the module's normalization rule and
    ``parents`` is the tuple of its (unique) parent type keys, sorted
    lexicographically, each already validated as a known type at registration
    time. Multiple inheritance is supported: a type may declare any number of
    parents, and ``is_subtype`` treats every parent chain as part of the
    closure. Both fields are validated and normalized at registration, so a
    stored type is always canonical, and the dataclass is frozen: a held type
    can never be mutated behind a caller's back.
    """

    name: str
    parents: Tuple[str, ...] = ()


@dataclass(frozen=True)
class RelationPredicate:
    """One relation predicate: its key, its domain/range typing, its flags.

    ``name`` is the normalized predicate key. ``domain`` is the tuple of
    subject type keys the predicate may take (sorted, deduplicated; empty
    means no constraint), ``range`` the tuple of object type keys (same
    rule). ``symmetric`` and ``transitive`` are declared schema metadata --
    ``validate_relation`` checks domain/range only, the flags describe the
    predicate for callers that reason over the schema. ``inverse`` is the
    key of the predicate that reverses this one, or ``None``; the inverse is
    declarative (never enforced bidirectionally) and must name a known,
    different predicate at registration time.
    """

    name: str
    domain: Tuple[str, ...] = ()
    range: Tuple[str, ...] = ()
    symmetric: bool = False
    inverse: Optional[str] = None
    transitive: bool = False


@dataclass(frozen=True)
class RelationRecord:
    """One typed relation record: the ``Observation`` contract plus a triple.

    The record carries the ``Observation`` contract by value -- ``id``,
    ``title``, ``content``, ``source``, ``tags``, ``valid_from`` -- plus the
    typed payload ``subject_key`` / ``subject_type`` / ``predicate`` /
    ``object_key`` / ``object_type`` and JSON-safe ``metadata``. It is not an
    instance of ``memory_stack.Observation`` (this module never imports it,
    not even lazily); it carries the same contract field for field, and the
    port protocol moves records opaquely, so a record travels through the
    layer stack exactly like any other port's record.

    Validation happens once, at construction, in a fixed order, so a held
    record is always canonical and the dataclass is frozen: nothing can be
    mutated behind a caller's back.

    * ``subject_key`` / ``object_key``: entity keys, non-blank strings,
      stored exactly as given -- canonicalizing them is the identity layer's
      job (``memory_identity``), never this one. A non-string raises
      ``ValueError`` (``"ontology relation record <field> needs a string,
      got <type>"``); a blank one raises ``ValueError``
      (``"ontology relation record <field> needs a non-blank string"``).
    * ``subject_type`` / ``predicate`` / ``object_type``: concept types and
      the predicate, normalized with the module's one rule (trimmed +
      casefolded); blank or non-str input raises from ``_name_key`` with the
      same contexts ``validate_relation`` uses.
    * ``id`` / ``title`` / ``content``: ``None`` generates the defaults in
      the shape ``RelationalMemoryAdapter._relation_observation`` uses
      (``"<subject>|<predicate>|<object>"``, the predicate, the triple
      spelled out); an explicit value must be a non-blank string (``id``)
      or a string (``title`` / ``content``), refused loudly otherwise.
    * ``tags``: coerced to a tuple like an ``Observation``'s; a single string
      is refused instead of split into characters
      (``"ontology relation record tags must be an iterable of strings, not
      a single string ..."`` / ``"... must be an iterable of strings"``).
    * ``metadata``: a mapping of string keys to JSON-safe values (``json.dumps``
      serializes it without ``TypeError``); anything else raises ``ValueError``
      (``"ontology relation record metadata must be a mapping, got <type>"``,
      ``"... metadata keys need strings, got <type>"`` or ``"... metadata must
      be JSON-safe: <the json error>"``). It is stored as a read-only
      ``MappingProxyType`` copy.

    ``to_dict()`` exports the record as a JSON-safe, deterministic payload.
    A record is addressed by its ``id``, never hashed: the frozen dataclass
    hash would trip over the metadata mapping, so use the id for addressing.
    """

    subject_key: str
    subject_type: str
    predicate: str
    object_key: str
    object_type: str
    id: Optional[str] = None
    title: Optional[str] = None
    content: Optional[str] = None
    source: str = "ontology"
    tags: Tuple[str, ...] = ()
    valid_from: Optional[str] = None
    metadata: Mapping[str, object] = MappingProxyType({})

    def __post_init__(self) -> None:
        # entity keys: non-blank strings, stored exactly as given
        subject_key = self.subject_key
        if not isinstance(subject_key, str):
            raise ValueError(
                f"ontology relation record subject_key needs a string, "
                f"got {type(subject_key).__name__}"
            )
        if not subject_key.strip():
            raise ValueError(
                "ontology relation record subject_key needs a non-blank string"
            )
        # concept types and predicate: the module's one normalization rule
        object.__setattr__(
            self,
            "subject_type",
            _name_key(self.subject_type, context="ontology relation subject type"),
        )
        object.__setattr__(
            self,
            "predicate",
            _name_key(self.predicate, context="ontology relation predicate"),
        )
        object_key = self.object_key
        if not isinstance(object_key, str):
            raise ValueError(
                f"ontology relation record object_key needs a string, "
                f"got {type(object_key).__name__}"
            )
        if not object_key.strip():
            raise ValueError(
                "ontology relation record object_key needs a non-blank string"
            )
        object.__setattr__(
            self,
            "object_type",
            _name_key(self.object_type, context="ontology relation object type"),
        )
        # id: generated from the triple in the relational layer's shape, or an
        # explicit non-blank string
        if self.id is None:
            object.__setattr__(
                self,
                "id",
                f"{self.subject_key}|{self.predicate}|{self.object_key}",
            )
        elif not isinstance(self.id, str):
            raise ValueError(
                f"ontology relation record id needs a string, "
                f"got {type(self.id).__name__}"
            )
        elif not self.id.strip():
            raise ValueError("ontology relation record id needs a non-blank string")
        # title/content: generated defaults in the relational layer's shape, or
        # explicit strings
        if self.title is None:
            object.__setattr__(self, "title", self.predicate)
        elif not isinstance(self.title, str):
            raise ValueError(
                f"ontology relation record title needs a string, "
                f"got {type(self.title).__name__}"
            )
        if self.content is None:
            object.__setattr__(
                self,
                "content",
                f"{self.subject_key} {self.predicate} {self.object_key}",
            )
        elif not isinstance(self.content, str):
            raise ValueError(
                f"ontology relation record content needs a string, "
                f"got {type(self.content).__name__}"
            )
        # tags: coerced to a tuple like an Observation's; a single string is
        # refused instead of split into characters
        if isinstance(self.tags, str):
            raise ValueError(
                "ontology relation record tags must be an iterable of "
                f"strings, not a single string {self.tags!r}"
            )
        try:
            tag_batch = tuple(self.tags)
        except TypeError:
            raise ValueError(
                "ontology relation record tags must be an iterable of strings"
            ) from None
        object.__setattr__(self, "tags", tag_batch)
        # metadata: a mapping of string keys to JSON-safe values
        if not isinstance(self.metadata, Mapping):
            raise ValueError(
                f"ontology relation record metadata must be a mapping, "
                f"got {type(self.metadata).__name__}"
            )
        data = dict(self.metadata)
        for key in data:
            if not isinstance(key, str):
                raise ValueError(
                    f"ontology relation record metadata keys need strings, "
                    f"got {type(key).__name__}"
                )
        try:
            json.dumps(data)
        except TypeError as exc:
            raise ValueError(
                f"ontology relation record metadata must be JSON-safe: {exc}"
            ) from None
        object.__setattr__(self, "metadata", MappingProxyType(data))

    def to_dict(self) -> Dict[str, object]:
        """The record as a JSON-safe, deterministic payload.

        A plain dict of the record's fields with ``tags`` as a list and
        ``metadata`` as a dict copy: ``json.dumps(record.to_dict(),
        sort_keys=True)`` always serializes, and two independent builds of
        the same triple serialize byte-identically.
        """
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "subject_key": self.subject_key,
            "subject_type": self.subject_type,
            "predicate": self.predicate,
            "object_key": self.object_key,
            "object_type": self.object_type,
            "source": self.source,
            "tags": list(self.tags),
            "valid_from": self.valid_from,
            "metadata": dict(self.metadata),
        }


def build_relation_record(
    *,
    subject_key: str,
    subject_type: str,
    predicate: str,
    object_key: str,
    object_type: str,
    id: Optional[str] = None,
    title: Optional[str] = None,
    content: Optional[str] = None,
    source: str = "ontology",
    tags: Iterable[str] = (),
    metadata: Mapping[str, object] = MappingProxyType({}),
) -> RelationRecord:
    """Build one typed relation record; the public entry point (W2, S3).

    The builder validates record *shape* only -- the exact messages are the
    ``RelationRecord`` ones documented on the class -- and never touches a
    schema: schema validation happens when the record travels through
    ``OntologyLayerAdapter.write``, which validates the triple through
    ``OntologySchema.validate_relation``. It never imports ``memory_stack``:
    the Observation-contract fields are generated by value (see the module
    docstring), so building a record keeps the module's zero runtime coupling.

    Concept types and the predicate are normalized; entity keys are stored
    exactly as given (canonicalization belongs to the identity layer). The
    generated ``id`` / ``title`` / ``content`` mirror the shape
    ``RelationalMemoryAdapter._relation_observation`` uses; ``source``
    defaults to ``"ontology"`` (provenance).
    """
    return RelationRecord(
        subject_key=subject_key,
        subject_type=subject_type,
        predicate=predicate,
        object_key=object_key,
        object_type=object_type,
        id=id,
        title=title,
        content=content,
        source=source,
        tags=tags,
        metadata=metadata,
    )


def read_relation_record(record: object) -> Optional[RelationRecord]:
    """The typed relation record carried by *record*, or ``None``.

    The documented reader: the record itself when the given object is a
    ``RelationRecord``, ``None`` otherwise -- the same documented-not-found
    result family as ``IdentityRegistry.resolve`` (``None`` for an unknown
    name) and ``OntologyLayerAdapter.read`` (``()`` for an unknown key). A
    plain ``Observation`` passing through the layer is not a typed relation
    record and reads as ``None``.
    """
    return record if isinstance(record, RelationRecord) else None


class OntologySchema:
    """The typed ontology of one process: types, predicates, relation checks.

    The state is two plain dicts: ``_types`` maps every known type key to its
    ``ConceptType`` and ``_predicates`` maps every known predicate key to its
    ``RelationPredicate``. Every operation validates fully before mutating
    anything, so a rejected call leaves the schema exactly as it was.

    Two derived caches keep the lookups O(1) (efficiency-pass S2):
    ``_closure_cache`` maps every type key to its full ancestor closure (self
    included) so ``is_subtype`` answers with one set membership, and
    ``_order_cache`` holds the topological order so ``types_in_order`` returns
    the cached tuple. Both start empty on every fresh schema (``__init__``,
    hence ``from_dict``) and are dropped on every ``_types`` mutation
    (``register_type``), so they can never go stale; a refused call mutates
    nothing and leaves them intact, and predicate registration does not touch
    ``_types`` so it never invalidates them.

    * ``register_type(name, parents=())`` registers a type with optional
      parents (multiple inheritance allowed) and returns the stored
      ``ConceptType``. Registering an existing name with identical parents is
      a documented no-op returning the same value; redefining it with
      different parents updates the parents after full validation (unknown
      parents, self-parents and cycles are refused loudly).
    * ``register_predicate(name, *, domain=(), range=(), symmetric=False,
      inverse=None, transitive=False)`` registers a predicate and returns the
      stored ``RelationPredicate``. Identical redefinitions are no-ops;
      conflicting ones are refused. Every referenced type must already be
      known, every inverse must name a known different predicate.
    * ``is_subtype(child, parent)`` is reflexive and transitive over the
      hierarchy; unknown types raise ``OntologyValidationError``.
    * ``types_in_order()`` returns every type key in a deterministic
      topological order: parents before children, and at every step the
      lexicographically smallest ready type -- the same order in every run.
    * ``validate_relation(subject_type, predicate, object_type)`` returns
      ``True`` when the triple satisfies the schema and raises
      ``OntologyValidationError`` for every violation (an unknown predicate
      or type, a domain or range mismatch), with a message naming the
      offending parts. There is no ``False`` return: every invalid relation
      is loud, never a silent boolean.
    * ``to_dict()`` exports the schema as a JSON-safe, deterministic payload;
      ``from_dict(payload)`` rebuilds a schema from one, order-free and loud
      on malformed input (the fresh schema is validated in full before it is
      returned, so a rejected payload leaves every existing schema untouched).
    """

    def __init__(self) -> None:
        self._types: Dict[str, ConceptType] = {}
        self._predicates: Dict[str, RelationPredicate] = {}
        # O(1) lookup caches (efficiency-pass S2): the full ancestor closure
        # per type key and the cached topological type order. Every _types
        # mutation drops both via _invalidate_type_caches.
        self._closure_cache: Dict[str, FrozenSet[str]] = {}
        self._order_cache: Optional[Tuple[str, ...]] = None

    def _invalidate_type_caches(self) -> None:
        """Drop every type-derived cache; call after each ``_types`` mutation.

        A type mutation can change the ancestor closure of any type that has
        it as an ancestor, and the topological order, so the whole cache is
        dropped -- never a single entry. Refused registrations mutate nothing
        and never reach this; predicate registration never touches ``_types``.
        """
        self._closure_cache = {}
        self._order_cache = None

    def _ancestor_closure(self, key: str) -> FrozenSet[str]:
        """The full ancestor closure of *key*, self included (walked once).

        The hierarchy is acyclic by construction (registration and
        ``from_dict`` both validate before mutating), so the closure is a
        plain parent walk with a seen-set; the result is cached by the caller.
        """
        seen: Set[str] = {key}
        stack = list(self._types[key].parents)
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(self._types[current].parents)
        return frozenset(seen)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OntologySchema):
            return NotImplemented
        return self._types == other._types and self._predicates == other._predicates

    @property
    def types(self) -> Tuple[str, ...]:
        """The known type keys, sorted (deterministic introspection)."""
        return tuple(sorted(self._types))

    @property
    def predicates(self) -> Tuple[str, ...]:
        """The known predicate keys, sorted (deterministic introspection)."""
        return tuple(sorted(self._predicates))

    def concept_type(self, name: str) -> ConceptType:
        """The stored ``ConceptType`` for *name*, or a loud refusal.

        An unknown type raises ``OntologyValidationError``
        (``"ontology schema concept_type: unknown type ..."``); blank or
        non-str input raises from ``_name_key``.
        """
        key = _name_key(name, context="ontology type name")
        stored = self._types.get(key)
        if stored is None:
            raise OntologyValidationError(
                f"ontology schema concept_type: unknown type {key!r}"
            )
        return stored

    def predicate(self, name: str) -> RelationPredicate:
        """The stored ``RelationPredicate`` for *name*, or a loud refusal.

        An unknown predicate raises ``OntologyValidationError``
        (``"ontology schema predicate: unknown predicate ..."``); blank or
        non-str input raises from ``_name_key``.
        """
        key = _name_key(name, context="ontology predicate name")
        stored = self._predicates.get(key)
        if stored is None:
            raise OntologyValidationError(
                f"ontology schema predicate: unknown predicate {key!r}"
            )
        return stored

    # --- types ---------------------------------------------------------------

    def register_type(self, name: str, parents: Iterable[str] = ()) -> ConceptType:
        """Register a type with optional *parents*; multiple inheritance allowed.

        *name* and every parent are normalized (trimmed + casefolded). The
        parents are stored sorted and deduplicated. An identical redefinition
        of an existing type is a documented no-op returning the same value; a
        redefinition with different parents updates them, after validation.

        Loud refusals, all before any mutation:

        * a single string or a non-iterable as *parents* raises ``ValueError``
          (``"ontology type registration: parents must be an iterable of
          strings, not a single string ..."`` / ``"... must be an iterable of
          strings"``);
        * a non-string or blank parent entry raises ``ValueError``
          (``"ontology type registration: parents need strings, got <type>"`` /
          ``"ontology type registration: parents need non-blank strings"``);
        * a parent naming itself raises ``OntologyValidationError``
          (``"ontology type registration: type <key!r> cannot be its own
          parent"``);
        * an unknown parent type raises ``OntologyValidationError``
          (``"ontology type registration: unknown parent type ..."``);
        * a redefinition that would close a cycle raises
          ``OntologyValidationError`` (``"ontology type registration:
          registering type ... would create a cycle; refusing"``).
        """
        key = _name_key(name, context="ontology type name")
        if isinstance(parents, str):
            raise ValueError(
                "ontology type registration: parents must be an iterable of "
                f"strings, not a single string {parents!r}"
            )
        try:
            batch = tuple(parents)
        except TypeError:
            raise ValueError(
                "ontology type registration: parents must be an iterable of strings"
            ) from None
        normalized: List[str] = []
        for parent in batch:
            if not isinstance(parent, str):
                raise ValueError(
                    f"ontology type registration: parents need strings, "
                    f"got {type(parent).__name__}"
                )
            if not parent.strip():
                raise ValueError(
                    "ontology type registration: parents need non-blank strings"
                )
            normalized.append(parent.strip().casefold())
        parent_keys = tuple(sorted(set(normalized)))
        if key in parent_keys:
            raise OntologyValidationError(
                f"ontology type registration: type {key!r} cannot be its own parent"
            )
        if key in self._types:
            existing = self._types[key]
            if existing.parents == parent_keys:
                return existing  # identical redefinition: a documented no-op
            for parent in parent_keys:
                if parent not in self._types:
                    raise OntologyValidationError(
                        f"ontology type registration: unknown parent type {parent!r}"
                    )
            if _would_create_cycle(self._types, key, parent_keys):
                raise OntologyValidationError(
                    f"ontology type registration: registering type {key!r} "
                    "would create a cycle; refusing"
                )
            updated = ConceptType(key, parent_keys)
            self._types[key] = updated
            self._invalidate_type_caches()
            return updated
        for parent in parent_keys:
            if parent not in self._types:
                raise OntologyValidationError(
                    f"ontology type registration: unknown parent type {parent!r}"
                )
        stored = ConceptType(key, parent_keys)
        self._types[key] = stored
        self._invalidate_type_caches()
        return stored

    def is_subtype(self, child: str, parent: str) -> bool:
        """Reflexive and transitive subtype check over the hierarchy.

        Both names are normalized; an unknown type on either side raises
        ``OntologyValidationError`` (``"ontology schema is_subtype: unknown
        type ..."``). ``is_subtype(x, x)`` is ``True`` for every known *x*
        (reflexive), and the check reads the cached ancestor closure of
        *child* (built once per type per schema version), so a child of a
        child of ... a type is a subtype of it (transitive) in O(1) set
        membership. A type that is not in the closure of *child* is ``False``
        -- never silently True.
        """
        child_key = _name_key(child, context="ontology subtype name")
        parent_key = _name_key(parent, context="ontology subtype name")
        for key in (child_key, parent_key):
            if key not in self._types:
                raise OntologyValidationError(
                    f"ontology schema is_subtype: unknown type {key!r}"
                )
        if child_key == parent_key:
            return True
        closure = self._closure_cache.get(child_key)
        if closure is None:
            closure = self._ancestor_closure(child_key)
            self._closure_cache[child_key] = closure
        return parent_key in closure

    def types_in_order(self) -> Tuple[str, ...]:
        """Every type key in a deterministic topological order.

        The rule: parents always come before children, and at every step the
        lexicographically smallest ready type (one whose parents are all
        already emitted) is taken. Registration refuses cycles, so the order
        always terminates and is identical in every run, on every platform,
        with no clock, locale or network involved. The ordered tuple is
        computed once per schema version and cached, so every later call
        returns the identical cached tuple (efficiency-pass S2).
        """
        if self._order_cache is None:
            self._order_cache = self._compute_types_in_order()
        return self._order_cache

    def _compute_types_in_order(self) -> Tuple[str, ...]:
        """The topological order computation (cached by ``types_in_order``)."""
        emitted: List[str] = []
        emitted_set: Set[str] = set()
        remaining: Set[str] = set(self._types)
        while remaining:
            ready = sorted(
                key
                for key in remaining
                if all(parent in emitted_set for parent in self._types[key].parents)
            )
            # Registration guarantees the graph is acyclic and every parent is
            # known, so ``ready`` is never empty while types remain.
            chosen = ready[0]
            emitted.append(chosen)
            emitted_set.add(chosen)
            remaining.discard(chosen)
        return tuple(emitted)

    # --- predicates ------------------------------------------------------------

    @staticmethod
    def _coerce_type_list(value: object, *, section: str) -> Tuple[str, ...]:
        """Normalize a domain/range argument into a sorted, deduplicated tuple.

        Loud refusals, all format-level ``ValueError``s: a single string
        (``"ontology predicate registration: <section> must be an iterable of
        strings, not a single string ..."``), a non-iterable
        (``"... must be an iterable of strings"``), a non-string entry
        (``"<section> entries need strings, got <type>"``) and a blank entry
        (``"<section> entries need non-blank strings"``).
        """
        if isinstance(value, str):
            raise ValueError(
                f"ontology predicate registration: {section} must be an "
                f"iterable of strings, not a single string {value!r}"
            )
        try:
            batch = tuple(value)
        except TypeError:
            raise ValueError(
                f"ontology predicate registration: {section} must be an "
                "iterable of strings"
            ) from None
        normalized: List[str] = []
        for entry in batch:
            if not isinstance(entry, str):
                raise ValueError(
                    f"ontology predicate registration: {section} entries need "
                    f"strings, got {type(entry).__name__}"
                )
            if not entry.strip():
                raise ValueError(
                    f"ontology predicate registration: {section} entries need "
                    "non-blank strings"
                )
            normalized.append(entry.strip().casefold())
        return tuple(sorted(set(normalized)))

    def register_predicate(
        self,
        name: str,
        *,
        domain: Iterable[str] = (),
        range: Iterable[str] = (),
        symmetric: bool = False,
        inverse: Optional[str] = None,
        transitive: bool = False,
    ) -> RelationPredicate:
        """Register a predicate with domain/range typing and documented flags.

        *domain* and *range* are the allowed subject and object type keys; an
        empty domain or range places no constraint. Every referenced type must
        already be known. ``symmetric`` and ``transitive`` must be booleans --
        they are declared schema metadata, never inferred. *inverse* names the
        predicate that reverses this one: it must name a known predicate and
        may never be the predicate itself (declare ``symmetric=True`` for a
        self-reversing predicate instead). The inverse is declarative: this
        module never enforces that the named inverse points back.

        Identical redefinitions are documented no-ops returning the same
        value; conflicting redefinitions raise ``OntologyValidationError``
        (``"ontology schema: predicate ... is already registered with a
        different definition; refusing to redefine it"``). Every check below
        runs before the first mutation, so a refused registration stores
        nothing:

        * a non-boolean ``symmetric`` or ``transitive`` raises
          ``OntologyValidationError`` (``"ontology predicate registration:
          symmetric must be a boolean, got <type>"``);
        * an unknown domain/range type raises ``OntologyValidationError``
          (``"ontology predicate registration: unknown type ... in domain"``
          / ``"... in range"``);
        * an unknown or self inverse raises ``OntologyValidationError``
          (``"ontology predicate registration: unknown inverse predicate ..."``
          / ``"ontology predicate registration: predicate ... cannot be its
          own inverse"``).
        """
        key = _name_key(name, context="ontology predicate name")
        for flag_name, flag in (("symmetric", symmetric), ("transitive", transitive)):
            if not isinstance(flag, bool):
                raise OntologyValidationError(
                    f"ontology predicate registration: {flag_name} must be a "
                    f"boolean, got {type(flag).__name__}"
                )
        domain_keys = self._coerce_type_list(domain, section="domain")
        range_keys = self._coerce_type_list(range, section="range")
        for section, keys in (("domain", domain_keys), ("range", range_keys)):
            for type_key in keys:
                if type_key not in self._types:
                    raise OntologyValidationError(
                        f"ontology predicate registration: unknown type "
                        f"{type_key!r} in {section}"
                    )
        inverse_key: Optional[str] = None
        if inverse is not None:
            inverse_key = _name_key(inverse, context="ontology predicate inverse")
            if inverse_key == key:
                raise OntologyValidationError(
                    f"ontology predicate registration: predicate {key!r} "
                    "cannot be its own inverse"
                )
            if inverse_key not in self._predicates:
                raise OntologyValidationError(
                    f"ontology predicate registration: unknown inverse predicate "
                    f"{inverse_key!r}"
                )
        candidate = RelationPredicate(
            name=key,
            domain=domain_keys,
            range=range_keys,
            symmetric=symmetric,
            inverse=inverse_key,
            transitive=transitive,
        )
        existing = self._predicates.get(key)
        if existing is not None:
            if existing == candidate:
                return existing  # identical redefinition: a documented no-op
            raise OntologyValidationError(
                f"ontology schema: predicate {key!r} is already registered "
                "with a different definition; refusing to redefine it"
            )
        self._predicates[key] = candidate
        return candidate

    # --- relation validation ----------------------------------------------------

    def validate_relation(
        self, subject_type: str, predicate: str, object_type: str
    ) -> bool:
        """Validate a relation triple against the schema; ``True`` or loud.

        The contract is deliberately one-sided: this returns ``True`` when the
        triple is schema-valid and raises ``OntologyValidationError`` for
        every violation -- an unknown predicate, an unknown subject or object
        type, or a domain/range mismatch -- each with an exact message naming
        the offending parts. There is no ``False`` return: an invalid relation
        must never look like a quiet "no".

        Domain/range compatibility follows the type hierarchy: a subject of a
        subtype satisfies a domain type, and likewise for the range side
        (``is_subtype``). An empty domain or range places no constraint. All
        three names are normalized; blank or non-str input raises from
        ``_name_key``. The checks run in a fixed order: predicate, subject
        type, object type, domain, range.
        """
        subject_key = _name_key(subject_type, context="ontology relation subject type")
        predicate_key = _name_key(predicate, context="ontology relation predicate")
        object_key = _name_key(object_type, context="ontology relation object type")
        stored = self._predicates.get(predicate_key)
        if stored is None:
            raise OntologyValidationError(
                f"ontology schema validate_relation: unknown predicate {predicate_key!r}"
            )
        if subject_key not in self._types:
            raise OntologyValidationError(
                f"ontology schema validate_relation: unknown subject type {subject_key!r}"
            )
        if object_key not in self._types:
            raise OntologyValidationError(
                f"ontology schema validate_relation: unknown object type {object_key!r}"
            )
        if stored.domain and not any(
            self.is_subtype(subject_key, allowed) for allowed in stored.domain
        ):
            allowed = ", ".join(repr(item) for item in stored.domain)
            raise OntologyValidationError(
                f"ontology schema validate_relation: subject type {subject_key!r} "
                f"does not satisfy the domain of predicate {predicate_key!r}; "
                f"allowed: {allowed}"
            )
        if stored.range and not any(
            self.is_subtype(object_key, allowed) for allowed in stored.range
        ):
            allowed = ", ".join(repr(item) for item in stored.range)
            raise OntologyValidationError(
                f"ontology schema validate_relation: object type {object_key!r} "
                f"does not satisfy the range of predicate {predicate_key!r}; "
                f"allowed: {allowed}"
            )
        return True

    # --- snapshot ----------------------------------------------------------------

    def to_dict(self) -> Dict[str, object]:
        """The schema as a JSON-safe, deterministic payload.

        Types are emitted in ``types_in_order()`` order (parents before
        children), predicates sorted by key, every name already normalized --
        so two runs over the same schema serialize byte-identically
        (``json.dumps(payload, sort_keys=True)``), and ``from_dict`` of the
        payload rebuilds an equal schema.
        """
        return {
            "types": [
                {"name": stored.name, "parents": list(stored.parents)}
                for stored in (self._types[key] for key in self.types_in_order())
            ],
            "predicates": [
                {
                    "name": stored.name,
                    "domain": list(stored.domain),
                    "range": list(stored.range),
                    "symmetric": stored.symmetric,
                    "inverse": stored.inverse,
                    "transitive": stored.transitive,
                }
                for stored in (self._predicates[key] for key in sorted(self._predicates))
            ],
        }

    @classmethod
    def from_dict(cls, payload: object) -> "OntologySchema":
        """Rebuild a schema from a ``to_dict`` payload; loud on malformed input.

        The payload order is free: types and predicates are loaded first and
        every reference (a type's parents, a predicate's domain/range types
        and inverse) is validated against the finished schema, so forward
        references and mutual inverse pairs round-trip. The fresh schema is
        validated in full before it is returned, so a rejected payload never
        touches any existing schema -- not the caller's, not this one.

        Malformed input raises ``OntologyValidationError`` with an exact
        message: a non-object top level, a missing or non-array section, a row
        that is not an object, unknown row keys, a blank or non-string name,
        a duplicate type or predicate key, malformed parents/domain/range
        entries, non-boolean flags, an inverse that is not a string or null --
        and every semantic refusal (unknown parent, unknown referenced type,
        cycle, self-inverse, unknown inverse).
        """
        if not isinstance(payload, Mapping):
            raise OntologyValidationError(
                f"ontology schema from_dict: the payload must be an object, "
                f"got {type(payload).__name__}"
            )
        for section in ("types", "predicates"):
            if section not in payload:
                raise OntologyValidationError(
                    f"ontology schema from_dict: missing required section {section!r}"
                )
            if not isinstance(payload[section], list):
                raise OntologyValidationError(
                    f"ontology schema from_dict: section {section!r} must be "
                    f"an array, got {type(payload[section]).__name__}"
                )
        type_rows: List[Tuple[str, Tuple[str, ...]]] = []
        seen_types: Set[str] = set()
        for index, row in enumerate(payload["types"]):
            if not isinstance(row, Mapping):
                raise OntologyValidationError(
                    f"ontology schema from_dict: type row {index} must be an "
                    f"object, got {type(row).__name__}"
                )
            unknown = sorted(set(row) - {"name", "parents"})
            if unknown:
                rendered = ", ".join(repr(item) for item in unknown)
                raise OntologyValidationError(
                    f"ontology schema from_dict: type row {index} has unknown "
                    f"keys: {rendered}"
                )
            name = row.get("name")
            if not isinstance(name, str) or not name.strip():
                raise OntologyValidationError(
                    f"ontology schema from_dict: type row {index} needs a "
                    "non-blank string name"
                )
            key = name.strip().casefold()
            if key in seen_types:
                raise OntologyValidationError(
                    f"ontology schema from_dict: duplicate type {key!r}"
                )
            seen_types.add(key)
            parents_raw = row.get("parents", [])
            if not isinstance(parents_raw, list):
                raise OntologyValidationError(
                    f"ontology schema from_dict: type row {index} parents must "
                    f"be an array, got {type(parents_raw).__name__}"
                )
            parents: List[str] = []
            for parent in parents_raw:
                if not isinstance(parent, str) or not parent.strip():
                    raise OntologyValidationError(
                        f"ontology schema from_dict: type row {index} parents "
                        "need non-blank strings"
                    )
                parents.append(parent.strip().casefold())
            type_rows.append((key, tuple(sorted(set(parents)))))
        predicate_rows: List[RelationPredicate] = []
        seen_predicates: Set[str] = set()
        for index, row in enumerate(payload["predicates"]):
            if not isinstance(row, Mapping):
                raise OntologyValidationError(
                    f"ontology schema from_dict: predicate row {index} must be "
                    f"an object, got {type(row).__name__}"
                )
            unknown = sorted(
                set(row) - {"name", "domain", "range", "symmetric", "inverse", "transitive"}
            )
            if unknown:
                rendered = ", ".join(repr(item) for item in unknown)
                raise OntologyValidationError(
                    f"ontology schema from_dict: predicate row {index} has "
                    f"unknown keys: {rendered}"
                )
            name = row.get("name")
            if not isinstance(name, str) or not name.strip():
                raise OntologyValidationError(
                    f"ontology schema from_dict: predicate row {index} needs a "
                    "non-blank string name"
                )
            key = name.strip().casefold()
            if key in seen_predicates:
                raise OntologyValidationError(
                    f"ontology schema from_dict: duplicate predicate {key!r}"
                )
            seen_predicates.add(key)
            domain_raw = row.get("domain", [])
            if not isinstance(domain_raw, list):
                raise OntologyValidationError(
                    f"ontology schema from_dict: predicate row {index} domain "
                    f"must be an array, got {type(domain_raw).__name__}"
                )
            domain = _schema_rows_to_keys(domain_raw, index=index, section="domain")
            range_raw = row.get("range", [])
            if not isinstance(range_raw, list):
                raise OntologyValidationError(
                    f"ontology schema from_dict: predicate row {index} range "
                    f"must be an array, got {type(range_raw).__name__}"
                )
            range_keys = _schema_rows_to_keys(range_raw, index=index, section="range")
            symmetric = row.get("symmetric", False)
            if not isinstance(symmetric, bool):
                raise OntologyValidationError(
                    f"ontology schema from_dict: predicate row {index} symmetric "
                    f"must be a boolean, got {type(symmetric).__name__}"
                )
            transitive = row.get("transitive", False)
            if not isinstance(transitive, bool):
                raise OntologyValidationError(
                    f"ontology schema from_dict: predicate row {index} transitive "
                    f"must be a boolean, got {type(transitive).__name__}"
                )
            inverse = row.get("inverse")
            inverse_key: Optional[str] = None
            if inverse is not None:
                if not isinstance(inverse, str):
                    raise OntologyValidationError(
                        f"ontology schema from_dict: predicate row {index} "
                        "inverse must be a string or null"
                    )
                if not inverse.strip():
                    raise OntologyValidationError(
                        f"ontology schema from_dict: predicate row {index} "
                        "inverse needs a non-blank string"
                    )
                inverse_key = inverse.strip().casefold()
            predicate_rows.append(
                RelationPredicate(
                    name=key,
                    domain=domain,
                    range=range_keys,
                    symmetric=symmetric,
                    inverse=inverse_key,
                    transitive=transitive,
                )
            )
        # All rows are well-formed: build the fresh schema, then validate every
        # reference against the finished graph before returning it. The fresh
        # instance starts with empty caches (``cls()``), so the direct
        # assignments below never need invalidation.
        schema = cls()
        for key, parents in type_rows:
            schema._types[key] = ConceptType(key, parents)
        for predicate in predicate_rows:
            schema._predicates[predicate.name] = predicate
        for key, stored in schema._types.items():
            for parent in stored.parents:
                if parent not in schema._types:
                    raise OntologyValidationError(
                        f"ontology schema from_dict: type {key!r} has unknown "
                        f"parent {parent!r}"
                    )
            if _would_create_cycle(schema._types, key, stored.parents):
                raise OntologyValidationError(
                    f"ontology schema from_dict: type {key!r} is part of a "
                    "cycle; refusing"
                )
        for key, stored in schema._predicates.items():
            for section, keys in (("domain", stored.domain), ("range", stored.range)):
                for type_key in keys:
                    if type_key not in schema._types:
                        raise OntologyValidationError(
                            f"ontology schema from_dict: predicate {key!r} "
                            f"references unknown type {type_key!r} in {section}"
                        )
            if stored.inverse is not None:
                if stored.inverse == key:
                    raise OntologyValidationError(
                        f"ontology schema from_dict: predicate {key!r} cannot "
                        "be its own inverse"
                    )
                if stored.inverse not in schema._predicates:
                    raise OntologyValidationError(
                        f"ontology schema from_dict: predicate {key!r} "
                        f"references unknown inverse {stored.inverse!r}"
                    )
        return schema


def _schema_rows_to_keys(entries: List[object], *, index: int, section: str) -> Tuple[str, ...]:
    """Normalize one domain/range row into a sorted, deduplicated key tuple.

    A non-string or blank entry raises ``OntologyValidationError``
    (``"ontology schema from_dict: predicate row <index> <section> entries
    need non-blank strings"``); every entry is trimmed and casefolded like
    every other name in this module.
    """
    normalized: List[str] = []
    for entry in entries:
        if not isinstance(entry, str) or not entry.strip():
            raise OntologyValidationError(
                f"ontology schema from_dict: predicate row {index} {section} "
                "entries need non-blank strings"
            )
        normalized.append(entry.strip().casefold())
    return tuple(sorted(set(normalized)))


class OntologyLayerAdapter:
    """In-memory ``MemoryPort`` carrying ontology records; inert until registered.

    Structural conformance with the ``memory_stack`` port protocol: a ``name``
    property (``"ontology"`` by default), ``read(key) -> tuple of
    observations`` and ``write(items) -> int`` -- satisfied by having those
    members, with no import of ``memory_stack`` and nothing inherited. The
    module never registers this adapter anywhere: it joins the layer stack
    only when a caller calls ``memory_stack.register_adapter`` explicitly, so
    importing ``memory_ontology`` leaves the default registry empty.

    In-memory only: no file, no environment variable, no network. Records
    travel through the layer addressed by their exact ``id``, with last write
    winning per id. ``write`` is batch-atomic: every item is validated before
    the first store, so a rejected batch leaves the store untouched.

    Validation split (the documented layer contract): a ``RelationRecord``
    (built with ``build_relation_record``) is validated through
    ``OntologySchema.validate_relation`` -- an invalid triple raises
    ``OntologyValidationError`` carrying the exact schema message -- while
    any other record passes through untouched after the non-blank ``id``
    check (the pass-through rule: the layer validates typed relation records,
    it never polices arbitrary records). ``read(key)`` round-trips whatever
    was stored -- typed records come back identical, and
    ``read_relation_record`` extracts them.

    The adapter owns a fresh ``OntologySchema`` unless one is injected,
    exposes it via ``schema``, and exports it deterministically via
    ``snapshot()`` (delegating to ``OntologySchema.to_dict``), so a caller can
    carry the schema between processes and rebuild it with
    ``OntologySchema.from_dict``.
    """

    def __init__(
        self,
        name: str = "ontology",
        *,
        schema: Optional[OntologySchema] = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "ontology layer adapter needs a non-empty string name"
            )
        self._name = name
        self._schema = OntologySchema() if schema is None else schema
        self._records: Dict[str, "Observation"] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def schema(self) -> OntologySchema:
        """The ontology schema this adapter validates its world with."""
        return self._schema

    def snapshot(self) -> Dict[str, object]:
        """The deterministic schema export (``OntologySchema.to_dict``)."""
        return self._schema.to_dict()

    def read(self, key: str) -> Tuple["Observation", ...]:
        """The record stored under *key*, or ``()`` when there is none.

        Round-trips whatever was stored: typed ``RelationRecord``s come back
        identical (extract them with ``read_relation_record``) and plain
        records come back untouched.
        """
        if not isinstance(key, str):
            raise ValueError("ontology layer read needs a string key")
        record = self._records.get(key)
        return (record,) if record is not None else ()

    def write(self, items: Iterable[object]) -> int:
        """Store every item under its ``id`` (last write wins); return the count.

        The documented layer contract: a ``RelationRecord`` is validated
        through ``OntologySchema.validate_relation`` -- an invalid triple
        raises ``OntologyValidationError`` carrying the exact schema message
        -- while any other record passes through untouched after the non-blank
        ``id`` check. Validation runs over the whole batch before the first
        store, so a refused batch leaves the store exactly as it was, whatever
        the record kinds in the batch.
        """
        batch = tuple(items)
        for item in batch:
            item_id = getattr(item, "id", None)
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError(
                    "ontology layer write needs items with a non-empty string "
                    f"id, got {item_id!r}"
                )
            if isinstance(item, RelationRecord):
                # typed relation record: validate the triple through the schema;
                # the exact schema message propagates (unknown parts, mismatches)
                self._schema.validate_relation(
                    item.subject_type, item.predicate, item.object_type
                )
        for item in batch:
            self._records[item.id] = item
        return len(batch)