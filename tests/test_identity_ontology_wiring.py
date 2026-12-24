"""Integration pin for the opt-in identity/ontology composition (W4, S3).

Spec: ``odd/tasks/identity-ontology-wiring.md`` W4 (S3).

This file proves the caller-side composition of the two opt-in layers through
the public interfaces only, with zero import side effects:

* an ``IdentityRegistry`` (canonical ``postgres`` with alias ``pg``, plus a
  second entity) and an ``OntologySchema`` (a type with a subtype and a
  predicate with domain/range) compose an ``IdentityLayerAdapter`` and an
  ``OntologyLayerAdapter``, both registered explicitly through
  ``memory_stack.register_adapter`` and resolved back through
  ``memory_stack.resolve_adapter``;
* end to end: a relation link written with an alias-shaped key (the exact
  ``RelationalMemoryAdapter`` relation-observation shape: ``id``
  ``subject|predicate|object``, ``content`` ``subject predicate object``,
  ``source`` subject) is canonicalized through the identity layer to the
  canonical entity keys, a typed ``RelationRecord`` is built from the
  canonical keys and concept types through ``build_relation_record``, and
  ``OntologyLayerAdapter.write`` stores it after schema validation and
  ``read`` returns it (extractable with ``read_relation_record``);
* negative paths pinned with the exact shipped messages: a typed relation
  whose object type violates the predicate range raises
  ``OntologyValidationError`` from ``OntologyLayerAdapter.write`` and leaves
  the adapter's stored state unchanged (batch-atomic); an alias that would
  silently rebind raises ``IdentityConflictError`` from the registry before
  any mutation; a rejected identity canonicalization (a blank entity key)
  stores nothing;
* determinism/idempotence: running the composition twice gives equal stored
  records, canonicalizing twice equals once, and the input record is never
  mutated;
* inertness: importing ``memory_identity``, ``memory_ontology`` and this
  test module registers nothing in the default ``memory_stack`` registry.

Registry hermeticity: ``memory_stack`` ships no unregister API -- only
``register_adapter`` and ``resolve_adapter`` -- so the composition is kept
hermetic with the same mechanism the shipped test files use: an autouse
fixture replaces the process-global ``ADAPTERS`` dict with a fresh one for
each test, and monkeypatch restores the module attribute afterwards. Every
test therefore starts from an empty default registry, no test depends on
ordering, and the default-registry-empty invariant of the other test files
(``tests/test_memory_identity.py``, ``tests/test_memory_ontology.py``,
``tests/test_memory_layers.py``) stays green.

Integration pin only: no production code, no new module, no third-party
imports -- the composition is caller-owned glue over the shipped APIs.
"""

import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
TESTS = os.path.join(REPO, "tests")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.memory.memory_stack as memory_stack  # noqa: E402
from memory_stack import (  # noqa: E402
    MemoryPort,
    Observation,
    register_adapter,
    resolve_adapter,
)

from memory_identity import (  # noqa: E402
    IdentityConflictError,
    IdentityLayerAdapter,
    IdentityRegistry,
    canonicalize_relation_record,
)
from memory_ontology import (  # noqa: E402
    OntologyLayerAdapter,
    OntologySchema,
    OntologyValidationError,
    build_relation_record,
    read_relation_record,
)


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    """Every test starts from an empty adapter registry.

    ``memory_stack`` has no unregister API, so this is the shipped
    hermetic mechanism: a fresh ``ADAPTERS`` dict per test, restored
    afterwards by monkeypatch.
    """
    monkeypatch.setattr(memory_stack, "ADAPTERS", {})


# --- the composed world ------------------------------------------------------

CANONICAL_ID = "postgres|depends_on|orders service"


def _build_world():
    """The composed world: registry, schema and both adapters, unregistered."""
    registry = IdentityRegistry()
    registry.register("postgres", ["pg"])
    registry.register("orders service", ["orders-db"])
    schema = OntologySchema()
    schema.register_type("service")
    schema.register_type("database", parents=["service"])
    schema.register_predicate("depends_on", domain=["service"], range=["service"])
    identity = IdentityLayerAdapter(registry=registry)
    ontology = OntologyLayerAdapter(schema=schema)
    return registry, schema, identity, ontology


def _alias_link():
    """A relation link in the exact shape ``RelationalMemoryAdapter`` writes."""
    return Observation(
        id="pg|depends_on|ORDERS-DB",
        title="depends_on",
        content="pg depends_on ORDERS-DB",
        source="pg",
    )


def _typed_from(canonical_record):
    """The typed relation record built from a canonical record's keys."""
    subject, predicate, object_key = canonical_record.id.split("|")
    return build_relation_record(
        subject_key=subject,
        subject_type="database",
        predicate=predicate,
        object_key=object_key,
        object_type="database",
    )


def _flow(identity_adapter, ontology_adapter, link):
    """The composition recipe end to end; returns the stored typed record.

    Alias-shaped link -> identity canonicalization through the adapter ->
    canonical entity keys -> typed relation record -> ontology validation and
    storage through the adapter.
    """
    assert identity_adapter.write([link]) == 1
    stored = identity_adapter.read(CANONICAL_ID)
    assert len(stored) == 1
    typed = _typed_from(stored[0])
    assert ontology_adapter.write([typed]) == 1
    return typed


# --- explicit registration and resolution ------------------------------------


def test_both_adapters_register_explicitly_and_resolve_back():
    registry, schema, identity, ontology = _build_world()
    # structural port conformance, both adapters
    assert isinstance(identity, MemoryPort)
    assert isinstance(ontology, MemoryPort)
    # the default registry starts empty (the fixture guarantees it here, and
    # the subprocess test below proves the modules themselves register nothing)
    assert set(memory_stack.ADAPTERS) == set()
    register_adapter("identity", identity)
    register_adapter("ontology", ontology)
    assert resolve_adapter("identity") is identity
    assert resolve_adapter("IDENTITY") is identity
    assert resolve_adapter("ontology") is ontology
    # only the explicit entries: the registry stays inert otherwise
    assert set(memory_stack.ADAPTERS) == {"identity", "ontology"}
    # the shipped duplicate-name refusal still holds on the composed registry
    with pytest.raises(ValueError) as excinfo:
        register_adapter("identity", IdentityLayerAdapter())
    assert str(excinfo.value) == (
        "memory adapter 'identity' already exists; refusing to shadow it"
    )
    # nothing about the composition changed the adapters' own state
    assert identity.registry is registry
    assert ontology.schema is schema


# --- end-to-end flow ----------------------------------------------------------


def test_alias_link_canonicalizes_to_a_validated_typed_relation_round_trip():
    registry, schema, identity, ontology = _build_world()
    register_adapter("identity", identity)
    register_adapter("ontology", ontology)
    identity_port = resolve_adapter("identity")
    ontology_port = resolve_adapter("ontology")
    link = _alias_link()
    # identity canonicalization: the alias-shaped link is stored under its
    # canonical id through the registered port
    assert identity_port.write([link]) == 1
    canonical = identity_port.read(CANONICAL_ID)
    assert len(canonical) == 1
    canonical = canonical[0]
    assert canonical.id == CANONICAL_ID
    assert canonical.source == "postgres"
    assert canonical.content == "postgres depends_on orders service"
    assert canonical.title == "depends_on"
    # the alias-shaped address no longer resolves
    assert identity_port.read("pg|depends_on|ORDERS-DB") == ()
    # canonicalization only resolved: the registry was never mutated by it
    assert registry.canonicals == ("orders service", "postgres")
    assert registry.aliases_of("postgres") == ("pg",)
    assert registry.aliases_of("orders service") == ("orders-db",)
    # typed relation record from the canonical keys + concept types
    typed = _typed_from(canonical)
    assert typed.id == CANONICAL_ID
    assert typed.title == "depends_on"
    assert typed.content == "postgres depends_on orders service"
    assert typed.subject_key == "postgres"
    assert typed.subject_type == "database"
    assert typed.object_key == "orders service"
    assert typed.object_type == "database"
    # ontology validation + storage through the registered port; read returns
    # the typed record, extractable with the documented reader
    assert ontology_port.write([typed]) == 1
    stored = ontology_port.read(typed.id)
    assert len(stored) == 1
    assert read_relation_record(stored[0]) is typed
    assert stored[0].subject_key == "postgres"
    assert stored[0].object_key == "orders service"
    # an unknown key is the documented not-found result
    assert ontology_port.read("nobody") == ()
    # the input link is untouched: canonicalization never mutates it
    assert link.id == "pg|depends_on|ORDERS-DB"
    assert link.source == "pg"
    assert link.content == "pg depends_on ORDERS-DB"


# --- negative paths ------------------------------------------------------------


def test_typed_relation_violating_the_predicate_range_is_refused_and_state_unchanged():
    registry, schema, identity, ontology = _build_world()
    register_adapter("identity", identity)
    register_adapter("ontology", ontology)
    identity_port = resolve_adapter("identity")
    ontology_port = resolve_adapter("ontology")
    # a known type outside the range: register it on the schema first so the
    # refusal is the range mismatch, not an unknown type
    ontology.schema.register_type("network")
    # seed a valid typed record so the state-unchanged check has something to
    # protect
    link = _alias_link()
    seed = _flow(identity_port, ontology_port, link)
    assert ontology_port.read(seed.id) == (seed,)
    # a typed relation whose object type violates the predicate range
    invalid = build_relation_record(
        subject_key="postgres",
        subject_type="database",
        predicate="depends_on",
        object_key="edge cache",
        object_type="network",
    )
    with pytest.raises(OntologyValidationError) as excinfo:
        ontology_port.write([invalid])
    assert str(excinfo.value) == (
        "ontology schema validate_relation: object type 'network' does not "
        "satisfy the range of predicate 'depends_on'; allowed: 'service'"
    )
    # validate-before-mutate: the refused record stored nothing ...
    assert ontology_port.read(invalid.id) == ()
    # ... the batch is atomic (a good + bad batch stores nothing either) ...
    valid = build_relation_record(
        subject_key="postgres",
        subject_type="database",
        predicate="depends_on",
        object_key="reports warehouse",
        object_type="database",
    )
    with pytest.raises(OntologyValidationError):
        ontology_port.write([valid, invalid])
    assert ontology_port.read(valid.id) == ()
    # ... and the previously stored record is untouched
    assert ontology_port.read(seed.id) == (seed,)


def test_an_alias_that_would_silently_rebind_is_refused_loudly():
    registry, schema, identity, ontology = _build_world()
    before = (
        registry.canonicals,
        registry.aliases_of("postgres"),
        registry.resolve("postgres"),
        registry.resolve("orders-db"),
    )
    # folding the canonical "postgres" in as an alias of a new canonical would
    # silently rebind it: the registry refuses, before any mutation
    with pytest.raises(IdentityConflictError) as excinfo:
        registry.register("warehouse", ["postgres"])
    assert str(excinfo.value) == (
        "identity registry: alias 'postgres' is bound to canonical 'postgres'; "
        "refusing to rebind it to 'warehouse'"
    )
    assert (
        registry.canonicals,
        registry.aliases_of("postgres"),
        registry.resolve("postgres"),
        registry.resolve("orders-db"),
    ) == before
    assert registry.resolve("warehouse") is None


def test_rejected_identity_canonicalization_stores_nothing():
    registry, schema, identity, ontology = _build_world()
    register_adapter("identity", identity)
    register_adapter("ontology", ontology)
    identity_port = resolve_adapter("identity")
    # seed a keeper record (not relation-shaped: travels by its exact id)
    keeper = Observation(id="keeper", title="note", content="keep me", source="identity")
    assert identity_port.write([keeper]) == 1
    # a relation record with a blank entity key is refused loudly
    blank = Observation(id="|depends_on|orders-db", title="depends_on", content="x", source="")
    with pytest.raises(ValueError) as excinfo:
        identity_port.write([blank])
    assert str(excinfo.value) == "canonical_key needs a non-blank string"
    # the rejected batch stored nothing and canonicalized nothing
    assert identity_port.read("keeper") == (keeper,)
    assert identity_port.read(CANONICAL_ID) == ()
    assert identity_port.read("postgres|depends_on|orders-db") == ()
    # and the registry was never mutated: canonicalization only resolves
    assert registry.canonicals == ("orders service", "postgres")
    assert registry.aliases_of("postgres") == ("pg",)


# --- determinism and idempotence -----------------------------------------------


def test_the_composition_is_deterministic_and_idempotent():
    # run 1 and run 2 on fresh, independent worlds: the stored typed records
    # are equal, down to their JSON-safe payloads
    registry1, schema1, identity1, ontology1 = _build_world()
    registry2, schema2, identity2, ontology2 = _build_world()
    link1 = _alias_link()
    link2 = _alias_link()
    typed1 = _flow(identity1, ontology1, link1)
    typed2 = _flow(identity2, ontology2, link2)
    assert typed2 == typed1
    assert typed2.to_dict() == typed1.to_dict()
    # canonicalization twice equals once, and is repeatable
    once = canonicalize_relation_record(link1, registry1)
    twice = canonicalize_relation_record(once, registry1)
    assert twice == once
    assert canonicalize_relation_record(link1, registry1) == once
    assert twice.id == CANONICAL_ID
    # the input records are unchanged by the whole composition
    for link in (link1, link2):
        assert link.id == "pg|depends_on|ORDERS-DB"
        assert link.source == "pg"
        assert link.content == "pg depends_on ORDERS-DB"
        assert link.title == "depends_on"


# --- inertness -------------------------------------------------------------------


def test_importing_the_modules_and_this_test_file_register_nothing():
    # zero import side effects: importing memory_identity, memory_ontology and
    # this test module leaves the default registry empty, and neither layer
    # resolves before explicit registration
    script = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "import memory_stack\n"
        "assert memory_stack.ADAPTERS == {}, memory_stack.ADAPTERS\n"
        "import memory_identity\n"
        "import memory_ontology\n"
        "assert memory_stack.ADAPTERS == {}, memory_stack.ADAPTERS\n"
        "import test_identity_ontology_wiring\n"
        "assert memory_stack.ADAPTERS == {}, memory_stack.ADAPTERS\n"
        "for name in ('identity', 'ontology'):\n"
        "    try:\n"
        "        memory_stack.resolve_adapter(name)\n"
        "    except ValueError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError(name + ' must not resolve before registration')\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, SRC, TESTS],
        cwd=REPO,
        env={
            "PYTHONPATH": os.pathsep.join([SRC, TESTS]),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"