"""Focused contract tests for the typed ontology layer.

Spec: ``odd/tasks/identity-ontology.md`` T3 (S2).

Rules pinned here, through the public interface only:

* ``OntologySchema.register_type`` normalizes names (trimmed + casefolded),
  stores the single-or-multiple parent hierarchy, and refuses blank/non-str
  names, unknown parents, self-parents and cycles loudly, validate-before-
  mutate so a rejected call leaves the schema exactly as it was;
* ``is_subtype`` is reflexive and transitive over the hierarchy, subtype-
  compatible in both directions, and loud on unknown types;
* ``types_in_order`` returns a deterministic topological ordering (parents
  before children, lexicographic tie-break), identical across runs;
* ``register_predicate`` validates domain/range type references, symmetric/
  transitive flags, inverse predicates (no unknown, no self-inverse) and
  redefinition conflicts loudly, before mutating anything;
* ``validate_relation`` returns ``True`` or raises a dedicated
  ``OntologyValidationError`` naming the offending parts, with subtype-aware
  domain/range compatibility and empty domain/range as "no constraint";
* ``to_dict``/``from_dict`` round-trip the schema deterministically and
  refuse malformed payloads loudly, leaving every other schema untouched;
* ``OntologyLayerAdapter`` satisfies ``MemoryPort`` structurally (no import
  of ``memory_stack`` needed), is in-memory only (no file, no env var, no
  network), and importing the module registers nothing: the default
  ``memory_stack`` registry stays empty;
* explicit registration through ``memory_stack.register_adapter`` lets
  ontology records travel as ``Observation`` records through the layer stack.
"""

import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import memory_stack  # noqa: E402
from memory_stack import (  # noqa: E402
    MemoryPort,
    MemoryStack,
    Observation,
    register_adapter,
    resolve_adapter,
)

import memory_ontology  # noqa: E402
from memory_ontology import (  # noqa: E402
    ConceptType,
    OntologyLayerAdapter,
    OntologySchema,
    OntologyValidationError,
    RelationPredicate,
)


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    """Every test starts from an empty adapter registry."""
    monkeypatch.setattr(memory_stack, "ADAPTERS", {})


def _run(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", script, SRC],
        cwd=REPO,
        env={"PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )


# --- register_type: normalization and hierarchy ------------------------------


def test_register_type_normalizes_names_and_stores_the_hierarchy():
    schema = OntologySchema()
    assert schema.types == ()
    assert schema.predicates == ()
    assert schema.types_in_order() == ()
    person = schema.register_type("  Person ")
    assert person == ConceptType(name="person", parents=())
    employee = schema.register_type("EMPLOYEE", parents=["  PERSON  "])
    assert employee == ConceptType(name="employee", parents=("person",))
    # names are trimmed and casefolded: one logical type per key
    assert schema.concept_type("PERSON") is person
    assert schema.types == ("employee", "person")
    # a blank or non-string name is a loud ValueError, never a silent key
    for bad in ("", "   ", None, 42):
        with pytest.raises(ValueError) as excinfo:
            schema.register_type(bad)
        if isinstance(bad, str):
            assert str(excinfo.value) == "ontology type name needs a non-blank string"
        else:
            assert str(excinfo.value) == (
                f"ontology type name needs a string, got {type(bad).__name__}"
            )
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.concept_type("nobody")
    assert str(excinfo.value) == "ontology schema concept_type: unknown type 'nobody'"


def test_register_type_rejects_malformed_parents_and_leaves_the_schema_unchanged():
    schema = OntologySchema()
    schema.register_type("person")
    before = schema.types
    with pytest.raises(ValueError) as excinfo:
        schema.register_type("ghost", "person")  # a single string, not an iterable
    assert str(excinfo.value) == (
        "ontology type registration: parents must be an iterable of strings, "
        "not a single string 'person'"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.register_type("ghost", 42)
    assert str(excinfo.value) == (
        "ontology type registration: parents must be an iterable of strings"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.register_type("ghost", [42])
    assert str(excinfo.value) == (
        "ontology type registration: parents need strings, got int"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.register_type("ghost", ["  "])
    assert str(excinfo.value) == (
        "ontology type registration: parents need non-blank strings"
    )
    # every rejected call stored nothing
    assert schema.types == before
    with pytest.raises(OntologyValidationError):
        schema.concept_type("ghost")


def test_register_type_rejects_unknown_parents_loudly_and_touches_nothing():
    schema = OntologySchema()
    schema.register_type("person")
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.register_type("ghost", ["nobody"])
    assert str(excinfo.value) == (
        "ontology type registration: unknown parent type 'nobody'"
    )
    assert schema.types == ("person",)
    with pytest.raises(OntologyValidationError):
        schema.concept_type("ghost")


def test_register_type_rejects_cycles_loudly_and_touches_nothing():
    schema = OntologySchema()
    schema.register_type("a")
    schema.register_type("b", ["a"])
    # redefining with the identical parents is a documented no-op
    assert schema.register_type("B", ["A"]) is schema.concept_type("b")
    assert schema.concept_type("b").parents == ("a",)
    # a redefinition that would close a cycle is refused, before any mutation
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.register_type("a", ["b"])
    assert str(excinfo.value) == (
        "ontology type registration: registering type 'a' would create a cycle; "
        "refusing"
    )
    assert schema.concept_type("a").parents == ()
    assert schema.is_subtype("b", "a") is True
    # a type cannot be its own parent, even when it does not exist yet
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.register_type("x", ["x"])
    assert str(excinfo.value) == (
        "ontology type registration: type 'x' cannot be its own parent"
    )
    assert schema.types == ("a", "b")
    # a valid redefinition updates the parents (documented update path)
    schema.register_type("c")
    updated = schema.register_type("b", ["c"])
    assert updated == ConceptType(name="b", parents=("c",))
    assert schema.is_subtype("b", "c") is True
    assert schema.is_subtype("b", "a") is False


def test_is_subtype_is_reflexive_transitive_and_sub_aware():
    schema = OntologySchema()
    schema.register_type("entity")
    schema.register_type("person", ["entity"])
    schema.register_type("employee", ["person"])
    schema.register_type("manager", ["employee"])
    # reflexive
    assert schema.is_subtype("manager", "manager") is True
    assert schema.is_subtype("entity", "entity") is True
    # transitive closure over the chain
    assert schema.is_subtype("manager", "employee") is True
    assert schema.is_subtype("manager", "person") is True
    assert schema.is_subtype("manager", "entity") is True
    # the other direction is False, never silently True
    assert schema.is_subtype("entity", "manager") is False
    assert schema.is_subtype("person", "manager") is False
    # multiple inheritance: both parents are satisfied
    schema.register_type("machine")
    schema.register_type("robot", ["person", "machine"])
    assert schema.is_subtype("robot", "person") is True
    assert schema.is_subtype("robot", "machine") is True
    assert schema.is_subtype("machine", "person") is False
    # names are normalized like everywhere else
    assert schema.is_subtype("  MANAGER ", "ENTITY") is True
    # unknown types are loud, for either side
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.is_subtype("nobody", "person")
    assert str(excinfo.value) == "ontology schema is_subtype: unknown type 'nobody'"
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.is_subtype("person", "nobody")
    assert str(excinfo.value) == "ontology schema is_subtype: unknown type 'nobody'"
    # blank or non-string input is a loud ValueError
    with pytest.raises(ValueError) as excinfo:
        schema.is_subtype("  ", "person")
    assert str(excinfo.value) == "ontology subtype name needs a non-blank string"
    with pytest.raises(ValueError) as excinfo:
        schema.is_subtype(None, "person")
    assert str(excinfo.value) == "ontology subtype name needs a string, got NoneType"


def test_types_in_order_is_a_deterministic_topological_order():
    schema = OntologySchema()
    schema.register_type("zeta")
    schema.register_type("alpha")
    schema.register_type("beta", ["alpha"])
    schema.register_type("gamma", ["beta", "zeta"])
    # parents before children; each step takes the lexicographically smallest
    # ready type
    assert schema.types_in_order() == ("alpha", "beta", "zeta", "gamma")
    script = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from memory_ontology import OntologySchema\n"
        "s = OntologySchema()\n"
        "s.register_type('zeta')\n"
        "s.register_type('alpha')\n"
        "s.register_type('beta', parents=['alpha'])\n"
        "s.register_type('gamma', parents=['beta', 'zeta'])\n"
        "print(s.types_in_order())\n"
    )
    first = _run(script)
    second = _run(script)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout
    assert first.stdout.strip() == "('alpha', 'beta', 'zeta', 'gamma')"


# --- register_predicate -------------------------------------------------------


def _seeded_schema() -> OntologySchema:
    schema = OntologySchema()
    schema.register_type("person")
    schema.register_type("company")
    return schema


def test_register_predicate_stores_domain_range_and_flags():
    schema = _seeded_schema()
    predicate = schema.register_predicate(
        "employs", domain=["person"], range=["company"]
    )
    assert predicate == RelationPredicate(
        name="employs",
        domain=("person",),
        range=("company",),
        symmetric=False,
        inverse=None,
        transitive=False,
    )
    knows = schema.register_predicate(
        "knows", domain=["PERSON"], range=["person"], symmetric=True, transitive=True
    )
    assert knows.symmetric is True
    assert knows.transitive is True
    assert knows.domain == ("person",)  # normalized like every other name
    assert schema.predicates == ("employs", "knows")
    assert schema.predicate("EMPLOYS") is predicate
    # empty domain/range means no constraint (pinned in validate_relation below)
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.predicate("nobody")
    assert str(excinfo.value) == "ontology schema predicate: unknown predicate 'nobody'"
    for bad in ("", None, 42):
        with pytest.raises(ValueError) as excinfo:
            schema.register_predicate(bad)
        if isinstance(bad, str):
            assert str(excinfo.value) == (
                "ontology predicate name needs a non-blank string"
            )
        else:
            assert str(excinfo.value) == (
                f"ontology predicate name needs a string, got {type(bad).__name__}"
            )


def test_register_predicate_refuses_bad_flags_and_type_references():
    schema = _seeded_schema()
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.register_predicate("bad", symmetric="yes")
    assert str(excinfo.value) == (
        "ontology predicate registration: symmetric must be a boolean, got str"
    )
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.register_predicate("bad", transitive=1)
    assert str(excinfo.value) == (
        "ontology predicate registration: transitive must be a boolean, got int"
    )
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.register_predicate("hates", domain=["ghost"])
    assert str(excinfo.value) == (
        "ontology predicate registration: unknown type 'ghost' in domain"
    )
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.register_predicate("hates", range=["ghost"])
    assert str(excinfo.value) == (
        "ontology predicate registration: unknown type 'ghost' in range"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.register_predicate("hates", domain="person")
    assert str(excinfo.value) == (
        "ontology predicate registration: domain must be an iterable of strings, "
        "not a single string 'person'"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.register_predicate("hates", range=42)
    assert str(excinfo.value) == (
        "ontology predicate registration: range must be an iterable of strings"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.register_predicate("hates", domain=[42])
    assert str(excinfo.value) == (
        "ontology predicate registration: domain entries need strings, got int"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.register_predicate("hates", domain=["  "])
    assert str(excinfo.value) == (
        "ontology predicate registration: domain entries need non-blank strings"
    )
    # every rejected registration stored nothing
    assert schema.predicates == ()


def test_register_predicate_validates_inverse_rules():
    schema = _seeded_schema()
    schema.register_predicate("employs", domain=["person"], range=["company"])
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.register_predicate("hates", inverse="nope")
    assert str(excinfo.value) == (
        "ontology predicate registration: unknown inverse predicate 'nope'"
    )
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.register_predicate("same", inverse="same")
    assert str(excinfo.value) == (
        "ontology predicate registration: predicate 'same' cannot be its own "
        "inverse"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.register_predicate("bad", inverse=42)
    assert str(excinfo.value) == (
        "ontology predicate inverse needs a string, got int"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.register_predicate("bad", inverse="   ")
    assert str(excinfo.value) == (
        "ontology predicate inverse needs a non-blank string"
    )
    # a known inverse is accepted
    inverse = schema.register_predicate(
        "employed_by", domain=["company"], range=["person"], inverse="employs"
    )
    assert inverse.inverse == "employs"
    assert schema.predicates == ("employed_by", "employs")


def test_register_predicate_redefinition_is_idempotent_or_loud():
    schema = _seeded_schema()
    original = schema.register_predicate("employs", domain=["person"], range=["company"])
    # an identical redefinition is a documented no-op returning the same value
    assert schema.register_predicate(
        "employs", domain=["person"], range=["company"]
    ) is original
    # a conflicting redefinition is refused, before any mutation
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.register_predicate("employs", domain=["company"], range=["person"])
    assert str(excinfo.value) == (
        "ontology schema: predicate 'employs' is already registered with a "
        "different definition; refusing to redefine it"
    )
    assert schema.predicate("employs") is original


# --- validate_relation ---------------------------------------------------------


def _relation_schema() -> OntologySchema:
    schema = OntologySchema()
    schema.register_type("entity")
    schema.register_type("person", ["entity"])
    schema.register_type("manager", ["person"])
    schema.register_type("company")
    schema.register_type("startup", ["company"])
    schema.register_predicate("employs", domain=["person"], range=["company"])
    return schema


def test_validate_relation_returns_true_for_valid_and_subtype_compatible_relations():
    schema = _relation_schema()
    assert schema.validate_relation("person", "employs", "company") is True
    # a subtype on either side satisfies the domain/range type
    assert schema.validate_relation("manager", "employs", "company") is True
    assert schema.validate_relation("person", "employs", "startup") is True
    assert schema.validate_relation("manager", "employs", "startup") is True
    # names are normalized like everywhere else
    assert schema.validate_relation(" MANAGER ", "EMPLOYS", "startup") is True
    # an empty domain and range place no constraint at all
    schema.register_predicate("relates")
    assert schema.validate_relation("startup", "relates", "manager") is True
    # multiple allowed domain types: subtype of any of them satisfies it
    schema.register_type("organization")
    schema.register_predicate("manages", domain=["organization", "person"])
    assert schema.validate_relation("manager", "manages", "company") is True
    assert schema.validate_relation("organization", "manages", "company") is True


def test_validate_relation_rejects_unknown_parts_and_mismatches_loudly():
    schema = _relation_schema()
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.validate_relation("person", "hates", "company")
    assert str(excinfo.value) == (
        "ontology schema validate_relation: unknown predicate 'hates'"
    )
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.validate_relation("ghost", "employs", "company")
    assert str(excinfo.value) == (
        "ontology schema validate_relation: unknown subject type 'ghost'"
    )
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.validate_relation("person", "employs", "ghost")
    assert str(excinfo.value) == (
        "ontology schema validate_relation: unknown object type 'ghost'"
    )
    # domain mismatch: the message names the offending parts
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.validate_relation("company", "employs", "company")
    assert str(excinfo.value) == (
        "ontology schema validate_relation: subject type 'company' does not "
        "satisfy the domain of predicate 'employs'; allowed: 'person'"
    )
    # range mismatch: same shape, naming the object side
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.validate_relation("person", "employs", "person")
    assert str(excinfo.value) == (
        "ontology schema validate_relation: object type 'person' does not "
        "satisfy the range of predicate 'employs'; allowed: 'company'"
    )
    # the allowed list is the sorted set of domain types
    schema.register_type("organization")
    schema.register_predicate("manages", domain=["person", "organization"])
    with pytest.raises(OntologyValidationError) as excinfo:
        schema.validate_relation("company", "manages", "company")
    assert str(excinfo.value) == (
        "ontology schema validate_relation: subject type 'company' does not "
        "satisfy the domain of predicate 'manages'; allowed: 'organization', "
        "'person'"
    )
    # blank or non-string arguments are loud ValueErrors, one per position
    with pytest.raises(ValueError) as excinfo:
        schema.validate_relation("  ", "employs", "company")
    assert str(excinfo.value) == (
        "ontology relation subject type needs a non-blank string"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.validate_relation(None, "employs", "company")
    assert str(excinfo.value) == (
        "ontology relation subject type needs a string, got NoneType"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.validate_relation("person", "  ", "company")
    assert str(excinfo.value) == (
        "ontology relation predicate needs a non-blank string"
    )
    with pytest.raises(ValueError) as excinfo:
        schema.validate_relation("person", "employs", 42)
    assert str(excinfo.value) == (
        "ontology relation object type needs a string, got int"
    )


# --- snapshot round-trip -------------------------------------------------------


def _rich_schema() -> OntologySchema:
    schema = OntologySchema()
    schema.register_type("entity")
    schema.register_type("person", ["entity"])
    schema.register_type("company")
    schema.register_type("robot", ["person", "company"])
    schema.register_predicate("employs", domain=["person"], range=["company"])
    schema.register_predicate(
        "employed_by",
        domain=["company"],
        range=["person"],
        inverse="employs",
        symmetric=False,
        transitive=False,
    )
    schema.register_predicate("knows", domain=["person"], range=["person"], symmetric=True)
    schema.register_predicate("descendant_of", domain=["entity"], range=["entity"], transitive=True)
    return schema


def test_snapshot_round_trips_types_and_predicates_deterministically():
    schema = _rich_schema()
    payload = schema.to_dict()
    twin = OntologySchema.from_dict(payload)
    assert twin == schema
    assert twin.to_dict() == payload
    # the payload is JSON-safe and byte-stable across two serializations
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    assert text == json.dumps(twin.to_dict(), sort_keys=True, ensure_ascii=False)
    # an independent rebuild produces the identical snapshot
    assert _rich_schema().to_dict() == payload
    # an empty schema round-trips too
    empty = OntologySchema()
    assert empty.to_dict() == {"types": [], "predicates": []}
    assert OntologySchema.from_dict(empty.to_dict()) == empty


def test_from_dict_accepts_forward_references_and_mutual_inverses():
    # a child listed before its parent, and a mutual inverse pair: the loader
    # validates every reference after loading all rows, so order is free
    payload = {
        "types": [
            {"name": "employee", "parents": ["person"]},
            {"name": "person", "parents": []},
        ],
        "predicates": [
            {"name": "a", "domain": [], "range": [], "symmetric": False,
             "inverse": "b", "transitive": False},
            {"name": "b", "domain": [], "range": [], "symmetric": False,
             "inverse": "a", "transitive": False},
        ],
    }
    schema = OntologySchema.from_dict(payload)
    assert schema.is_subtype("employee", "person") is True
    assert schema.predicate("a").inverse == "b"
    assert schema.predicate("b").inverse == "a"
    assert OntologySchema.from_dict(schema.to_dict()) == schema


def test_from_dict_rejects_malformed_payloads_loudly_and_leaves_state_alone():
    schema = _rich_schema()
    before = schema.to_dict()
    bad_payloads = [
        ([], "ontology schema from_dict: the payload must be an object, got list"),
        ({}, "ontology schema from_dict: missing required section 'types'"),
        (
            {"types": []},
            "ontology schema from_dict: missing required section 'predicates'",
        ),
        (
            {"types": {}, "predicates": []},
            "ontology schema from_dict: section 'types' must be an array, got dict",
        ),
        (
            {"types": ["x"], "predicates": []},
            "ontology schema from_dict: type row 0 must be an object, got str",
        ),
        (
            {"types": [{"name": "a", "parent": "b"}], "predicates": []},
            "ontology schema from_dict: type row 0 has unknown keys: 'parent'",
        ),
        (
            {"types": [{"name": "  "}], "predicates": []},
            "ontology schema from_dict: type row 0 needs a non-blank string name",
        ),
        (
            {"types": [{"name": "a"}, {"name": "A"}], "predicates": []},
            "ontology schema from_dict: duplicate type 'a'",
        ),
        (
            {"types": [{"name": "a", "parents": "b"}], "predicates": []},
            "ontology schema from_dict: type row 0 parents must be an array, got str",
        ),
        (
            {"types": [{"name": "a", "parents": [42]}], "predicates": []},
            "ontology schema from_dict: type row 0 parents need non-blank strings",
        ),
        (
            {"types": [], "predicates": ["x"]},
            "ontology schema from_dict: predicate row 0 must be an object, got str",
        ),
        (
            {"types": [], "predicates": [{"name": "a", "symetric": True}]},
            "ontology schema from_dict: predicate row 0 has unknown keys: 'symetric'",
        ),
        (
            {"types": [], "predicates": [{"name": ""}]},
            "ontology schema from_dict: predicate row 0 needs a non-blank string name",
        ),
        (
            {
                "types": [],
                "predicates": [{"name": "a"}, {"name": "A"}],
            },
            "ontology schema from_dict: duplicate predicate 'a'",
        ),
        (
            {"types": [], "predicates": [{"name": "a", "domain": "x"}]},
            "ontology schema from_dict: predicate row 0 domain must be an array, got str",
        ),
        (
            {"types": [], "predicates": [{"name": "a", "domain": ["  "]}]},
            "ontology schema from_dict: predicate row 0 domain entries need non-blank strings",
        ),
        (
            {"types": [], "predicates": [{"name": "a", "symmetric": "yes"}]},
            "ontology schema from_dict: predicate row 0 symmetric must be a boolean, got str",
        ),
        (
            {"types": [], "predicates": [{"name": "a", "inverse": 42}]},
            "ontology schema from_dict: predicate row 0 inverse must be a string or null",
        ),
        (
            {"types": [], "predicates": [{"name": "a", "inverse": "  "}]},
            "ontology schema from_dict: predicate row 0 inverse needs a non-blank string",
        ),
        # semantic rejections: unknown references, cycles, self-inverse
        (
            {"types": [{"name": "a", "parents": ["ghost"]}], "predicates": []},
            "ontology schema from_dict: type 'a' has unknown parent 'ghost'",
        ),
        (
            {
                "types": [{"name": "a", "parents": ["b"]}, {"name": "b", "parents": ["a"]}],
                "predicates": [],
            },
            "ontology schema from_dict: type 'a' is part of a cycle; refusing",
        ),
        (
            {"types": [], "predicates": [{"name": "a", "domain": ["ghost"]}]},
            "ontology schema from_dict: predicate 'a' references unknown type 'ghost' in domain",
        ),
        (
            {"types": [], "predicates": [{"name": "a", "range": ["ghost"]}]},
            "ontology schema from_dict: predicate 'a' references unknown type 'ghost' in range",
        ),
        (
            {"types": [], "predicates": [{"name": "a", "inverse": "a"}]},
            "ontology schema from_dict: predicate 'a' cannot be its own inverse",
        ),
        (
            {"types": [], "predicates": [{"name": "a", "inverse": "ghost"}]},
            "ontology schema from_dict: predicate 'a' references unknown inverse 'ghost'",
        ),
    ]
    for payload, message in bad_payloads:
        with pytest.raises(OntologyValidationError) as excinfo:
            OntologySchema.from_dict(payload)
        assert str(excinfo.value) == message, payload
        # a failed load left the original schema exactly as it was
        assert schema.to_dict() == before


# --- OntologyLayerAdapter: structural port conformance ------------------------


def test_adapter_satisfies_the_memory_port_protocol_structurally():
    adapter = OntologyLayerAdapter()
    assert isinstance(adapter, MemoryPort)
    assert adapter.name == "ontology"
    assert callable(adapter.read) and callable(adapter.write)
    # each adapter owns a fresh schema; an injected one is used as-is
    assert isinstance(adapter.schema, OntologySchema)
    custom = _rich_schema()
    assert OntologyLayerAdapter(schema=custom).schema is custom
    for bad_name in ("", "   ", None, 42):
        with pytest.raises(ValueError) as excinfo:
            OntologyLayerAdapter(bad_name)
        assert str(excinfo.value) == (
            "ontology layer adapter needs a non-empty string name"
        )


def test_adapter_round_trips_records_in_memory_and_validates_loudly():
    adapter = OntologyLayerAdapter()
    schema = adapter.schema
    schema.register_type("person")
    schema.register_predicate("employs", domain=["person"], range=["person"])
    record = Observation(id="rel-1", title="employs", content="a employs b", source="ontology")
    assert adapter.write([record]) == 1
    assert adapter.read("rel-1") == (record,)
    assert adapter.read("nobody") == ()
    assert adapter.write([]) == 0
    # last write wins per id; the record travels untouched
    replacement = Observation(id="rel-1", title="employs", content="updated", source="ontology")
    assert adapter.write([replacement]) == 1
    assert adapter.read("rel-1") == (replacement,)
    # the snapshot delegates to the schema export
    assert adapter.snapshot() == schema.to_dict()
    # loud refusals, all before any mutation
    with pytest.raises(ValueError) as excinfo:
        adapter.read(42)
    assert str(excinfo.value) == "ontology layer read needs a string key"

    class NoId:
        pass

    with pytest.raises(ValueError) as excinfo:
        adapter.write([NoId()])
    assert str(excinfo.value) == (
        "ontology layer write needs items with a non-empty string id, got None"
    )
    with pytest.raises(ValueError) as excinfo:
        adapter.write([Observation(id="  ", title="t", content="c")])
    assert str(excinfo.value) == (
        "ontology layer write needs items with a non-empty string id, got '  '"
    )
    # the rejected batch stored nothing: the previous record is untouched
    assert adapter.read("rel-1") == (replacement,)
    assert adapter.read("  ") == ()


# --- inertness and the wire-through proof -------------------------------------


def test_importing_the_module_registers_nothing_in_the_default_registry():
    script = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import memory_ontology\n"
        "import memory_stack as m\n"
        "assert m.ADAPTERS == {}, m.ADAPTERS\n"
        "try:\n"
        "    m.resolve_adapter('ontology')\n"
        "except ValueError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('ontology must not resolve before registration')\n"
        "print('ok')\n"
    )
    completed = _run(script)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_explicit_registration_lets_ontology_records_travel_through_the_stack():
    adapter = OntologyLayerAdapter()
    register_adapter("ontology", adapter)
    resolved = resolve_adapter("ontology")
    assert resolved is adapter
    assert resolve_adapter("ONTOLOGY") is adapter
    record = Observation(id="rel-1", title="employs", content="a employs b", source="ontology")
    assert resolved.write([record]) == 1
    assert resolved.read("rel-1") == (record,)
    # MemoryStack composes LAYER_ORDER names only (pinned in test_memory_layers),
    # so the ontology layer travels through the registry and the port protocol,
    # never through stack composition.
    with pytest.raises(ValueError, match=r"ontology"):
        MemoryStack({"ontology": OntologyLayerAdapter()})