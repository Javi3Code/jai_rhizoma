"""Focused contract tests for the canonical entity identity layer.

Spec: ``odd/tasks/identity-ontology.md`` T2 (S2).

Rules pinned here, through the public interface only:

* ``canonical_key`` applies the exact documented rule (NFKC normalization,
  ``str.casefold``, whitespace trim and internal-whitespace collapse), is
  idempotent and deterministic across runs, and refuses blank/non-str input
  loudly with the exact messages;
* the pure normalization behind ``canonical_key`` is memoized in a bounded
  LRU cache (``CANONICAL_KEY_CACHE_SIZE``): a repeated surface form
  normalizes exactly once, error inputs keep raising the exact messages and
  are never cached as values (an unhashable input still raises the loud
  ``ValueError``, never the cache machinery's ``TypeError``), and past the
  bound the least-recently-used entry is evicted and re-normalized;
* ``EntityIdentity`` is a frozen value: canonical key normalized, aliases
  canonicalized, sorted, deduplicated and never holding the canonical itself;
* ``IdentityRegistry`` resolves any surface form to its canonical key (or
  ``None`` -- the documented not-found result -- when unknown), refuses
  silently-rebinding alias/canonical bindings with ``IdentityConflictError``
  before touching anything, folds a loser into a winner deterministically
  through ``merge`` (unknown targets loud), and rejects bad input loudly;
* ``IdentityLayerAdapter`` satisfies ``MemoryPort`` structurally (no import
  of ``memory_stack`` needed), is in-memory only (no file, no env var, no
  network), and importing the module registers nothing: the default
  ``memory_stack`` registry stays empty;
* explicit registration through ``memory_stack.register_adapter`` lets
  identity records travel as ``Observation`` records through the layer stack;
* ``canonicalize_key`` resolves a registered surface form to its registered
  canonical key through ``IdentityRegistry.resolve``, passes an unknown
  surface form through canonicalized (never registered, never refused), and
  refuses blank/non-str input with ``canonical_key``'s exact messages;
* ``canonicalize_relation_record`` returns a new record with canonical
  entity keys for the relation-record shape ``RelationalMemoryAdapter``
  writes (an ``id`` of ``subject|predicate|object``), leaving the input
  record untouched, copying every non-entity field, passing the predicate
  verbatim, rejecting malformed ids and blank entity keys loudly, and
  recording no resolution provenance on the record;
* ``IdentityLayerAdapter`` canonicalizes relation records on ``write`` only
  when a registry is injected explicitly: with no injected registry it stores
  whatever it gets (the unchanged contract), relation-shaped records are
  stored under their canonical ids, every other record travels by its exact
  id, and a rejected canonicalization stores nothing and mutates no registry
  state;
* ``IdentityGraphPort`` (feature ``odd/tasks/identity-graph-port.md`` T1, S2)
  is the opt-in structural decorator at the graph boundary: query inputs
  (``neighbours`` node, ``traverse`` start) canonicalize through the registry
  with ``canonical_key``'s exact loud refusals, returned edge endpoints and
  reached node ids canonicalize the same way, unknown surface forms are
  normalized and never registered, non-string ids pass through unchanged,
  edge ``kind``/``weight`` travel exactly in new objects, the wrapped port
  and the registry are never mutated (no write verb is ever called), the
  decorator satisfies ``GraphPort`` structurally, and importing the module
  stays inert in both registries.
"""

import os
import subprocess
import sys
import unicodedata
from dataclasses import FrozenInstanceError

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.memory.memory_stack as memory_stack  # noqa: E402
from memory_stack import (  # noqa: E402
    MemoryPort,
    MemoryStack,
    Observation,
    register_adapter,
    resolve_adapter,
)

import rhizoma.memory.memory_identity as memory_identity  # noqa: E402
from memory_identity import (  # noqa: E402
    EntityIdentity,
    IdentityConflictError,
    IdentityGraphPort,
    IdentityLayerAdapter,
    IdentityRegistry,
    canonical_key,
    canonicalize_key,
    canonicalize_relation_record,
)

# Test-only import: the production module never imports graph_ports at
# runtime; the tests may, to pin structural GraphPort conformance and the
# protocol's own edge shape and defaults.
from graph_ports import (  # noqa: E402
    DEFAULT_MIN_WEIGHT as GRAPH_DEFAULT_MIN_WEIGHT,
    GraphEdge,
    GraphPort,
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


# --- canonical_key ----------------------------------------------------------


def test_canonical_key_applies_the_documented_normalization_rule():
    # trimming + casefold
    assert canonical_key("  Alice Smith  ") == "alice smith"
    # NFKC: ligature, fullwidth forms, roman numeral
    assert canonical_key("ﬁle") == "file"
    assert canonical_key("ＡＢＣ") == "abc"
    assert canonical_key("Ⅻ") == "xii"
    # casefold: ß folds to ss, so both spellings share one key
    assert canonical_key("ß") == "ss"
    assert canonical_key("SS") == "ss"
    assert canonical_key("ß") == canonical_key("SS")
    # accents fold with casefold
    assert canonical_key("ÉCOLE Polytechnique") == "école polytechnique"
    # whitespace: tabs/newlines collapse, NBSP becomes a plain space (NFKC),
    # and internal runs collapse to a single separator
    assert canonical_key("a\tb\n\nc") == "a b c"
    assert canonical_key("A\u00a0B") == "a b"
    assert canonical_key("  a   b \t c  ") == "a b c"
    # separators inside a token survive: the rule collapses whitespace only
    assert canonical_key("alice-smith") == "alice-smith"
    assert canonical_key("alice_smith") == "alice_smith"


def test_canonical_key_is_idempotent():
    samples = [
        "  Alice Smith  ",
        "ÉCOLE Polytechnique",
        "ﬁle",
        "ß",
        "ＡＢＣ",
        "Ⅻ",
        "a\tb\n\nc",
        "A\u00a0B",
        "alice-smith",
    ]
    for sample in samples:
        once = canonical_key(sample)
        assert canonical_key(once) == once, sample
        assert canonical_key(canonical_key(once)) == once, sample
    # a canonical key is already canonical
    assert canonical_key("alice smith") == "alice smith"


def test_canonical_key_is_deterministic_across_runs():
    script = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import memory_identity\n"
        "print(memory_identity.canonical_key('  ÉCOLE  ﬁleß '))\n"
    )
    first = _run(script)
    second = _run(script)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout
    assert first.stdout.strip() == "école filess"


def test_canonical_key_rejects_blank_and_non_string_input_loudly():
    for blank in ("", "   ", "\t\n "):
        with pytest.raises(ValueError) as excinfo:
            canonical_key(blank)
        assert str(excinfo.value) == "canonical_key needs a non-blank string"
    for value, type_name in ((None, "NoneType"), (42, "int"), (b"x", "bytes"), (["a"], "list")):
        with pytest.raises(ValueError) as excinfo:
            canonical_key(value)
        assert str(excinfo.value) == f"canonical_key needs a string, got {type_name}"


# --- canonical_key: the bounded memoization of the pure rule (efficiency-pass E2, S2) ---


class CountingUnicodedata:
    """Stand-in for ``unicodedata`` that counts every ``normalize`` call.

    Swapped into ``memory_identity.unicodedata`` via monkeypatch (restored
    afterwards): the real normalize still runs, so results stay exact while
    the test observes how often the pure normalization actually executes.
    """

    def __init__(self):
        self.calls = []

    def normalize(self, form, text):
        self.calls.append((form, text))
        return unicodedata.normalize(form, text)


def test_canonical_key_memoizes_repeated_normalization(monkeypatch):
    # Probes unique to this test, so the cache is cold for them regardless
    # of what earlier tests in this process normalized.
    counter = CountingUnicodedata()
    monkeypatch.setattr(memory_identity, "unicodedata", counter)
    probe = "  e2 memo probe \u00c9COLE  "
    first = canonical_key(probe)
    assert first == "e2 memo probe \u00e9cole"
    assert len(counter.calls) == 1  # normalized exactly once ...
    second = canonical_key(probe)
    assert second == first
    assert len(counter.calls) == 1  # ... and the repeat is a cache hit
    # a different surface form normalizes exactly once in turn
    other = canonical_key("e2 memo probe other")
    assert other == "e2 memo probe other"
    assert len(counter.calls) == 2
    assert canonical_key("e2 memo probe other") == other
    assert len(counter.calls) == 2  # still a hit, never a second normalization


def test_canonical_key_error_inputs_raise_exact_messages_and_are_not_cached(monkeypatch):
    counter = CountingUnicodedata()
    monkeypatch.setattr(memory_identity, "unicodedata", counter)
    # blank input: the exact message on every call, never cached as a value
    for _ in range(2):
        with pytest.raises(ValueError) as excinfo:
            canonical_key("   ")
        assert str(excinfo.value) == "canonical_key needs a non-blank string"
    # non-str input: the exact message -- and validation must run BEFORE any
    # cache lookup, so an unhashable input still raises the loud ValueError,
    # never the cache machinery's TypeError
    for value, type_name in (
        (None, "NoneType"),
        (42, "int"),
        (b"x", "bytes"),
        (["a", "b"], "list"),
    ):
        with pytest.raises(ValueError) as excinfo:
            canonical_key(value)
        assert str(excinfo.value) == f"canonical_key needs a string, got {type_name}"
    # the error calls poisoned nothing: a fresh valid input normalizes exactly
    # once, and its repeat is still a cache hit
    valid = "e2 error probe valid"
    assert canonical_key(valid) == "e2 error probe valid"
    assert counter.calls.count(("NFKC", valid)) == 1
    assert canonical_key(valid) == "e2 error probe valid"
    assert counter.calls.count(("NFKC", valid)) == 1


def test_canonical_key_cache_is_bounded_with_lru_eviction(monkeypatch):
    # The bound is a documented module constant; the cache is an LRU
    # (functools.lru_cache): past the bound the least-recently-used entry is
    # evicted and re-normalized on its next call, so memory stays bounded and
    # determinism is unaffected (the rule is a pure function of its input).
    bound = memory_identity.CANONICAL_KEY_CACHE_SIZE
    assert isinstance(bound, int) and bound > 0
    counter = CountingUnicodedata()
    monkeypatch.setattr(memory_identity, "unicodedata", counter)
    sentinel = "e2 lru sentinel"
    assert canonical_key(sentinel) == "e2 lru sentinel"
    # Fill the cache past the bound with distinct inputs: the sentinel is then
    # the least-recently-used entry touched, so it is evicted for sure.
    for i in range(bound):
        canonical_key(f"e2 lru fill {i}")
    calls_after_fill = len(counter.calls)
    # The sentinel was evicted: its next call re-normalizes (a miss).
    assert canonical_key(sentinel) == "e2 lru sentinel"
    assert len(counter.calls) == calls_after_fill + 1
    # A recently-seen input is still a hit: no new normalization.
    calls_before = len(counter.calls)
    assert canonical_key(f"e2 lru fill {bound - 1}") == f"e2 lru fill {bound - 1}"
    assert len(counter.calls) == calls_before


# --- EntityIdentity ---------------------------------------------------------


def test_entity_identity_is_a_frozen_normalized_value():
    identity = EntityIdentity("  Alice Smith ")
    assert identity.canonical == "alice smith"
    assert identity.aliases == ()
    identity = EntityIdentity("bob", ["Zeta", "alpha", "ALPHA", "bob", " bob "])
    # aliases canonicalized, sorted, deduplicated, canonical never an alias
    assert identity.canonical == "bob"
    assert identity.aliases == ("alpha", "zeta")
    with pytest.raises(FrozenInstanceError):
        identity.canonical = "x"
    with pytest.raises(FrozenInstanceError):
        identity.aliases = ()


def test_entity_identity_rejects_blank_and_non_string_aliases():
    with pytest.raises(ValueError) as excinfo:
        EntityIdentity("bob", ["  "])
    assert str(excinfo.value) == "canonical_key needs a non-blank string"
    with pytest.raises(ValueError) as excinfo:
        EntityIdentity("bob", [42])
    assert str(excinfo.value) == "EntityIdentity aliases need strings, got int"
    with pytest.raises(ValueError) as excinfo:
        EntityIdentity(42)
    assert str(excinfo.value) == "canonical_key needs a string, got int"
    with pytest.raises(ValueError) as excinfo:
        EntityIdentity("  ")
    assert str(excinfo.value) == "canonical_key needs a non-blank string"


# --- IdentityRegistry: register and resolve --------------------------------


def test_register_binds_canonical_and_aliases_and_resolve_finds_them():
    registry = IdentityRegistry()
    identity = registry.register("  Alice Smith ", ["ALI", "alice-smith", "ALI"])
    assert identity == EntityIdentity("alice smith", ("ali", "alice-smith"))
    assert registry.canonicals == ("alice smith",)
    assert registry.resolve("Alice Smith") == "alice smith"
    assert registry.resolve("  ALI  ") == "alice smith"
    assert registry.resolve("alice-smith") == "alice smith"
    assert registry.aliases_of("alice smith") == ("ali", "alice-smith")
    assert registry.aliases_of("ALICE SMITH") == ("ali", "alice-smith")


def test_register_is_additive_for_an_existing_canonical():
    registry = IdentityRegistry()
    registry.register("alice", ["a"])
    identity = registry.register("ALICE", ["b", "A"])
    assert identity == EntityIdentity("alice", ("a", "b"))
    assert registry.resolve("b") == "alice"
    assert registry.resolve("a") == "alice"
    assert registry.canonicals == ("alice",)
    assert registry.aliases_of("alice") == ("a", "b")


def test_register_refuses_an_alias_bound_to_another_canonical_and_touches_nothing():
    registry = IdentityRegistry()
    registry.register("alice", ["ali"])
    before = (registry.resolve("ali"), registry.canonicals, registry.aliases_of("alice"))
    with pytest.raises(IdentityConflictError) as excinfo:
        registry.register("bob", ["ali"])
    assert str(excinfo.value) == (
        "identity registry: alias 'ali' is bound to canonical 'alice'; "
        "refusing to rebind it to 'bob'"
    )
    assert (registry.resolve("ali"), registry.canonicals, registry.aliases_of("alice")) == before
    assert registry.resolve("bob") is None


def test_register_refuses_rebinding_a_canonical_and_touches_nothing():
    # promoting an alias to a canonical would rebind it
    registry = IdentityRegistry()
    registry.register("alice", ["bob"])
    with pytest.raises(IdentityConflictError) as excinfo:
        registry.register("bob")
    assert str(excinfo.value) == (
        "identity registry: canonical 'bob' is bound as an alias of 'alice'; "
        "refusing to rebind it"
    )
    assert registry.resolve("bob") == "alice"
    assert registry.canonicals == ("alice",)
    # aliasing an existing canonical to another canonical is the same rebind
    registry.register("carol")
    with pytest.raises(IdentityConflictError) as excinfo:
        registry.register("dave", ["carol"])
    assert str(excinfo.value) == (
        "identity registry: alias 'carol' is bound to canonical 'carol'; "
        "refusing to rebind it to 'dave'"
    )
    assert registry.resolve("carol") == "carol"
    assert registry.canonicals == ("alice", "carol")
    assert registry.resolve("dave") is None


def test_register_rejects_bad_input_and_touches_nothing():
    registry = IdentityRegistry()
    with pytest.raises(ValueError) as excinfo:
        registry.register("  ")
    assert str(excinfo.value) == "canonical_key needs a non-blank string"
    with pytest.raises(ValueError) as excinfo:
        registry.register(None)
    assert str(excinfo.value) == "canonical_key needs a string, got NoneType"
    with pytest.raises(ValueError) as excinfo:
        registry.register("alice", "abc")
    assert str(excinfo.value) == (
        "identity registry register: aliases must be an iterable of strings, "
        "not a single string 'abc'"
    )
    with pytest.raises(ValueError) as excinfo:
        registry.register("alice", 42)
    assert str(excinfo.value) == (
        "identity registry register: aliases must be an iterable of strings"
    )
    with pytest.raises(ValueError) as excinfo:
        registry.register("alice", ["  "])
    assert str(excinfo.value) == "canonical_key needs a non-blank string"
    with pytest.raises(ValueError) as excinfo:
        registry.register("alice", [None])
    assert str(excinfo.value) == (
        "identity registry register: aliases need strings, got NoneType"
    )
    assert registry.canonicals == ()
    assert registry.resolve("alice") is None


def test_resolve_returns_none_for_unknown_names_and_rejects_blank_input():
    registry = IdentityRegistry()
    registry.register("alice", ["ali"])
    assert registry.resolve("nobody") is None
    assert registry.resolve("ALIASES") is None
    # blank input is a loud ValueError, never a silent None
    with pytest.raises(ValueError) as excinfo:
        registry.resolve("   ")
    assert str(excinfo.value) == "canonical_key needs a non-blank string"
    with pytest.raises(ValueError) as excinfo:
        registry.resolve(None)
    assert str(excinfo.value) == "canonical_key needs a string, got NoneType"


def test_aliases_of_returns_sorted_aliases_and_rejects_unknown_canonicals():
    registry = IdentityRegistry()
    registry.register("alice", ["zeta", "alpha"])
    registry.register("bob")
    assert registry.aliases_of("bob") == ()
    assert registry.aliases_of("ALICE") == ("alpha", "zeta")
    with pytest.raises(ValueError) as excinfo:
        registry.aliases_of("nobody")
    assert str(excinfo.value) == "identity registry aliases_of: unknown canonical 'nobody'"
    with pytest.raises(ValueError) as excinfo:
        registry.aliases_of("  ")
    assert str(excinfo.value) == "canonical_key needs a non-blank string"


# --- IdentityRegistry: merge ------------------------------------------------


def test_merge_folds_the_loser_into_the_winner_deterministically():
    registry = IdentityRegistry()
    registry.register("alpha", ["a1"])
    registry.register("beta", ["b1", "b2"])
    merged = registry.merge("  ALPHA ", "BETA")
    assert merged == EntityIdentity("alpha", ("a1", "b1", "b2", "beta"))
    assert registry.canonicals == ("alpha",)
    # later resolution: every loser surface form now resolves to the winner
    assert registry.resolve("beta") == "alpha"
    assert registry.resolve("b1") == "alpha"
    assert registry.resolve("B2") == "alpha"
    assert registry.aliases_of("alpha") == ("a1", "b1", "b2", "beta")
    with pytest.raises(ValueError) as excinfo:
        registry.aliases_of("beta")
    assert str(excinfo.value) == "identity registry aliases_of: unknown canonical 'beta'"
    # the folded canonical cannot re-enter as a canonical: loud, never silent
    with pytest.raises(IdentityConflictError) as excinfo:
        registry.register("beta")
    assert str(excinfo.value) == (
        "identity registry: canonical 'beta' is bound as an alias of 'alpha'; "
        "refusing to rebind it"
    )
    # merge(winner, winner) is a documented no-op
    assert registry.merge("alpha", "alpha") == EntityIdentity("alpha", ("a1", "b1", "b2", "beta"))
    assert registry.canonicals == ("alpha",)
    # determinism: the same scenario on a second registry yields the same identity
    twin = IdentityRegistry()
    twin.register("alpha", ["a1"])
    twin.register("beta", ["b1", "b2"])
    assert twin.merge("alpha", "beta") == merged


def test_merge_rejects_unknown_targets_and_touches_nothing():
    registry = IdentityRegistry()
    registry.register("alpha")
    before = (registry.canonicals, registry.aliases_of("alpha"))
    with pytest.raises(ValueError) as excinfo:
        registry.merge("alpha", "ghost")
    assert str(excinfo.value) == "identity registry merge: unknown canonical 'ghost'"
    with pytest.raises(ValueError) as excinfo:
        registry.merge("ghost", "alpha")
    assert str(excinfo.value) == "identity registry merge: unknown canonical 'ghost'"
    with pytest.raises(ValueError) as excinfo:
        registry.merge("  ", "alpha")
    assert str(excinfo.value) == "canonical_key needs a non-blank string"
    assert (registry.canonicals, registry.aliases_of("alpha")) == before


# --- IdentityLayerAdapter: structural port conformance ----------------------


def test_adapter_satisfies_the_memory_port_protocol_structurally():
    adapter = IdentityLayerAdapter()
    assert isinstance(adapter, MemoryPort)
    assert adapter.name == "identity"
    assert callable(adapter.read) and callable(adapter.write)
    # each adapter owns a fresh registry; an injected one is used as-is
    assert isinstance(adapter.registry, IdentityRegistry)
    custom = IdentityRegistry()
    assert IdentityLayerAdapter(registry=custom).registry is custom
    for bad_name in ("", "   ", None, 42):
        with pytest.raises(ValueError) as excinfo:
            IdentityLayerAdapter(bad_name)
        assert str(excinfo.value) == "identity layer adapter needs a non-empty string name"


def test_adapter_round_trips_records_in_memory_and_validates_loudly():
    adapter = IdentityLayerAdapter()
    record = Observation(id="alice", title="Alice", content="entity record", source="identity")
    assert adapter.write([record]) == 1
    assert adapter.read("alice") == (record,)
    assert adapter.read("nobody") == ()
    assert adapter.write([]) == 0
    # last write wins per id; the record travels untouched
    replacement = Observation(id="alice", title="Alice", content="updated", source="identity")
    assert adapter.write([replacement]) == 1
    assert adapter.read("alice") == (replacement,)
    # loud refusals, all before any mutation
    with pytest.raises(ValueError) as excinfo:
        adapter.read(42)
    assert str(excinfo.value) == "identity layer read needs a string key"

    class NoId:
        pass

    with pytest.raises(ValueError) as excinfo:
        adapter.write([NoId()])
    assert str(excinfo.value) == (
        "identity layer write needs items with a non-empty string id, got None"
    )
    with pytest.raises(ValueError) as excinfo:
        adapter.write([Observation(id="  ", title="t", content="c")])
    assert str(excinfo.value) == (
        "identity layer write needs items with a non-empty string id, got '  '"
    )
    # the rejected batch stored nothing: the previous record is untouched
    assert adapter.read("alice") == (replacement,)
    assert adapter.read("  ") == ()


# --- inertness and the wire-through proof -----------------------------------


def test_importing_the_module_registers_nothing_in_the_default_registry():
    script = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import memory_identity\n"
        "import memory_stack as m\n"
        "assert m.ADAPTERS == {}, m.ADAPTERS\n"
        "try:\n"
        "    m.resolve_adapter('identity')\n"
        "except ValueError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('identity must not resolve before registration')\n"
        "print('ok')\n"
    )
    completed = _run(script)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_explicit_registration_lets_identity_records_travel_through_the_stack():
    adapter = IdentityLayerAdapter()
    register_adapter("identity", adapter)
    resolved = resolve_adapter("identity")
    assert resolved is adapter
    assert resolve_adapter("IDENTITY") is adapter
    record = Observation(id="alice", title="Alice", content="entity", source="identity")
    assert resolved.write([record]) == 1
    assert resolved.read("alice") == (record,)
    # MemoryStack composes LAYER_ORDER names only (pinned in test_memory_layers),
    # so the identity layer travels through the registry and the port protocol,
    # never through stack composition.
    with pytest.raises(ValueError, match=r"identity"):
        MemoryStack({"identity": IdentityLayerAdapter()})


# --- canonicalize_key: registry-aware entity-key canonicalization -----------


def test_canonicalize_key_resolves_registered_surface_forms_to_their_canonical():
    registry = IdentityRegistry()
    registry.register("  Alice Smith ", ["ALI", "alice-smith"])
    before = (registry.canonicals, registry.aliases_of("alice smith"))
    # a registered alias resolves to the registered canonical
    assert canonicalize_key("  ALI ", registry) == "alice smith"
    assert canonicalize_key("alice-smith", registry) == "alice smith"
    # a registered canonical resolves to itself
    assert canonicalize_key("ALICE SMITH", registry) == "alice smith"
    # canonicalization never mutates the registry: it only resolves
    assert (registry.canonicals, registry.aliases_of("alice smith")) == before


def test_canonicalize_key_passes_unknown_keys_through_canonicalized_and_never_registers():
    registry = IdentityRegistry()
    # an unknown surface form is normalized by the canonical_key rule and
    # returned: not refused, not bound, not registered
    assert canonicalize_key("  BOB ", registry) == "bob"
    assert registry.canonicals == ()
    assert registry.resolve("bob") is None
    # the same holds next to existing bindings: nothing is invented
    registry.register("alice", ["ali"])
    assert canonicalize_key("zed", registry) == "zed"
    assert canonicalize_key("  ZED ", registry) == "zed"
    assert registry.canonicals == ("alice",)
    assert registry.resolve("zed") is None
    assert registry.resolve("  ZED ") is None


def test_canonicalize_key_rejects_blank_and_non_string_input_exactly_like_canonical_key():
    registry = IdentityRegistry()
    registry.register("alice", ["ali"])
    for blank in ("", "   ", "\t\n "):
        with pytest.raises(ValueError) as excinfo:
            canonicalize_key(blank, registry)
        assert str(excinfo.value) == "canonical_key needs a non-blank string"
    for value, type_name in ((None, "NoneType"), (42, "int"), (b"x", "bytes")):
        with pytest.raises(ValueError) as excinfo:
            canonicalize_key(value, registry)
        assert str(excinfo.value) == f"canonical_key needs a string, got {type_name}"
    # a rejected call leaves the registry exactly as it was
    assert registry.canonicals == ("alice",)
    assert registry.resolve("alice") == "alice"


def test_canonicalize_key_is_idempotent_and_deterministic():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali"])
    once = canonicalize_key("  ALI ", registry)
    assert once == "alice smith"
    assert canonicalize_key(once, registry) == once
    assert canonicalize_key("  ALI ", registry) == once
    # an unknown key: the canonical form is stable and repeatable
    unknown = canonicalize_key("  Nobody  ", registry)
    assert unknown == "nobody"
    assert canonicalize_key(unknown, registry) == unknown


# --- canonicalize_relation_record --------------------------------------------


def _relation_record(source="ali", relation="knows", target="bob", **extra):
    """A record in the exact shape ``RelationalMemoryAdapter`` writes."""
    return Observation(
        id=f"{source}|{relation}|{target}",
        title=relation,
        content=f"{source} {relation} {target}",
        source=source,
        **extra,
    )


def test_canonicalize_relation_record_returns_a_new_record_with_canonical_entity_keys():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali"])
    registry.register("bob")
    record = _relation_record(
        tags=("x", "y"), valid_from="2026-01-01T00:00:00+00:00", salience=0.5, valence=-0.5
    )
    result = canonicalize_relation_record(record, registry)
    # a new record, never the input object
    assert result is not record
    # the entity keys are canonicalized through the registry
    assert result.id == "alice smith|knows|bob"
    assert result.source == "alice smith"
    assert result.content == "alice smith knows bob"
    # the predicate travels verbatim (never canonicalized), whatever its spelling
    odd = _relation_record(relation="KNOWS  IT")
    odd_result = canonicalize_relation_record(odd, registry)
    assert odd_result.title == "KNOWS  IT"
    assert odd_result.id == "alice smith|KNOWS  IT|bob"
    # every non-entity field is copied verbatim
    assert result.title == "knows"
    assert result.tags == ("x", "y")
    assert result.valid_from == "2026-01-01T00:00:00+00:00"
    assert result.salience == 0.5
    assert result.valence == -0.5
    # the input record is untouched: canonicalization never mutates it
    assert record.id == "ali|knows|bob"
    assert record.source == "ali"
    assert record.content == "ali knows bob"
    # the registry is untouched: canonicalization only resolves
    assert registry.canonicals == ("alice smith", "bob")
    assert registry.aliases_of("alice smith") == ("ali",)


def test_canonicalize_relation_record_passes_unknown_entity_keys_through_canonicalized():
    registry = IdentityRegistry()
    record = _relation_record(source="  ALI  ", target="BOB")
    result = canonicalize_relation_record(record, registry)
    # unknown keys are normalized by the canonical_key rule, never bound
    assert result.id == "ali|knows|bob"
    assert result.source == "ali"
    assert result.content == "ali knows bob"
    assert registry.canonicals == ()
    assert registry.resolve("ali") is None
    # the input is untouched
    assert record.id == "  ALI  |knows|BOB"


def test_canonicalize_relation_record_is_idempotent_and_deterministic():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali"])
    record = _relation_record()
    once = canonicalize_relation_record(record, registry)
    twice = canonicalize_relation_record(once, registry)
    assert twice == once
    assert twice.id == once.id == "alice smith|knows|bob"
    # repeatable: the same input always yields the same record
    assert canonicalize_relation_record(record, registry) == once
    # idempotent even on an already-canonical record with unknown keys
    plain = canonicalize_relation_record(_relation_record(source="zed"), IdentityRegistry())
    assert plain.id == "zed|knows|bob"
    assert canonicalize_relation_record(plain, IdentityRegistry()) == plain


def test_canonicalize_relation_record_rejects_malformed_ids_loudly():
    registry = IdentityRegistry()
    registry.register("alice", ["ali"])
    # the supported shape is exactly "subject|predicate|object": one, two or
    # four-plus segments are not a relation record in the shipped shape
    for bad_id in ("alice", "a|knows", "a|knows|bob|extra"):
        record = Observation(id=bad_id, title="knows", content="x", source="a")
        with pytest.raises(ValueError) as excinfo:
            canonicalize_relation_record(record, registry)
        assert str(excinfo.value) == (
            "identity relation canonicalization: record id must have the shape "
            f"'subject|predicate|object', got {bad_id!r}"
        )
    # a refused record leaves the registry untouched
    assert registry.canonicals == ("alice",)


def test_canonicalize_relation_record_rejects_a_non_string_id_loudly():
    record = Observation(id=42, title="knows", content="x", source="a")
    with pytest.raises(ValueError) as excinfo:
        canonicalize_relation_record(record, IdentityRegistry())
    assert str(excinfo.value) == (
        "identity relation canonicalization: record id must be a string, got int"
    )


def test_canonicalize_relation_record_rejects_blank_entity_keys_with_canonical_key_messages():
    registry = IdentityRegistry()
    registry.register("alice", ["ali"])
    # a blank subject or object is a blank entity key: canonical_key's exact message
    for blank_id in ("|knows|bob", "ali|knows|", "  |knows|bob"):
        record = Observation(id=blank_id, title="knows", content="x", source="ali")
        with pytest.raises(ValueError) as excinfo:
            canonicalize_relation_record(record, registry)
        assert str(excinfo.value) == "canonical_key needs a non-blank string"
    # the refusal happens before any mutation, registry included
    assert registry.canonicals == ("alice",)
    assert registry.resolve("ali") == "alice"


# --- IdentityLayerAdapter: opt-in canonicalization on write ------------------


def test_adapter_without_an_explicit_registry_stores_relation_records_unchanged():
    adapter = IdentityLayerAdapter()
    record = _relation_record()
    assert adapter.write([record]) == 1
    # stored addressed by the exact id, untouched: no registry was injected
    assert adapter.read("ali|knows|bob") == (record,)
    assert adapter.read("alice|knows|bob") == ()
    assert adapter.registry.canonicals == ()
    # the input record is untouched
    assert record.id == "ali|knows|bob"


def test_adapter_with_an_explicit_registry_canonicalizes_relation_records_on_write():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali"])
    adapter = IdentityLayerAdapter(registry=registry)
    record = _relation_record()
    assert adapter.write([record]) == 1
    # the stored record carries canonical entity keys and is addressed by them
    stored = adapter.read("alice smith|knows|bob")
    assert len(stored) == 1
    canonical = stored[0]
    assert canonical.id == "alice smith|knows|bob"
    assert canonical.source == "alice smith"
    assert canonical.content == "alice smith knows bob"
    assert canonical.title == "knows"
    # the raw surface form no longer addresses the record
    assert adapter.read("ali|knows|bob") == ()
    # the input record is untouched, and canonicalization never mutates the registry
    assert record.id == "ali|knows|bob"
    assert record.source == "ali"
    assert registry.canonicals == ("alice smith",)
    assert registry.aliases_of("alice smith") == ("ali",)
    # idempotent through the port: writing the canonical record again stores it as-is
    assert adapter.write([canonical]) == 1
    assert adapter.read("alice smith|knows|bob") == (canonical,)


def test_adapter_with_an_explicit_registry_stores_non_relation_records_unchanged():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali"])
    adapter = IdentityLayerAdapter(registry=registry)
    # an identity record (not relation-shaped) travels by its exact id
    record = Observation(id="  ALI ", title="Alice", content="entity record", source="identity")
    assert adapter.write([record]) == 1
    assert adapter.read("  ALI ") == (record,)
    assert adapter.read("alice smith") == ()
    # and a two-segment id is not canonicalized either: the supported shape is
    # exactly "subject|predicate|object"
    pair = Observation(id="ali|knows", title="knows", content="ali knows", source="ali")
    assert adapter.write([pair]) == 1
    assert adapter.read("ali|knows") == (pair,)


def test_adapter_canonicalization_rejects_a_bad_batch_loudly_and_stores_nothing():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali"])
    adapter = IdentityLayerAdapter(registry=registry)
    keeper = Observation(id="keep", title="t", content="c", source="identity")
    assert adapter.write([keeper]) == 1
    good = _relation_record()
    blank_subject = Observation(id="|knows|bob", title="knows", content="x", source="")
    with pytest.raises(ValueError) as excinfo:
        adapter.write([good, blank_subject])
    assert str(excinfo.value) == "canonical_key needs a non-blank string"
    # the rejected batch stored nothing and canonicalized nothing
    assert adapter.read("keep") == (keeper,)
    assert adapter.read("alice smith|knows|bob") == ()
    assert adapter.read("ali|knows|bob") == ()
    assert registry.canonicals == ("alice smith",)


def test_adapter_canonicalization_collision_is_last_write_wins():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali"])
    adapter = IdentityLayerAdapter(registry=registry)
    first = _relation_record(source="ali", target="bob")
    second = _relation_record(source="ALI", target="bob")  # canonicalizes to the same id
    assert adapter.write([first]) == 1
    assert adapter.write([second]) == 1
    # both canonicalize to "alice smith|knows|bob": the documented
    # last-write-wins rule applies to canonical ids too
    stored = adapter.read("alice smith|knows|bob")
    assert len(stored) == 1
    assert stored[0].content == "alice smith knows bob"


# --- IdentityGraphPort: the opt-in graph-boundary decorator ------------------


class RecordingGraphPort:
    """A structural ``GraphPort`` fake that records every call it receives.

    It also carries write verbs (``add``/``write``) that record and then fail
    loudly, so a test can pin that the decorator never calls them.
    """

    def __init__(self, *, name="fake", edges=(), reached=()):
        self._name = name
        self._edges = tuple(edges)
        self._reached = tuple(reached)
        self.calls = []

    @property
    def name(self):
        return self._name

    def neighbours(self, node, *, min_weight=GRAPH_DEFAULT_MIN_WEIGHT):
        self.calls.append(("neighbours", node, min_weight))
        return self._edges

    def traverse(self, start, *, depth, budget, min_weight=GRAPH_DEFAULT_MIN_WEIGHT):
        self.calls.append(("traverse", start, depth, budget, min_weight))
        return self._reached

    def add(self, *args, **kwargs):
        self.calls.append(("add", args, kwargs))
        raise AssertionError("the decorator must never call add")

    def write(self, *args, **kwargs):
        self.calls.append(("write", args, kwargs))
        raise AssertionError("the decorator must never call write")


def test_identity_graph_port_delegates_name_and_forwards_canonical_query_args():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali", "ALICE"])
    port = RecordingGraphPort(name="memory")
    decorator = IdentityGraphPort(port, registry)
    # the name delegates to the wrapped port
    assert decorator.name == "memory"
    # the query canonicalizes before the wrapped port sees it
    decorator.neighbours("  ALI ", min_weight=0.7)
    assert port.calls == [("neighbours", "alice smith", 0.7)]
    decorator.traverse("ALI", depth=2, budget=5, min_weight=0.3)
    assert port.calls[-1] == ("traverse", "alice smith", 2, 5, 0.3)
    # the default min_weight matches the protocol's own default
    decorator.neighbours("ali")
    assert port.calls[-1] == ("neighbours", "alice smith", GRAPH_DEFAULT_MIN_WEIGHT)


def test_identity_graph_port_canonicalizes_edge_endpoints_preserving_kind_and_weight():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali"])
    registry.register("bob")
    original = GraphEdge(src_id="ali", dst_id="BOB", kind="mentions", weight=0.9)
    port = RecordingGraphPort(edges=(original,))
    decorator = IdentityGraphPort(port, registry)
    result = decorator.neighbours("ALI")
    assert len(result) == 1
    edge = result[0]
    # a new object: the wrapped port's edge is never mutated
    assert edge is not original
    # both endpoints canonicalized through the registry
    assert edge.src_id == "alice smith"
    assert edge.dst_id == "bob"
    # kind and weight travel exactly
    assert edge.kind == "mentions"
    assert edge.weight == 0.9
    assert original.src_id == "ali"
    assert original.dst_id == "BOB"
    # the wrapped port received only the canonicalized query
    assert port.calls == [("neighbours", "alice smith", GRAPH_DEFAULT_MIN_WEIGHT)]


def test_identity_graph_port_canonicalizes_traverse_node_ids():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali"])
    port = RecordingGraphPort(reached=("ALI", "bob", "  ZED "))
    decorator = IdentityGraphPort(port, registry)
    reached = decorator.traverse("  ALI ", depth=2, budget=4, min_weight=0.2)
    assert reached == ("alice smith", "bob", "zed")
    assert port.calls == [("traverse", "alice smith", 2, 4, 0.2)]


def test_identity_graph_port_unknown_keys_are_normalized_and_never_registered():
    registry = IdentityRegistry()
    port = RecordingGraphPort(
        edges=(GraphEdge(src_id="  ZED ", dst_id="Nobody", kind="about_person", weight=0.5),),
        reached=("  ZED ",),
    )
    decorator = IdentityGraphPort(port, registry)
    edges = decorator.neighbours("  ZED ")
    assert edges[0].src_id == "zed"
    assert edges[0].dst_id == "nobody"
    assert decorator.traverse("  ZED ", depth=1, budget=3) == ("zed",)
    # the shipped unknown-key rule: normalized, never registered, never refused
    assert registry.canonicals == ()
    assert registry.resolve("zed") is None
    assert registry.resolve("nobody") is None
    assert port.calls[0] == ("neighbours", "zed", GRAPH_DEFAULT_MIN_WEIGHT)


def test_identity_graph_port_rejects_blank_and_non_string_queries_with_canonical_key_messages():
    registry = IdentityRegistry()
    registry.register("alice", ["ali"])
    port = RecordingGraphPort()
    decorator = IdentityGraphPort(port, registry)
    for blank in ("", "   ", "\t\n "):
        with pytest.raises(ValueError) as excinfo:
            decorator.neighbours(blank)
        assert str(excinfo.value) == "canonical_key needs a non-blank string"
        with pytest.raises(ValueError) as excinfo:
            decorator.traverse(blank, depth=1, budget=1)
        assert str(excinfo.value) == "canonical_key needs a non-blank string"
    for value, type_name in ((None, "NoneType"), (42, "int")):
        with pytest.raises(ValueError) as excinfo:
            decorator.neighbours(value)
        assert str(excinfo.value) == f"canonical_key needs a string, got {type_name}"
        with pytest.raises(ValueError) as excinfo:
            decorator.traverse(value, depth=1, budget=1)
        assert str(excinfo.value) == f"canonical_key needs a string, got {type_name}"
    # a refused query calls nothing and mutates nothing
    assert port.calls == []
    assert registry.canonicals == ("alice",)
    assert registry.resolve("alice") == "alice"


def test_identity_graph_port_passes_non_string_ids_through_unchanged():
    registry = IdentityRegistry()
    registry.register("alice", ["ali"])
    int_edge = GraphEdge(src_id=7, dst_id="ALI", kind="mentions", weight=0.6)
    none_edge = GraphEdge(src_id=None, dst_id=3, kind="contradicts", weight=0.4)
    port = RecordingGraphPort(edges=(int_edge, none_edge), reached=(7, "  ALI ", None))
    decorator = IdentityGraphPort(port, registry)
    edges = decorator.neighbours("ali")
    # GraphEdge endpoints are Any: non-str ids pass through, str ids canonicalize
    assert edges[0].src_id == 7
    assert edges[0].dst_id == "alice"
    assert edges[1].src_id is None
    assert edges[1].dst_id == 3
    # kind and weight stay exact on passthrough edges
    assert (edges[0].kind, edges[0].weight) == ("mentions", 0.6)
    assert (edges[1].kind, edges[1].weight) == ("contradicts", 0.4)
    assert decorator.traverse("ali", depth=2, budget=4) == (7, "alice", None)


def test_identity_graph_port_never_mutates_the_registry_or_the_wrapped_port():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali", "alice-smith"])
    registry.register("bob")
    before = (
        registry.canonicals,
        registry.aliases_of("alice smith"),
        registry.resolve("bob"),
    )
    original = GraphEdge(src_id="ali", dst_id="bob", kind="mentions", weight=0.8)
    port = RecordingGraphPort(edges=(original,), reached=("bob",))
    decorator = IdentityGraphPort(port, registry)
    decorator.neighbours("ALI")
    decorator.traverse("alice-smith", depth=3, budget=10, min_weight=0.1)
    # resolve-only: the registry is exactly as it was
    assert (
        registry.canonicals,
        registry.aliases_of("alice smith"),
        registry.resolve("bob"),
    ) == before
    # no write/add verb was ever called on the wrapped port
    assert [call[0] for call in port.calls] == ["neighbours", "traverse"]
    # the edge object the wrapped port returned is untouched
    assert original.src_id == "ali"
    assert original.dst_id == "bob"
    assert original.kind == "mentions"
    assert original.weight == 0.8


def test_identity_graph_port_canonicalization_is_idempotent():
    registry = IdentityRegistry()
    registry.register("alice smith", ["ali"])
    port = RecordingGraphPort(
        edges=(GraphEdge(src_id="alice smith", dst_id="bob", kind="mentions", weight=0.5),),
        reached=("alice smith", "bob"),
    )
    decorator = IdentityGraphPort(port, registry)
    edges = decorator.neighbours("  ALI ")
    # canonicalizing twice equals once: every returned string endpoint is
    # already canonical
    for endpoint in (edges[0].src_id, edges[0].dst_id):
        assert canonicalize_key(endpoint, registry) == endpoint
    reached = decorator.traverse("  ALI ", depth=1, budget=5)
    for node in reached:
        assert canonicalize_key(node, registry) == node
    # querying with a returned canonical id reaches the same canonical query
    decorator.neighbours(edges[0].src_id)
    assert port.calls[-1] == ("neighbours", "alice smith", GRAPH_DEFAULT_MIN_WEIGHT)


def test_identity_graph_port_satisfies_the_graph_port_protocol_structurally():
    registry = IdentityRegistry()
    port = RecordingGraphPort(name="memory")
    decorator = IdentityGraphPort(port, registry)
    # GraphPort is @runtime_checkable: structural conformance by having the
    # members, with no base class and no runtime import of graph_ports
    assert isinstance(decorator, GraphPort)
    assert decorator.name == "memory"
    assert callable(decorator.neighbours)
    assert callable(decorator.traverse)


def test_importing_memory_identity_stays_inert_in_both_registries():
    script = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import graph_ports as g\n"
        "before = set(g.GRAPH_ADAPTERS)\n"
        "import memory_identity\n"
        "import memory_stack as m\n"
        "assert m.ADAPTERS == {}, m.ADAPTERS\n"
        "assert set(g.GRAPH_ADAPTERS) == before\n"
        "registry = memory_identity.IdentityRegistry()\n"
        "port = g.GRAPH_ADAPTERS['memory']\n"
        "decorator = memory_identity.IdentityGraphPort(port, registry)\n"
        "assert isinstance(decorator, g.GraphPort)\n"
        "assert set(g.GRAPH_ADAPTERS) == before\n"
        "assert m.ADAPTERS == {}\n"
        "print('ok')\n"
    )
    completed = _run(script)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"