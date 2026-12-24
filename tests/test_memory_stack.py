"""Focused contract tests for the pluggable layered memory composition.

Spec: ``odd/tasks/graph-mem-wiki-layers.md`` T4 (S4, S6).

Rules pinned here, through the public interface only:

* ``Observation`` is a frozen value object;
* ``LAYER_ORDER``/``LAYERS`` describe the five layers, with ``brain_analogy``
  explicitly labelled a metaphor, never a biological claim;
* ``MemoryPort`` is structural: a plain adapter needs no base class;
* registration refuses duplicate and negative names without changing the
  registry, and resolution refuses unknown names;
* ``configured_adapters`` is injectable, reads only the supplied mapping,
  treats blank/``off``/``-``/whitespace as empty, skips empty segments, dedupes
  preserving first occurrence, and rejects unknown layer names loudly;
* ``stack_from_env`` is inert by default (no adapter touched) and composes
  adapters in the configured order;
* ``promote``/``evict``/``consolidate`` delegate in deterministic order and a
  rejected call leaves every adapter unchanged;
* importing the module pulls in no concrete memory system, no provider and no
  dependency; no API key is needed and no socket is opened.
"""

import dataclasses
import importlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.memory.memory_stack as memory_stack  # noqa: E402
from memory_stack import (  # noqa: E402
    LAYER_ORDER,
    LAYERS,
    MEMORY_LAYERS_ENV,
    MEMORY_LAYERS_LEGACY_ENV,
    LayerSpec,
    LongTermMemoryAdapter,
    MemoryPort,
    MemoryStack,
    MemoryStackError,
    Observation,
    WorkingMemoryAdapter,
    configured_adapters,
    register_adapter,
    resolve_adapter,
    stack_from_env,
)


# --- helpers --------------------------------------------------------------


class SpyPort:
    """A plain structural adapter: no inheritance from the module."""

    def __init__(self, name, data=None):
        self._name = name
        self.data = {key: tuple(items) for key, items in (data or {}).items()}
        self.read_calls = []
        self.write_calls = []
        self.evict_calls = []
        self.written = []

    @property
    def name(self):
        return self._name

    def read(self, key):
        self.read_calls.append(key)
        return tuple(self.data.get(key, ()))

    def write(self, items):
        batch = tuple(items)
        self.write_calls.append(batch)
        self.written.extend(batch)
        return len(batch)

    def evict(self, keys):
        batch = tuple(keys)
        self.evict_calls.append(batch)
        removed = 0
        for key in batch:
            if key in self.data:
                del self.data[key]
                removed += 1
        return removed

    def calls(self):
        return (
            tuple(self.read_calls),
            tuple(self.write_calls),
            tuple(self.evict_calls),
        )


class ReadWriteOnlyPort:
    """A port that satisfies the minimum protocol and has no eviction verb."""

    name = "rw-only"

    def __init__(self):
        self.read_calls = []
        self.write_calls = []

    def read(self, key):
        self.read_calls.append(key)
        return ()

    def write(self, items):
        batch = tuple(items)
        self.write_calls.append(batch)
        return len(batch)


class RecordingMapping(Mapping):
    """A non-dict mapping so the injectable-env contract is observable."""

    def __init__(self, data):
        self._data = dict(data)
        self.keys_requested = []

    def __getitem__(self, key):
        self.keys_requested.append(key)
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def get(self, key, default=None):
        self.keys_requested.append(key)
        return self._data.get(key, default)


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    """Every test starts from an empty adapter registry."""
    monkeypatch.setattr(memory_stack, "ADAPTERS", {})


OBS_A = Observation(id="a", title="Alpha", content="first", source="test", tags=("x",))
OBS_B = Observation(id="b", title="Beta", content="second", source="test")
OBS_C = Observation(id="c", title="Gamma", content="third", source="test")
OBS_D = Observation(id="d", title="Delta", content="fourth", source="test")
OBS_A_VARIANT = Observation(id="a", title="Alpha", content="duplicate id")
OBS_B_VARIANT = Observation(id="b", title="Beta", content="duplicate id")


# --- the value object and the layer table ---------------------------------


def test_observation_is_a_frozen_value_object():
    assert dataclasses.is_dataclass(Observation)
    assert Observation.__dataclass_params__.frozen is True
    obs = Observation(id="1", title="t", content="c")
    assert (obs.id, obs.title, obs.content) == ("1", "t", "c")
    assert obs.source == ""
    assert obs.tags == ()
    assert isinstance(obs.tags, tuple)
    assert obs.valid_from is None
    assert obs == Observation(id="1", title="t", content="c")
    with pytest.raises(dataclasses.FrozenInstanceError):
        obs.title = "changed"


def test_layers_mirror_the_order_and_label_every_analogy_as_a_metaphor():
    assert LAYER_ORDER == ("l1", "l2", "ram", "gpu", "disk")
    assert tuple(LAYERS) == LAYER_ORDER
    assert set(LAYERS) == set(LAYER_ORDER)
    for name, spec in LAYERS.items():
        assert isinstance(spec, LayerSpec)
        assert dataclasses.is_dataclass(LayerSpec)
        assert LayerSpec.__dataclass_params__.frozen is True
        assert spec.name == name
        for field in ("residence", "volatility", "brain_analogy", "cost_hint"):
            value = getattr(spec, field)
            assert isinstance(value, str) and value.strip()
        # The analogy is explicitly a metaphor, never a biological claim.
        assert "METAPHOR ONLY" in spec.brain_analogy
        assert "not a biological claim" in spec.brain_analogy
        with pytest.raises(dataclasses.FrozenInstanceError):
            spec.residence = "changed"
    assert "sensory" in LAYERS["l1"].brain_analogy.lower()
    assert "working" in LAYERS["l2"].brain_analogy.lower()
    assert "hippocampal" in LAYERS["ram"].brain_analogy.lower()
    assert "neocortical" in LAYERS["disk"].brain_analogy.lower()


def test_memory_port_protocol_is_structural_and_needs_no_base_class():
    spy = SpyPort("l1")
    assert isinstance(spy, MemoryPort)
    assert SpyPort.__mro__ == (SpyPort, object)
    # A minimal read/write port satisfies the protocol; a bare object does not.
    rw = ReadWriteOnlyPort()
    assert isinstance(rw, MemoryPort)
    assert not isinstance(object(), MemoryPort)


# --- registry -------------------------------------------------------------


def test_register_and_resolve_round_trip_normalizes_names():
    spy = SpyPort("l1")
    assert register_adapter(" L1 ", spy) is None
    assert resolve_adapter("l1") is spy
    assert resolve_adapter("L1") is spy
    assert resolve_adapter(" l1 ") is spy
    assert spy.calls() == ((), (), ())


def test_duplicate_registration_is_rejected_and_preserves_the_first_adapter():
    first = SpyPort("l1")
    second = SpyPort("l1")
    register_adapter("l1", first)
    before = first.calls()
    with pytest.raises(ValueError, match=r"l1"):
        register_adapter(" L1 ", second)
    assert resolve_adapter("l1") is first
    assert resolve_adapter("l1") is not second
    assert first.calls() == before
    assert second.calls() == ((), (), ())


@pytest.mark.parametrize("bad_name", ["", "   ", "\t\n"])
def test_negative_names_are_rejected_and_leave_the_registry_unchanged(bad_name):
    spy = SpyPort("l1")
    with pytest.raises(ValueError):
        register_adapter(bad_name, spy)
    with pytest.raises(ValueError):
        resolve_adapter(bad_name)
    with pytest.raises(ValueError):
        resolve_adapter("l1")
    assert spy.calls() == ((), (), ())


def test_register_rejects_a_non_adapter_without_touching_the_registry():
    with pytest.raises(ValueError):
        register_adapter("l1", object())
    with pytest.raises(ValueError):
        register_adapter("l1", None)
    with pytest.raises(ValueError):
        resolve_adapter("l1")


def test_resolve_rejects_an_unknown_name_loudly_with_no_state_change():
    spy = SpyPort("l1")
    register_adapter("l1", spy)
    before = spy.calls()
    with pytest.raises(ValueError, match=r"gpu"):
        resolve_adapter("gpu")
    assert resolve_adapter("l1") is spy
    assert spy.calls() == before


# --- configured_adapters --------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [None, "", "   ", "\t\n", "off", " OFF ", "-", " - ", "OFF"],
)
def test_configured_adapters_treats_empty_off_dash_and_whitespace_as_empty(raw):
    env = {} if raw is None else {MEMORY_LAYERS_ENV: raw}
    assert configured_adapters(env) == ()


def test_configured_adapters_parses_commas_whitespace_and_dedupes_in_order():
    env = {
        MEMORY_LAYERS_ENV: " RAM, l1 , l2,ram, L1 , gpu ",
    }
    assert configured_adapters(env) == ("ram", "l1", "l2", "gpu")
    assert configured_adapters({MEMORY_LAYERS_ENV: "l1,,disk,"}) == ("l1", "disk")
    assert configured_adapters({MEMORY_LAYERS_ENV: "disk,l1,disk"}) == ("disk", "l1")


def test_configured_adapters_rejects_unknown_names_and_touches_no_adapter():
    spy = SpyPort("l1")
    register_adapter("l1", spy)
    before = spy.calls()
    for raw in ("l1,bogus", "l6", "l1,off", "l1,l2,neo"):
        with pytest.raises(ValueError, match=r"RHIZOMA_MEMORY_LAYERS"):
            configured_adapters({MEMORY_LAYERS_ENV: raw})
    assert resolve_adapter("l1") is spy
    assert spy.calls() == before
    with pytest.raises(ValueError):
        resolve_adapter("bogus")


def test_configured_adapters_uses_the_injected_mapping_only():
    env = RecordingMapping({MEMORY_LAYERS_ENV: "l1,ram"})
    assert configured_adapters(env) == ("l1", "ram")
    # A value at the head answers the read: the legacy link is only consulted
    # when the Rhizoma variable is absent or blank (T1, S4).
    assert env.keys_requested == [MEMORY_LAYERS_ENV]


def test_configured_adapters_falls_through_to_the_legacy_link_when_blank():
    env = RecordingMapping({MEMORY_LAYERS_ENV: "   "})
    assert configured_adapters(env) == ()
    assert env.keys_requested == [MEMORY_LAYERS_ENV, MEMORY_LAYERS_LEGACY_ENV]


def test_rhizoma_memory_layers_is_the_head_and_the_legacy_name_still_works():
    """``RHIZOMA_MEMORY_LAYERS`` wins over ``JAI_CTX_MEMORY_LAYERS`` (T1, S1);
    the legacy name keeps resolving when the new head is absent (S4)."""
    assert (
        configured_adapters(
            {MEMORY_LAYERS_ENV: "l1", MEMORY_LAYERS_LEGACY_ENV: "ram"}
        )
        == ("l1",)
    ), "the Rhizoma head must win over the legacy variable"
    assert configured_adapters({MEMORY_LAYERS_LEGACY_ENV: "ram"}) == ("ram",)
    assert MEMORY_LAYERS_LEGACY_ENV == "JAI_CTX_MEMORY_LAYERS"


def test_configured_adapters_handles_a_none_value_and_ignores_other_keys():
    assert configured_adapters({MEMORY_LAYERS_ENV: None}) == ()
    assert configured_adapters({"SOMETHING_ELSE": "l1"}) == ()


# --- stack_from_env -------------------------------------------------------


def test_stack_from_env_is_inert_by_default_and_touches_no_adapter():
    spies = {name: SpyPort(name) for name in LAYER_ORDER}
    for name, spy in spies.items():
        register_adapter(name, spy)
    for env in (
        {},
        {MEMORY_LAYERS_ENV: ""},
        {MEMORY_LAYERS_ENV: "   "},
        {MEMORY_LAYERS_ENV: "off"},
        {MEMORY_LAYERS_ENV: "-"},
        {MEMORY_LAYERS_ENV: None},
    ):
        stack = stack_from_env(env)
        assert isinstance(stack, MemoryStack)
        assert stack.layers == ()
        assert len(stack) == 0
        for spy in spies.values():
            assert spy.calls() == ((), (), ())
    # Even rejected stack operations touch nothing.
    stack = stack_from_env({})
    with pytest.raises(ValueError):
        stack.promote("disk", "ram", ["a"])
    with pytest.raises(ValueError):
        stack.evict("ram", ["a"])
    with pytest.raises(ValueError):
        stack.consolidate("disk", "a")
    for spy in spies.values():
        assert spy.calls() == ((), (), ())


def test_stack_from_env_composes_adapters_in_configured_order():
    ram = SpyPort("ram", {"k": (OBS_A,)})
    l1 = SpyPort("l1", {"k": (OBS_B,)})
    disk = SpyPort("disk", {"k": (OBS_C,)})
    register_adapter("ram", ram)
    register_adapter("l1", l1)
    register_adapter("disk", disk)
    stack = stack_from_env({MEMORY_LAYERS_ENV: "disk, ram ,l1"})
    assert stack.layers == ("disk", "ram", "l1")
    assert len(stack) == 3
    assert "ram" in stack
    assert "l2" not in stack
    assert stack.read("ram", "k") == (OBS_A,)
    assert ram.read_calls == ["k"]
    assert l1.read_calls == []
    assert disk.read_calls == []
    assert stack.write("l1", [OBS_C]) == 1
    assert l1.write_calls == [(OBS_C,)]
    assert ram.write_calls == []
    assert disk.write_calls == []


def test_stack_from_env_rejects_a_configured_layer_without_a_registered_adapter():
    l1 = SpyPort("l1")
    register_adapter("l1", l1)
    with pytest.raises(ValueError, match=r"ram"):
        stack_from_env({MEMORY_LAYERS_ENV: "l1,ram"})
    assert l1.calls() == ((), (), ())


# --- MemoryStack operations ----------------------------------------------


def test_promote_reads_source_keys_in_order_and_writes_destination():
    disk = SpyPort("disk", {"k2": (OBS_B,), "k1": (OBS_A,)})
    ram = SpyPort("ram")
    stack = MemoryStack({"disk": disk, "ram": ram})
    assert stack.promote("disk", "ram", ["k2", "k1"]) == 2
    assert disk.read_calls == ["k2", "k1"]
    assert disk.write_calls == []
    assert disk.evict_calls == []
    assert ram.read_calls == []
    assert ram.evict_calls == []
    assert ram.write_calls == [(OBS_B, OBS_A)]
    assert ram.written == [OBS_B, OBS_A]


def test_promote_accepts_observation_items_and_empty_items_deterministically():
    disk = SpyPort("disk", {"k": (OBS_A,)})
    ram = SpyPort("ram")
    stack = MemoryStack({"disk": disk, "ram": ram})
    assert stack.promote("disk", "ram", [OBS_C]) == 1
    assert disk.read_calls == []
    assert ram.write_calls == [(OBS_C,)]
    assert stack.promote("disk", "ram", []) == 0
    assert disk.read_calls == []
    assert ram.write_calls == [(OBS_C,), ()]
    assert ram.written == [OBS_C]


def test_promote_rejects_missing_layers_before_touching_any_adapter():
    disk = SpyPort("disk", {"k": (OBS_A,)})
    stack = MemoryStack({"disk": disk})
    with pytest.raises(ValueError, match=r"ram"):
        stack.promote("disk", "ram", ["k"])
    with pytest.raises(ValueError, match=r"gpu"):
        stack.promote("gpu", "disk", ["k"])
    assert disk.read_calls == []
    assert disk.write_calls == []
    assert disk.evict_calls == []
    assert disk.data == {"k": (OBS_A,)}


def test_evict_delegates_keys_in_order_and_removes_entries():
    ram = SpyPort("ram", {"k1": (OBS_A,), "k2": (OBS_B,), "k3": (OBS_C,)})
    stack = MemoryStack({"ram": ram})
    assert stack.evict("ram", ["k2", "missing", "k1"]) == 2
    assert ram.evict_calls == [("k2", "missing", "k1")]
    assert ram.read_calls == []
    assert ram.write_calls == []
    assert sorted(ram.data) == ["k3"]
    assert ram.data["k3"] == (OBS_C,)


def test_evict_rejects_a_missing_layer_and_an_adapter_without_eviction():
    ram = SpyPort("ram", {"k1": (OBS_A,)})
    stack = MemoryStack({"ram": ram})
    with pytest.raises(ValueError, match=r"gpu"):
        stack.evict("gpu", ["k1"])
    assert ram.evict_calls == []
    assert ram.data == {"k1": (OBS_A,)}

    plain = ReadWriteOnlyPort()
    stack = MemoryStack({"l1": plain})
    with pytest.raises(MemoryStackError):
        stack.evict("l1", ["k1"])
    assert plain.read_calls == []
    assert plain.write_calls == []


def test_consolidate_merges_sources_in_order_deduping_by_id_and_writes_destination():
    l1 = SpyPort("l1", {"topic": (OBS_A, OBS_B)})
    l2 = SpyPort("l2", {"topic": (OBS_A_VARIANT, OBS_C, OBS_B_VARIANT)})
    ram = SpyPort("ram", {"topic": (OBS_D,)})
    disk = SpyPort("disk")
    stack = MemoryStack({"l1": l1, "l2": l2, "ram": ram, "disk": disk})
    assert stack.consolidate("disk", "topic") == 4
    assert l1.read_calls == ["topic"]
    assert l2.read_calls == ["topic"]
    assert ram.read_calls == ["topic"]
    assert disk.read_calls == []
    assert disk.write_calls == [(OBS_A, OBS_B, OBS_C, OBS_D)]
    assert disk.written == [OBS_A, OBS_B, OBS_C, OBS_D]
    assert l1.write_calls == l1.evict_calls == []
    assert l2.write_calls == l2.evict_calls == []
    assert ram.write_calls == ram.evict_calls == []
    # The first observation for an id wins; a duplicate id never replaces it.
    assert disk.written[0] == OBS_A
    assert all(obs.id != "a" or obs is OBS_A for obs in disk.written)


def test_consolidate_honours_explicit_source_order_and_empty_source_set():
    l1 = SpyPort("l1", {"topic": (OBS_A, OBS_B)})
    ram = SpyPort("ram", {"topic": (OBS_A_VARIANT, OBS_D)})
    disk = SpyPort("disk")
    stack = MemoryStack({"l1": l1, "ram": ram, "disk": disk})
    assert stack.consolidate("disk", "topic", sources=("ram", "l1")) == 3
    assert ram.read_calls == ["topic"]
    assert l1.read_calls == ["topic"]
    assert disk.write_calls == [(OBS_A_VARIANT, OBS_D, OBS_B)]

    empty_disk = SpyPort("disk")
    only_disk = MemoryStack({"disk": empty_disk})
    assert only_disk.consolidate("disk", "topic") == 0
    assert empty_disk.write_calls == []
    assert empty_disk.read_calls == []


def test_consolidate_rejects_missing_layers_before_reading_anything():
    l1 = SpyPort("l1", {"topic": (OBS_A,)})
    disk = SpyPort("disk")
    stack = MemoryStack({"l1": l1, "disk": disk})
    with pytest.raises(ValueError, match=r"gpu"):
        stack.consolidate("gpu", "topic")
    with pytest.raises(ValueError, match=r"nope"):
        stack.consolidate("disk", "topic", sources=("l1", "nope"))
    assert l1.read_calls == []
    assert l1.write_calls == []
    assert disk.read_calls == []
    assert disk.write_calls == []


# --- composition boundaries ----------------------------------------------


FORBIDDEN_ROOTS = frozenset(
    {
        "engram",
        "gentle_engram",
        "neo4j",
        "letta",
        "mem0",
        "zep",
        "graphiti",
        "openai",
        "anthropic",
        "providers",
        "sources",
        "rhizoma_core",
        "candidate_store",
        "memory_graph",
    }
)


def test_module_source_has_no_reference_to_a_concrete_memory_system():
    with open(os.path.join(SRC, "rhizoma", "memory", "memory_stack.py"), encoding="utf-8") as fh:
        source = fh.read().lower()
    for token in ("gentle-engram", "gentle_engram", "engram", "neo4j", "letta", "openai"):
        assert token not in source


def test_import_pulls_no_forbidden_dependency_and_needs_no_api_key():
    script = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import memory_stack as m\n"
        "after = set(sys.modules)\n"
        "assert m.configured_adapters({}) == ()\n"
        "assert m.stack_from_env({}).layers == ()\n"
        "print('ok')\n"
        "print(','.join(sorted(after - before)))\n"
    )
    env = {
        "PYTHONPATH": SRC,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    lines = completed.stdout.splitlines()
    assert lines[0] == "ok"
    new_modules = [name for name in lines[1].split(",") if name]
    new_roots = {name.split(".")[0] for name in new_modules}
    assert "memory_stack" in new_roots
    assert new_roots.isdisjoint(FORBIDDEN_ROOTS)


def test_import_is_repeatable_and_standard_library_only():
    before = set(sys.modules)
    # Sibling test modules hold from-imported references to this module's
    # public objects, and reload rebinds every module-level name to a fresh
    # object. Frozen dataclass equality and exception identity are per-class,
    # so a test module that imported before this reload would otherwise
    # compare against or catch the wrong objects. Snapshot the namespace
    # before reloading and restore it after the assertions below, keeping
    # the suite order-independent.
    saved = dict(vars(memory_stack))
    reloaded = importlib.reload(memory_stack)
    after = set(sys.modules)
    assert reloaded is memory_stack
    new_roots = {name.split(".")[0] for name in after - before}
    assert new_roots.isdisjoint(FORBIDDEN_ROOTS)
    namespace = vars(memory_stack)
    namespace.clear()
    namespace.update(saved)
    # Pin the restore: every name is bound again to the very object a
    # from-import holder captured, regardless of test order.
    for name, value in saved.items():
        assert getattr(memory_stack, name) is value


# --- affective salience/valence metadata (T31, S1/S3/S5) -------------------


def test_observation_appends_defaulted_affective_fields_after_the_existing_ones():
    names = [field.name for field in dataclasses.fields(Observation)]
    assert names[-2:] == ["salience", "valence"]
    obs = Observation(id="1", title="t", content="c")
    assert obs.salience == 0.0
    assert obs.valence == 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        obs.salience = 0.5


def test_observation_positional_construction_still_works_with_and_without_affective_fields():
    legacy = Observation("1", "t", "c", "src", ("x",), "2026-01-01T00:00:00+00:00")
    assert (legacy.salience, legacy.valence) == (0.0, 0.0)
    full = Observation(
        "1", "t", "c", "src", ("x",), "2026-01-01T00:00:00+00:00", 0.75, -0.5
    )
    assert (full.salience, full.valence) == (0.75, -0.5)
    assert full == Observation(
        id="1",
        title="t",
        content="c",
        source="src",
        tags=("x",),
        valid_from="2026-01-01T00:00:00+00:00",
        salience=0.75,
        valence=-0.5,
    )


def test_observation_accepts_the_affective_boundaries_and_coerces_ints_to_floats():
    top = Observation(id="1", title="t", content="c", salience=1, valence=-1)
    assert top.salience == 1.0 and isinstance(top.salience, float)
    assert top.valence == -1.0 and isinstance(top.valence, float)
    zero = Observation(id="1", title="t", content="c", salience=0.0, valence=0.0)
    assert (zero.salience, zero.valence) == (0.0, 0.0)


@pytest.mark.parametrize(
    "bad",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), "0.5", None, True],
)
def test_observation_rejects_invalid_salience_loudly(bad):
    # The documented rule: non-finite or non-numeric values get the finite
    # message, in-range-check failures get the range message, both loud.
    if isinstance(bad, (int, float)) and not isinstance(bad, bool) and math.isfinite(bad):
        with pytest.raises(
            ValueError,
            match=r"Observation salience must be within \[0\.0, 1\.0\], got",
        ):
            Observation(id="1", title="t", content="c", salience=bad)
    else:
        with pytest.raises(
            ValueError,
            match=r"Observation salience must be a finite number, got",
        ):
            Observation(id="1", title="t", content="c", salience=bad)


@pytest.mark.parametrize(
    "bad",
    [-1.1, 1.1, float("nan"), float("inf"), "-0.5", None, True],
)
def test_observation_rejects_invalid_valence_loudly(bad):
    if isinstance(bad, (int, float)) and not isinstance(bad, bool) and math.isfinite(bad):
        with pytest.raises(
            ValueError,
            match=r"Observation valence must be within \[-1\.0, 1\.0\], got",
        ):
            Observation(id="1", title="t", content="c", valence=bad)
    else:
        with pytest.raises(
            ValueError,
            match=r"Observation valence must be a finite number, got",
        ):
            Observation(id="1", title="t", content="c", valence=bad)


def test_long_term_adapter_round_trips_affective_metadata(tmp_path):
    path = tmp_path / "long.json"
    writer = LongTermMemoryAdapter(path=path)
    writer.write(
        [Observation(id="k", title="t", content="c", salience=0.8, valence=-0.25)]
    )
    reader = LongTermMemoryAdapter(path=path)
    (observed,) = reader.read("k")
    assert (observed.salience, observed.valence) == (0.8, -0.25)


def test_long_term_adapter_reads_rows_without_affective_fields_as_defaults(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps(
            {
                "k": {
                    "id": "k",
                    "title": "t",
                    "content": "c",
                    "source": "",
                    "tags": [],
                    "valid_from": None,
                }
            }
        ),
        encoding="utf-8",
    )
    reader = LongTermMemoryAdapter(path=path)
    (observed,) = reader.read("k")
    assert (observed.salience, observed.valence) == (0.0, 0.0)


def test_long_term_adapter_reads_rows_with_invalid_affective_values_as_unusable(tmp_path):
    # A damaged file costs the long-term memory, never the caller: an
    # out-of-range affective value makes the row unusable, exactly like a
    # malformed id or content, and the read stays empty instead of raising.
    path = tmp_path / "damaged.json"
    path.write_text(
        json.dumps(
            {
                "k": {
                    "id": "k",
                    "title": "t",
                    "content": "c",
                    "salience": 5.0,
                }
            }
        ),
        encoding="utf-8",
    )
    reader = LongTermMemoryAdapter(path=path)
    assert reader.read("k") == ()


# --- executive working-memory operations (T39, S12) -------------------------


def test_working_memory_preserves_lru_eviction_and_read_refresh_without_executive_calls():
    # PRESERVE: an adapter that never sees an executive call behaves exactly
    # as it shipped -- bounded by capacity, LRU eviction on overflow, and a
    # read refreshes the entry's recency.
    working = WorkingMemoryAdapter(capacity=3)
    working.write([OBS_A, OBS_B, OBS_C])
    assert len(working) == 3
    working.read(OBS_B.id)  # refresh B: A becomes the least-recently-used
    working.write([OBS_D])  # overflow evicts the oldest entry, A
    assert working.read(OBS_A.id) == ()
    assert [obs.id for obs in working.read(OBS_B.id)] == ["b"]
    assert [obs.id for obs in working.read(OBS_C.id)] == ["c"]
    assert [obs.id for obs in working.read(OBS_D.id)] == ["d"]


def test_update_replaces_the_stored_item_in_place_preserving_position_and_capacity():
    working = WorkingMemoryAdapter(capacity=3)
    working.write([OBS_A, OBS_B, OBS_C])
    working.read(OBS_B.id)  # B most recent; A the oldest
    replacement = Observation(id="a", title="Alpha", content="updated in place")
    assert working.update("a", replacement) is None
    assert len(working) == 3  # capacity unchanged: the slot was already counted
    # Position preserved: the update is not a fresh use, so the next overflow
    # still evicts the oldest entry, a -- not c, which a refresh would have.
    # (No read of a between the update and the overflow: a read would refresh
    # the entry and destroy the very evidence being pinned.)
    working.write([OBS_D])
    assert working.read("a") == ()
    assert [obs.id for obs in working.read("c")] == ["c"]
    # The content check rides on a different item, after the eviction, so it
    # cannot refresh the updated entry before the proof above.
    replacement_b = Observation(id="b", title="Beta", content="second updated")
    working.update("b", replacement_b)
    assert working.read("b") == (replacement_b,)


def test_update_rejects_unknown_ids_and_invalid_items_loudly_and_touches_nothing():
    working = WorkingMemoryAdapter(capacity=3)
    working.write([OBS_A, OBS_B])
    with pytest.raises(ValueError, match=r"no stored item with id 'zzz'"):
        working.update("zzz", OBS_A_VARIANT)
    with pytest.raises(ValueError, match=r"needs an Observation"):
        working.update("a", "not an observation")
    with pytest.raises(ValueError, match=r"does not match the requested id"):
        working.update("a", OBS_B_VARIANT)
    with pytest.raises(ValueError, match=r"non-empty string item id"):
        working.update("", OBS_A)
    with pytest.raises(ValueError, match=r"non-empty string item id"):
        working.update(5, OBS_A)
    # Every rejected update left the store exactly as it was.
    assert working.read("a") == (OBS_A,)
    assert working.read("b") == (OBS_B,)
    assert len(working) == 2


def test_update_on_an_inhibited_item_preserves_the_inhibition_state():
    working = WorkingMemoryAdapter(capacity=3)
    working.write([OBS_A])
    working.inhibit("a")
    working.update("a", Observation(id="a", title="Alpha", content="updated"))
    assert working.read("a") == ()  # still suppressed while inhibited
    working.release("a")
    assert working.read("a")[0].content == "updated"


def test_inhibit_excludes_an_item_from_read_while_retaining_it_in_storage():
    working = WorkingMemoryAdapter(capacity=3)
    working.write([OBS_A, OBS_B, OBS_C])
    working.inhibit("b")
    assert working.read("b") == ()
    assert working.active_ids() == ("a", "c")
    # The inhibited slot still counts toward capacity: len is unchanged and
    # the next overflow still evicts the oldest stored entry.
    assert len(working) == 3
    working.write([OBS_D])
    assert working.read("a") == ()  # a evicted as the oldest stored entry
    assert working.read("b") == ()  # b still inhibited
    # The inhibited entry is excluded from active_ids while it still occupies
    # a capacity slot: the active ids are c and d, in stored order.
    assert working.active_ids() == ("c", "d")


def test_inhibit_and_release_are_idempotent_and_reversible():
    working = WorkingMemoryAdapter(capacity=3)
    working.write([OBS_A, OBS_B])
    working.inhibit("a")
    working.inhibit("a")  # idempotent
    assert working.read("a") == ()
    working.release("a")
    working.release("a")  # idempotent
    assert working.active_ids() == ("a", "b")
    # Reversible suppression, not deletion: the item is back exactly as it
    # was (checked after the active_ids assertion, because this read
    # refreshes the entry's recency).
    assert working.read("a") == (OBS_A,)


def test_inhibit_and_release_reject_unknown_ids_loudly_and_touch_nothing():
    working = WorkingMemoryAdapter(capacity=3)
    working.write([OBS_A, OBS_B])
    with pytest.raises(ValueError, match=r"no stored item with id 'zzz'"):
        working.inhibit("zzz")
    with pytest.raises(ValueError, match=r"no stored item with id 'zzz'"):
        working.release("zzz")
    with pytest.raises(ValueError, match=r"non-empty string item id"):
        working.inhibit(5)
    assert working.read("a") == (OBS_A,)
    assert working.read("b") == (OBS_B,)
    assert working.active_ids() == ("a", "b")


def test_no_socket_is_opened_by_the_composition(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("memory_stack must not open a socket")

    monkeypatch.setattr("socket.socket", boom)
    monkeypatch.setattr("socket.create_connection", boom)
    monkeypatch.setattr("socket.getaddrinfo", boom)
    ram = SpyPort("ram", {"k": (OBS_A,)})
    disk = SpyPort("disk")
    register_adapter("ram", ram)
    register_adapter("disk", disk)
    stack = stack_from_env({MEMORY_LAYERS_ENV: "disk,ram"})
    assert stack.layers == ("disk", "ram")
    assert stack.consolidate("disk", "k") == 1
    assert stack.promote("ram", "disk", ["k"]) == 1
    assert disk.written == [OBS_A, OBS_A]
    assert configured_adapters({}) == ()
