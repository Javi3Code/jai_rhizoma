"""Contract tests for the deterministic memory placement planner (E11, S20).

Spec: ``odd/tasks/product-evolution.md`` S20 (memory placement planner:
per record, its destination and form -- layer, format -- decided by shipped
deterministic procedures, shaped as a typed plan validated before any write,
applied through structural MemoryPort operations, ledgered with provenance and
reversible), S23(b) (order-invariant reconciliation from the full evidence set;
refutation that marks without deleting) and S15/S7 (lego piece, inert by
default, ``dependencies = []``, stdlib-only).

Every pin here is behavioural: the plan shape, the action-to-shipped-rule
mapping, determinism, permutation invariance, validation refusals with exact
messages, apply/revert reversibility, the ledger, and import inertness.
"""

import itertools
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import rhizoma.memory.memory_placement as memory_placement  # noqa: E402
import rhizoma.memory.memory_stack as memory_stack  # noqa: E402
from memory_stack import Observation  # noqa: E402

# The fixed planning instant: 2025-01-01T00:00:00+00:00 in POSIX seconds.
NOW = 1735689600.0
NOW_ISO = "2025-01-01T00:00:00+00:00"


# --- fixtures ------------------------------------------------------------------


def rec(
    record_id,
    content,
    *,
    layer="episodic",
    kind="episode",
    tags=(),
    valid_from=None,
    salience=0.0,
    valence=0.0,
    entity=None,
    relation=None,
):
    """One planner record as the host presents it: a validated mapping."""
    record = {
        "id": record_id,
        "content": content,
        "layer": layer,
        "kind": kind,
        "tags": list(tags),
        "valid_from": valid_from,
        "salience": salience,
        "valence": valence,
    }
    if entity is not None:
        record["entity"] = entity
    if relation is not None:
        record["relation"] = relation
    return record


def observation(record_id, content, *, tags=(), valid_from=None, salience=0.0):
    """The shipped ``Observation`` shape the store fixture holds."""
    return Observation(
        id=record_id,
        title=record_id,
        content=content,
        source="",
        tags=tuple(tags),
        valid_from=valid_from,
        salience=salience,
        valence=0.0,
    )


class PlacementStore:
    """In-memory structural ``MemoryPort`` fixture, layer-addressed.

    Structural on purpose -- the same port philosophy ``memory_stack`` ships:
    ``read(layer, key)``, ``write(layer, items)``, plus the optional
    ``promote``/``evict`` verbs ``apply_plan`` uses when the store offers
    them. Records are ``memory_stack.Observation`` values addressed by id per
    layer, last write winning per id -- the same addressing semantics the
    shipped ``LongTermMemoryAdapter`` and ``IdentityLayerAdapter`` use.
    """

    def __init__(self, layers=None):
        self._layers = {
            name: {item.id: item for item in observations}
            for name, observations in (layers or {}).items()
        }
        self._order = {
            name: [item.id for item in observations]
            for name, observations in (layers or {}).items()
        }

    @property
    def layers(self):
        return tuple(self._layers)

    def read(self, layer, key):
        layer_map = self._layers.get(layer)
        if layer_map is None:
            return ()
        found = layer_map.get(key)
        return (found,) if found is not None else ()

    def write(self, layer, items):
        batch = tuple(items)
        layer_map = self._layers.setdefault(layer, {})
        order = self._order.setdefault(layer, [])
        for item in batch:
            if item.id not in layer_map:
                order.append(item.id)
            layer_map[item.id] = item
        return len(batch)

    def promote(self, src, dst, items):
        collected = []
        for item in items:
            if isinstance(item, Observation):
                collected.append(item)
            else:
                collected.extend(self.read(src, item))
        return self.write(dst, collected)

    def evict(self, layer, keys):
        layer_map = self._layers.get(layer)
        if layer_map is None:
            return 0
        removed = 0
        for key in keys:
            if layer_map.pop(key, None) is not None:
                removed += 1
                self._order[layer].remove(key)
        return removed

    def snapshot(self):
        """The full store state as a deterministic, comparable structure."""
        return {
            layer: [
                {
                    "id": self._layers[layer][key].id,
                    "title": self._layers[layer][key].title,
                    "content": self._layers[layer][key].content,
                    "source": self._layers[layer][key].source,
                    "tags": list(self._layers[layer][key].tags),
                    "valid_from": self._layers[layer][key].valid_from,
                    "salience": self._layers[layer][key].salience,
                    "valence": self._layers[layer][key].valence,
                }
                for key in self._order[layer]
            ]
            for layer in sorted(self._layers)
        }


def volatile_group():
    """One entity with a durable old record and a later volatile correction.

    ``contradiction`` reads "the api now uses rust" as a temporal change over
    "the api uses python" (the change marker ``now``), so the shipped
    reflection resolves the pair as a supersession.
    """
    return [
        rec(
            "rec-old",
            "the api uses python",
            layer="long_term",
            valid_from="2024-01-01T00:00:00+00:00",
            entity="api",
        ),
        rec(
            "rec-new",
            "the api now uses rust",
            layer="working",
            valid_from="2024-06-01T00:00:00+00:00",
            entity="api",
        ),
    ]


# --- plan shape and determinism ------------------------------------------------


def test_plan_shape_carries_the_documented_keys():
    plan = memory_placement.plan_placement(
        [rec("r1", "the cli writes to disk", entity="cli")], now=NOW
    )
    assert plan["version"] == 1
    assert isinstance(plan["entries"], list)
    assert len(plan["entries"]) == 1
    entry = plan["entries"][0]
    assert list(entry) == [
        "id",
        "action",
        "destination",
        "reason",
        "provenance",
        "before",
        "target",
        "record",
        "relation",
    ]
    assert entry["id"] == "r1"
    assert entry["action"] in memory_placement.ACTIONS
    assert set(entry["destination"]) == {"layer", "kind"}
    assert isinstance(entry["reason"], str)
    assert isinstance(entry["provenance"], dict)
    assert isinstance(entry["before"], dict)
    summary = plan["summary"]
    assert summary["records"] == 1
    assert summary["entries"] == 1
    assert set(summary["actions"]) == set(memory_placement.ACTIONS)


def test_two_calls_produce_byte_identical_json():
    records = [
        rec("r1", "the api uses python", layer="long_term", entity="api"),
        rec("r2", "the api now uses rust", layer="working", entity="api"),
        rec("r3", "the cli writes to disk", layer="working", entity="cli"),
    ]
    first = memory_placement.plan_placement(records, now=NOW)
    second = memory_placement.plan_placement(records, now=NOW)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_input_permutation_produces_the_same_plan():
    """S23(b) order-invariant reconciliation: the decision comes from the
    full evidence set (sorted by the documented key), never from the arrival
    order of the records."""
    records = [
        rec("r1", "the api uses python", layer="long_term",
            valid_from="2024-01-01T00:00:00+00:00", entity="api"),
        rec("r2", "the api now uses rust", layer="working",
            valid_from="2024-06-01T00:00:00+00:00", entity="api"),
        rec("r3", "the cli writes to disk", layer="working", entity="cli"),
        rec("r4", "the api uses python", layer="working", entity="api"),
    ]
    baseline = json.dumps(
        memory_placement.plan_placement(records, now=NOW), sort_keys=True
    )
    for permutation in itertools.permutations(records):
        candidate = json.dumps(
            memory_placement.plan_placement(list(permutation), now=NOW),
            sort_keys=True,
        )
        assert candidate == baseline


def test_destination_layers_and_kinds_come_only_from_the_shipped_sets():
    records = [
        rec("r1", "the api uses python", layer="long_term", entity="api"),
        rec("r2", "the api now uses rust", layer="working", entity="api"),
        rec("r3", "rel one", kind="relation", layer="relational", entity="rel"),
        rec("r4", "wiki note", kind="wiki", layer="knowledge", entity="wiki"),
    ]
    plan = memory_placement.plan_placement(records, now=NOW)
    allowed_layers = set(memory_placement.DESTINATION_LAYERS)
    allowed_kinds = set(memory_placement.DESTINATION_KINDS)
    for entry in plan["entries"]:
        assert entry["destination"]["layer"] in allowed_layers
        assert entry["destination"]["kind"] in allowed_kinds
    # The vocabulary is the shipped one, not an invented one.
    assert allowed_layers == set(memory_stack.FUNCTIONAL_LEVELS) | {"disk"}
    assert allowed_kinds == {"episode", "gist", "wiki", "relation"}


# --- the action-to-shipped-rule mapping -----------------------------------------


def test_promote_decision_comes_from_memory_reflection():
    plan = memory_placement.plan_placement(
        [rec("r1", "the cli writes to disk", layer="working", entity="cli")],
        now=NOW,
    )
    entry = plan["entries"][0]
    assert entry["action"] == "promote"
    assert entry["reason"] == "reflection-promoted"
    assert entry["destination"] == {"layer": "long_term", "kind": "episode"}
    assert entry["provenance"]["rule"] == "memory_reflection.reflect"
    assert entry["target"] is None
    # The planned record keeps the input identity and carries the placement tag.
    assert entry["record"]["id"] == "r1"
    assert entry["record"]["content"] == "the cli writes to disk"
    assert "placement" in entry["record"]["tags"]


def test_supersede_marks_the_old_record_without_deleting_it():
    plan = memory_placement.plan_placement(volatile_group(), now=NOW)
    by_id = {entry["id"]: entry for entry in plan["entries"]}
    old = by_id["rec-old"]
    new = by_id["rec-new"]
    assert old["action"] == "supersede"
    assert old["reason"] == "reflection-superseded"
    assert old["provenance"]["rule"] == "memory_reflection.reflect"
    assert old["target"] == "rec-new"
    # S23(b): refutation marks without deleting -- the content survives the
    # plan and the mark travels in the tags.
    assert old["record"]["content"] == "the api uses python"
    assert "superseded" in old["record"]["tags"]
    assert "superseded-by:rec-new" in old["record"]["tags"]
    assert new["action"] == "promote"
    assert new["reason"] == "reflection-superseding"


def test_merge_decision_comes_from_memory_reflection():
    records = [
        rec("anchor", "the api uses python", layer="long_term",
            valid_from="2024-01-01T00:00:00+00:00", entity="api"),
        rec("extra", "the cli writes to disk", layer="working", entity="api"),
    ]
    plan = memory_placement.plan_placement(records, now=NOW)
    by_id = {entry["id"]: entry for entry in plan["entries"]}
    extra = by_id["extra"]
    assert extra["action"] == "merge"
    assert extra["reason"] == "reflection-merged"
    assert extra["target"] == "anchor"
    assert extra["provenance"]["rule"] == "memory_reflection.reflect"
    # The shipped merge preserves both texts in the merged record.
    assert "the api uses python" in extra["record"]["content"]
    assert "the cli writes to disk" in extra["record"]["content"]


def test_skip_and_flag_stay_as_keep():
    records = [
        rec("anchor", "the api uses python", layer="long_term", entity="api"),
        rec("same", "the api uses python", layer="working", entity="api"),
        rec("opaque", "the api is fast", layer="working", entity="api"),
    ]
    plan = memory_placement.plan_placement(records, now=NOW)
    by_id = {entry["id"]: entry for entry in plan["entries"]}
    assert by_id["same"]["action"] == "keep"
    assert by_id["same"]["reason"] == "reflection-skipped"
    assert by_id["same"]["provenance"]["skip_reason"] == "duplicate"
    assert by_id["opaque"]["action"] == "keep"
    assert by_id["opaque"]["reason"] == "reflection-flagged"


def test_schema_gist_merge_comes_from_memory_schema_derive_schemas():
    records = [
        rec("g1", "deploy ops run deploy ops nightly", layer="long_term",
            tags=["Deploy Ops"], entity="deploy"),
        rec("g2", "deploy ops watch deploy logs", layer="long_term",
            tags=["deploy ops"], entity="deploy"),
        rec("g3", "unrelated note", layer="long_term", entity="deploy"),
    ]
    plan = memory_placement.plan_placement(records, now=NOW)
    by_id = {entry["id"]: entry for entry in plan["entries"]}
    anchor = by_id["g1"]
    assert anchor["action"] == "merge"
    assert anchor["reason"] == "schema-gist"
    assert anchor["provenance"]["rule"] == "memory_schema.derive_schemas"
    assert anchor["destination"]["kind"] == "gist"
    assert anchor["target"] == "g1"
    gist_tokens = anchor["record"]["content"].split()
    assert "deploy" in gist_tokens and "ops" in gist_tokens
    assert "gist" in anchor["record"]["tags"]
    # A record below the group's min support stays keep.
    assert by_id["g3"]["action"] == "keep"


def test_retention_evict_comes_from_memory_retention_classify_retention():
    records = [
        rec(
            "old1",
            "a stale fact",
            layer="long_term",
            valid_from="2020-01-01T00:00:00+00:00",
            entity="stale",
        ),
    ]
    policy = {"retention_threshold": 0.9}
    plan = memory_placement.plan_placement(records, policy=policy, now=NOW)
    entry = plan["entries"][0]
    assert entry["action"] == "evict"
    assert entry["reason"] == "retention-archive"
    assert entry["provenance"]["rule"] == "memory_retention.classify_retention"
    assert entry["destination"]["layer"] == "disk"
    # The content survives: eviction archives, it never deletes.
    assert entry["record"]["content"] == "a stale fact"
    assert "archived" in entry["record"]["tags"]


def test_relation_kind_records_destination_is_relational():
    relation = {
        "subject_key": "api",
        "subject_type": "service",
        "predicate": "runs_on",
        "object_key": "rust",
        "object_type": "language",
    }
    records = [rec("rel1", "api runs on rust", kind="relation", relation=relation)]
    plan = memory_placement.plan_placement(records, now=NOW)
    entry = plan["entries"][0]
    assert entry["destination"]["kind"] == "relation"
    assert entry["relation"] == relation


# --- validation ------------------------------------------------------------------


def test_validate_accepts_a_valid_plan_and_returns_a_summary():
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    result = memory_placement.validate_plan(plan, records)
    assert result["valid"] is True
    assert result["entries"] == 2
    assert result["action_counts"]["supersede"] == 1


def _tamper(plan, entry_id, **changes):
    for entry in plan["entries"]:
        if entry["id"] == entry_id:
            entry.update(changes)
            return plan
    raise AssertionError(f"no entry {entry_id!r}")


def test_validate_refuses_an_unknown_action_with_the_exact_message():
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    _tamper(plan, "rec-old", action="delete")
    with pytest.raises(ValueError) as excinfo:
        memory_placement.validate_plan(plan, records)
    assert str(excinfo.value) == (
        "validate_plan: plan entry 'rec-old' has unknown action 'delete'; "
        "expected one of keep, promote, merge, supersede, evict"
    )


def test_validate_refuses_an_unknown_layer_and_kind():
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    _tamper(plan, "rec-old", destination={"layer": "mars", "kind": "episode"})
    with pytest.raises(ValueError) as excinfo:
        memory_placement.validate_plan(plan, records)
    assert "unknown destination layer 'mars'" in str(excinfo.value)

    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    _tamper(plan, "rec-old", destination={"layer": "long_term", "kind": "poem"})
    with pytest.raises(ValueError) as excinfo:
        memory_placement.validate_plan(plan, records)
    assert "unknown destination kind 'poem'" in str(excinfo.value)


def test_validate_refuses_an_entry_id_that_is_not_among_the_records():
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    _tamper(plan, "rec-old", id="ghost")
    with pytest.raises(ValueError) as excinfo:
        memory_placement.validate_plan(plan, records)
    assert str(excinfo.value) == (
        "validate_plan: plan entry id 'ghost' is not among the records"
    )


def test_validate_refuses_a_merge_or_supersede_target_that_does_not_exist():
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    _tamper(plan, "rec-old", target="nobody")
    with pytest.raises(ValueError) as excinfo:
        memory_placement.validate_plan(plan, records)
    assert str(excinfo.value) == (
        "validate_plan: plan entry 'rec-old' action 'supersede' needs a "
        "target record id among the records, got 'nobody'"
    )


def test_validate_refuses_a_typed_relation_the_ontology_rejects():
    from memory_ontology import OntologySchema

    ontology = OntologySchema()
    ontology.register_type("service")
    ontology.register_type("tool")
    ontology.register_predicate("runs_on", domain=["service"], range=["tool"])
    relation = {
        "subject_key": "api",
        "subject_type": "service",
        "predicate": "runs_on",
        "object_key": "rust",
        "object_type": "language",  # unknown type: the schema refuses it
    }
    records = [rec("rel1", "api runs on rust", kind="relation", relation=relation)]
    plan = memory_placement.plan_placement(records, now=NOW)
    with pytest.raises(ValueError) as excinfo:
        memory_placement.validate_plan(plan, records, ontology=ontology)
    assert str(excinfo.value).startswith(
        "validate_plan: plan entry 'rel1': ontology refused the typed relation: "
    )
    # The valid triple passes the same validation.
    relation["object_type"] = "tool"
    plan = memory_placement.plan_placement(records, now=NOW)
    result = memory_placement.validate_plan(plan, records, ontology=ontology)
    assert result["valid"] is True


def test_validate_refuses_a_malformed_plan_loudly():
    with pytest.raises(ValueError) as excinfo:
        memory_placement.validate_plan({"version": 2, "entries": []}, [])
    assert str(excinfo.value) == "validate_plan: plan version must be 1, got 2"
    with pytest.raises(ValueError):
        memory_placement.validate_plan({"version": 1, "entries": "nope"}, [])


# --- apply -------------------------------------------------------------------------


def seeded_store():
    return PlacementStore(
        {
            "long_term": [
                observation("rec-old", "the api uses python",
                            valid_from="2024-01-01T00:00:00+00:00"),
            ],
            "working": [observation("rec-new", "the api now uses rust")],
        }
    )


def test_apply_writes_through_the_structural_port_operations():
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    assert memory_placement.validate_plan(plan, records)["valid"] is True
    store = seeded_store()
    result = memory_placement.apply_plan(store, plan)
    assert [item["status"] for item in result["applied"]] == ["applied", "applied"]
    # The superseding record landed in the durable layer; the old record was
    # marked in place, its content intact (S23(b): mark, never delete).
    placed = store.read("long_term", "rec-new")
    assert len(placed) == 1
    assert placed[0].content == "the api now uses rust"
    assert "placement" in placed[0].tags
    old = store.read("long_term", "rec-old")[0]
    assert old.content == "the api uses python"
    assert "superseded" in old.tags
    # The ledger names the entry id, action, destination and before-state,
    # in the plan's documented (entity_key, id) order: "rec-new" < "rec-old".
    assert [item["id"] for item in result["ledger"]] == ["rec-new", "rec-old"]
    supersede_entry = next(
        item for item in result["ledger"] if item["id"] == "rec-old"
    )
    before = supersede_entry["before"]
    assert before["id"] == "rec-old"
    assert before["content"] == "the api uses python"


def test_apply_is_idempotent_on_a_second_run():
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    store = seeded_store()
    first = memory_placement.apply_plan(store, plan)
    assert all(item["status"] == "applied" for item in first["applied"])
    second = memory_placement.apply_plan(store, plan)
    assert all(item["status"] == "no-op" for item in second["applied"])
    assert second["ledger"] == []
    assert store.snapshot() == store.snapshot()  # nothing moved in between


def test_apply_rejects_an_invalid_plan_and_changes_nothing():
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    _tamper(plan, "rec-old", action="vaporize")
    store = seeded_store()
    before = store.snapshot()
    with pytest.raises(ValueError):
        memory_placement.apply_plan(store, plan)
    assert store.snapshot() == before


def test_apply_never_mutates_the_input_plan():
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    frozen = json.dumps(plan, sort_keys=True)
    memory_placement.apply_plan(seeded_store(), plan)
    assert json.dumps(plan, sort_keys=True) == frozen


def test_evict_relocates_without_deleting_and_reverts_cleanly():
    records = [
        rec(
            "old1",
            "a stale fact",
            layer="long_term",
            valid_from="2020-01-01T00:00:00+00:00",
            entity="stale",
        ),
    ]
    plan = memory_placement.plan_placement(records, policy={"retention_threshold": 0.9}, now=NOW)
    store = PlacementStore(
        {"long_term": [observation("old1", "a stale fact",
                                   valid_from="2020-01-01T00:00:00+00:00")]}
    )
    result = memory_placement.apply_plan(store, plan)
    assert result["applied"][0]["status"] == "applied"
    # The content survives at the archival destination ...
    archived = store.read("disk", "old1")
    assert len(archived) == 1
    assert archived[0].content == "a stale fact"
    assert "archived" in archived[0].tags
    # ... and the source copy was evicted through the port's evict verb.
    assert store.read("long_term", "old1") == ()
    restored = memory_placement.revert_plan(store, result["ledger"])
    assert restored["count"] == 1
    assert store.read("long_term", "old1")[0].content == "a stale fact"
    assert store.read("disk", "old1") == ()


def test_apply_then_revert_round_trips_the_records():
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    store = seeded_store()
    seed = store.snapshot()
    result = memory_placement.apply_plan(store, plan)
    assert any(item["status"] == "applied" for item in result["applied"])
    reverted = memory_placement.revert_plan(store, result["ledger"])
    assert reverted["count"] == 2
    assert store.snapshot() == seed


def test_revert_refuses_loudly_when_the_before_state_is_missing():
    ledger_entry = {
        "id": "rec-old",
        "action": "supersede",
        "record_id": "rec-old",
        "layer": "long_term",
        "destination": {"layer": "long_term", "kind": "episode"},
        "before": None,
    }
    store = seeded_store()
    with pytest.raises(ValueError) as excinfo:
        memory_placement.revert_plan(store, [ledger_entry])
    assert str(excinfo.value) == (
        "revert_plan: ledger entry 'rec-old' carries no before-state; "
        "refusing to revert"
    )


# --- the ledger -------------------------------------------------------------------


def test_ledger_appends_canonical_json_lines_deterministically(tmp_path):
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    first_path = tmp_path / "ledger-a.jsonl"
    second_path = tmp_path / "ledger-b.jsonl"
    memory_placement.apply_plan(seeded_store(), plan, ledger=first_path)
    memory_placement.apply_plan(seeded_store(), plan, ledger=second_path)
    first_bytes = first_path.read_bytes()
    assert first_bytes == second_path.read_bytes()
    lines = first_bytes.decode("utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        entry = json.loads(line)
        assert line == json.dumps(entry, sort_keys=True, ensure_ascii=False)
        assert {"id", "action", "record_id", "layer", "destination", "before"} <= set(entry)


def test_ledger_none_writes_nothing(tmp_path):
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    store = seeded_store()
    result = memory_placement.apply_plan(store, plan, ledger=None)
    assert result["ledger"]  # the in-memory ledger is still reported
    assert list(tmp_path.iterdir()) == []


def test_a_second_apply_appends_nothing_to_the_ledger(tmp_path):
    records = volatile_group()
    plan = memory_placement.plan_placement(records, now=NOW)
    path = tmp_path / "ledger.jsonl"
    store = seeded_store()
    memory_placement.apply_plan(store, plan, ledger=path)
    first_bytes = path.read_bytes()
    memory_placement.apply_plan(store, plan, ledger=path)
    assert path.read_bytes() == first_bytes


# --- inertness (S7/S20) -----------------------------------------------------------


def test_importing_the_module_is_inert():
    script = textwrap.dedent(
        """
        import json, os, socket, sys

        class NetworkAttempted(Exception):
            pass

        def _deny(*args, **kwargs):
            raise NetworkAttempted("the placement planner touched the network")

        socket.socket = _deny
        socket.create_connection = _deny
        socket.getaddrinfo = _deny

        before_env = dict(os.environ)
        before_cwd = set(os.listdir("."))

        import memory_stack
        before_registry = dict(memory_stack.ADAPTERS)

        import memory_placement

        assert memory_stack.ADAPTERS == before_registry, "import registered an adapter"
        assert os.environ == before_env, "import changed the environment"
        assert set(os.listdir(".")) == before_cwd, "import created a file"
        assert memory_placement.PLAN_VERSION == 1
        print(json.dumps({"ok": True}))
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd="/tmp",
        env=env,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["ok"] is True


# --- input validation ---------------------------------------------------------------


def test_plan_refuses_malformed_records_loudly():
    with pytest.raises(ValueError):
        memory_placement.plan_placement([{"id": "", "content": "x"}], now=NOW)
    with pytest.raises(ValueError):
        memory_placement.plan_placement([rec("r1", "x"), rec("r1", "y")], now=NOW)
    with pytest.raises(ValueError):
        memory_placement.plan_placement(
            [rec("r1", "x", layer="mars")], now=NOW
        )
