"""Python exporter to the GPUI memory-view JSON schema (T44).

Spec: ``odd/tasks/gpui-memory-view.md`` T44 (S6 "the zero-dependency rule stays
untouched", S7 "the Python exporter ships its own tests"). The exporter turns
shipped memory records (``Observation``-like objects or mappings) plus relations
(``memory_graph.Relation`` or mappings) into the exact ``jai-memory-view/1``
document the Rust crate ``gpui-memory-view`` parses and validates
(``gpui-memory-view/src/model.rs``, seeded by ``gpui-memory-view/fixtures/sample-graph.json``).

Rules pinned here, and nothing else:

* schema parity: exporting the fixture's own nodes and edges reproduces the
  fixture document key-by-key (same ``schema`` id, same node/edge fields, every
  closed vocabulary value the crate enforces);
* validation with the exact documented messages, mirroring the crate's own
  ``ModelError`` wording: duplicate ids, empty ids, dangling endpoints,
  self-loops, unknown kind/layer/state, out-of-range salience/valence/confidence/
  trust/weight, missing or empty validity instants;
* superseded and flagged records and closed edges are retained, never dropped;
* deterministic ordering: the crate's canonical order — nodes by
  ``(layer, kind order, salience desc, id asc)``, edges by ``(from, to, rel,
  id)`` — independent of the input permutation;
* no mutation of the inputs; empty inputs export an empty document;
* ``Observation`` objects and equivalent mappings export identically; documented
  defaults (kind ``semantic``, layer ``L2``, state ``current``, confidence 0.5,
  ``created`` falling back to ``valid_from``) land on values that validate;
* ``write_graph`` validates before writing (a rejected export leaves no file and
  no temp file behind) and its bytes are stable across runs;
* stdlib-only and inert hygiene: only stdlib imports, no environment knob, no
  import of the retrieval path;
* the module is registered in ``pyproject.toml`` ``py-modules`` (pinned in
  ``tests/test_packaging.py``);
* the tiny CLI ``python -m memory_view_export`` round-trips a JSON document.
"""

import ast
import copy
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import rhizoma.memory.memory_view_export as memory_view_export  # noqa: E402
from memory_graph import Relation  # noqa: E402
from memory_stack import Observation  # noqa: E402
from memory_view_export import (  # noqa: E402
    KINDS,
    LAYERS,
    SCHEMA_ID,
    STATES,
    export_graph,
    graph_to_json,
    write_graph,
)

FIXTURE = REPO / "gpui-memory-view" / "fixtures" / "sample-graph.json"


@pytest.fixture(scope="module")
def fixture_doc():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _node(identifier, **extra):
    node = {"id": identifier, "title": f"t-{identifier}", "content": f"c-{identifier}"}
    node.update(extra)
    return node


# --- schema parity against the seeded fixture ---------------------------------


def test_fixture_nodes_and_edges_export_key_by_key(fixture_doc):
    """The fixture's own data re-exports to the same document, field for field."""
    graph = export_graph(fixture_doc["nodes"], fixture_doc["edges"])
    assert graph["schema"] == SCHEMA_ID == "rhizoma-view/1"
    assert set(graph) == {"schema", "nodes", "edges"}

    exported_nodes = {n["id"]: n for n in graph["nodes"]}
    fixture_nodes = {n["id"]: n for n in fixture_doc["nodes"]}
    assert set(exported_nodes) == set(fixture_nodes)
    assert len(exported_nodes) == len(fixture_doc["nodes"]) == 16
    for identifier, node in fixture_nodes.items():
        assert exported_nodes[identifier] == node, identifier

    exported_edges = {e["id"]: e for e in graph["edges"]}
    fixture_edges = {e["id"]: e for e in fixture_doc["edges"]}
    assert set(exported_edges) == set(fixture_edges)
    assert len(exported_edges) == len(fixture_doc["edges"]) == 15
    for identifier, edge in fixture_edges.items():
        assert exported_edges[identifier] == edge, identifier


def test_closed_vocabularies_match_the_crate(fixture_doc):
    """Every shipped value sits inside the crate's closed vocabularies."""
    graph = export_graph(fixture_doc["nodes"], fixture_doc["edges"])
    assert all(n["kind"] in KINDS for n in graph["nodes"])
    assert all(n["layer"] in LAYERS for n in graph["nodes"])
    assert all(n["state"] in STATES for n in graph["nodes"])
    assert all(0.0 <= n["salience"] <= 1.0 for n in graph["nodes"])
    assert all(-1.0 <= n["valence"] <= 1.0 for n in graph["nodes"])
    assert all(0.0 <= n["confidence"] <= 1.0 for n in graph["nodes"])
    assert all("trust" not in n or 0.0 <= n["trust"] <= 1.0 for n in graph["nodes"])
    assert all(0.0 <= e["weight"] <= 1.0 for e in graph["edges"])
    ids = [n["id"] for n in graph["nodes"]]
    assert len(ids) == len(set(ids))
    node_ids = set(ids)
    for edge in graph["edges"]:
        assert edge["from"] in node_ids and edge["to"] in node_ids
        assert edge["from"] != edge["to"]


# --- deterministic ordering ----------------------------------------------------


def test_canonical_ordering_matches_the_crate_model(fixture_doc):
    """Nodes come out in (layer, kind order, salience desc, id asc); edges in
    (from, to, rel, id) — the crate's own parse order (model.rs)."""
    graph = export_graph(fixture_doc["nodes"], fixture_doc["edges"])
    expected_nodes = sorted(
        fixture_doc["nodes"],
        key=lambda n: (
            LAYERS.index(n["layer"]),
            KINDS.index(n["kind"]),
            -n["salience"],
            n["id"],
        ),
    )
    expected_edges = sorted(
        fixture_doc["edges"], key=lambda e: (e["from"], e["to"], e["rel"], e["id"])
    )
    assert [n["id"] for n in graph["nodes"]] == [n["id"] for n in expected_nodes]
    assert [
        (e["from"], e["to"], e["rel"], e["id"]) for e in graph["edges"]
    ] == [
        (e["from"], e["to"], e["rel"], e["id"]) for e in expected_edges
    ]


def test_ordering_is_independent_of_input_permutation(fixture_doc):
    """Shuffling both inputs never changes the exported document."""
    base = export_graph(fixture_doc["nodes"], fixture_doc["edges"])
    rng = random.Random(44)
    for _ in range(8):
        nodes = list(fixture_doc["nodes"])
        edges = list(fixture_doc["edges"])
        rng.shuffle(nodes)
        rng.shuffle(edges)
        assert export_graph(nodes, edges) == base


# --- retention of superseded / flagged / closed records ------------------------


def test_superseded_flagged_and_closed_edges_are_retained(fixture_doc):
    """Nothing is dropped: superseded, flagged and invalidated records stay."""
    graph = export_graph(fixture_doc["nodes"], fixture_doc["edges"])
    by_id = {n["id"]: n for n in graph["nodes"]}
    assert by_id["mem_0296"]["state"] == "superseded"
    assert by_id["mem_0296"]["invalid_at"] == "2026-12-02"
    assert by_id["mem_0445"]["state"] == "flagged"
    edges = {e["id"]: e for e in graph["edges"]}
    assert edges["e03"]["invalid_at"] == "2026-12-02"
    assert edges["e03"]["verdict"] == "temporal_change"
    assert edges["e03"]["rel"] == "supersedes"
    # The superseded node keeps its history trail.
    assert by_id["mem_0296"]["history"]


# --- validation: exact documented messages -------------------------------------


def test_duplicate_node_id_raises():
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1"), _node("n1")])
    assert str(exc.value) == "duplicate node id n1"


def test_empty_node_id_raises():
    with pytest.raises(ValueError) as exc:
        export_graph([_node("")])
    assert str(exc.value) == "node id must not be empty"


def test_non_string_node_id_raises():
    with pytest.raises(ValueError) as exc:
        export_graph([_node(5)])
    assert str(exc.value) == "node id must be a non-empty string, got 5"


def test_missing_required_field_raises():
    with pytest.raises(ValueError) as exc:
        export_graph([{"id": "n1", "content": "c"}])
    assert str(exc.value) == "node n1: title is required"


def test_unknown_kind_raises():
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1", kind="alien")])
    assert str(exc.value) == (
        "unknown node kind 'alien'; expected one of "
        "semantic, episodic, procedural, relational"
    )


def test_unknown_layer_raises():
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1", layer="L9")])
    assert str(exc.value) == (
        "unknown node layer 'L9'; expected one of L0, L1, L2, L3, L4, L5"
    )


def test_unknown_state_raises():
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1", state="archived")])
    assert str(exc.value) == (
        "unknown node state 'archived'; expected one of current, superseded, flagged"
    )


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("salience", 1.5, "node n1: salience 1.5 out of range [0, 1]"),
        ("valence", -2.0, "node n1: valence -2.0 out of range [-1, 1]"),
        ("confidence", 1.5, "node n1: confidence 1.5 out of range [0, 1]"),
        ("trust", 2, "node n1: trust 2 out of range [0, 1]"),
    ],
)
def test_out_of_range_node_numbers_raise(field, value, message):
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1", **{field: value})])
    assert str(exc.value) == message


def test_non_finite_salience_raises():
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1", salience="high")])
    assert str(exc.value) == "node n1: salience must be a finite number, got 'high'"


def test_empty_valid_from_raises():
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1", valid_from="")])
    assert str(exc.value) == "node n1: valid_from must not be empty"


def test_missing_valid_from_without_now_raises():
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1")])
    assert str(exc.value) == (
        "node n1: valid_from missing; supply it or pass now= to export_graph"
    )


def test_missing_valid_from_with_now_uses_now():
    graph = export_graph([_node("n1")], now="2026-12-16T00:00:00Z")
    assert graph["nodes"][0]["valid_from"] == "2026-12-16T00:00:00Z"
    assert graph["nodes"][0]["created"] == "2026-12-16T00:00:00Z"


def test_duplicate_edge_id_raises():
    edge = {"id": "e1", "from": "n1", "to": "n2", "rel": "mentions",
            "weight": 0.5, "valid_from": "2026-12-01"}
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1"), _node("n2")], [edge, dict(edge)])
    assert str(exc.value) == "duplicate edge id e1"


def test_empty_edge_id_raises():
    edge = {"id": "", "from": "n1", "to": "n2", "rel": "mentions",
            "weight": 0.5, "valid_from": "2026-12-01"}
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1"), _node("n2")], [edge])
    assert str(exc.value) == "edge id must not be empty"


def test_dangling_endpoint_raises():
    edge = {"id": "e1", "from": "n1", "to": "ghost", "rel": "mentions",
            "weight": 0.5, "valid_from": "2026-12-01"}
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1")], [edge])
    assert str(exc.value) == "edge e1: unknown endpoint ghost"


def test_self_loop_raises():
    edge = {"id": "e1", "from": "n1", "to": "n1", "rel": "mentions",
            "weight": 0.5, "valid_from": "2026-12-01"}
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1")], [edge])
    assert str(exc.value) == "edge e1: self-loop on n1"


def test_edge_weight_out_of_range_raises():
    edge = {"id": "e1", "from": "n1", "to": "n2", "rel": "mentions",
            "weight": 1.5, "valid_from": "2026-12-01"}
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1"), _node("n2")], [edge])
    assert str(exc.value) == "edge e1: weight 1.5 out of range [0, 1]"


def test_edge_empty_valid_from_raises():
    edge = {"id": "e1", "from": "n1", "to": "n2", "rel": "mentions",
            "weight": 0.5, "valid_from": "  "}
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1"), _node("n2")], [edge])
    assert str(exc.value) == "edge e1: valid_from must not be empty"


def test_edge_missing_rel_raises():
    edge = {"id": "e1", "from": "n1", "to": "n2", "weight": 0.5,
            "valid_from": "2026-12-01"}
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n1"), _node("n2")], [edge])
    assert str(exc.value) == "edge e1: rel missing; supply rel or kind"


def test_edge_missing_endpoint_raises():
    edge = {"id": "e1", "to": "n2", "rel": "mentions", "weight": 0.5,
            "valid_from": "2026-12-01"}
    with pytest.raises(ValueError) as exc:
        export_graph([_node("n2")], [edge])
    assert str(exc.value) == "edge e1: from must not be empty"


# --- Relation objects and documented defaults ----------------------------------


def test_relation_object_maps_to_the_crate_edge_schema():
    """A memory_graph.Relation becomes an edge with a deterministic derived id;
    the closed validity window is retained."""
    nodes = [_node("mem_0417", valid_from="2026-11-20"), _node("mem_0296", valid_from="2026-11-20")]
    relation = Relation(
        src_id="mem_0417",
        dst_id="mem_0296",
        kind="supersedes",
        weight=0.9,
        valid_from="2026-11-20",
        invalid_at="2026-12-02",
    )
    graph = export_graph(nodes, [relation])
    (edge,) = graph["edges"]
    assert edge == {
        "id": "rel:mem_0417->mem_0296:supersedes",
        "from": "mem_0417",
        "to": "mem_0296",
        "rel": "supersedes",
        "weight": 0.9,
        "valid_from": "2026-11-20",
        "invalid_at": "2026-12-02",
    }


def test_relation_int_endpoints_become_string_ids():
    """memory_graph encodes int ids; the crate needs strings, so they stringify."""
    nodes = [_node("7", valid_from="2026-12-01"), _node("8", valid_from="2026-12-01")]
    relation = Relation(src_id=7, dst_id=8, kind="mentions", valid_from="2026-12-01")
    graph = export_graph(nodes, [relation])
    assert (graph["edges"][0]["from"], graph["edges"][0]["to"]) == ("7", "8")


def test_relation_without_valid_from_uses_now():
    nodes = [_node("a"), _node("b")]
    relation = Relation(src_id="a", dst_id="b", kind="precedes")
    graph = export_graph(nodes, [relation], now="2026-12-16T00:00:00Z")
    assert graph["edges"][0]["valid_from"] == "2026-12-16T00:00:00Z"
    assert graph["edges"][0]["weight"] == 0.5  # memory_graph's DEFAULT_WEIGHT


def test_observation_object_and_mapping_export_identically():
    """The same record as an Observation and as a mapping export the same node."""
    observation = Observation(
        id="obs1",
        title="Title",
        content="Content",
        tags=("a", "b"),
        valid_from="2026-12-01",
        salience=0.4,
        valence=-0.2,
    )
    mapping = {
        "id": "obs1",
        "title": "Title",
        "content": "Content",
        "tags": ["a", "b"],
        "valid_from": "2026-12-01",
        "salience": 0.4,
        "valence": -0.2,
    }
    assert export_graph([observation]) == export_graph([mapping])


def test_observation_defaults_validate_in_the_crate():
    """Documented defaults for absent optional values."""
    observation = Observation(id="obs1", title="Title", content="Content")
    (node,) = export_graph([observation], now="2026-12-16T00:00:00Z")["nodes"]
    assert node["kind"] == "semantic"
    assert node["layer"] == "L2"
    assert node["state"] == "current"
    assert node["confidence"] == 0.5
    assert node["salience"] == 0.0
    assert node["valence"] == 0.0
    assert node["tags"] == []
    assert node["history"] == []
    assert node["valid_from"] == "2026-12-16T00:00:00Z"
    assert node["created"] == "2026-12-16T00:00:00Z"
    # The crate's closed vocabularies and ranges hold.
    assert node["kind"] in KINDS and node["layer"] in LAYERS
    assert node["state"] in STATES


def test_crate_fields_pass_through_from_mappings():
    """Every optional crate field a mapping carries is exported unchanged."""
    mapping = _node(
        "n1",
        kind="episodic",
        layer="L4",
        state="flagged",
        salience=0.3,
        valence=-0.1,
        confidence=0.7,
        trust=0.6,
        scope={"project": "ai_suite", "agent": "pi", "user": "javitxy",
               "visibility": "local"},
        valid_from="2026-12-01",
        invalid_at="2026-12-10",
        created="2026-12-01T08:00:00Z",
        source_path="~/.engram/engram.db#obs/n1",
        hash="sha256:deadbeef",
        ingested_at="2026-12-01T08:01:00Z",
        recorded_via="mem_save",
        tags=["x"],
        history=["2026-12-10: marked for review"],
    )
    (node,) = export_graph([mapping])["nodes"]
    assert node == mapping


# --- purity ---------------------------------------------------------------------


def test_empty_inputs_export_an_empty_document():
    assert export_graph([]) == {"schema": SCHEMA_ID, "nodes": [], "edges": []}
    assert export_graph([], [])["edges"] == []


def test_inputs_are_never_mutated(fixture_doc):
    nodes = copy.deepcopy(fixture_doc["nodes"])
    edges = copy.deepcopy(fixture_doc["edges"])
    observations = [
        Observation(id=f"obs{i}", title=f"t{i}", content=f"c{i}",
                    valid_from="2026-12-01")
        for i in range(3)
    ]
    relations = [Relation(src_id="obs0", dst_id="obs1", kind="mentions",
                          valid_from="2026-12-01")]
    nodes_snapshot = copy.deepcopy(nodes)
    edges_snapshot = copy.deepcopy(edges)
    relations_snapshot = copy.deepcopy(relations)
    export_graph(nodes + observations, edges + relations)
    assert nodes == nodes_snapshot
    assert edges == edges_snapshot
    assert relations == relations_snapshot


# --- serialization and write_graph ----------------------------------------------


def test_graph_to_json_is_deterministic_text():
    nodes = [_node("n1", valid_from="2026-12-01"), _node("n2", valid_from="2026-12-01")]
    text = graph_to_json(nodes)
    assert json.loads(text) == export_graph(nodes)
    assert graph_to_json(nodes) == text
    assert text.endswith("\n")


def test_write_graph_is_stable_and_atomic(tmp_path):
    nodes = [_node("n1", valid_from="2026-12-01"), _node("n2", valid_from="2026-12-01")]
    first = tmp_path / "graph.json"
    second = tmp_path / "graph2.json"
    assert write_graph(first, nodes) == first
    assert write_graph(second, nodes) == second
    assert first.read_bytes() == second.read_bytes()
    assert write_graph(first, nodes).read_bytes() == first.read_bytes()
    assert not list(tmp_path.glob("*.tmp"))
    payload = json.loads(first.read_text(encoding="utf-8"))
    assert payload["schema"] == SCHEMA_ID
    assert [n["id"] for n in payload["nodes"]] == ["n1", "n2"]


def test_write_graph_leaves_no_file_on_validation_failure(tmp_path):
    target = tmp_path / "graph.json"
    with pytest.raises(ValueError):
        write_graph(target, [_node("n1"), _node("n1")])
    assert not target.exists()
    assert not list(tmp_path.glob("*.tmp"))


# --- stdlib-only and inert hygiene ------------------------------------------------


def test_module_imports_only_stdlib_and_reads_no_env():
    source = (REPO / "src" / "rhizoma" / "memory" / "memory_view_export.py").read_text(encoding="utf-8")
    allowed = {"json", "math", "os", "pathlib", "sys", "datetime", "typing"}
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= allowed, f"non-stdlib imports: {sorted(imported - allowed)}"
    assert "os.environ" not in source
    assert "getenv" not in source
    # Nothing on the retrieval path imports this module.
    for sibling in ("rhizoma/core/rhizoma_core.py",
                    "rhizoma/memory/memory_manager.py",
                    "rhizoma/memory/memory_stack.py"):
        path = REPO / "src" / sibling
        assert "memory_view_export" not in path.read_text(encoding="utf-8")


# --- the tiny CLI -------------------------------------------------------------------


def test_cli_round_trips_a_json_document(tmp_path):
    payload = {
        "nodes": [_node("n1", valid_from="2026-12-01"), _node("n2", valid_from="2026-12-01")],
        "edges": [{"id": "e1", "from": "n1", "to": "n2", "rel": "mentions",
                   "weight": 0.5, "valid_from": "2026-12-01"}],
    }
    source = tmp_path / "in.json"
    target = tmp_path / "out.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    result = subprocess.run(
        [sys.executable, "-m", "memory_view_export", str(source), str(target)],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    exported = json.loads(target.read_text(encoding="utf-8"))
    assert exported["schema"] == SCHEMA_ID
    assert [n["id"] for n in exported["nodes"]] == ["n1", "n2"]
    assert exported["edges"] == payload["edges"]


def test_cli_without_arguments_prints_usage(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    result = subprocess.run(
        [sys.executable, "-m", "memory_view_export"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert result.returncode == 2
    assert "usage" in result.stderr.lower()