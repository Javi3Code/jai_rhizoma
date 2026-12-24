"""A2A portable memory envelope: export, parse, merge (T49, S5).

Spec: ``odd/tasks/memory-os.md`` S5 -- envelopes carry scope, validity and
provenance; import validates loudly, with append-only/merge rules. The envelope
is a portable transport format, not authentication: scope metadata travels with
the records and the receiver must apply its own guard (``memory_scope_guard`` /
``candidate_store``) to enforce access.

Rules pinned here, and nothing else:

* closed envelope schema ``{"envelope_version": 1, "agent", "created_at",
  "scope"?, "records", "relations"}`` with loud ``ValueError`` messages and
  exact wording for every documented defect: unknown/missing version, missing
  or invalid agent/created_at, duplicate ids, out-of-range salience/valence/
  weight, unknown scope kinds/visibilities and unknown relation kinds, dangling
  relation endpoints (self-contained: endpoints must reference ids exported in
  the same envelope), malformed instants, non-string ids;
* ``created_at`` is required (pinned): ``None`` is a loud error, never an
  invented instant -- the envelope is a deterministic artifact;
* export is deterministic and canonically ordered (records by id, relations by
  effective id), validated before returning, never mutates its inputs, and
  drops nothing (unknown keys pass through untouched);
* ``Observation`` objects and mappings export identically; ``Relation`` objects
  export with the derived id ``rel:<src>-><dst>:<kind>`` and stringified
  endpoints;
* parse round-trips an exported document (export -> json -> parse equality);
* ``envelope_to_json``/``write_envelope`` are deterministic, atomic and
  debris-free, and validate before anything is written;
* merge is append-only and idempotent: identical records/relations are
  already-present, new ids are added, same-id-different-content is a conflict
  that keeps the local record and preserves the incoming record in the report
  (never lost, never overwritten), dangling endpoints raise before any merge
  change, counts are exact data, inputs are never mutated, and merging an
  envelope with itself adds nothing;
* the measured two-agent scenario: exact added/already-present/conflicting
  counts, zero duplicate ids, no incoming record lost, idempotent self-merge;
* stdlib-only and inert hygiene: only stdlib imports, no environment knob, and
  no other src module imports it;
* the restated vocabularies never drift from their source modules
  (``candidate_store``/``memory_graph``);
* the module is registered in ``pyproject.toml`` ``py-modules`` (pinned in
  ``tests/test_packaging.py``).
"""

import ast
import copy
import json
import os
import random
import sys
from pathlib import Path

import pytest

REPO = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import rhizoma.memory.memory_envelope as memory_envelope  # noqa: E402
from memory_envelope import (  # noqa: E402
    ENVELOPE_VERSION,
    RELATION_KINDS,
    SOURCE_KINDS,
    VISIBILITY_LEVELS,
    ConflictEntry,
    Envelope,
    MergeReport,
    envelope_to_json,
    export_envelope,
    merge_envelopes,
    parse_envelope,
    write_envelope,
)
from memory_graph import Relation  # noqa: E402
from memory_stack import Observation  # noqa: E402

AGENT = "alpha"
CREATED = "2026-12-17T00:00:00+00:00"


def _record(identifier, **extra):
    record = {"id": identifier, "title": f"t-{identifier}", "content": f"c-{identifier}"}
    record.update(extra)
    return record


def _relation(identifier, src, dst, kind="mentions", **extra):
    relation = {"id": identifier, "from": src, "to": dst, "kind": kind,
                "weight": 0.5, "valid_from": "2026-12-01"}
    relation.update(extra)
    return relation


def _envelope(records=(), relations=(), *, agent=AGENT, created_at=CREATED, scope=None):
    return export_envelope(
        records, relations, agent=agent, created_at=created_at, scope=scope
    )


# --- schema and export ----------------------------------------------------------


def test_export_builds_the_closed_schema():
    doc = _envelope(
        [_record("r1"), _record("r2")],
        [_relation("e1", "r1", "r2")],
    )
    assert set(doc) == {"envelope_version", "agent", "created_at", "records", "relations"}
    assert doc["envelope_version"] == ENVELOPE_VERSION == 1
    assert doc["agent"] == AGENT
    assert doc["created_at"] == CREATED
    assert len(doc["records"]) == 2
    assert len(doc["relations"]) == 1


def test_empty_inputs_export_an_empty_envelope():
    doc = _envelope([], [])
    assert doc["records"] == []
    assert doc["relations"] == []
    assert doc["envelope_version"] == 1
    # Empty inputs are allowed: the envelope is still a valid document.
    assert parse_envelope(doc).records == ()


def test_records_carry_every_documented_field():
    """Observation-like fields plus scope, validity and provenance all travel."""
    record = _record(
        "r1",
        source="memory-manager",
        tags=["a", "b"],
        valid_from="2026-12-01",
        invalid_at="2026-12-10",
        salience=0.7,
        valence=-0.3,
        scope={"project": "ai_suite", "agent": "pi", "visibility": "shared"},
        provenance={"ledger": "T46", "item_id": "r1"},
    )
    (exported,) = _envelope([record])["records"]
    assert exported == record
    # Defaults land on the normalized shape when fields are absent.
    (bare,) = _envelope([_record("r2")])["records"]
    assert bare == {
        "id": "r2", "title": "t-r2", "content": "c-r2",
        "source": "", "tags": [], "salience": 0.0, "valence": 0.0,
    }


def test_unknown_record_and_relation_keys_pass_through_untouched():
    """Nothing is ever silently dropped: unknown keys travel with the record."""
    record = _record("r1", custom_field={"x": 1})
    relation = _relation("e1", "r1", "r2", custom_note="kept")
    doc = _envelope([record, _record("r2")], [relation])
    assert doc["records"][0]["custom_field"] == {"x": 1}
    assert doc["relations"][0]["custom_note"] == "kept"


def test_scope_travels_with_the_envelope_and_with_records():
    doc = _envelope(
        [_record("r1", scope={"agent": "pi"})],
        scope={"project": "ai_suite", "kind": "project"},
    )
    assert doc["scope"] == {"project": "ai_suite", "kind": "project"}
    assert doc["records"][0]["scope"] == {"agent": "pi"}
    parsed = parse_envelope(doc)
    assert parsed.scope == {"project": "ai_suite", "kind": "project"}
    assert parsed.records[0]["scope"] == {"agent": "pi"}


# --- deterministic ordering -------------------------------------------------------


def test_canonical_ordering_records_by_id_relations_by_effective_id():
    doc = _envelope(
        [_record("r3"), _record("r1"), _record("r2")],
        [
            _relation("e2", "r1", "r2"),
            _relation("e1", "r2", "r3"),
        ],
    )
    assert [r["id"] for r in doc["records"]] == ["r1", "r2", "r3"]
    assert [r["id"] for r in doc["relations"]] == ["e1", "e2"]
    # Relations without an explicit id derive rel:<src>-><dst>:<kind> and sort by it.
    doc2 = _envelope(
        [_record("a"), _record("b"), _record("c")],
        [
            {"from": "c", "to": "a", "kind": "mentions", "weight": 0.5},
            {"from": "a", "to": "b", "kind": "mentions", "weight": 0.5},
        ],
    )
    assert [r["id"] for r in doc2["relations"]] == [
        "rel:a->b:mentions", "rel:c->a:mentions"
    ]


def test_ordering_is_independent_of_input_permutation():
    records = [_record(f"r{i}") for i in range(6)]
    relations = [
        _relation("e1", "r0", "r1"),
        _relation("e2", "r1", "r2"),
        _relation("e3", "r2", "r3"),
    ]
    base = _envelope(records, relations)
    rng = random.Random(49)
    for _ in range(8):
        shuffled_records = list(records)
        shuffled_relations = list(relations)
        rng.shuffle(shuffled_records)
        rng.shuffle(shuffled_relations)
        assert _envelope(shuffled_records, shuffled_relations) == base


def test_export_is_deterministic_bytes():
    records = [_record("r1"), _record("r2")]
    relations = [_relation("e1", "r1", "r2")]
    first = envelope_to_json(_envelope(records, relations))
    second = envelope_to_json(_envelope(records, relations))
    assert first == second
    assert first.endswith("\n")
    assert json.loads(first) == _envelope(records, relations)


# --- validation: exact documented messages ---------------------------------------


def test_unknown_envelope_version_raises():
    doc = _envelope([_record("r1")])
    doc["envelope_version"] = 2
    with pytest.raises(ValueError) as exc:
        parse_envelope(doc)
    assert str(exc.value) == (
        "envelope: envelope_version 2 unsupported; this build reads version 1"
    )


def test_missing_envelope_version_raises():
    doc = _envelope([_record("r1")])
    del doc["envelope_version"]
    with pytest.raises(ValueError) as exc:
        parse_envelope(doc)
    assert str(exc.value) == (
        "envelope: envelope_version missing; this build reads version 1"
    )


def test_missing_agent_raises():
    with pytest.raises(ValueError) as exc:
        export_envelope([_record("r1")], agent=None, created_at=CREATED)
    assert str(exc.value) == (
        f"envelope: agent must be a non-empty string, got {None!r}"
    )


def test_non_string_agent_raises():
    with pytest.raises(ValueError) as exc:
        export_envelope([], agent=5, created_at=CREATED)
    assert str(exc.value) == (
        f"envelope: agent must be a non-empty string, got {5!r}"
    )


def test_empty_agent_raises():
    with pytest.raises(ValueError) as exc:
        export_envelope([], agent="  ", created_at=CREATED)
    assert str(exc.value) == "envelope: agent must not be empty"


def test_missing_created_at_raises_loudly():
    """Pinned policy: created_at is required -- an invented instant is a lie."""
    with pytest.raises(ValueError) as exc:
        export_envelope([_record("r1")], agent=AGENT, created_at=None)
    assert str(exc.value) == "envelope: created_at is required"


def test_empty_created_at_raises():
    with pytest.raises(ValueError) as exc:
        export_envelope([], agent=AGENT, created_at="")
    assert str(exc.value) == "envelope: created_at must not be empty"


def test_non_string_created_at_raises():
    with pytest.raises(ValueError) as exc:
        export_envelope([], agent=AGENT, created_at=12345)
    assert str(exc.value) == (
        f"envelope: created_at must be a string, got {12345!r}"
    )


def test_malformed_created_at_raises():
    with pytest.raises(ValueError) as exc:
        export_envelope([], agent=AGENT, created_at="not-a-date")
    assert str(exc.value) == (
        "envelope: created_at must be an ISO-8601 instant, got 'not-a-date'"
    )


def test_duplicate_record_id_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1"), _record("r1")])
    assert str(exc.value) == "duplicate record id r1"


def test_non_string_record_id_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record(5)])
    assert str(exc.value) == "record id must be a non-empty string, got 5"


def test_empty_record_id_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("")])
    assert str(exc.value) == "record id must not be empty"


def test_missing_title_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([{"id": "r1", "content": "c"}])
    assert str(exc.value) == "record r1: title is required"


def test_missing_content_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([{"id": "r1", "title": "t"}])
    assert str(exc.value) == "record r1: content is required"


def test_non_string_title_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([{"id": "r1", "title": 5, "content": "c"}])
    assert str(exc.value) == "record r1: title must be a string, got 5"


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("salience", 1.5, "record r1: salience 1.5 out of range [0, 1]"),
        ("valence", -2.0, "record r1: valence -2.0 out of range [-1, 1]"),
    ],
)
def test_out_of_range_record_numbers_raise(field, value, message):
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1", **{field: value})])
    assert str(exc.value) == message


def test_non_finite_salience_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1", salience="high")])
    assert str(exc.value) == (
        "record r1: salience must be a finite number, got 'high'"
    )


def test_malformed_valid_from_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1", valid_from="yesterday")])
    assert str(exc.value) == (
        "record r1: valid_from must be an ISO-8601 instant, got 'yesterday'"
    )


def test_blank_invalid_at_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1", invalid_at="  ")])
    assert str(exc.value) == "record r1: invalid_at must not be empty"


def test_non_string_instant_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1", valid_from=42)])
    assert str(exc.value) == "record r1: valid_from must be a string, got 42"


def test_open_validity_window_omits_absent_instants():
    """Absent valid_from/invalid_at mean an open window and stay absent."""
    (exported,) = _envelope([_record("r1")])["records"]
    assert "valid_from" not in exported
    assert "invalid_at" not in exported


def test_duplicate_relation_id_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1"), _record("r2")], [_relation("e1", "r1", "r2"), _relation("e1", "r2", "r1")])
    assert str(exc.value) == "duplicate relation id e1"


def test_non_string_relation_id_raises():
    relation = _relation(5, "r1", "r2")
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1"), _record("r2")], [relation])
    assert str(exc.value) == "relation id must be a non-empty string, got 5"


def test_empty_relation_id_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1"), _record("r2")], [_relation("", "r1", "r2")])
    assert str(exc.value) == "relation id must not be empty"


def test_missing_relation_endpoint_raises():
    relation = {"id": "e1", "to": "r2", "kind": "mentions", "weight": 0.5}
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1"), _record("r2")], [relation])
    assert str(exc.value) == "relation e1: from must not be empty"


def test_non_string_relation_endpoint_raises():
    relation = _relation("e1", 5, "r2")
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1"), _record("r2")], [relation])
    assert str(exc.value) == "relation e1: from must be a non-empty string, got 5"


def test_missing_relation_kind_raises():
    relation = {"id": "e1", "from": "r1", "to": "r2", "weight": 0.5}
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1"), _record("r2")], [relation])
    assert str(exc.value) == "relation e1: kind is required"


def test_unknown_relation_kind_raises():
    relation = _relation("e1", "r1", "r2", kind="alien")
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1"), _record("r2")], [relation])
    assert str(exc.value) == (
        "unknown relation kind 'alien'; expected one of "
        "mentions, about_person, in_project, precedes, supersedes, "
        "contradicts, consolidated_into"
    )


def test_relation_weight_out_of_range_raises():
    relation = _relation("e1", "r1", "r2", weight=1.5)
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1"), _record("r2")], [relation])
    assert str(exc.value) == "relation e1: weight 1.5 out of range [0, 1]"


def test_dangling_relation_endpoint_raises():
    """Pinned policy: endpoints must reference ids exported in the same envelope."""
    relation = _relation("e1", "r1", "ghost")
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1")], [relation])
    assert str(exc.value) == "relation e1: unknown endpoint ghost"


def test_self_loop_raises():
    relation = _relation("e1", "r1", "r1")
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1")], [relation])
    assert str(exc.value) == "relation e1: self-loop on r1"


def test_unknown_scope_kind_raises():
    """The scope vocabulary is the repository's own (candidate_store)."""
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1")], scope={"kind": "alien"})
    assert str(exc.value) == (
        "unknown scope kind 'alien'; expected one of 'personal', 'project', "
        "'technical', 'documentation', 'conversation', 'agent', 'external'"
    )


def test_unknown_record_scope_visibility_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1", scope={"visibility": "secret"})])
    assert str(exc.value) == (
        "unknown scope visibility 'secret'; expected one of 'private', "
        "'shared', 'public'"
    )


def test_non_mapping_scope_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([], scope="ai_suite")
    assert str(exc.value) == "envelope: scope must be a mapping, got 'str'"


def test_non_mapping_record_scope_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1", scope=5)])
    assert str(exc.value) == "record r1: scope must be a mapping, got 'int'"


def test_non_mapping_provenance_raises():
    with pytest.raises(ValueError) as exc:
        _envelope([_record("r1", provenance="ledger-T46")])
    assert str(exc.value) == "record r1: provenance must be a mapping, got 'str'"


def test_parse_rejects_a_non_object_document():
    with pytest.raises(ValueError) as exc:
        parse_envelope([_record("r1")])
    assert str(exc.value) == "envelope document must be a JSON object, got 'list'"


def test_parse_rejects_missing_records_section():
    doc = _envelope([])
    del doc["records"]
    with pytest.raises(ValueError) as exc:
        parse_envelope(doc)
    assert str(exc.value) == "envelope: records section missing"


def test_parse_rejects_missing_relations_section():
    doc = _envelope([])
    del doc["relations"]
    with pytest.raises(ValueError) as exc:
        parse_envelope(doc)
    assert str(exc.value) == "envelope: relations section missing"


def test_parse_rejects_non_array_sections():
    doc = _envelope([])
    doc["records"] = {}
    with pytest.raises(ValueError) as exc:
        parse_envelope(doc)
    assert str(exc.value) == "envelope: records must be an array, got 'dict'"


def test_parse_rejects_non_mapping_records():
    doc = _envelope([])
    doc["records"] = ["not-a-record"]
    with pytest.raises(ValueError) as exc:
        parse_envelope(doc)
    assert str(exc.value) == (
        "record must be a mapping or an Observation-like object, got 'str'"
    )


# --- Observation and Relation objects --------------------------------------------


def test_observation_object_and_mapping_export_identically():
    observation = Observation(
        id="obs1",
        title="Title",
        content="Content",
        source="memory-manager",
        tags=("a", "b"),
        valid_from="2026-12-01",
        salience=0.4,
        valence=-0.2,
    )
    mapping = {
        "id": "obs1",
        "title": "Title",
        "content": "Content",
        "source": "memory-manager",
        "tags": ["a", "b"],
        "valid_from": "2026-12-01",
        "salience": 0.4,
        "valence": -0.2,
    }
    assert _envelope([observation]) == _envelope([mapping])


def test_observation_validates_affective_metadata_through_the_envelope():
    with pytest.raises(ValueError) as exc:
        _envelope([Observation(id="o", title="t", content="c", salience=2.0)])
    assert str(exc.value) == "Observation salience must be within [0.0, 1.0], got 2.0"


def test_relation_object_exports_with_derived_id_and_string_endpoints():
    nodes = [_record("mem_1"), _record("mem_2")]
    relation = Relation(
        src_id="mem_1",
        dst_id="mem_2",
        kind="supersedes",
        weight=0.9,
        valid_from="2026-11-20",
        invalid_at="2026-12-02",
    )
    doc = _envelope(nodes, [relation])
    (exported,) = doc["relations"]
    assert exported == {
        "id": "rel:mem_1->mem_2:supersedes",
        "from": "mem_1",
        "to": "mem_2",
        "kind": "supersedes",
        "weight": 0.9,
        "valid_from": "2026-11-20",
        "invalid_at": "2026-12-02",
    }


def test_relation_int_endpoints_become_string_ids():
    doc = _envelope(
        [_record("7"), _record("8")],
        [Relation(src_id=7, dst_id=8, kind="mentions", valid_from="2026-12-01")],
    )
    (exported,) = doc["relations"]
    assert (exported["from"], exported["to"]) == ("7", "8")
    assert exported["id"] == "rel:7->8:mentions"
    assert exported["weight"] == 0.5  # memory_graph's DEFAULT_WEIGHT


# --- parse round-trip --------------------------------------------------------------


def test_parse_round_trips_an_exported_document():
    doc = _envelope(
        [_record("r1", salience=0.3, scope={"agent": "pi"}), _record("r2")],
        [_relation("e1", "r1", "r2")],
        scope={"project": "ai_suite"},
    )
    parsed = parse_envelope(doc)
    assert isinstance(parsed, Envelope)
    assert parsed.envelope_version == 1
    assert parsed.agent == AGENT
    assert parsed.created_at == CREATED
    assert parsed.scope == {"project": "ai_suite"}
    assert parsed.records == tuple(doc["records"])
    assert parsed.relations == tuple(doc["relations"])


def test_parse_round_trips_through_json_text():
    doc = _envelope([_record("r1"), _record("r2")], [_relation("e1", "r1", "r2")])
    text = envelope_to_json(doc)
    reparsed = parse_envelope(json.loads(text))
    assert reparsed == parse_envelope(doc)
    assert envelope_to_json(reparsed) == text


def test_envelope_to_json_accepts_parsed_envelopes():
    parsed = parse_envelope(_envelope([_record("r1")]))
    assert json.loads(envelope_to_json(parsed))["agent"] == AGENT


# --- write_envelope ------------------------------------------------------------------


def test_write_envelope_is_stable_atomic_and_debris_free(tmp_path):
    doc = _envelope([_record("r1"), _record("r2")])
    first = tmp_path / "envelope.json"
    second = tmp_path / "envelope2.json"
    assert write_envelope(first, doc) == first
    assert write_envelope(second, doc) == second
    assert first.read_bytes() == second.read_bytes()
    assert write_envelope(first, doc).read_bytes() == first.read_bytes()
    assert not list(tmp_path.glob("*.tmp"))
    payload = json.loads(first.read_text(encoding="utf-8"))
    assert payload["envelope_version"] == 1
    assert [r["id"] for r in payload["records"]] == ["r1", "r2"]


def test_write_envelope_leaves_no_file_on_validation_failure(tmp_path):
    target = tmp_path / "envelope.json"
    with pytest.raises(ValueError):
        write_envelope(target, _envelope([_record("r1"), _record("r1")]))
    assert not target.exists()
    assert not list(tmp_path.glob("*.tmp"))


# --- merge rules ----------------------------------------------------------------------


def _two_agent_envelopes():
    """The measured scenario: two agents with overlapping ids.

    Local (alpha): r1 (shared), r2 (local content), r3 (local only);
    e1 (shared), e2 (local tuple), e3 (local only).
    Incoming (beta) is self-contained (its relations reference only its own
    records): r1 (identical), r2 (conflicting content), r4 + r5 (new);
    e1 (identical), e2 (same id, different tuple: r1 -> r4, weight 0.4),
    e4 (new, r4 -> r5).
    """
    local = _envelope(
        [_record("r1", salience=0.5), _record("r2"), _record("r3")],
        [
            _relation("e1", "r1", "r2"),
            _relation("e2", "r1", "r3", weight=0.9),
            _relation("e3", "r2", "r3"),
        ],
        agent="alpha",
    )
    incoming = _envelope(
        [
            _record("r1", salience=0.5),  # identical
            _record("r2", content="c-r2-beta"),  # conflicting
            _record("r4"),  # new
            _record("r5"),  # new
        ],
        [
            _relation("e1", "r1", "r2"),  # identical
            _relation("e2", "r1", "r4", weight=0.4),  # same id, different tuple
            _relation("e4", "r4", "r5"),  # new
        ],
        agent="beta",
    )
    return local, incoming


def test_merge_scenario_counts_are_exact():
    local, incoming = _two_agent_envelopes()
    report = merge_envelopes(parse_envelope(local), parse_envelope(incoming))
    assert isinstance(report, MergeReport)
    assert report.added_records == 2  # r4, r5
    assert report.already_present_records == 1  # r1
    assert report.conflicting_records == 1  # r2
    assert report.added_relations == 1  # e4
    assert report.already_present_relations == 1  # e1
    assert report.conflicting_relations == 1  # e2


def test_merge_scenario_has_no_duplicate_ids_and_loses_nothing():
    local, incoming = _two_agent_envelopes()
    report = merge_envelopes(parse_envelope(local), parse_envelope(incoming))
    record_ids = [r["id"] for r in report.records]
    relation_ids = [r["id"] for r in report.relations]
    assert len(record_ids) == len(set(record_ids)) == 5
    assert record_ids == ["r1", "r2", "r3", "r4", "r5"]
    assert len(relation_ids) == len(set(relation_ids)) == 4
    assert relation_ids == ["e1", "e2", "e3", "e4"]
    # The local r2 wins (kept local); the incoming r2 is preserved, not lost.
    local_r2 = next(r for r in report.records if r["id"] == "r2")
    assert local_r2["content"] == "c-r2"
    # The local e2 wins (kept local); the incoming e2 is preserved, not lost.
    local_e2 = next(r for r in report.relations if r["id"] == "e2")
    assert local_e2["to"] == "r3"
    assert local_e2["weight"] == 0.9
    record_conflicts = [c for c in report.conflicts if c.kind == "record"]
    assert len(record_conflicts) == 1
    assert record_conflicts[0].id == "r2"
    assert record_conflicts[0].incoming["content"] == "c-r2-beta"
    relation_conflicts = [c for c in report.conflicts if c.kind == "relation"]
    assert len(relation_conflicts) == 1
    assert relation_conflicts[0].id == "e2"
    assert relation_conflicts[0].incoming["to"] == "r4"
    assert relation_conflicts[0].incoming["weight"] == 0.4


def test_merge_scenario_merged_content_is_deterministic():
    local, incoming = _two_agent_envelopes()
    first = merge_envelopes(parse_envelope(local), parse_envelope(incoming))
    second = merge_envelopes(parse_envelope(local), parse_envelope(incoming))
    assert first == second


def test_merge_self_is_idempotent():
    local, _ = _two_agent_envelopes()
    env = parse_envelope(local)
    report = merge_envelopes(env, env)
    assert report.added_records == 0
    assert report.added_relations == 0
    assert report.conflicting_records == 0
    assert report.conflicting_relations == 0
    assert report.already_present_records == 3
    assert report.already_present_relations == 3
    assert report.conflicts == ()
    assert report.records == env.records
    assert report.relations == env.relations


def test_merge_empty_envelopes_is_a_no_op():
    empty = parse_envelope(_envelope([], []))
    report = merge_envelopes(empty, empty)
    assert report.added_records == 0
    assert report.already_present_records == 0
    assert report.conflicting_records == 0
    assert report.records == ()
    assert report.relations == ()


def test_merge_new_ids_are_added_and_identical_ids_are_already_present():
    local = parse_envelope(_envelope([_record("r1")]))
    incoming = parse_envelope(_envelope([_record("r1"), _record("r2")]))
    report = merge_envelopes(local, incoming)
    assert report.added_records == 1
    assert report.already_present_records == 1
    assert [r["id"] for r in report.records] == ["r1", "r2"]


def test_merge_conflict_keeps_local_and_reports_incoming():
    local = parse_envelope(_envelope([_record("r1", content="local")]))
    incoming = parse_envelope(_envelope([_record("r1", content="incoming")]))
    report = merge_envelopes(local, incoming)
    assert report.conflicting_records == 1
    assert report.added_records == 0
    assert report.records[0]["content"] == "local"
    (conflict,) = report.conflicts
    assert conflict.kind == "record"
    assert conflict.id == "r1"
    assert conflict.incoming["content"] == "incoming"


def test_merge_relation_conflict_same_id_different_tuple():
    local = parse_envelope(
        _envelope([_record("a"), _record("b")], [_relation("e1", "a", "b", weight=0.9)])
    )
    incoming = parse_envelope(
        _envelope([_record("a"), _record("b")], [_relation("e1", "a", "b", weight=0.1)])
    )
    report = merge_envelopes(local, incoming)
    assert report.conflicting_relations == 1
    assert report.added_relations == 0
    assert report.relations[0]["weight"] == 0.9
    (conflict,) = report.conflicts
    assert conflict.kind == "relation"
    assert conflict.incoming["weight"] == 0.1


def test_merge_relation_identical_is_already_present():
    local = parse_envelope(
        _envelope([_record("a"), _record("b")], [_relation("e1", "a", "b")])
    )
    incoming = parse_envelope(
        _envelope([_record("a"), _record("b")], [_relation("e1", "a", "b")])
    )
    report = merge_envelopes(local, incoming)
    assert report.already_present_relations == 1
    assert report.added_relations == 0
    assert report.conflicting_relations == 0


def test_merge_dangling_endpoint_raises_before_any_change():
    """A hand-constructed Envelope with a dangling endpoint is refused loudly.

    The envelope boundary re-validates what it is given, so an envelope that
    bypassed ``parse_envelope`` (a directly constructed frozen ``Envelope``)
    still cannot smuggle a relation whose endpoint resolves nowhere.
    """
    local = parse_envelope(_envelope([_record("r1")]))
    incoming = Envelope(
        envelope_version=1,
        agent="beta",
        created_at=CREATED,
        scope=None,
        records=(_record("r2"),),
        relations=(_relation("e1", "ghost", "r2"),),
    )
    with pytest.raises(ValueError) as exc:
        merge_envelopes(local, incoming)
    assert str(exc.value) == "relation e1: unknown endpoint ghost"


def test_merge_accepts_mapping_documents():
    local = _envelope([_record("r1")])
    incoming = _envelope([_record("r2")])
    report = merge_envelopes(local, incoming)  # raw dicts, coerced by parse
    assert report.added_records == 1


def test_merge_rejects_non_envelope_inputs():
    with pytest.raises(ValueError) as exc:
        merge_envelopes("not-an-envelope", _envelope([]))
    assert str(exc.value) == "expected an Envelope or a mapping, got 'str'"


def test_merge_never_mutates_its_inputs():
    local, incoming = _two_agent_envelopes()
    local_env = parse_envelope(local)
    incoming_env = parse_envelope(incoming)
    local_snapshot = copy.deepcopy(local)
    incoming_snapshot = copy.deepcopy(incoming)
    merge_envelopes(local_env, incoming_env)
    assert envelope_to_json(local_env) == json.dumps(
        local_snapshot, indent=2, sort_keys=True, ensure_ascii=False
    ) + "\n"
    assert envelope_to_json(incoming_env) == json.dumps(
        incoming_snapshot, indent=2, sort_keys=True, ensure_ascii=False
    ) + "\n"


# --- stdlib-only and inert hygiene ---------------------------------------------------


def test_module_imports_only_stdlib_and_reads_no_env():
    source = (REPO / "src" / "rhizoma" / "memory" / "memory_envelope.py").read_text(encoding="utf-8")
    allowed = {"dataclasses", "datetime", "json", "math", "pathlib", "typing"}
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


def test_no_src_module_imports_the_envelope():
    """Inert by default: nothing on the retrieval path pulls this in.

    rhizoma_cli.py is exempt: it is the explicit product CLI wrapper
    (odd/tasks/rhizoma-rebrand.md T1), not the retrieval path -- it imports this
    module only when an operator runs `rhiz envelope`, so the default wiring
    stays inert.
    """
    src_dir = REPO / "src"
    for path in sorted(src_dir.glob("*.py")):
        if path.stem in ("memory_envelope", "rhizoma_cli"):
            continue
        assert "memory_envelope" not in path.read_text(encoding="utf-8"), path


def test_restated_vocabularies_never_drift():
    """The stdlib-only restatements must match their source modules exactly."""
    import candidate_store
    import rhizoma.memory.memory_graph as memory_graph

    assert SOURCE_KINDS == candidate_store.SOURCE_KINDS
    assert VISIBILITY_LEVELS == candidate_store.VISIBILITY_LEVELS
    assert RELATION_KINDS == memory_graph.RELATION_KINDS
    assert memory_envelope.DEFAULT_WEIGHT == memory_graph.DEFAULT_WEIGHT


def test_conflict_entry_is_frozen_data():
    entry = ConflictEntry(kind="record", id="r1", incoming={"id": "r1"})
    with pytest.raises(Exception):
        entry.id = "r2"  # frozen dataclass refuses assignment
