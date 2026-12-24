"""Deterministic migration adapter: external record shapes -> canonical rows.

Spec: ``odd/tasks/memory-migration.md`` T1 (S1).

The rules these tests pin, and nothing else:

* ``adapt_record`` maps the external key aliases (content/text/body,
  title/name, tags/labels, created_at/timestamp, source/origin) onto the
  canonical ``Observation``/LocalStore fields (id, title, content, source,
  tags tuple, valid_from, salience, valence) and collects everything else
  into a ``metadata`` dict;
* tags are normalized to the canonical slugs (``candidate_store``'s
  ``normalize_tag_slug``), deduplicated in order, empty slugs skipped;
* a record with no content is refused with the typed
  ``MissingContentError``; unknown keys never raise;
* the function is pure and deterministic: the same input twice yields the
  same output, byte for byte;
* ``adapt_batch`` collapses near-duplicate paraphrases via ``dedup`` and
  marks the superseded records for invalidation (an ``invalidated`` list
  carrying the record and its ``superseded_by``), never deleting them;
* within a duplication group the newer ``valid_from`` survives, ties going
  to the later arrival, so two runs cannot disagree.

Every test is in-process: no network, no store, no clock, no files.
"""

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

import rhizoma.memory.memory_migration as memory_migration  # noqa: E402
from memory_migration import (  # noqa: E402
    MissingContentError,
    adapt_batch,
    adapt_record,
)


# --------------------------------------------------------------------------
# adapt_record: field mapping
# --------------------------------------------------------------------------


def test_maps_english_aliases_to_canonical_fields():
    raw = {
        "id": "ext-1",
        "title": "Server restart",
        "content": "The server restarts the cache nightly.",
        "source": "openmemory",
        "tags": ["ops", "cache"],
        "created_at": "2026-01-02T03:04:05Z",
        "salience": 0.7,
        "valence": -0.2,
    }
    out = adapt_record(raw)
    assert out["id"] == "ext-1"
    assert out["title"] == "Server restart"
    assert out["content"] == "The server restarts the cache nightly."
    assert out["source"] == "openmemory"
    assert out["tags"] == ("ops", "cache")
    assert out["valid_from"] == "2026-01-02T03:04:05Z"
    assert out["salience"] == 0.7
    assert out["valence"] == -0.2
    assert isinstance(out["tags"], tuple)


def test_maps_external_aliases_text_body_name_labels_timestamp_origin():
    raw = {
        "name": "Nota",
        "text": "Contenido de la nota.",
        "labels": "proj-x",
        "timestamp": "2026-02-01",
        "origin": "obsidian",
    }
    out = adapt_record(raw)
    assert out["title"] == "Nota"
    assert out["content"] == "Contenido de la nota."
    assert out["tags"] == ("proj-x",)
    assert out["valid_from"] == "2026-02-01"
    assert out["source"] == "obsidian"


def test_body_alias_and_defaults():
    out = adapt_record({"body": "solo cuerpo"})
    assert out["content"] == "solo cuerpo"
    assert out["source"] == ""
    assert out["tags"] == ()
    assert out["valid_from"] is None
    assert out["salience"] == 0.0
    assert out["valence"] == 0.0
    # title defaults to the id when no title/name is given
    assert out["title"] == out["id"]
    assert out["id"]  # a deterministic id was derived


def test_extra_keys_ride_into_metadata_and_never_raise():
    raw = {
        "content": "algo",
        "type": "fact",
        "kind": "episodic",
        "scope": "project",
        "project": "ai_suite",
        "unknown_future_key": {"nested": [1, 2]},
    }
    out = adapt_record(raw)
    assert out["metadata"]["type"] == "fact"
    assert out["metadata"]["kind"] == "episodic"
    assert out["metadata"]["scope"] == "project"
    assert out["metadata"]["project"] == "ai_suite"
    assert out["metadata"]["unknown_future_key"] == {"nested": [1, 2]}
    # consumed aliases do not leak into metadata
    for consumed in ("content", "body", "text", "title", "name", "id",
                     "source", "origin", "tags", "labels", "created_at",
                     "timestamp", "salience", "valence"):
        assert consumed not in out["metadata"]


def test_missing_id_is_derived_deterministically_from_content():
    a = adapt_record({"content": "mismo contenido"})
    b = adapt_record({"content": "mismo contenido"})
    c = adapt_record({"content": "otro contenido"})
    assert a["id"] == b["id"]
    assert a["id"] != c["id"]


def test_salience_and_valence_are_clamped_into_observation_ranges():
    out = adapt_record({"content": "x", "salience": 5, "valence": -9})
    assert out["salience"] == 1.0
    assert out["valence"] == -1.0
    bad = adapt_record({"content": "x", "salience": "no-num", "valence": None})
    assert bad["salience"] == 0.0
    assert bad["valence"] == 0.0


# --------------------------------------------------------------------------
# tag slug normalization
# --------------------------------------------------------------------------


def test_tags_are_normalized_to_canonical_slugs():
    out = adapt_record({"content": "x", "tags": ["Deploy Ops", "deploy-ops", "DEPLOY OPS"]})
    assert out["tags"] == ("deploy-ops",)


def test_empty_slugs_are_skipped_and_order_preserved():
    out = adapt_record({"content": "x", "tags": ["Cache", "!!!", "Nightly", "cache"]})
    assert out["tags"] == ("cache", "nightly")


def test_single_string_tag_is_accepted():
    out = adapt_record({"content": "x", "labels": "Ops"})
    assert out["tags"] == ("ops",)


# --------------------------------------------------------------------------
# refusal and determinism
# --------------------------------------------------------------------------


def test_missing_content_is_refused_with_typed_error():
    with pytest.raises(MissingContentError):
        adapt_record({"id": "no-content", "title": "sin cuerpo"})
    with pytest.raises(MissingContentError):
        adapt_record({"content": "   "})
    with pytest.raises(MissingContentError):
        adapt_record({})


def test_determinism_same_input_twice_same_output():
    raw = {
        "id": "det-1",
        "title": "Determinista",
        "text": "Mismo contenido, siempre igual.",
        "tags": ["Beta", "alfa"],
        "created_at": "2026-03-01",
        "source": "x",
        "extra": {"k": "v"},
    }
    first = adapt_record(raw)
    second = adapt_record(raw)
    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    # the input itself is never mutated
    assert raw["tags"] == ["Beta", "alfa"]


# --------------------------------------------------------------------------
# adapt_batch: dedup collapse and superseded invalidation
# --------------------------------------------------------------------------


def test_batch_collapses_paraphrases_and_keeps_distinct_records():
    records = [
        {"id": "a1", "content": "el servidor reinicia la caché cada noche"},
        {"id": "a2", "content": "el servidor reinicia la caché cada noche ahora"},
        {"id": "b1", "content": "la base de datos se migra a postgresql el viernes"},
    ]
    kept, invalidated = adapt_batch(records)
    kept_ids = [rec["id"] for rec in kept]
    assert kept_ids == ["a2", "b1"]  # the paraphrase pair collapsed, tie -> later arrival
    assert len(invalidated) == 1
    assert invalidated[0]["id"] == "a1"
    assert invalidated[0]["superseded_by"] == "a2"


def test_batch_invalidation_marks_superseded_without_deleting():
    records = [
        {"id": "old-1", "content": "el servidor usa la versión dos del motor de plantillas",
         "created_at": "2026-01-01"},
        {"id": "new-1", "content": "el servidor usa la versión dos del motor de plantillas",
         "created_at": "2026-06-01"},
    ]
    kept, invalidated = adapt_batch(records)
    assert [rec["id"] for rec in kept] == ["new-1"]  # the newer record survives
    assert len(invalidated) == 1
    entry = invalidated[0]
    assert entry["id"] == "old-1"
    assert entry["kind"] == "superseded"
    assert entry["superseded_by"] == "new-1"
    # the superseded record is preserved for the audit, not deleted
    assert entry["record"]["id"] == "old-1"
    assert entry["record"]["content"] == records[0]["content"]


def test_batch_tie_goes_to_later_arrival():
    records = [
        {"id": "first", "content": "texto idéntico uno dos tres cuatro cinco seis"},
        {"id": "second", "content": "texto idéntico uno dos tres cuatro cinco seis"},
    ]
    kept, invalidated = adapt_batch(records)
    assert [rec["id"] for rec in kept] == ["second"]
    assert invalidated[0]["id"] == "first"
    assert invalidated[0]["superseded_by"] == "second"


def test_batch_empty_and_single():
    assert adapt_batch([]) == ([], [])
    kept, invalidated = adapt_batch([{"content": "una sola"}])
    assert len(kept) == 1
    assert invalidated == []


def test_batch_determinism():
    records = [
        {"id": "p1", "content": "la caché se reinicia cada noche sin excepción alguna"},
        {"id": "p2", "content": "la caché se reinicia cada noche sin excepción alguna también"},
        {"id": "p3", "content": "el despliegue usa contenedores desde marzo"},
    ]
    first = adapt_batch(records)
    second = adapt_batch(records)
    assert first == second


def test_batch_refuses_missing_content():
    with pytest.raises(MissingContentError):
        adapt_batch([{"id": "ok", "content": "algo"}, {"id": "bad"}])