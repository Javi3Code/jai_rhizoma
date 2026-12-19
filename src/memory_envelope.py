"""A2A portable memory envelope: export, parse, merge (T49, S5).

Spec: ``odd/tasks/memory-os.md`` S5 -- A2A portable memory envelope
export/import; envelopes carry scope, validity and provenance; import validates
loudly, with append-only/merge rules. This is the envelope half of the A2A
story the audit named: records travel between agents and processes as one
versioned, validated document, and the receiver decides -- loudly -- what to do
with it.

Contract, in one paragraph: ``export_envelope(records, relations=(), *, agent,
created_at=None, scope=None)`` maps shipped memory records
(``memory_stack.Observation``-like objects or mappings carrying the record
fields) plus relations (``memory_graph.Relation``-like objects or mappings
carrying the relation fields) into the closed envelope document
``{"envelope_version": 1, "agent": ..., "created_at": ..., "scope"?: ...,
"records": [...], "relations": [...]}``, validated with loud ``ValueError``
messages before it is returned and ordered deterministically (records by id,
relations by effective id). ``parse_envelope`` validates a document back into a
frozen ``Envelope``; ``envelope_to_json``/``write_envelope`` serialize it as
stable pretty JSON (``write_envelope`` validates first and writes atomically,
leaving no file or temp file behind on rejection); ``merge_envelopes`` performs
the append-only/idempotent merge and returns a frozen ``MergeReport`` whose
counts are data. Nothing is ever dropped: unknown record/relation keys pass
through untouched, and inputs are never mutated.

What an envelope is -- and is not, documented loudly
----------------------------------------------------

* **A portable transport format, not authentication.** ``agent``,
  ``created_at`` and ``scope`` are metadata the sender asserts; the envelope
  cannot verify them and carries no identity proof. The receiver MUST apply its
  own scope guard before ingesting -- the repository's opt-in scope-enforcement
  guard, or ``candidate_store.normalize_scope`` + ``scope_matches`` directly --
  to enforce access; scope metadata travels with the envelope and with every
  record for exactly that purpose.
* **No network, no signing, no encryption.** This module moves bytes between
  processes; transport, tamper-evidence and confidentiality are out of scope.
  Reopen condition: when envelopes must cross a trust boundary over a network,
  or a receiver needs tamper evidence, a signing/transport layer is designed
  separately on top of this schema -- this module never grows one silently.
* **Inert by default.** Nothing on the retrieval path imports this module
  (``tests/test_memory_envelope.py`` pins that with a grep), no environment
  knob is read, and no file is ever created unless ``write_envelope`` is called
  with an explicit path. Stdlib only, ``dependencies = []`` unchanged.
* **Read-only/validation-first.** Export, parse and merge never touch a storage
  backend, never mutate their inputs, and validate every defect loudly before
  producing a result.

Schema and validation (exact messages, pinned by the tests)
-----------------------------------------------------------

* Top level: ``envelope_version`` must be ``1`` (missing or unknown is loud),
  ``agent`` a non-empty string, ``created_at`` a required non-empty ISO-8601
  instant (``None`` is a loud error -- an invented instant would be a lie, and
  the envelope is a deterministic artifact), ``scope`` an optional mapping,
  ``records``/``relations`` required arrays.
* Records: ``id``/``title``/``content`` required strings; optional ``source``
  (string, default ``""``), ``tags`` (array of strings, default ``[]``),
  ``salience`` (finite, ``[0, 1]``, default ``0.0``), ``valence`` (finite,
  ``[-1, 1]``, default ``0.0``), ``valid_from``/``invalid_at`` (optional ISO-8601
  instants; absent means an open validity window), ``scope`` (mapping; the
  closed scope vocabularies are checked, everything else travels untouched),
  ``provenance`` (free-form mapping of provenance references -- the envelope
  neither interprets nor verifies it). Unknown keys pass through.
* Relations: ``kind`` required and inside the closed ``RELATION_KINDS``
  vocabulary; ``from``/``to`` required non-empty strings; ``weight`` finite in
  ``[0, 1]`` (default ``0.5``); ``valid_from``/``invalid_at`` optional ISO-8601
  instants. An explicit ``id`` is kept; without one a deterministic id is
  derived, ``rel:<src>-><dst>:<kind>`` (the ``memory_view_export`` convention).
* Closed vocabularies: relation ``kind`` from ``memory_graph.RELATION_KINDS``
  and scope ``kind``/``visibility`` from ``candidate_store`` are restated here
  because this module stays stdlib-only (the ``memory_view_export`` precedent);
  ``tests/test_memory_envelope.py`` pins that the restatements never drift.
  Scope error messages mirror ``candidate_store``'s own wording exactly.
* Pinned policies: relation endpoints must reference record ids exported in the
  same envelope (self-contained transport -- no ambient ids, no lookups);
  ``created_at`` is required; same-id-different-content on merge is a conflict
  that keeps the local record and preserves the incoming record in the report
  (never overwritten, never lost); self-loops are refused.
* Resolution order (pinned): envelope header first, then record ids (duplicate
  ids reported before any field defect), then relation ids, then the relations
  (so an edge defect is reported as an edge defect), then the record fields.

Merge rules (``merge_envelopes``, append-only and idempotent)
-------------------------------------------------------------

* identical record (same id, same normalized content/validity/scope) ->
  already-present, counted, no change;
* same id, different content -> conflict: the local record is kept and the
  incoming record is preserved as a conflict entry in the report -- incoming
  data is never lost and never silently applied;
* new id -> added; the merged record set never carries duplicate ids;
* relations: identical -> already-present; same id, different tuple ->
  conflict (same keep-local/report policy); a dangling endpoint (not in the
  local records nor in the records the merge would add) is a loud error raised
  before any merge change;
* both inputs are re-validated at the boundary -- a frozen ``Envelope`` is
  re-parsed through its own document, so the merge never trusts how either
  envelope was constructed;
* merging an envelope with itself is idempotent: everything is already-present,
  nothing is added, no conflict;
* the report carries the counts as data plus the merged record/relation sets
  (sorted by id) and the conflict entries; the caller owns the merged envelope's
  own metadata (agent/created_at) when it re-exports through
  ``export_envelope`` -- the merge never invents a sender or an instant.

Limits, stated so they are not mistaken for coverage
----------------------------------------------------

* Scope payloads travel as given: only the closed ``kind``/``visibility``
  vocabularies are validated here; trust, identities and expiry windows are the
  receiver guard's business (``candidate_store.normalize_scope`` applies the
  full semantics there).
* Record content equality on merge is the normalized record as a whole
  (defaults included), so a record that only differs by an omitted default
  (e.g. ``salience: 0.0`` spelled out) is identical, not a conflict.
* Deterministic ordering is this module's own: records by ``id``, relations by
  effective ``id`` -- independent of the input permutation.
"""

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Tuple

__all__ = [
    "DEFAULT_WEIGHT",
    "ENVELOPE_VERSION",
    "RELATION_KINDS",
    "SOURCE_KINDS",
    "VISIBILITY_LEVELS",
    "ConflictEntry",
    "Envelope",
    "MergeReport",
    "envelope_to_json",
    "export_envelope",
    "merge_envelopes",
    "parse_envelope",
    "write_envelope",
]

# The envelope document version. An unknown version raises loudly; it is never
# guessed, migrated or silently read as this shape.
ENVELOPE_VERSION: int = 1

# The repository's closed vocabularies, restated because this module stays
# stdlib-only (the memory_view_export precedent). The drift test in
# tests/test_memory_envelope.py pins these against their source modules.
# candidate_store.SOURCE_KINDS / candidate_store.VISIBILITY_LEVELS:
SOURCE_KINDS: Tuple[str, ...] = (
    "personal",
    "project",
    "technical",
    "documentation",
    "conversation",
    "agent",
    "external",
)
VISIBILITY_LEVELS: Tuple[str, ...] = ("private", "shared", "public")
# memory_graph.RELATION_KINDS (§5.7's closed edge vocabulary):
RELATION_KINDS: Tuple[str, ...] = (
    "mentions",
    "about_person",
    "in_project",
    "precedes",
    "supersedes",
    "contradicts",
    "consolidated_into",
)
# memory_graph.DEFAULT_WEIGHT, restated for the same reason.
DEFAULT_WEIGHT: float = 0.5

# The known record keys; anything else in a record passes through untouched.
_RECORD_KEYS = (
    "id", "title", "content", "source", "tags", "valid_from", "invalid_at",
    "salience", "valence", "scope", "provenance",
)

# The known relation keys; anything else in a relation passes through untouched.
_RELATION_KEYS = ("id", "from", "to", "kind", "weight", "valid_from", "invalid_at")


# --- input extraction ----------------------------------------------------------


def _record_fields(value: Any) -> Any:
    """One record input as a plain mapping of the fields it carries."""
    if isinstance(value, dict):
        return value
    if hasattr(value, "keys"):
        return dict(value)
    if hasattr(value, "id") and hasattr(value, "title"):
        fields: dict = {}
        for name in _RECORD_KEYS:
            field = getattr(value, name, None)
            if field is not None:
                fields[name] = field
        return fields
    raise ValueError(
        "record must be a mapping or an Observation-like object, got "
        f"{type(value).__name__!r}"
    )


def _relation_fields(value: Any) -> Any:
    """One relation input as a plain mapping of the relation fields."""
    if isinstance(value, dict):
        return value
    if hasattr(value, "keys"):
        return dict(value)
    if hasattr(value, "src_id") and hasattr(value, "dst_id"):
        # A memory_graph.Relation: no id of its own, so derive a deterministic
        # one; int endpoints stringify (the envelope's ids are strings).
        src = str(value.src_id)
        dst = str(value.dst_id)
        kind = getattr(value, "kind", None)
        weight = getattr(value, "weight", None)
        return {
            "id": f"rel:{src}->{dst}:{kind}",
            "from": src,
            "to": dst,
            "kind": kind,
            "weight": DEFAULT_WEIGHT if weight is None else weight,
            "valid_from": getattr(value, "valid_from", None),
            "invalid_at": getattr(value, "invalid_at", None),
        }
    raise ValueError(
        "relation must be a mapping or a memory_graph.Relation, got "
        f"{type(value).__name__!r}"
    )


# --- validation ----------------------------------------------------------------


def _check_number(subject: str, name: str, value: Any, lo: int, hi: int) -> Any:
    """One numeric field inside its closed range, or a loud ``ValueError``.

    Returns the validated value unchanged so a caller may reassign the field
    with it. The wording mirrors ``memory_view_export``: a non-number (or
    ``NaN``/``inf``/``bool``) is a different defect and gets its own message.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"{subject}: {name} must be a finite number, got {value!r}"
        )
    if not (lo <= value <= hi):
        raise ValueError(
            f"{subject}: {name} {value} out of range [{lo}, {hi}]"
        )
    return value


def _require_iso(subject: str, name: str, value: Any) -> None:
    """A present instant: a non-blank, ISO-8601-parseable string."""
    if not isinstance(value, str):
        raise ValueError(f"{subject}: {name} must be a string, got {value!r}")
    if not value.strip():
        raise ValueError(f"{subject}: {name} must not be empty")
    try:
        datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(
            f"{subject}: {name} must be an ISO-8601 instant, got {value!r}"
        ) from None


def _optional_instant(subject: str, name: str, value: Any) -> Optional[str]:
    """An optional validity instant: absent means an open window."""
    if value is None:
        return None
    _require_iso(subject, name, value)
    return value


def _check_scope(subject: str, scope: Any) -> None:
    """One scope payload: a mapping whose closed vocabularies hold.

    Only ``kind`` and ``visibility`` are checked, with ``candidate_store``'s own
    exact wording -- a typo must not look like a working scope. Everything else
    (identities, trust, expiry) travels untouched: the receiver's guard applies
    the full semantics.
    """
    if not isinstance(scope, Mapping):
        raise ValueError(
            f"{subject}: scope must be a mapping, got {type(scope).__name__!r}"
        )
    kind = scope.get("kind")
    if kind is not None:
        text = str(kind).strip()
        if text and text not in SOURCE_KINDS:
            raise ValueError(
                f"unknown scope kind {text!r}; expected one of "
                + ", ".join(repr(k) for k in SOURCE_KINDS)
            )
    visibility = scope.get("visibility")
    if visibility is not None:
        text = str(visibility).strip()
        if text and text not in VISIBILITY_LEVELS:
            raise ValueError(
                f"unknown scope visibility {text!r}; expected one of "
                + ", ".join(repr(v) for v in VISIBILITY_LEVELS)
            )


def _check_header(agent: Any, created_at: Any, scope: Any) -> None:
    """The envelope header: agent, the required created_at, the optional scope."""
    if not isinstance(agent, str):
        raise ValueError(
            f"envelope: agent must be a non-empty string, got {agent!r}"
        )
    if not agent.strip():
        raise ValueError("envelope: agent must not be empty")
    if created_at is None:
        # Pinned: an invented instant would be a lie, and the envelope is a
        # deterministic artifact -- the sender states when it was created.
        raise ValueError("envelope: created_at is required")
    _require_iso("envelope", "created_at", created_at)
    if scope is not None:
        _check_scope("envelope", scope)


# --- record and relation documents ------------------------------------------------


def _record_document(record: Mapping[str, Any]) -> dict:
    """Validate one record and build its normalized envelope record dict."""
    subject = f"record {record['id']}"  # id validated in the first pass

    for name in ("title", "content"):
        value = record.get(name)
        if value is None:
            raise ValueError(f"{subject}: {name} is required")
        if not isinstance(value, str):
            raise ValueError(f"{subject}: {name} must be a string, got {value!r}")

    source = record.get("source")
    if source is not None and not isinstance(source, str):
        raise ValueError(f"{subject}: source must be a string, got {source!r}")

    tags = record.get("tags")
    if tags is None:
        tags = []
    elif not isinstance(tags, (list, tuple)):
        raise ValueError(
            f"{subject}: tags must be an array, got {type(tags).__name__!r}"
        )
    else:
        tags = list(tags)
        for index, tag in enumerate(tags):
            if not isinstance(tag, str):
                raise ValueError(
                    f"{subject}: tag {index} must be a string, got {tag!r}"
                )

    salience = record.get("salience")
    salience = (
        0.0
        if salience is None
        else _check_number(subject, "salience", salience, 0, 1)
    )
    valence = record.get("valence")
    valence = (
        0.0
        if valence is None
        else _check_number(subject, "valence", valence, -1, 1)
    )

    valid_from = _optional_instant(subject, "valid_from", record.get("valid_from"))
    invalid_at = _optional_instant(subject, "invalid_at", record.get("invalid_at"))

    scope = record.get("scope")
    if scope is not None:
        _check_scope(subject, scope)

    provenance = record.get("provenance")
    if provenance is not None and not isinstance(provenance, Mapping):
        raise ValueError(
            f"{subject}: provenance must be a mapping, "
            f"got {type(provenance).__name__!r}"
        )

    document: dict = {
        "id": record["id"],
        "title": record["title"],
        "content": record["content"],
        "source": source if source is not None else "",
        "tags": tags,
        "salience": salience,
        "valence": valence,
    }
    if valid_from is not None:
        document["valid_from"] = valid_from
    if invalid_at is not None:
        document["invalid_at"] = invalid_at
    if scope is not None:
        document["scope"] = scope
    if provenance is not None:
        document["provenance"] = provenance
    for name, value in record.items():
        if name not in _RECORD_KEYS:
            document[name] = value
    return document


def _relation_id(record: Mapping[str, Any]) -> str:
    """The effective relation id: the explicit one, or the derived ``rel:`` id.

    The derived form is ``memory_view_export``'s convention:
    ``rel:<src>-><dst>:<kind>``. Raw values are used for derivation; a malformed
    endpoint or kind is reported by the relation pass with its own message.
    """
    explicit = record.get("id")
    if explicit is not None:
        if not isinstance(explicit, str):
            raise ValueError(
                f"relation id must be a non-empty string, got {explicit!r}"
            )
        if not explicit.strip():
            raise ValueError("relation id must not be empty")
        return explicit
    return f"rel:{record.get('from')}->{record.get('to')}:{record.get('kind')}"


def _relation_document(
    record: Mapping[str, Any], relation_id: str, record_ids: set
) -> dict:
    """Validate one relation and build its normalized envelope relation dict."""
    subject = f"relation {relation_id}"

    for name in ("from", "to"):
        value = record.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"{subject}: {name} must not be empty")
        if not isinstance(value, str):
            raise ValueError(
                f"{subject}: {name} must be a non-empty string, got {value!r}"
            )

    src = record["from"]
    dst = record["to"]
    # Pinned policy: the envelope is self-contained -- endpoints must reference
    # ids exported in the same envelope, never an ambient or foreign id.
    if src not in record_ids:
        raise ValueError(f"{subject}: unknown endpoint {src}")
    if dst not in record_ids:
        raise ValueError(f"{subject}: unknown endpoint {dst}")
    if src == dst:
        raise ValueError(f"{subject}: self-loop on {src}")

    kind = record.get("kind")
    if kind is None:
        raise ValueError(f"{subject}: kind is required")
    if not isinstance(kind, str):
        raise ValueError(f"{subject}: kind must be a string, got {kind!r}")
    if kind not in RELATION_KINDS:
        raise ValueError(
            f"unknown relation kind {kind!r}; expected one of "
            + ", ".join(RELATION_KINDS)
        )

    weight = record.get("weight")
    weight = (
        DEFAULT_WEIGHT
        if weight is None
        else _check_number(subject, "weight", weight, 0, 1)
    )

    valid_from = _optional_instant(subject, "valid_from", record.get("valid_from"))
    invalid_at = _optional_instant(subject, "invalid_at", record.get("invalid_at"))

    document: dict = {
        "id": relation_id,
        "from": src,
        "to": dst,
        "kind": kind,
        "weight": weight,
    }
    if valid_from is not None:
        document["valid_from"] = valid_from
    if invalid_at is not None:
        document["invalid_at"] = invalid_at
    for name, value in record.items():
        if name not in _RELATION_KEYS:
            document[name] = value
    return document


# --- the frozen result shapes -------------------------------------------------------


@dataclass(frozen=True)
class Envelope:
    """One validated envelope document, as frozen read-only data.

    ``records``/``relations`` are the normalized documents (defaults filled,
    validation passed) in canonical order. Frozen so a parsed envelope can be
    handed between merge steps without anything rewriting it behind the
    caller's back.
    """

    envelope_version: int
    agent: str
    created_at: str
    scope: Optional[Mapping[str, Any]]
    records: Tuple[Mapping[str, Any], ...]
    relations: Tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class ConflictEntry:
    """One merge conflict: what the incoming envelope carried, preserved.

    ``kind`` is ``"record"`` or ``"relation"``, ``id`` the effective id the
    conflict happened on, and ``incoming`` the incoming document exactly as it
    arrived -- the conflict policy never loses incoming data, it reports it.
    """

    kind: str
    id: str
    incoming: Mapping[str, Any]


@dataclass(frozen=True)
class MergeReport:
    """What one ``merge_envelopes`` call decided, as deterministic data.

    The six counts are the merge's outcome categories; ``conflicts`` carries
    every conflict entry (sorted by kind, then id) so no incoming record is
    lost; ``records``/``relations`` are the merged sets (sorted by id, no
    duplicate ids). The merged envelope's own metadata (agent/created_at) is
    the caller's: the report never invents a sender or an instant.
    """

    added_records: int
    already_present_records: int
    conflicting_records: int
    added_relations: int
    already_present_relations: int
    conflicting_relations: int
    conflicts: Tuple[ConflictEntry, ...] = ()
    records: Tuple[Mapping[str, Any], ...] = ()
    relations: Tuple[Mapping[str, Any], ...] = ()


# --- public surface -------------------------------------------------------------------


def export_envelope(
    records: Iterable[Any],
    relations: Iterable[Any] = (),
    *,
    agent: Any,
    created_at: Any = None,
    scope: Any = None,
) -> dict:
    """Map memory records and relations into the versioned envelope document.

    Validated, deterministically ordered, read-only: the inputs are never
    mutated and nothing is dropped or invented. Raises ``ValueError`` with the
    documented messages on any invalid input (see the module docstring). Empty
    inputs are allowed: the result is a valid envelope with empty sections.
    """
    _check_header(agent, created_at, scope)

    record_inputs = [_record_fields(record) for record in records]
    relation_inputs = [_relation_fields(relation) for relation in relations]

    # First pass: record ids, before any field check, so a duplicate is
    # reported as a duplicate even when the records carry other defects.
    record_ids: set = set()
    for record in record_inputs:
        value = record.get("id")
        if not isinstance(value, str):
            raise ValueError(
                f"record id must be a non-empty string, got {value}"
            )
        if not value.strip():
            raise ValueError("record id must not be empty")
        if value in record_ids:
            raise ValueError(f"duplicate record id {value}")
        record_ids.add(value)

    # Second pass: relation ids (explicit or derived), same reason.
    relation_ids: list = []
    seen_relation_ids: set = set()
    for relation in relation_inputs:
        relation_id = _relation_id(relation)
        if relation_id in seen_relation_ids:
            raise ValueError(f"duplicate relation id {relation_id}")
        seen_relation_ids.add(relation_id)
        relation_ids.append(relation_id)

    # Third pass: the relations, before the record fields, so a relation
    # defect is reported as a relation defect and never masked by a record
    # that is missing a field (the resolution order the tests pin).
    exported_relations = [
        _relation_document(relation, relation_id, record_ids)
        for relation, relation_id in zip(relation_inputs, relation_ids)
    ]

    # Fourth pass: the records.
    exported_records = [_record_document(record) for record in record_inputs]

    # Canonical order: records by id, relations by effective id -- independent
    # of the input permutation.
    exported_records.sort(key=lambda record: record["id"])
    exported_relations.sort(key=lambda relation: relation["id"])

    document: dict = {
        "envelope_version": ENVELOPE_VERSION,
        "agent": agent,
        "created_at": created_at,
        "records": exported_records,
        "relations": exported_relations,
    }
    if scope is not None:
        document["scope"] = scope
    return document


def parse_envelope(data: Any) -> Envelope:
    """Validate one envelope document into a frozen ``Envelope``.

    Runs the same validation as ``export_envelope`` on the document's own
    records and relations, so a document that parses is a document that would
    export. Every defect is a loud ``ValueError`` with the documented message.
    """
    if not isinstance(data, Mapping):
        raise ValueError(
            f"envelope document must be a JSON object, got "
            f"{type(data).__name__!r}"
        )

    version = data.get("envelope_version")
    if version is None:
        raise ValueError(
            "envelope: envelope_version missing; this build reads version 1"
        )
    if version != ENVELOPE_VERSION:
        raise ValueError(
            f"envelope: envelope_version {version!r} unsupported; "
            f"this build reads version {ENVELOPE_VERSION}"
        )

    _check_header(data.get("agent"), data.get("created_at"), data.get("scope"))

    records_raw = data.get("records")
    if records_raw is None:
        raise ValueError("envelope: records section missing")
    if not isinstance(records_raw, list):
        raise ValueError(
            f"envelope: records must be an array, got {type(records_raw).__name__!r}"
        )
    relations_raw = data.get("relations")
    if relations_raw is None:
        raise ValueError("envelope: relations section missing")
    if not isinstance(relations_raw, list):
        raise ValueError(
            f"envelope: relations must be an array, "
            f"got {type(relations_raw).__name__!r}"
        )

    record_inputs = [_record_fields(record) for record in records_raw]
    relation_inputs = [_relation_fields(relation) for relation in relations_raw]

    record_ids: set = set()
    for record in record_inputs:
        value = record.get("id")
        if not isinstance(value, str):
            raise ValueError(
                f"record id must be a non-empty string, got {value}"
            )
        if not value.strip():
            raise ValueError("record id must not be empty")
        if value in record_ids:
            raise ValueError(f"duplicate record id {value}")
        record_ids.add(value)

    relation_id_list: list = []
    seen_relation_ids: set = set()
    for relation in relation_inputs:
        relation_id = _relation_id(relation)
        if relation_id in seen_relation_ids:
            raise ValueError(f"duplicate relation id {relation_id}")
        seen_relation_ids.add(relation_id)
        relation_id_list.append(relation_id)

    exported_relations = [
        _relation_document(relation, relation_id, record_ids)
        for relation, relation_id in zip(relation_inputs, relation_id_list)
    ]
    exported_records = [_record_document(record) for record in record_inputs]
    exported_records.sort(key=lambda record: record["id"])
    exported_relations.sort(key=lambda relation: relation["id"])

    return Envelope(
        envelope_version=ENVELOPE_VERSION,
        agent=data["agent"],
        created_at=data["created_at"],
        scope=data.get("scope"),
        records=tuple(exported_records),
        relations=tuple(exported_relations),
    )


def _coerce_envelope(value: Any) -> Envelope:
    """An ``Envelope`` or a mapping, re-validated into a frozen ``Envelope``.

    A frozen ``Envelope`` is re-parsed through its own document, not trusted:
    the envelope boundary (merge, serialization) is where two agents' data
    meets, and it must not depend on how either envelope was constructed. The
    re-validation is idempotent for envelopes that came from ``parse_envelope``
    or ``export_envelope``.
    """
    if isinstance(value, Envelope):
        return parse_envelope(_envelope_document(value))
    if isinstance(value, Mapping):
        return parse_envelope(value)
    raise ValueError(
        f"expected an Envelope or a mapping, got {type(value).__name__!r}"
    )


def _envelope_document(envelope: Envelope) -> dict:
    """The frozen envelope as its normalized document."""
    document: dict = {
        "envelope_version": envelope.envelope_version,
        "agent": envelope.agent,
        "created_at": envelope.created_at,
        "records": [dict(record) for record in envelope.records],
        "relations": [dict(relation) for relation in envelope.relations],
    }
    if envelope.scope is not None:
        document["scope"] = envelope.scope
    return document


def envelope_to_json(envelope: Any) -> str:
    """The envelope as stable pretty JSON text (trailing newline).

    Accepts an ``Envelope`` or a mapping (parsed and validated first). The
    serialization is deterministic: sorted keys, stable order, ``ensure_ascii
    =False`` -- two identical envelopes produce identical bytes.
    """
    document = _envelope_document(_coerce_envelope(envelope))
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_envelope(path: Any, envelope: Any) -> Path:
    """Validate, then write the envelope atomically; returns the target path.

    Validation runs before anything is created, so a rejected envelope leaves
    no file and no temp file behind. The write goes through a ``.tmp`` sibling
    and an atomic replace, so the bytes are stable across runs.
    """
    text = envelope_to_json(envelope)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(target)
    return target


def merge_envelopes(local: Any, incoming: Any) -> MergeReport:
    """Append-only, idempotent merge of two envelopes; never mutates inputs.

    Both inputs are validated first (an ``Envelope`` or a mapping parsed into
    one). Records merge by id: identical -> already-present; same id, different
    content -> conflict (local kept, incoming preserved in the report); new id
    -> added. Relations merge by effective id under the same rules, and every
    incoming relation's endpoints must resolve inside the merged record set
    (local records plus the records the merge would add) -- a dangling endpoint
    raises loudly before any merge change. Merging an envelope with itself is
    idempotent: everything is already-present, nothing is added. The report is
    deterministic data; see the module docstring for the full policy.
    """
    local_env = _coerce_envelope(local)
    incoming_env = _coerce_envelope(incoming)

    local_records = {record["id"]: record for record in local_env.records}
    local_relations = {relation["id"]: relation for relation in local_env.relations}

    added_records: dict = {}
    already_present_records = 0
    conflicting_records: list = []
    for record in incoming_env.records:
        record_id = record["id"]
        if record_id in local_records:
            if local_records[record_id] == record:
                already_present_records += 1
            else:
                conflicting_records.append(
                    ConflictEntry(kind="record", id=record_id, incoming=record)
                )
        else:
            added_records[record_id] = record

    merged_record_ids = set(local_records) | set(added_records)

    added_relations: dict = {}
    already_present_relations = 0
    conflicting_relations: list = []
    for relation in incoming_env.relations:
        relation_id = relation["id"]
        # Dangling endpoints are checked against the merged record set before
        # anything is decided, so a rejected merge changes nothing.
        for endpoint in (relation["from"], relation["to"]):
            if endpoint not in merged_record_ids:
                raise ValueError(
                    f"relation {relation_id}: unknown endpoint {endpoint}"
                )
        if relation_id in local_relations:
            if local_relations[relation_id] == relation:
                already_present_relations += 1
            else:
                conflicting_relations.append(
                    ConflictEntry(kind="relation", id=relation_id, incoming=relation)
                )
        else:
            added_relations[relation_id] = relation

    conflicts = sorted(
        conflicting_records + conflicting_relations,
        key=lambda entry: (entry.kind, entry.id),
    )
    merged_records = sorted(
        [*local_records.values(), *added_records.values()],
        key=lambda record: record["id"],
    )
    merged_relations = sorted(
        [*local_relations.values(), *added_relations.values()],
        key=lambda relation: relation["id"],
    )

    return MergeReport(
        added_records=len(added_records),
        already_present_records=already_present_records,
        conflicting_records=len(conflicting_records),
        added_relations=len(added_relations),
        already_present_relations=already_present_relations,
        conflicting_relations=len(conflicting_relations),
        conflicts=tuple(conflicts),
        records=tuple(dict(record) for record in merged_records),
        relations=tuple(dict(relation) for relation in merged_relations),
    )
