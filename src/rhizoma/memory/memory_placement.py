"""Deterministic memory placement planner: per record, its destination and form.

Spec: ``odd/tasks/product-evolution.md`` E11 -- S20 (a piece that decides, per
record, its destination and form -- layer, format -- through procedures the
repository owns, shaped as a typed plan validated before any write, applied
through the shipped structural ``MemoryPort`` operations, recorded with
provenance and reversible), S23(b) (order-invariant reconciliation from the
full evidence set; refutation that marks without deleting), S15 and S7 (one
lego piece, stdlib-only, inert by default, ``dependencies = []``).

What this module is: the router the shipped deterministic brain pieces lack.
``memory_reflection``, ``memory_manager`` consolidation, ``memory_schema``
gists, ``memory_retention``, ``memory_identity`` and ``memory_ontology``
already ship as inert, tested surfaces; this module composes their decisions
into one typed plan per record -- it never re-implements any of them. It is
explicit curation only: a host calls ``plan_placement`` when it wants a
placement decision, and nothing on any default path imports this module.

The public API, in the order a host uses it:

1. ``plan_placement(records, *, policy=None, now=None) -> dict`` -- the pure
   planner. It never touches a store, never mutates its inputs and reads no
   clock beyond the injectable ``now`` (a number or a zero-argument clock
   callable, the same convention ``memory_reflection`` documents; ``None``
   reads the wall clock once per call, so byte-identical plans across calls
   require an injected ``now``). Equal inputs produce byte-identical plans.

   The plan shape, with the documented entry key order:

   ``{"version": 1, "entries": [...], "summary": {...}}`` where each entry is

   ``{"id", "action", "destination", "reason", "provenance", "before",
   "target", "record", "relation"}``:

   * ``id`` the record's own id;
   * ``action`` one of ``ACTIONS`` -- ``keep``, ``promote``, ``merge``,
     ``supersede``, ``evict``;
   * ``destination`` ``{"layer", "kind"}`` -- both drawn only from the
     documented shipped vocabularies below;
   * ``reason`` a short machine token from ``REASONS``;
   * ``provenance`` names the shipped rule that decided it (``"rule"`` key)
     plus the rule's own evidence (category, skip_reason, schema_id, role);
   * ``before`` the record's normalized stored state at planning time -- the
     planner's view, kept for reversibility;
   * ``target`` the anchor/target record id for ``merge``/``supersede``
     entries (``None`` otherwise); for a ``schema-gist`` merge the target is
     the anchor record itself -- the record that takes the gist form;
   * ``record`` the planned after-state record payload (a JSON-safe mapping
     of the ``Observation`` contract fields), or ``None`` for ``keep``;
   * ``relation`` the record's typed relation payload when it carries one,
     else ``None``.

   ``summary`` is ``{"records", "entities", "entries", "actions"}`` with the
   action counts in ``ACTIONS`` order. Entries are ordered by the documented
   reconciliation key ``(entity_key, id)`` -- one total order, so two runs or
   two insertion orders cannot disagree.

   The destination vocabularies, both shipped, both documented:

   * layers: ``memory_stack.FUNCTIONAL_LEVELS`` (the L0-L5 functional levels:
     ``working``, ``short_term``, ``long_term``, ``knowledge``, ``episodic``,
     ``relational``) plus ``"disk"``, the durable archival tier of
     ``memory_stack.LAYERS``, the evict destination;
   * kinds: ``("episode", "gist", "wiki", "relation")`` -- S20's format
     vocabulary, one shipped surface each: ``memory_stack`` observations
     (episode), ``memory_schema.SchemaRecord`` (gist), ``wiki_form`` (wiki),
     ``memory_ontology.RelationRecord`` (relation). The deterministic planner
     emits ``episode``, ``gist`` and ``relation``; ``wiki`` stays in the
     vocabulary for hosts that place wiki-form records (an input ``wiki``
     record keeps its kind).

   The action-to-shipped-rule mapping -- every decision composes a shipped
   deterministic function, never a re-implementation:

   * ``promote`` (reason ``reflection-promoted`` / ``reflection-superseding``):
     ``memory_reflection.reflect`` promoted the record's fact (nothing current
     knows about its key) or made it the new current record of a supersession;
     destination ``long_term`` (``memory_manager.DEFAULT_TARGET_LAYER``), or
     ``relational`` for a relation-kind record;
   * ``merge`` (reason ``reflection-merged``): ``memory_reflection.reflect``
     classified the pair ``complementary`` through ``contradiction.decide``;
     the entry belongs to the merged-in record and names the anchor as its
     target; the planned record is the shipped merged record's observation;
   * ``merge`` (reason ``schema-gist``): ``memory_schema.derive_schemas``
     derived a gist from the record's tag group (``min_support`` or more); the
     entry belongs to the group's anchor record (the lexicographically
     smallest member id) and the planned record carries the gist with the
     gist provenance tags; the other members stay ``keep``;
   * ``supersede`` (reason ``reflection-superseded``):
     ``memory_reflection.reflect`` resolved the pair through
     ``contradiction``'s invalidating verdicts (``INVALIDATING_VERDICTS``);
     S23(b) -- the old record is MARKED, never deleted: its content survives
     verbatim and the mark travels in its tags (``superseded``,
     ``superseded-by:<id>``);
   * ``evict`` (reason ``retention-archive``):
     ``memory_retention.classify_retention`` scored the record below the
     policy threshold; eviction archives -- the record is relocated to the
     policy's ``evict_layer`` (``disk`` by default) with its content intact
     and the ``archived`` tag, never deleted;
   * ``keep`` (reasons ``stable``, ``reflection-skipped``,
     ``reflection-flagged``): nothing fired, the reflection pass skipped the
     record (duplicate/stale/already-reflected) or flagged it for human
     review (unknown) -- the conservatism ``memory_reflection`` ships.

   Order-invariant reconciliation (S23(b)): records are grouped by their
   entity key -- ``memory_identity.canonical_key`` of the record's ``entity``
   field (or its ``key``/``id``), resolved through the policy's
   ``IdentityRegistry`` when one is injected via ``memory_identity.
   canonicalize_key`` -- and each group's FULL evidence set (sorted by
   ``(valid_from, id)``) is handed to the shipped rules at once. No decision
   depends on the order the records arrive in; permuting the input produces
   the byte-identical plan.

   Records are ``memory_stack.Observation`` values or mappings with a
   non-blank ``id`` and non-empty ``content``, plus the optional fields
   ``title``, ``source``, ``tags``, ``valid_from``, ``salience``, ``valence``,
   ``layer`` (default ``episodic``, ``memory_manager.DEFAULT_SOURCE_LAYER``),
   ``kind`` (default ``episode``), ``entity``, ``key`` and ``relation``.
   Malformed input is a loud ``ValueError``, never a silent guess.

   The ``policy`` mapping (all keys optional, all validated loudly) is:

   * ``identity``: a ``memory_identity.IdentityRegistry`` for entity-key
     canonicalization (``None``: plain ``canonical_key``);
   * ``min_support``: the gist group support (default
     ``memory_schema.DEFAULT_MIN_SUPPORT``);
   * ``retention_threshold``: the archive threshold (default ``0.0`` -- every
     active record retains, so eviction never fires without an explicit
     opt-in);
   * ``evict_layer``: the archival destination layer (default ``disk``).

2. ``validate_plan(plan, records, *, ontology=None) -> dict`` -- validates a
   plan BEFORE any write: an unknown action, an unknown destination layer or
   kind, an entry whose id is not among the records, a ``supersede``/``merge``
   target that does not exist among the records, a malformed entry field, or a
   typed relation the supplied ``memory_ontology.OntologySchema`` rejects each
   raise ``ValueError`` with the exact documented message. Validation is
   all-or-nothing: it runs to completion before anything is returned, and a
   rejected plan applies nothing. The result is
   ``{"valid": True, "entries": <count>, "action_counts": {...}}``.

3. ``apply_plan(store, plan, *, ledger=None) -> dict`` -- applies through the
   store's structural operations only: ``read(layer, key)`` and
   ``write(layer, items)``, plus ``promote``/``evict`` when the store offers
   them. The store is layer-aware (``memory_stack.MemoryStack`` satisfies the
   contract structurally; hosts composing functional levels inject their own
   layer-aware store). The plan is re-validated before the first write, so a
   rejected plan changes nothing; the input plan is never mutated. The result
   is ``{"applied": [...], "ledger": [...]}``: ``applied`` names every entry
   with ``status`` ``applied`` or ``no-op`` (the idempotent second run reports
   no-op entries and appends nothing to the ledger), and each ``ledger`` entry
   records the entry ``id``, ``action``, the mutated ``record_id``, its
   ``layer``, the ``destination`` and the observed ``before`` state (``None``
   when the record was absent from the store). ``evict`` relocates without
   deleting (the source copy is evicted through the port's ``evict`` verb when
   the store offers it, and the archival copy carries the full content);
   ``supersede`` marks without deleting. When ``ledger`` is a path
   (``str``/``Path``), the entries are appended as canonical JSON lines
   (``json.dumps(..., sort_keys=True, ensure_ascii=False)``, one per line, in
   plan order); when it is ``None`` nothing durable is written.

4. ``revert_plan(store, ledger_entries) -> dict`` -- replays the inverse
   operations from the recorded before-state, in reverse application order,
   and returns ``{"restored": [...], "count": n}``. An entry that lacks the
   before-state needed to reverse raises ``ValueError`` loudly; a relocation
   revert on a store without the ``evict`` verb raises ``ValueError`` loudly
   rather than leaving a copy behind. Apply-then-revert round-trips the
   records to their original state (pinned by the tests).

Inert by default (S7/S20): importing this module registers nothing, opens
nothing, reads no environment knob, starts no thread and touches no file; the
default ``memory_stack`` registry stays empty. No new MCP tool, no CLI
command, no required setting -- the piece is invisible to the user by design,
and its effects show only as placement quality and in the ledger for audit.
Deterministic: no model, no network, and no clock other than the injectable
``now``. Standard library only; ``dependencies = []`` stays.
"""

import json
import math
import time
from collections.abc import Mapping
from dataclasses import replace as dataclass_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import rhizoma.memory.memory_identity as memory_identity
import rhizoma.memory.memory_manager as memory_manager
import rhizoma.memory.memory_ontology as memory_ontology
import rhizoma.memory.memory_reflection as memory_reflection
import rhizoma.memory.memory_retention as memory_retention
import rhizoma.memory.memory_schema as memory_schema
import rhizoma.memory.memory_stack as memory_stack
from rhizoma.memory.memory_stack import Observation

__all__ = [
    "ACTIONS",
    "ARCHIVE_LAYER",
    "ARCHIVED_TAG",
    "CURRENT_LAYERS",
    "DESTINATION_KINDS",
    "DESTINATION_LAYERS",
    "DEFAULT_RETENTION_THRESHOLD",
    "GIST_TAG",
    "PLAN_VERSION",
    "PLACEMENT_TAG",
    "REASONS",
    "SUPERSEDED_TAG",
    "apply_plan",
    "plan_placement",
    "revert_plan",
    "validate_plan",
]

# The plan document version. An unknown version on validation is a loud error.
PLAN_VERSION: int = 1

# The closed vocabulary of placement actions.
ACTIONS: Tuple[str, ...] = ("keep", "promote", "merge", "supersede", "evict")

# The closed destination vocabularies, both shipped (see the module docstring).
# The functional memory levels L0-L5 of ``memory_stack``, plus the durable
# ``disk`` tier of ``memory_stack.LAYERS`` as the archival evict destination.
DESTINATION_LAYERS: Tuple[str, ...] = memory_stack.FUNCTIONAL_LEVELS + ("disk",)
# S20's format vocabulary: episode, gist, wiki, typed relation.
DESTINATION_KINDS: Tuple[str, ...] = ("episode", "gist", "wiki", "relation")

# The reason tokens, one per decided path (see the action mapping above).
REASONS: Tuple[str, ...] = (
    "stable",
    "reflection-promoted",
    "reflection-merged",
    "reflection-superseded",
    "reflection-superseding",
    "reflection-skipped",
    "reflection-flagged",
    "schema-gist",
    "retention-archive",
)

# The marker tags the planner writes: placement on every planned record, the
# S23(b) refutation mark on a superseded record, the archival mark on an
# evicted one, and the gist form tag on a schema-merged anchor.
PLACEMENT_TAG: str = "placement"
SUPERSEDED_TAG: str = "superseded"
ARCHIVED_TAG: str = "archived"
GIST_TAG: str = "gist"

# The layers whose records are already durable: the reflection pass reads them
# as the current records it classifies volatile candidates against.
CURRENT_LAYERS: Tuple[str, ...] = ("long_term", "knowledge")

# The shipped routing constants and the documented defaults.
DEFAULT_SOURCE_LAYER: str = memory_manager.DEFAULT_SOURCE_LAYER  # episodic
DEFAULT_TARGET_LAYER: str = memory_manager.DEFAULT_TARGET_LAYER  # long_term
RELATIONAL_LAYER: str = "relational"
ARCHIVE_LAYER: str = "disk"
DEFAULT_RETENTION_THRESHOLD: float = 0.0


# --- instants, policy and record normalization -----------------------------------


def _resolve_now(now: Any) -> float:
    """The planning instant: a fixed number, a clock callable, or the wall clock.

    The same convention ``memory_reflection`` documents, resolved once per call
    so every decision of one pass carries the same instant.
    """
    if now is None:
        return time.time()
    if callable(now):
        raw = now()
        try:
            return float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"plan_placement: the injected clock must return a number, "
                f"got {raw!r}"
            ) from exc
    if isinstance(now, (int, float)) and not isinstance(now, bool):
        return float(now)
    raise ValueError(
        f"plan_placement: now must be a number, a callable clock or None, "
        f"got {type(now).__name__}"
    )


def _epoch_to_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _resolve_policy(policy: Any) -> Dict[str, Any]:
    """The policy mapping, fully validated before anything is planned."""
    if policy is None:
        policy = {}
    if not isinstance(policy, Mapping):
        raise ValueError(
            f"plan_placement: policy must be a mapping or None, "
            f"got {type(policy).__name__}"
        )
    resolved: Dict[str, Any] = {
        "identity": None,
        "min_support": memory_schema.DEFAULT_MIN_SUPPORT,
        "retention_threshold": DEFAULT_RETENTION_THRESHOLD,
        "evict_layer": ARCHIVE_LAYER,
    }
    for key in policy:
        if key not in resolved:
            known = ", ".join(sorted(resolved))
            raise ValueError(
                f"plan_placement: unknown policy key {key!r}; expected one of {known}"
            )
    resolved.update(policy)
    identity = resolved["identity"]
    if identity is not None and not isinstance(
        identity, memory_identity.IdentityRegistry
    ):
        raise ValueError(
            f"plan_placement: policy identity must be a "
            f"memory_identity.IdentityRegistry, got {type(identity).__name__}"
        )
    min_support = resolved["min_support"]
    if (
        isinstance(min_support, bool)
        or not isinstance(min_support, int)
        or min_support < 0
    ):
        raise ValueError(
            f"plan_placement: policy min_support must be a non-negative "
            f"integer, got {min_support!r}"
        )
    threshold = resolved["retention_threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or threshold < 0.0
        or threshold > 1.0
    ):
        raise ValueError(
            f"plan_placement: policy retention_threshold must be a finite "
            f"number within [0.0, 1.0], got {threshold!r}"
        )
    evict_layer = resolved["evict_layer"]
    if evict_layer not in DESTINATION_LAYERS:
        known = ", ".join(DESTINATION_LAYERS)
        raise ValueError(
            f"plan_placement: policy evict_layer {evict_layer!r} is not a "
            f"destination layer; expected one of {known}"
        )
    return resolved


def _coerce_record(item: Any, *, position: int) -> Dict[str, Any]:
    """One record as a fully validated normalized mapping.

    An ``Observation`` or a mapping; the ``Observation`` constructor is the one
    validation of the affective fields, so an invalid ``salience``/``valence``
    raises its exact shipped message here, before any decision. Loud refusals
    for a non-record element, a blank id, empty content, malformed tags, an
    unknown layer or kind -- never a silent guess.
    """
    if isinstance(item, Observation):
        source: Mapping[str, Any] = item
        layer = DEFAULT_SOURCE_LAYER
        kind = "episode"
        entity: Any = None
        relation: Any = None
    elif isinstance(item, Mapping):
        source = item
        layer = item.get("layer", DEFAULT_SOURCE_LAYER)
        kind = item.get("kind", "episode")
        entity = item.get("entity", item.get("key"))
        relation = item.get("relation")
    else:
        raise ValueError(
            f"plan_placement: record at position {position} must be an "
            f"Observation or a mapping, got {type(item).__name__}"
        )
    record_id = source.get("id") if isinstance(source, Mapping) else source.id
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError(
            f"plan_placement: record at position {position} needs a non-blank "
            f"string id, got {record_id!r}"
        )
    content = source.get("content") if isinstance(source, Mapping) else source.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            f"plan_placement: record {record_id!r} needs non-empty string "
            f"content, got {content!r}"
        )
    title = source.get("title") if isinstance(source, Mapping) else source.title
    if title is None:
        title = record_id
    source_field = source.get("source") if isinstance(source, Mapping) else source.source
    tags = source.get("tags") if isinstance(source, Mapping) else source.tags
    if tags is None:
        tags = ()
    if isinstance(tags, (str, bytes)) or not hasattr(tags, "__iter__"):
        raise ValueError(
            f"plan_placement: record {record_id!r} tags must be a sequence "
            f"of strings, got {tags!r}"
        )
    tags = tuple(tags)
    if any(not isinstance(tag, str) for tag in tags):
        raise ValueError(
            f"plan_placement: record {record_id!r} tags must be a sequence "
            f"of strings"
        )
    valid_from = (
        source.get("valid_from") if isinstance(source, Mapping) else source.valid_from
    )
    if valid_from is not None and not isinstance(valid_from, str):
        raise ValueError(
            f"plan_placement: record {record_id!r} valid_from must be a "
            f"string or None, got {valid_from!r}"
        )
    if layer not in DESTINATION_LAYERS:
        known = ", ".join(DESTINATION_LAYERS)
        raise ValueError(
            f"plan_placement: record {record_id!r} has unknown layer "
            f"{layer!r}; expected one of {known}"
        )
    if kind not in DESTINATION_KINDS:
        known = ", ".join(DESTINATION_KINDS)
        raise ValueError(
            f"plan_placement: record {record_id!r} has unknown kind "
            f"{kind!r}; expected one of {known}"
        )
    if relation is not None and not isinstance(relation, Mapping):
        raise ValueError(
            f"plan_placement: record {record_id!r} relation must be a mapping "
            f"or None, got {type(relation).__name__}"
        )
    salience = source.get("salience", 0.0) if isinstance(source, Mapping) else source.salience
    valence = source.get("valence", 0.0) if isinstance(source, Mapping) else source.valence
    try:
        observation = Observation(
            id=record_id,
            title=title if isinstance(title, str) else record_id,
            content=content,
            source=str(source_field or "") if source_field else "",
            tags=tags,
            valid_from=valid_from,
            salience=salience,
            valence=valence,
        )
    except ValueError as exc:
        # The Observation validation is the one interpretation of the ranges;
        # it is the loud refusal the planner ships, with its record context.
        raise ValueError(f"plan_placement: record {record_id!r}: {exc}") from exc
    return {
        "id": observation.id,
        "title": observation.title,
        "content": observation.content,
        "source": observation.source,
        "tags": observation.tags,
        "valid_from": observation.valid_from,
        "salience": observation.salience,
        "valence": observation.valence,
        "layer": layer,
        "kind": kind,
        "entity": entity if isinstance(entity, str) and entity.strip() else record_id,
        "relation": dict(relation) if relation is not None else None,
    }


def _payload(record: Dict[str, Any], *, content: Optional[str] = None,
             tags: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
    """One record (or its planned after-state) as a JSON-safe payload."""
    return {
        "id": record["id"],
        "title": record["title"],
        "content": record["content"] if content is None else content,
        "source": record["source"],
        "tags": list(record["tags"] if tags is None else tags),
        "valid_from": record["valid_from"],
        "salience": record["salience"],
        "valence": record["valence"],
    }


def _before_payload(record: Dict[str, Any]) -> Dict[str, Any]:
    """The record's stored state as the plan's ``before``: the observation
    payload plus the layer and kind the planner read it at -- the state
    ``apply_plan``'s ledger and ``revert_plan`` replay from."""
    payload = _payload(record)
    payload["layer"] = record["layer"]
    payload["kind"] = record["kind"]
    return payload


def _payload_of(observation: Observation) -> Dict[str, Any]:
    """A stored observation as the same JSON-safe payload shape."""
    return {
        "id": observation.id,
        "title": observation.title,
        "content": observation.content,
        "source": observation.source,
        "tags": list(observation.tags),
        "valid_from": observation.valid_from,
        "salience": observation.salience,
        "valence": observation.valence,
    }


def _observation_from_payload(payload: Mapping[str, Any]) -> Observation:
    """A planned payload as an ``Observation`` (the shipped validation runs)."""
    return Observation(
        id=payload["id"],
        title=payload.get("title", payload["id"]),
        content=payload["content"],
        source=payload.get("source", ""),
        tags=tuple(payload.get("tags", ())),
        valid_from=payload.get("valid_from"),
        salience=payload.get("salience", 0.0),
        valence=payload.get("valence", 0.0),
    )


def _tagged(record: Dict[str, Any], *extra: str) -> Tuple[str, ...]:
    """The record's tags plus *extra*, deduplicated, order preserved."""
    return tuple(dict.fromkeys((*record["tags"], *extra)))


def _entry(
    record: Dict[str, Any],
    *,
    action: str,
    reason: str,
    destination: Tuple[str, str],
    provenance: Dict[str, Any],
    target: Optional[str] = None,
    record_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """One plan entry, with the documented key order."""
    return {
        "id": record["id"],
        "action": action,
        "destination": {"layer": destination[0], "kind": destination[1]},
        "reason": reason,
        "provenance": provenance,
        "before": _before_payload(record),
        "target": target,
        "record": record_payload,
        "relation": record["relation"],
    }


# --- the deterministic planner ------------------------------------------------------


def _reflection_episode(record: Dict[str, Any]) -> Dict[str, Any]:
    """One volatile record as a ``memory_reflection`` episode mapping."""
    return {
        "key": record["entity_key"],
        "value": record["content"],
        "content": record["content"],
        "timestamp": record["valid_from"],
        "episode_ids": [record["id"]],
        "salience": record["salience"],
        "valence": record["valence"],
    }


def _reflection_current(record: Dict[str, Any]) -> Dict[str, Any]:
    """One durable record as the reflection pass's current-record mapping."""
    return {
        "key": record["entity_key"],
        "id": record["id"],
        "value": record["content"],
        "content": record["content"],
        "valid_from": record["valid_from"],
        "episode_ids": [],
        "salience": record["salience"],
        "valence": record["valence"],
    }


def _promote_destination(record: Dict[str, Any]) -> Tuple[str, str]:
    """The promote destination: relational for a relation, else long-term."""
    if record["kind"] == "relation":
        return (RELATIONAL_LAYER, record["kind"])
    return (DEFAULT_TARGET_LAYER, record["kind"])


def _absorb_report(
    report: memory_reflection.ReflectionReport,
    group: List[Dict[str, Any]],
    acted: Dict[str, Dict[str, Any]],
) -> None:
    """Map one reflection report's resolved entries onto plan entries.

    The shipped pass decided; this only routes its outcomes. Every candidate
    carries the originating record id in its episode ids (the planner stamped
    it), and every merged/superseded outcome names its anchor through the
    resolved record's record id.
    """
    by_id = {record["id"]: record for record in group}

    def candidate_record(entry: memory_reflection.ReflectionEntry) -> Dict[str, Any]:
        if not entry.candidate.episode_ids:
            raise ValueError(
                "plan_placement: a reflection candidate carries no episode "
                "provenance; the planner stamps every episode id"
            )
        record = by_id.get(entry.candidate.episode_ids[0])
        if record is None:
            raise ValueError(
                f"plan_placement: the reflection pass resolved a candidate "
                f"outside the entity group: {entry.candidate.episode_ids[0]!r}"
            )
        return record

    def anchor_record_id(
        resolved: memory_reflection.Record, candidate: memory_reflection.ReflectionEntry
    ) -> str:
        """The anchor's record id behind one resolved merge/supersession.

        A durable anchor carries its storage id; an anchor this same pass
        promoted carries none, and its identity is its episode provenance --
        the one episode id that is not the candidate's own.
        """
        if resolved.record_id is not None:
            return resolved.record_id
        own = candidate.episode_ids[0] if candidate.episode_ids else None
        others = [eid for eid in resolved.episode_ids if eid != own]
        if len(others) == 1:
            return others[0]
        raise ValueError(
            "plan_placement: a reflection merge/supersession names an anchor "
            "this pass cannot identify"
        )

    for entry in report.promoted:
        record = candidate_record(entry)
        acted[record["id"]] = _entry(
            record,
            action="promote",
            reason="reflection-promoted",
            destination=_promote_destination(record),
            provenance={"rule": "memory_reflection.reflect", "category": "promoted"},
            record_payload=_payload(record, tags=_tagged(record, PLACEMENT_TAG)),
        )
    for entry in report.merged:
        record = candidate_record(entry)
        if entry.record is None:
            raise ValueError(
                f"plan_placement: the reflection merge for {record['id']!r} "
                "carries no merged record"
            )
        anchor_id = anchor_record_id(entry.record, entry.candidate)
        anchor = by_id.get(anchor_id)
        if anchor is None:
            raise ValueError(
                f"plan_placement: the reflection merge for {record['id']!r} "
                f"names anchor {anchor_id!r} outside the group"
            )
        # The shipped merged record carries the merged content, the accumulated
        # provenance and the aggregated affective metadata; its identity is the
        # anchor's (a pass-promoted anchor has no storage id of its own, so the
        # observation is re-addressed to the anchor record it merges into).
        merged = dataclass_replace(
            entry.record.to_observation(), id=anchor["id"], title=anchor["title"]
        )
        acted[record["id"]] = _entry(
            record,
            action="merge",
            reason="reflection-merged",
            destination=(anchor["layer"], anchor["kind"]),
            provenance={"rule": "memory_reflection.reflect", "category": "merged"},
            target=anchor["id"],
            record_payload=_payload_of(merged),
        )
    for entry in report.superseded:
        record = candidate_record(entry)
        if entry.superseded is None:
            raise ValueError(
                f"plan_placement: the reflection supersession for "
                f"{record['id']!r} carries no superseded record"
            )
        anchor_id = anchor_record_id(entry.superseded, entry.candidate)
        anchor = by_id.get(anchor_id)
        if anchor is None:
            raise ValueError(
                f"plan_placement: the reflection supersession for "
                f"{record['id']!r} names anchor {anchor_id!r} outside the group"
            )
        # S23(b): refutation marks without deleting -- the old record's
        # content survives verbatim and the mark travels in its tags.
        acted[anchor["id"]] = _entry(
            anchor,
            action="supersede",
            reason="reflection-superseded",
            destination=(anchor["layer"], anchor["kind"]),
            provenance={"rule": "memory_reflection.reflect", "category": "superseded"},
            target=record["id"],
            record_payload=_payload(
                anchor,
                tags=_tagged(anchor, SUPERSEDED_TAG, f"superseded-by:{record['id']}"),
            ),
        )
        acted[record["id"]] = _entry(
            record,
            action="promote",
            reason="reflection-superseding",
            destination=_promote_destination(record),
            provenance={
                "rule": "memory_reflection.reflect",
                "category": "superseding",
            },
            record_payload=_payload(record, tags=_tagged(record, PLACEMENT_TAG)),
        )
    for entry in report.skipped:
        record = candidate_record(entry)
        acted[record["id"]] = _entry(
            record,
            action="keep",
            reason="reflection-skipped",
            destination=(record["layer"], record["kind"]),
            provenance={
                "rule": "memory_reflection.reflect",
                "skip_reason": entry.reason or "skipped",
            },
        )
    for entry in report.flagged:
        record = candidate_record(entry)
        acted[record["id"]] = _entry(
            record,
            action="keep",
            reason="reflection-flagged",
            destination=(record["layer"], record["kind"]),
            provenance={
                "rule": "memory_reflection.reflect",
                "flag_reason": entry.reason or "unknown",
            },
        )


def _retention_item(record: Dict[str, Any]) -> memory_retention.RetentionItem:
    """One record as a ``RetentionItem`` for the shipped retention policy.

    A ``valid_from`` that is not a timezone-aware ISO instant is no evidence
    instant (``None``), the documented retention handling -- never a second
    reading of a date.
    """
    created_at: Optional[str] = None
    if record["valid_from"]:
        try:
            parsed = datetime.fromisoformat(record["valid_from"])
        except ValueError:
            parsed = None
        if parsed is not None and parsed.tzinfo is not None:
            created_at = record["valid_from"]
    return memory_retention.RetentionItem(
        id=record["id"],
        content=record["content"],
        created_at=created_at,
        salience=record["salience"],
    )


def plan_placement(
    records: Iterable[Any],
    *,
    policy: Optional[Mapping[str, Any]] = None,
    now: Optional[Union[float, Callable[[], float]]] = None,
) -> Dict[str, Any]:
    """The pure deterministic placement plan over *records* (see the module
    docstring for the plan shape, the vocabularies, the action-to-rule mapping
    and the order-invariant reconciliation rule).

    The planner never touches a store, never mutates its inputs and reads no
    clock beyond the injectable ``now``; equal inputs produce byte-identical
    plans. Malformed records, policies or clocks are loud ``ValueError``s.
    """
    instant = _resolve_now(now)
    resolved_policy = _resolve_policy(policy)
    try:
        batch = tuple(records)
    except TypeError as exc:
        raise ValueError(
            f"plan_placement: records must be an iterable of records, "
            f"got {records!r}"
        ) from exc

    normalized = [
        _coerce_record(item, position=position)
        for position, item in enumerate(batch)
    ]
    seen: set = set()
    registry = resolved_policy["identity"]
    for record in normalized:
        if record["id"] in seen:
            raise ValueError(
                f"plan_placement: duplicate record id {record['id']!r}"
            )
        seen.add(record["id"])
        if registry is not None:
            record["entity_key"] = memory_identity.canonicalize_key(
                record["entity"], registry
            )
        else:
            record["entity_key"] = memory_identity.canonical_key(record["entity"])

    # Order-invariant reconciliation (S23(b)): group by the canonical entity
    # key, then hand each group's FULL evidence set -- sorted by the documented
    # key -- to the shipped rules at once.
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for record in normalized:
        groups.setdefault(record["entity_key"], []).append(record)

    acted: Dict[str, Dict[str, Any]] = {}
    for entity_key in sorted(groups):
        group = sorted(
            groups[entity_key],
            key=lambda record: (record["valid_from"] or "", record["id"]),
        )
        durable = [r for r in group if r["layer"] in CURRENT_LAYERS]
        volatile = [r for r in group if r["layer"] not in CURRENT_LAYERS]
        if volatile:
            # The shipped pass decides: a volatile-only group promotes its
            # records (nothing current knows about their keys), and a group
            # with durable records classifies its volatile ones against them.
            report = memory_reflection.reflect(
                [_reflection_episode(record) for record in volatile],
                [_reflection_current(record) for record in durable],
                now=instant,
            )
            _absorb_report(report, group, acted)

    # One documented total order for every result: (entity_key, id).
    ordered = sorted(normalized, key=lambda record: (record["entity_key"], record["id"]))
    by_id = {record["id"]: record for record in ordered}

    for record in ordered:
        if record["id"] not in acted:
            acted[record["id"]] = _entry(
                record,
                action="keep",
                reason="stable",
                destination=(record["layer"], record["kind"]),
                provenance={"rule": "memory_placement.planner"},
            )

    # Schema gists (memory_schema.derive_schemas) over the records the
    # reflection pass left as keep: a tag group of min_support or more members
    # collapses into its anchor record as a gist form.
    remaining = [
        record for record in ordered if acted[record["id"]]["action"] == "keep"
    ]
    if remaining:
        schemas = memory_schema.derive_schemas(
            [
                {
                    "id": record["id"],
                    "title": record["title"],
                    "content": record["content"],
                    "tags": record["tags"],
                }
                for record in remaining
            ],
            min_support=resolved_policy["min_support"],
        )
        for schema in schemas:
            members = [
                record for record in remaining if record["id"] in schema.source_ids
            ]
            anchor = min(members, key=lambda record: record["id"])
            acted[anchor["id"]] = _entry(
                anchor,
                action="merge",
                reason="schema-gist",
                destination=(anchor["layer"], "gist"),
                provenance={
                    "rule": "memory_schema.derive_schemas",
                    "schema_id": schema.id,
                },
                target=anchor["id"],
                record_payload=_payload(
                    anchor,
                    content=schema.gist,
                    tags=_tagged(
                        anchor, GIST_TAG, schema.id, *schema.source_ids
                    ),
                ),
            )
            for member in members:
                if member["id"] != anchor["id"]:
                    acted[member["id"]] = _entry(
                        member,
                        action="keep",
                        reason="stable",
                        destination=(member["layer"], member["kind"]),
                        provenance={
                            "rule": "memory_schema.derive_schemas",
                            "schema_id": schema.id,
                            "role": "source",
                        },
                    )

    # Retention (memory_retention.classify_retention) over the records that
    # are still keep: archive candidates are evicted to the archival layer --
    # archived, never deleted (S8's append-only rule the retention surface
    # ships). The default threshold 0.0 retains every active record, so
    # eviction never fires without an explicit policy opt-in.
    if resolved_policy["retention_threshold"] > 0.0:
        keep_records = [
            record
            for record in ordered
            if acted[record["id"]]["action"] == "keep"
        ]
        if keep_records:
            items = tuple(_retention_item(record) for record in keep_records)
            _retained, archive_candidates = memory_retention.classify_retention(
                items,
                now=_epoch_to_iso(instant),
                threshold=resolved_policy["retention_threshold"],
            )
            for item in archive_candidates:
                record = by_id[item.id]
                acted[record["id"]] = _entry(
                    record,
                    action="evict",
                    reason="retention-archive",
                    destination=(resolved_policy["evict_layer"], record["kind"]),
                    provenance={
                        "rule": "memory_retention.classify_retention",
                    },
                    record_payload=_payload(
                        record, tags=_tagged(record, ARCHIVED_TAG)
                    ),
                )

    entries = [acted[record["id"]] for record in ordered]
    action_counts = {action: 0 for action in ACTIONS}
    for entry in entries:
        action_counts[entry["action"]] += 1
    return {
        "version": PLAN_VERSION,
        "entries": entries,
        "summary": {
            "records": len(normalized),
            "entities": len(groups),
            "entries": len(entries),
            "actions": action_counts,
        },
    }


# --- validation ------------------------------------------------------------------------


def _validate_relation_payload(
    entry_id: str, relation: Mapping[str, Any], ontology: memory_ontology.OntologySchema
) -> None:
    """The shipped ontology's verdict on one entry's typed relation.

    A schema-level refusal is re-raised as the planner's loud ``ValueError``
    with the exact ontology message inside, so a rejected plan names the entry
    and the schema violation in one refusal.
    """
    for field in ("subject_type", "predicate", "object_type"):
        value = relation.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"validate_plan: plan entry {entry_id!r} relation {field} "
                f"needs a non-blank string, got {value!r}"
            )
    try:
        ontology.validate_relation(
            relation["subject_type"], relation["predicate"], relation["object_type"]
        )
    except memory_ontology.OntologyValidationError as exc:
        raise ValueError(
            f"validate_plan: plan entry {entry_id!r}: ontology refused the "
            f"typed relation: {exc}"
        ) from exc


def validate_plan(
    plan: Any,
    records: Iterable[Any],
    *,
    ontology: Optional[memory_ontology.OntologySchema] = None,
) -> Dict[str, Any]:
    """Validate a placement plan BEFORE any write (all-or-nothing).

    Every check runs to completion before the result is returned, so a
    rejected plan applies nothing. Loud ``ValueError``s with exact messages:
    a non-mapping plan, an unknown version, a non-list ``entries``, a
    malformed entry, an entry id not among the records, an unknown action, an
    unknown destination layer or kind, a non-string reason, a non-mapping
    provenance or before-state, a ``merge``/``supersede`` target that is not a
    record id, a ``keep`` entry carrying a record payload, a non-``keep`` entry
    without one, a malformed relation payload, or -- when an ontology is
    supplied -- a typed relation the shipped ontology rejects.

    Returns ``{"valid": True, "entries": <count>, "action_counts": {...}}``.
    """
    if not isinstance(plan, Mapping):
        raise ValueError(
            f"validate_plan: plan must be a mapping, got {type(plan).__name__}"
        )
    version = plan.get("version")
    if version != PLAN_VERSION:
        raise ValueError(
            f"validate_plan: plan version must be {PLAN_VERSION}, got {version!r}"
        )
    entries_raw = plan.get("entries")
    if not isinstance(entries_raw, list):
        raise ValueError("validate_plan: plan entries must be a list")
    try:
        record_batch = tuple(records)
    except TypeError as exc:
        raise ValueError(
            f"validate_plan: records must be an iterable of records, "
            f"got {records!r}"
        ) from exc
    record_ids = {
        _coerce_record(item, position=position)["id"]
        for position, item in enumerate(record_batch)
    }
    action_counts = {action: 0 for action in ACTIONS}
    for index, entry in enumerate(entries_raw):
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"validate_plan: plan entry {index} must be a mapping, "
                f"got {type(entry).__name__}"
            )
        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise ValueError(
                f"validate_plan: plan entry {index} needs a non-blank string "
                f"id, got {entry_id!r}"
            )
        if entry_id not in record_ids:
            raise ValueError(
                f"validate_plan: plan entry id {entry_id!r} is not among the "
                "records"
            )
        action = entry.get("action")
        if action not in ACTIONS:
            known = ", ".join(ACTIONS)
            raise ValueError(
                f"validate_plan: plan entry {entry_id!r} has unknown action "
                f"{action!r}; expected one of {known}"
            )
        destination = entry.get("destination")
        if not isinstance(destination, Mapping):
            raise ValueError(
                f"validate_plan: plan entry {entry_id!r} needs a destination "
                f"mapping, got {type(destination).__name__}"
            )
        layer = destination.get("layer")
        kind = destination.get("kind")
        if layer not in DESTINATION_LAYERS:
            known = ", ".join(DESTINATION_LAYERS)
            raise ValueError(
                f"validate_plan: plan entry {entry_id!r} has unknown "
                f"destination layer {layer!r}; expected one of {known}"
            )
        if kind not in DESTINATION_KINDS:
            known = ", ".join(DESTINATION_KINDS)
            raise ValueError(
                f"validate_plan: plan entry {entry_id!r} has unknown "
                f"destination kind {kind!r}; expected one of {known}"
            )
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                f"validate_plan: plan entry {entry_id!r} needs a non-blank "
                f"string reason, got {reason!r}"
            )
        provenance = entry.get("provenance")
        if not isinstance(provenance, Mapping):
            raise ValueError(
                f"validate_plan: plan entry {entry_id!r} needs a provenance "
                f"mapping, got {type(provenance).__name__}"
            )
        before = entry.get("before")
        if not isinstance(before, Mapping):
            raise ValueError(
                f"validate_plan: plan entry {entry_id!r} needs a before-state "
                f"mapping, got {type(before).__name__}"
            )
        target = entry.get("target")
        if action in ("merge", "supersede"):
            if not isinstance(target, str) or target not in record_ids:
                raise ValueError(
                    f"validate_plan: plan entry {entry_id!r} action "
                    f"{action!r} needs a target record id among the records, "
                    f"got {target!r}"
                )
        record_payload = entry.get("record")
        if action == "keep":
            if record_payload is not None:
                raise ValueError(
                    f"validate_plan: plan entry {entry_id!r} action 'keep' "
                    "must carry no record payload"
                )
        elif not isinstance(record_payload, Mapping):
            raise ValueError(
                f"validate_plan: plan entry {entry_id!r} action {action!r} "
                f"needs a record payload mapping, got "
                f"{type(record_payload).__name__}"
            )
        relation = entry.get("relation")
        if relation is not None and not isinstance(relation, Mapping):
            raise ValueError(
                f"validate_plan: plan entry {entry_id!r} relation must be a "
                f"mapping or null, got {type(relation).__name__}"
            )
        if ontology is not None and relation is not None:
            _validate_relation_payload(entry_id, relation, ontology)
        action_counts[action] += 1
    return {
        "valid": True,
        "entries": len(entries_raw),
        "action_counts": action_counts,
    }


# --- apply ------------------------------------------------------------------------------


def _require_store(store: Any, context: str) -> None:
    """The layer-aware structural port contract, checked before any write."""
    if not callable(getattr(store, "read", None)) or not callable(
        getattr(store, "write", None)
    ):
        raise ValueError(
            f"{context}: store must expose callable read(layer, key) and "
            "write(layer, items)"
        )


def _observed(store: Any, layer: str, key: str) -> Optional[Dict[str, Any]]:
    """The store's observed state for one record, or ``None`` when absent."""
    found = store.read(layer, key)
    return _payload_of(found[0]) if found else None


def apply_plan(
    store: Any,
    plan: Any,
    *,
    ledger: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Apply a validated plan through the store's structural operations.

    The plan is re-validated (with the entries' before-states as the record
    set -- the self-contained validation) before the first write, so a rejected
    plan changes nothing; the input plan is never mutated. Every entry is
    applied in plan order: ``keep`` never writes; ``promote``/``merge`` write
    the planned record to its destination; ``supersede`` marks the record in
    place (content intact, S23(b)); ``evict`` relocates the record to its
    archival destination and evicts the source copy through the store's
    ``evict`` verb when it offers one. Applying the same plan twice is
    idempotent: the second run reports ``no-op`` entries and appends nothing
    to the ledger.

    The ledger: ``None`` keeps it in memory (reported, nothing durable); a
    ``str``/``Path`` appends one canonical JSON line per applied entry, in plan
    order. Each ledger entry records the entry ``id``, ``action``, the mutated
    ``record_id``, its ``layer``, the ``destination`` and the observed
    ``before`` state (``None`` when the record was absent from the store --
    ``revert_plan`` refuses loudly on such an entry).
    """
    _require_store(store, "apply_plan")
    if not isinstance(plan, Mapping):
        raise ValueError(
            f"apply_plan: plan must be a mapping, got {type(plan).__name__}"
        )
    entries_raw = plan.get("entries")
    if not isinstance(entries_raw, list):
        raise ValueError("apply_plan: plan entries must be a list")
    validate_plan(plan, [entry.get("before") for entry in entries_raw])

    ledger_path: Optional[Path] = None
    if ledger is not None:
        if not isinstance(ledger, (str, Path)) or not str(ledger).strip():
            raise ValueError(
                f"apply_plan: ledger must be a path string or Path, or None "
                f"for an in-memory ledger, got {ledger!r}"
            )
        ledger_path = Path(ledger)

    applied: List[Dict[str, Any]] = []
    ledger_entries: List[Dict[str, Any]] = []
    has_evict = callable(getattr(store, "evict", None))

    for entry in entries_raw:
        entry_id = entry["id"]
        action = entry["action"]
        destination = entry["destination"]
        if action == "keep":
            applied.append(
                {"id": entry_id, "action": action, "status": "no-op",
                 "destination": dict(destination)}
            )
            continue

        payload = entry["record"]
        assert isinstance(payload, Mapping)  # validate_plan pinned it
        before = entry["before"]
        assert isinstance(before, Mapping)

        if action in ("promote", "merge"):
            record_id = payload["id"]
            dest_layer = destination["layer"]
            existing = store.read(dest_layer, record_id)
            if existing and any(_payload_of(item) == dict(payload) for item in existing):
                applied.append(
                    {"id": entry_id, "action": action, "status": "no-op",
                     "destination": dict(destination)}
                )
                continue
            # The ledger's before-state is the store's observed state BEFORE
            # the write: the anchor for a merge, the source copy for a
            # promote. ``None`` when the record was absent from the store.
            if action == "promote":
                ledger_layer = before["layer"]
                observed_before = _observed(store, ledger_layer, record_id)
            else:
                ledger_layer = dest_layer
                observed_before = _observed(store, ledger_layer, record_id)
            store.write(dest_layer, [_observation_from_payload(payload)])
            ledger_entries.append(
                {
                    "id": entry_id,
                    "action": action,
                    "record_id": record_id,
                    "layer": ledger_layer,
                    "destination": dict(destination),
                    "before": observed_before,
                }
            )
        elif action == "supersede":
            record_id = entry_id
            layer = destination["layer"]
            existing = store.read(layer, record_id)
            if any(SUPERSEDED_TAG in item.tags for item in existing):
                applied.append(
                    {"id": entry_id, "action": action, "status": "no-op",
                     "destination": dict(destination)}
                )
                continue
            # S23(b): the mark replaces the stored record, so the ledger keeps
            # the pre-mark state observed here -- the evidence revert replays.
            observed_before = _observed(store, layer, record_id)
            store.write(layer, [_observation_from_payload(payload)])
            ledger_entries.append(
                {
                    "id": entry_id,
                    "action": action,
                    "record_id": record_id,
                    "layer": layer,
                    "destination": dict(destination),
                    "before": observed_before,
                }
            )
        else:  # evict
            record_id = entry_id
            dest_layer = destination["layer"]
            source_layer = before["layer"]
            existing = store.read(dest_layer, record_id)
            if existing and any(_payload_of(item) == dict(payload) for item in existing):
                applied.append(
                    {"id": entry_id, "action": action, "status": "no-op",
                     "destination": dict(destination)}
                )
                continue
            observed_before = _observed(store, source_layer, record_id)
            store.write(dest_layer, [_observation_from_payload(payload)])
            if has_evict:
                store.evict(source_layer, [record_id])
            ledger_entries.append(
                {
                    "id": entry_id,
                    "action": action,
                    "record_id": record_id,
                    "layer": source_layer,
                    "destination": dict(destination),
                    "before": observed_before,
                }
            )
        applied.append(
            {"id": entry_id, "action": action, "status": "applied",
             "destination": dict(destination)}
        )

    if ledger_path is not None and ledger_entries:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ledger_path, "a", encoding="utf-8") as handle:
            for ledger_entry in ledger_entries:
                handle.write(
                    json.dumps(ledger_entry, sort_keys=True, ensure_ascii=False)
                    + "\n"
                )
    return {"applied": applied, "ledger": ledger_entries}


# --- revert ------------------------------------------------------------------------------


def revert_plan(store: Any, ledger_entries: Iterable[Any]) -> Dict[str, Any]:
    """Replay the inverse operations of applied ledger entries.

    Entries are reverted in reverse application order. Each inverse replays
    from the recorded before-state: ``merge`` and ``supersede`` write the
    record's pre-state back to its layer (unmarking a supersession, restoring
    an anchor); ``promote`` and ``evict`` write the pre-state back to the
    source layer and evict the relocated copy from its destination through the
    store's ``evict`` verb. A relocation revert on a store that does not offer
    ``evict`` raises ``ValueError`` loudly rather than leaving a copy behind,
    and an entry that lacks the before-state needed to reverse raises
    ``ValueError`` with the exact message below. Returns
    ``{"restored": [...ids in revert order...], "count": n}``.
    """
    _require_store(store, "revert_plan")
    try:
        batch = tuple(ledger_entries)
    except TypeError as exc:
        raise ValueError(
            f"revert_plan: ledger_entries must be an iterable of ledger "
            f"entries, got {ledger_entries!r}"
        ) from exc
    restored: List[str] = []
    for entry in reversed(batch):
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"revert_plan: a ledger entry must be a mapping, "
                f"got {type(entry).__name__}"
            )
        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise ValueError(
                f"revert_plan: a ledger entry needs a non-blank string id, "
                f"got {entry_id!r}"
            )
        action = entry.get("action")
        if action not in ACTIONS:
            known = ", ".join(ACTIONS)
            raise ValueError(
                f"revert_plan: ledger entry {entry_id!r} has unknown action "
                f"{action!r}; expected one of {known}"
            )
        if action == "keep":
            continue
        before = entry.get("before")
        if not isinstance(before, Mapping) or "id" not in before:
            raise ValueError(
                f"revert_plan: ledger entry {entry_id!r} carries no "
                "before-state; refusing to revert"
            )
        layer = entry.get("layer")
        record_id = entry.get("record_id")
        if not isinstance(layer, str) or not isinstance(record_id, str):
            raise ValueError(
                f"revert_plan: ledger entry {entry_id!r} needs a layer and a "
                "record_id to restore"
            )
        observation = _observation_from_payload(before)
        if action in ("promote", "evict"):
            destination = entry.get("destination")
            if not isinstance(destination, Mapping) or "layer" not in destination:
                raise ValueError(
                    f"revert_plan: ledger entry {entry_id!r} reverts a "
                    "relocation but carries no destination"
                )
            if not callable(getattr(store, "evict", None)):
                raise ValueError(
                    f"revert_plan: ledger entry {entry_id!r} reverts a "
                    "relocation but the store does not offer evict(layer, "
                    "keys); refusing to leave a copy behind"
                )
            store.write(layer, [observation])
            store.evict(destination["layer"], [record_id])
        else:  # merge, supersede: the record was rewritten in place
            store.write(layer, [observation])
        restored.append(entry_id)
    return {"restored": restored, "count": len(restored)}
