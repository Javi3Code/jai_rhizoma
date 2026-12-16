"""Memory Manager: the lifecycle owner of the functional memory levels.

Spec: ``odd/tasks/audit-improvements.md`` T9 (S7 memory manager -- the owner
of what is kept, modified, removed and retained -- and S8 memory
consolidation -- transforming conversations and experiences into persistent
knowledge).

The manager composes the shipped functional adapters from ``memory_stack``
(L0-L5), either by explicit mapping or by resolving registered adapters by
name, and owns the lifecycle decisions on top of them: what is saved,
updated, deleted and kept. It imports and uses the adapters and never
changes their semantics: an adapter that refuses a write (the read-only
knowledge level) still refuses, loudly, through the manager.

Ownership model: the manager keeps an ownership ledger of the records that
passed through it, keyed by layer and key. ``read`` serves the ledger, not
the raw adapter, so ``update`` replaces one canonical record per key even on
append-oriented adapters and ``delete`` removes ownership even where the
underlying storage is append-only; a durable adapter keeps its own history,
and that is stated here, not hidden. ``save`` validates records (non-empty
id/key and content), refuses to silently overwrite an existing key -- the
error names the key and points the caller at ``update`` -- and a rejected
call touches no adapter. ``update`` replaces an owned record and errors
clearly on a missing key, an id/key mismatch or an invalid record.
``delete`` removes an owned record and returns whether it existed; deleting
a missing key returns ``False`` and is logged as "nothing to delete", never
reported as a silent success as if the key had existed.

Consolidation (S8): ``consolidate(episode_keys)`` turns episode entries
(conversation/experience records, e.g. from the episodic layer) into durable
records in a target layer (``long_term`` by default). Per episode source key
the episodes are merged deterministically -- oldest first, ordered by
``(valid_from, id)`` regardless of the adapter's read order -- into one
consolidated record whose content joins the episode contents. Provenance is
preserved: the record carries the episode source, the contributing episode
ids in its tags and the earliest episode timestamp; ``provenance(layer, key)``
returns the contributing ``(episode id, timestamp)`` pairs. Consolidation is
idempotent: episodes already recorded in a key's provenance are never merged
twice, so consolidating the same episodes twice does not duplicate records.
Episodes with empty content are rejected into the report's skipped entries,
never written. The report names every promoted, merged and skipped key.

Reflection application (T21 -- S7/S8/S13 glue): ``apply_reflection(report, layer=...)``
is the one-call bridge between the pure ``memory_reflection`` pass and this manager.
Promoted records are persisted through ``save``'s own validation and no-overwrite
rules (the derived record's provenance tags and instant survive); merged records
replace the anchor through ``update``, keeping its identity; supersessions are
applied by retaining the closed old record in a per-key history ledger -- nothing
is physically deleted, so consultation of the original records stays possible --
and writing the new current record through ``save``/``update``. Skips (duplicate,
stale, already-reflected) and flagged unknowns are never written, and ``ApplyReport``
names every outcome with its counts. Applying the same report twice is idempotent:
an entry the ledger already holds is skipped as ``already-applied``, with no second
write and no duplicate history entry. The optional ``reflect`` convenience runs
``memory_reflection.reflect`` over the manager's episodic ledger records (or
caller-supplied episodes) and the target layer's current records, then applies the
report -- the whole dreaming lifecycle in one call. ``memory_reflection`` is
imported lazily inside those methods, so importing ``memory_manager`` never pulls
the contradiction/sources stack into the import graph of callers that never
reflect.

Source monitoring (T39, S12): ``sources_for(layer, key)`` and
``origin_chain(layer, key)`` are read-only queries derived from the same
ledger, provenance and history ``provenance`` and ``history`` expose -- no
new storage file, no ledger format change and no change to the existing
query semantics; they never mutate and raise loudly on an unknown layer or
key.

Every mutating operation appends one line to the decision log (``decisions``)
and an optional injected ``log`` callable receives the same lines, so the
caller always knows what was stored, modified, removed and kept. The clock is
injectable (any zero-argument callable returning POSIX seconds) and stamps a
consolidated record when episodes carry no timestamp. No network, no
scheduler, no external dependency: consolidation is an explicit curated step
the caller invokes, and ``dependencies = []`` stays.
"""

import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Tuple

import memory_stack
from memory_stack import (
    MemoryPort,
    Observation,
    _normalize_name,
    _validate_adapter,
    resolve_adapter,
)

# The default consolidation route: episode sources live in the episodic
# level (L4) and durable records land in the long-term level (L2).
DEFAULT_SOURCE_LAYER: str = "episodic"
DEFAULT_TARGET_LAYER: str = "long_term"

if TYPE_CHECKING:  # pragma: no cover - typing only; the runtime import is lazy
    import memory_reflection

# The tag every consolidated record carries, alongside its episode ids.
CONSOLIDATED_TAG: str = "consolidated"

__all__ = [
    "ApplyReport",
    "CONSOLIDATED_TAG",
    "ConsolidationReport",
    "DEFAULT_SOURCE_LAYER",
    "DEFAULT_TARGET_LAYER",
    "MemoryManager",
    "MemoryManagerError",
    "SkippedEntry",
    "SourceRecord",
]


class MemoryManagerError(Exception):
    """A lifecycle operation the manager refused to perform."""


@dataclass(frozen=True)
class SkippedEntry:
    """One consolidation entry that was neither promoted nor merged.

    ``key`` names the episode source key (or the episode id, for an empty
    entry) and ``reason`` is one of ``"no-episodes"``, ``"empty-content"``
    or ``"already-consolidated"``.
    """

    key: str
    reason: str


@dataclass(frozen=True)
class SourceRecord:
    """One source-monitoring evidence line behind a managed key (T39, S12).

    Derived read-only from the ledger, provenance and history the manager
    already keeps -- no new storage file, no ledger format change. ``source``
    is the origin of the evidence (the retained record's subject, the episode
    source key for a consolidated contribution, the current record's source,
    or ``"owner-ledger"`` when the record carries no source of its own);
    ``action`` is one of ``"superseded"``, ``"consolidated"`` or
    ``"current"``; ``at`` is the ISO instant the evidence was recorded or
    closed (``None`` when the ledger carries none); ``item_id`` is the
    contributing episode id for a consolidated line and the key otherwise;
    and ``valid_from`` is the ISO validity start of the evidence (``None``
    when the ledger carries none).
    """

    source: str
    action: str
    at: Optional[str]
    item_id: str
    valid_from: Optional[str]


@dataclass(frozen=True)
class ConsolidationReport:
    """What one ``consolidate`` call decided, per episode source key."""

    promoted: Tuple[str, ...] = ()
    merged: Tuple[str, ...] = ()
    skipped: Tuple[SkippedEntry, ...] = ()


@dataclass(frozen=True)
class ApplyReport:
    """What one ``apply_reflection`` call decided, per reflection entry.

    ``promoted``/``merged``/``superseded`` name the keys written through the
    manager's own rules. ``skipped`` and ``flagged`` carry ``(key, reason)``
    pairs: the pass's skips (``duplicate``, ``stale``, ``already-reflected``),
    its flagged unknowns, and entries the ledger already holds
    (``already-applied``, the idempotency skip). ``counts`` summarises the
    five categories.
    """

    promoted: Tuple[str, ...] = ()
    merged: Tuple[str, ...] = ()
    superseded: Tuple[str, ...] = ()
    skipped: Tuple[Tuple[str, str], ...] = ()
    flagged: Tuple[Tuple[str, str], ...] = ()

    @property
    def counts(self) -> Dict[str, int]:
        return {
            "promoted": len(self.promoted),
            "merged": len(self.merged),
            "superseded": len(self.superseded),
            "skipped": len(self.skipped),
            "flagged": len(self.flagged),
        }


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


class MemoryManager:
    """The owner of what is kept, modified, removed and retained.

    Composed from functional level adapters by explicit mapping (values may
    be adapter instances or names resolved through ``memory_stack``) or from
    the whole registry when no mapping is given. Layer names are normalized
    (stripped and lowercased) exactly as ``memory_stack`` normalizes them, and
    a layer may be given only once.
    """

    def __init__(
        self,
        adapters: Optional[Mapping] = None,
        *,
        clock: Optional[Callable[[], float]] = None,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        if clock is not None and not callable(clock):
            raise ValueError("memory manager clock must be a callable")
        if log is not None and not callable(log):
            raise ValueError("memory manager log must be a callable")
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self._log = log
        self._adapters: Dict[str, MemoryPort] = {}
        self._records: Dict[str, Dict[str, Observation]] = {}
        self._history: Dict[str, Dict[str, List["memory_reflection.Record"]]] = {}
        self._provenance: Dict[
            Tuple[str, str], Tuple[Tuple[str, str], ...]
        ] = {}
        self._decisions: List[str] = []
        for name, adapter in self._resolve_adapters(adapters).items():
            self._adapters[name] = adapter
            self._records[name] = {}
            self._history[name] = {}

    # --- composition -------------------------------------------------------

    def _resolve_adapters(self, adapters: Optional[Mapping]) -> Dict[str, MemoryPort]:
        resolved: Dict[str, MemoryPort] = {}
        if adapters is None:
            source = dict(memory_stack.ADAPTERS)
            if not source:
                raise ValueError(
                    "no memory adapters are registered; register adapters in "
                    "memory_stack or pass an explicit mapping"
                )
            for name, adapter in source.items():
                resolved[_normalize_name(name, context="MemoryManager")] = adapter
            return resolved
        if not isinstance(adapters, Mapping):
            raise ValueError(
                "adapters must be a mapping of layer name to adapter, or None "
                "to resolve the registered adapters"
            )
        for raw_name, value in adapters.items():
            key = _normalize_name(raw_name, context="MemoryManager")
            if key in resolved:
                raise ValueError(f"memory layer {key!r} was given twice")
            if isinstance(value, str):
                resolved[key] = resolve_adapter(value)
            else:
                _validate_adapter(value)
                resolved[key] = value
        return resolved

    @property
    def layers(self) -> Tuple[str, ...]:
        """The composed layer names, in composition order."""
        return tuple(self._adapters)

    @property
    def decisions(self) -> Tuple[str, ...]:
        """Every decision the manager has taken, in chronological order."""
        return tuple(self._decisions)

    def _record_decision(self, line: str) -> None:
        self._decisions.append(line)
        if self._log is not None:
            self._log(line)

    def _require_layer(self, layer: object) -> str:
        try:
            key = _normalize_name(layer, context="MemoryManager")
        except ValueError as exc:
            raise MemoryManagerError(str(exc)) from exc
        if key not in self._adapters:
            known = ", ".join(self._adapters) or "(none)"
            raise MemoryManagerError(
                f"layer {key!r} is not composed in this manager; "
                f"composed layers: {known}"
            )
        return key

    # --- record validation ---------------------------------------------------

    def _coerce_record(self, item: object, *, context: str) -> Observation:
        """One record -- an ``Observation`` or a mapping -- fully validated."""
        if isinstance(item, Observation):
            record = item
        elif isinstance(item, Mapping):
            record = self._record_from_mapping(item, context=context)
        else:
            raise MemoryManagerError(
                f"{context}: record must be an Observation or a mapping, "
                f"got {type(item).__name__}"
            )
        if not isinstance(record.id, str) or not record.id.strip():
            raise MemoryManagerError(
                f"{context}: record id must be a non-empty string"
            )
        if not isinstance(record.content, str) or not record.content.strip():
            raise MemoryManagerError(
                f"{context}: record content must be a non-empty string "
                f"(id {record.id!r})"
            )
        return record

    def _record_from_mapping(self, item: Mapping, *, context: str) -> Observation:
        identifier = item.get("id")
        content = item.get("content")
        title = item.get("title")
        if title is None:
            title = identifier if isinstance(identifier, str) else ""
        tags = item.get("tags")
        if tags is None:
            tags = ()
        if not isinstance(tags, (list, tuple)):
            raise MemoryManagerError(
                f"{context}: tags must be a list or tuple when present"
            )
        valid_from = item.get("valid_from")
        if valid_from is not None and not isinstance(valid_from, str):
            raise MemoryManagerError(
                f"{context}: valid_from must be a string or None when present"
            )
        try:
            return Observation(
                id=identifier,
                title=title,
                content=content,
                source=str(item.get("source") or ""),
                tags=tuple(tags),
                valid_from=valid_from,
                salience=item.get("salience", 0.0),
                valence=item.get("valence", 0.0),
            )
        except ValueError as exc:
            # The affective validation of ``Observation`` (T31) is the one
            # interpretation of the ranges; the manager reports it as its own
            # lifecycle refusal, with the context, instead of letting the
            # bare ValueError escape.
            raise MemoryManagerError(f"{context}: {exc}") from exc

    # --- lifecycle: save / update / delete / read ---------------------------

    def save(self, layer: str, items: Iterable) -> int:
        """Store validated records under new keys; return how many were stored.

        Every record is validated before the first write, so a rejected batch
        -- an invalid record or a key the manager already owns -- touches no
        adapter. An existing key is never silently overwritten: the error
        names the key and tells the caller to use ``update``.
        """
        layer_key = self._require_layer(layer)
        try:
            batch = tuple(items)
        except TypeError as exc:
            raise MemoryManagerError(
                f"save to layer {layer_key!r} needs an iterable of records, "
                f"got {items!r}"
            ) from exc
        context = f"save to layer {layer_key!r}"
        records = [self._coerce_record(item, context=context) for item in batch]
        owned = self._records[layer_key]
        seen = set()
        for record in records:
            if record.id in owned:
                raise MemoryManagerError(
                    f"layer {layer_key!r} already holds a record for key "
                    f"{record.id!r}; use update(layer, key, item) to modify it"
                )
            if record.id in seen:
                raise MemoryManagerError(
                    f"{context} contains duplicate key {record.id!r}"
                )
            seen.add(record.id)
        if records:
            self._adapters[layer_key].write(tuple(records))
            for record in records:
                owned[record.id] = record
            self._record_decision(
                f"saved {len(records)} record(s) to layer {layer_key!r}"
            )
        return len(records)

    def update(self, layer: str, key: str, item: object) -> Observation:
        """Replace an existing record; return the new canonical record.

        The key must already be owned (a missing key errors and points at
        ``save``), the record's id must match the key, and the record must
        pass the same validation as ``save``. A rejected update writes
        nothing.
        """
        layer_key = self._require_layer(layer)
        context = f"update of key {key!r} in layer {layer_key!r}"
        record = self._coerce_record(item, context=context)
        owned = self._records[layer_key]
        if key not in owned:
            raise MemoryManagerError(
                f"layer {layer_key!r} does not hold a record for key "
                f"{key!r}; use save(layer, items) to create it"
            )
        if record.id != key:
            raise MemoryManagerError(
                f"{context} was given a record with id {record.id!r}; "
                "the record id must match the key"
            )
        self._adapters[layer_key].write([record])
        owned[key] = record
        self._record_decision(f"updated key {key!r} in layer {layer_key!r}")
        return record

    def delete(self, layer: str, key: str) -> bool:
        """Remove an owned record; return whether it existed.

        Deleting a missing key is not an error and never a silent success:
        the return is ``False`` and the decision log says nothing was
        deleted. The manager stops serving the key; an append-only adapter
        keeps its own history, which the manager does not rewrite.
        """
        layer_key = self._require_layer(layer)
        owned = self._records[layer_key]
        existed = key in owned
        if existed:
            del owned[key]
        self._record_decision(
            f"deleted key {key!r} from layer {layer_key!r}"
            if existed
            else f"delete of key {key!r} in layer {layer_key!r} "
            "found nothing to delete"
        )
        return existed

    def read(self, layer: str, key: str) -> Tuple[Observation, ...]:
        """The records the manager owns under *key* (zero or one).

        Reads are served from the ownership ledger, never from raw adapter
        state: a deleted key reads as nothing and an append-oriented adapter
        never surfaces stale duplicates behind the manager's back.
        """
        layer_key = self._require_layer(layer)
        record = self._records[layer_key].get(key)
        return (record,) if record is not None else ()

    # --- consolidation (S8) --------------------------------------------------

    def consolidate(
        self,
        episode_keys: Iterable[str],
        *,
        source_layer: Optional[str] = None,
        target_layer: Optional[str] = None,
    ) -> ConsolidationReport:
        """Turn episode entries into durable records in *target_layer*.

        Each episode source key is read from *source_layer* (``episodic`` by
        default) and its episodes are merged deterministically -- oldest
        first, ordered by ``(valid_from, id)`` -- into one consolidated
        record written to *target_layer* (``long_term`` by default). The
        record preserves provenance: its source is the episode key, its tags
        carry the contributing episode ids and its ``valid_from`` is the
        earliest episode timestamp (the injected clock stamps it when no
        episode carries one). Episodes already recorded in the key's
        provenance are never merged twice, so consolidating the same episodes
        twice does not duplicate records; empty-content entries are rejected
        into the report, never written. Layers are validated before any
        adapter is read.

        Affective metadata (T31, S1/S5) aggregates over every valid
        contributing episode of the key, with the documented rule: ``salience``
        is the max of the contributing episodes' saliences and ``valence`` is
        the mean of their valences. The rule is deterministic given the source
        state and leaves the provenance, tags and ``valid_from`` semantics
        exactly as they were; episodes without the fields aggregate the zero
        defaults, so an episode set predating the fields consolidates
        identically to before.
        """
        source_key = self._require_layer(
            source_layer if source_layer is not None else DEFAULT_SOURCE_LAYER
        )
        target_key = self._require_layer(
            target_layer if target_layer is not None else DEFAULT_TARGET_LAYER
        )
        try:
            raw_keys = tuple(episode_keys)
        except TypeError as exc:
            raise MemoryManagerError(
                f"consolidate needs an iterable of episode keys, got {episode_keys!r}"
            ) from exc
        keys: List[str] = []
        seen = set()
        for raw in raw_keys:
            if not isinstance(raw, str) or not raw.strip():
                raise MemoryManagerError(
                    f"consolidate needs non-empty string episode keys, got {raw!r}"
                )
            if raw not in seen:
                seen.add(raw)
                keys.append(raw)

        source_port = self._adapters[source_key]
        target_port = self._adapters[target_key]
        promoted: List[str] = []
        merged: List[str] = []
        skipped: List[SkippedEntry] = []

        for key in keys:
            episodes = source_port.read(key)
            if not episodes:
                skipped.append(SkippedEntry(key, "no-episodes"))
                continue
            valid = []
            for episode in episodes:
                if isinstance(episode.content, str) and episode.content.strip():
                    valid.append(episode)
                else:
                    skipped.append(SkippedEntry(episode.id, "empty-content"))
            if not valid:
                continue
            ordered = sorted(valid, key=lambda e: (e.valid_from or "", e.id))
            proven_key = (target_key, key)
            known = self._provenance.get(proven_key, ())
            known_pairs = set(known)
            new_episodes = [
                e for e in ordered if (e.id, e.valid_from or "") not in known_pairs
            ]
            if not new_episodes:
                skipped.append(SkippedEntry(key, "already-consolidated"))
                continue
            existing = self._records[target_key].get(key)
            new_content = "\n".join(e.content for e in new_episodes)
            content = (
                f"{existing.content}\n{new_content}"
                if existing is not None
                else new_content
            )
            all_ids = {episode_id for episode_id, _ in known} | {
                e.id for e in new_episodes
            }
            timestamps = [ts for _, ts in known] + [
                e.valid_from or "" for e in new_episodes
            ]
            earliest = min((ts for ts in timestamps if ts), default="")
            # The documented T31 aggregation rule: salience = max of the
            # contributing episodes, valence = mean of their valences, over
            # every valid episode of the key (earlier and new alike).
            salience = max(episode.salience for episode in valid)
            valence = sum(episode.valence for episode in valid) / len(valid)
            record = Observation(
                id=key,
                title=key,
                content=content,
                source=key,
                tags=(CONSOLIDATED_TAG, *sorted(all_ids)),
                valid_from=earliest if earliest else _iso(self._clock()),
                salience=salience,
                valence=valence,
            )
            target_port.write([record])
            self._records[target_key][key] = record
            self._provenance[proven_key] = known + tuple(
                (e.id, e.valid_from or "") for e in new_episodes
            )
            if existing is not None:
                merged.append(key)
            else:
                promoted.append(key)

        report = ConsolidationReport(
            promoted=tuple(promoted), merged=tuple(merged), skipped=tuple(skipped)
        )
        self._record_decision(
            f"consolidated episodes into layer {target_key!r}: "
            f"promoted={len(promoted)}, merged={len(merged)}, "
            f"skipped={len(skipped)}"
        )
        return report

    def provenance(self, layer: str, key: str) -> Tuple[Tuple[str, str], ...]:
        """The ``(episode id, timestamp)`` pairs behind a consolidated record."""
        layer_key = self._require_layer(layer)
        return tuple(self._provenance.get((layer_key, key), ()))

    # --- source monitoring (T39, S12) ---------------------------------------

    def sources_for(self, layer: str, key: str) -> Tuple[SourceRecord, ...]:
        """The source-monitoring evidence behind *key*, in deterministic order.

        Read-only: every line is derived from the ledger, provenance and
        history the manager already keeps -- nothing is written, no decision
        line is appended, no adapter is touched, and the existing
        ``provenance``/``history``/ledger semantics are unchanged. The order
        is the origin order: retained superseded records first (history
        order), then the contributing episodes of a consolidation (recorded
        order), then the current record last.

        An unknown layer raises the manager's layer error; a key with no
        record, no provenance and no history in the layer raises a loud
        ``MemoryManagerError`` naming the key.
        """
        layer_key = self._require_layer(layer)
        owned = self._records[layer_key]
        history = self._history.get(layer_key, {}).get(key, ())
        pairs = self._provenance.get((layer_key, key), ())
        record = owned.get(key)
        if not history and not pairs and record is None:
            raise MemoryManagerError(
                f"layer {layer_key!r} holds no source records for key {key!r}"
            )
        records: List[SourceRecord] = []
        for closed in history:
            records.append(
                SourceRecord(
                    source=closed.subject or key,
                    action="superseded",
                    at=(
                        _iso(closed.invalid_at)
                        if closed.invalid_at is not None
                        else None
                    ),
                    item_id=key,
                    valid_from=(
                        _iso(closed.timestamp)
                        if closed.timestamp is not None
                        else None
                    ),
                )
            )
        for episode_id, timestamp in pairs:
            records.append(
                SourceRecord(
                    source=key,
                    action="consolidated",
                    at=timestamp or None,
                    item_id=episode_id,
                    valid_from=timestamp or None,
                )
            )
        if record is not None:
            records.append(
                SourceRecord(
                    source=record.source or "owner-ledger",
                    action="current",
                    at=record.valid_from,
                    item_id=record.id,
                    valid_from=record.valid_from,
                )
            )
        return tuple(records)

    def origin_chain(self, layer: str, key: str) -> Tuple[str, ...]:
        """The chain of item ids that produced *key*: superseded keys first.

        The retained history's keys in order, then the current record's id
        when the ledger still owns the key. A deleted key keeps its chain --
        the retained history is the evidence, and nothing is physically
        deleted. Unknown layers and keys raise the same loud errors as
        ``sources_for``.
        """
        layer_key = self._require_layer(layer)
        owned = self._records[layer_key]
        history = self._history.get(layer_key, {}).get(key, ())
        record = owned.get(key)
        if not history and record is None:
            raise MemoryManagerError(
                f"layer {layer_key!r} holds no origin chain for key {key!r}"
            )
        chain = [closed.key for closed in history]
        if record is not None:
            chain.append(record.id)
        return tuple(chain)

    # --- reflection application (T21: S7/S8/S13 glue) -----------------------

    def apply_reflection(
        self, report: "memory_reflection.ReflectionReport", *, layer: str = DEFAULT_TARGET_LAYER
    ) -> ApplyReport:
        """Persist one ``memory_reflection`` report through the manager's rules.

        This is the glue that turns the pure dreaming pass into lifecycle
        decisions without changing the pass or any adapter:

        * **promoted** entries are stored with ``save``'s own validation and
          its no-silent-overwrite rule -- a key the ledger already holds under
          a different record is refused loudly, never overwritten;
        * **merged** entries replace the anchor record with ``update``, keeping
          the anchor's identity and accumulating both provenances;
        * **superseded** entries retain the closed old record in the per-key
          history ledger (``history``) -- deprecated, named as ``superseded_by``
          and stamped ``invalid_at`` -- so nothing is physically deleted, and
          write the new current record through ``update`` (or ``save`` when the
          key is unowned);
        * **skipped** and **flagged** entries are never written; their reasons
          travel into the report.

        Every entry is resolved against the ledger before the first write, so a
        conflicting report touches no adapter. Applying the same report twice is
        idempotent: an entry the ledger already holds is skipped as
        ``already-applied``, with no second write and no duplicate history.
        """
        import memory_reflection

        if not isinstance(report, memory_reflection.ReflectionReport):
            raise MemoryManagerError(
                "apply_reflection needs a memory_reflection.ReflectionReport, "
                f"got {type(report).__name__}"
            )
        layer_key = self._require_layer(layer)
        owned = self._records[layer_key]

        # Resolve every record-bearing entry before the first write, so a
        # conflicting report touches no adapter (the all-or-nothing rule
        # ``save`` follows per batch).
        plan: List[Tuple[str, str, Observation, Optional["memory_reflection.Record"]]] = []
        skipped: List[Tuple[str, str]] = []
        for category, entries in (
            ("promoted", report.promoted),
            ("merged", report.merged),
            ("superseded", report.superseded),
        ):
            for entry in entries:
                if entry.record is None:
                    raise MemoryManagerError(
                        f"a {category} reflection entry for key {entry.key!r} "
                        "carries no record"
                    )
                observation = entry.record.to_observation()
                existing = owned.get(observation.id)
                if existing == observation:
                    skipped.append((observation.id, "already-applied"))
                    continue
                if category == "promoted" and existing is not None:
                    raise MemoryManagerError(
                        f"layer {layer_key!r} already holds a different record "
                        f"for key {observation.id!r}; apply_reflection never "
                        "silently overwrites -- use update(layer, key, item)"
                    )
                closed: Optional["memory_reflection.Record"] = None
                if category == "superseded":
                    if entry.superseded is None:
                        raise MemoryManagerError(
                            f"a superseded reflection entry for key "
                            f"{entry.key!r} carries no superseded record"
                        )
                    closed = entry.superseded
                plan.append((category, observation.id, observation, closed))

        promoted: List[str] = []
        merged: List[str] = []
        superseded: List[str] = []
        for category, key, observation, closed in plan:
            if closed is not None:
                history = self._history[layer_key].setdefault(key, [])
                if closed not in history:
                    history.append(closed)
            if key in owned:
                self.update(layer_key, key, observation)
            else:
                self.save(layer_key, [observation])
            if category == "promoted":
                promoted.append(key)
            elif category == "merged":
                merged.append(key)
            else:
                superseded.append(key)

        for entry in report.skipped:
            skipped.append((entry.key, entry.reason or "skipped"))
        flagged = [(entry.key, entry.reason or "unknown") for entry in report.flagged]

        self._record_decision(
            f"applied reflection report to layer {layer_key!r}: "
            f"promoted={len(promoted)}, merged={len(merged)}, "
            f"superseded={len(superseded)}, skipped={len(skipped)}, "
            f"flagged={len(flagged)}"
        )
        return ApplyReport(
            promoted=tuple(promoted),
            merged=tuple(merged),
            superseded=tuple(superseded),
            skipped=tuple(skipped),
            flagged=tuple(flagged),
        )

    def history(self, layer: str, key: str) -> Tuple["memory_reflection.Record", ...]:
        """The closed records retained behind *key* in *layer*, in order.

        Superseded records are never physically deleted: ``apply_reflection``
        retains each closed ``memory_reflection.Record`` -- deprecated, named
        as ``superseded_by`` and stamped ``invalid_at`` -- so consultation of
        the original records always remains possible (S12/S15).
        """
        layer_key = self._require_layer(layer)
        return tuple(self._history.get(layer_key, {}).get(key, ()))

    def _current_records(self, layer_key: str) -> List[Dict[str, object]]:
        """The layer's ledger records as reflection-shaped mappings.

        Provenance travels in the tags: every tag except the reflection marker
        is an originating episode id, so a second pass recognises its own
        episodes behind each key instead of duplicating the record.
        """
        import memory_reflection

        return [
            {
                "key": key,
                "id": record.id,
                "value": record.content,
                "content": record.content,
                "valid_from": record.valid_from,
                "episode_ids": [
                    tag
                    for tag in record.tags
                    if tag and tag != memory_reflection.REFLECTED_TAG
                ],
                "salience": record.salience,
                "valence": record.valence,
            }
            for key, record in self._records[layer_key].items()
        ]

    def reflect(
        self,
        episodes: Optional[Iterable] = None,
        *,
        source_layer: Optional[str] = None,
        layer: str = DEFAULT_TARGET_LAYER,
        extractor: Optional[Callable] = None,
        now: Optional[object] = None,
    ) -> Tuple["memory_reflection.ReflectionReport", ApplyReport]:
        """One dreaming lifecycle call: reflect over traces, then apply.

        Runs ``memory_reflection.reflect`` -- the pure pass -- over *episodes*
        (the manager's ``episodic`` ledger records by default, or caller
        traces) and the current records of *layer* (``long_term`` by default),
        then applies the report through ``apply_reflection``. Returns the
        ``(report, applied)`` pair. The reflection instant defaults to the
        manager's injected clock, so a manager with a pinned clock reflects
        deterministically; ``now`` overrides it.
        """
        import memory_reflection

        layer_key = self._require_layer(layer)
        if episodes is None:
            source_key = self._require_layer(
                source_layer if source_layer is not None else DEFAULT_SOURCE_LAYER
            )
            episodes = tuple(self._records[source_key].values())
        report = memory_reflection.reflect(
            episodes,
            self._current_records(layer_key),
            extractor=extractor,
            now=self._clock if now is None else now,
        )
        applied = self.apply_reflection(report, layer=layer_key)
        return report, applied