"""Structure-aware context compaction (E10; specs S19, S23(a), S15, S7).

What this is: the second, structure-aware context-compaction mode beside the
shipped deterministic budget packing (``src/rhizoma/context/context_builder.py``). It is a
composition, not a new engine: every mechanism it runs is a shipped surface
called through its public interface -- the packing and the token counter from
``context_builder``, the episode->gist derivation from ``memory_schema``
(the ``schema_derive`` mechanism), the bi-temporal invalidation reading from
``contradiction`` -- and nothing here duplicates, replaces or modifies them.
Stdlib plus those shipped siblings is the entire import set; ``dependencies``
stays ``[]``; the module is inert by default: importing it registers nothing,
opens nothing, writes nothing, reads no environment knob, and the shipped
``build_context`` path is untouched.

The public API::

    compact_context(items, max_tokens, *,
                    mode="structure_aware",
                    compactable_kinds=("episode",),
                    pinned=(),
                    now=None) -> dict

Two documented modes:

* ``mode="deterministic"`` delegates to the shipped packing -- it calls
  ``context_builder.build_context`` on the same items and budget and carries
  its five result fields (``text``, ``items``, ``dropped``, ``tokens_used``,
  ``max_tokens``) unchanged -- plus an empty compaction record. For the same
  inputs it is byte-identical to what the shipped builder returns; the
  differential is pinned by ``tests/test_context_compaction.py``.
* ``mode="structure_aware"`` runs the S23(a) three-level deterministic ladder
  (absorbed from the ``lcm-lossless-context`` reference): the budget usage is
  measured by the shipped token counter (``build_context``'s own packed cost,
  which uses ``estimate_tokens``); above ``TAU_SOFT`` the compactable items
  are replaced by their gist derived through the shipped ``memory_schema``
  derivation (episodes -> gist -- never an invented summary), recording each
  gist with its ``source_ids``; still above ``TAU_HARD`` the remaining
  compactable detail is pruned deterministically. Protected, canonical and
  pinned items are never compacted; if they alone exceed the budget they are
  reported in ``dropped`` with reason ``budget`` rather than silently cut.

The three named mechanisms (S19), each mapped to a shipped surface and
recorded in the result:

* ``summarised`` -- gist replacements, derived through ``memory_schema.derive_schemas``
  (the ``schema_derive`` mechanism): one entry per derived schema carrying
  ``id``, ``topic``, ``gist``, ``source_ids`` and ``token_count``, in the
  derivation's documented total order;
* ``pruned`` -- items dropped to fit the budget, each carrying ``id``,
  ``kind``, ``reason`` (``budget`` or ``duplicate``) and ``source_ids``
  (the derivation provenance when the item is a gist, else empty);
* ``retracted`` -- items the shipped bi-temporal invalidation says are
  invalidated (``contradiction.decide_against_candidates`` +
  ``invalidations_from_decisions``): recorded, never deleted. The entry is the
  shipped sidecar entry minus its clock-derived transaction stamp
  ``expired_at`` (the compaction record must stay byte-identical for identical
  inputs; the sidecar shape keeps it), one entry per invalidated id -- the
  last binding decision for an id wins, the shipped resolution rule --
  ordered by id asc.

The classification rule, stated. Every item is exactly one of:

* ``pinned`` -- its ``id`` is in the caller-supplied ``pinned`` sequence;
* ``canonical`` -- it carries one of the two shipped canonical signals in the
  record shape: an ``id`` with the ``memory_schema`` derived-record prefix
  ``schema:`` (a derived gist is canonical by construction -- it carries its
  ``source_ids`` provenance and is citable), or a ``source`` in the shipped
  durable provenance vocabulary ``("knowledge", "ontology")`` -- the only
  source values the shipped adapters stamp as authoritative
  (``memory_stack.KnowledgeAdapter`` and the ``memory_ontology`` default);
* ``compactable`` -- its kind is in ``compactable_kinds`` and it is not
  pinned/canonical. The kind is read from the item's ``kind`` key, falling
  back to its ``layer`` key (first string value, stripped and lowercased);
  an item declaring no kind is protected -- compaction never guesses. Kind
  matching is case-insensitive and trimmed on both sides, so the caller's
  vocabulary is its own (the default ``("episode",)``; ``("episodic",)`` also
  matches the ``memory_stack.FUNCTIONAL_LEVELS`` spelling when declared);
* ``protected`` -- everything else.

The result shape, with its stable key order::

    {"mode", "text", "items", "dropped", "tokens_used", "max_tokens",
     "compaction": {"summarised", "pruned", "retracted", "level"}}

``level`` is ``0`` (no compaction needed), ``1`` (gists replaced) or ``2``
(pruning ran). ``text`` stays within ``max_tokens`` strictly for every
positive budget; ``tokens_used <= max_tokens`` always. Identical input
produces byte-identical JSON of the result. Input items are never mutated.

Degenerate budgets mirror the shipped builder: a non-positive ``max_tokens``
yields empty text, empty items, every input item reported in ``dropped`` with
reason ``budget``, ``tokens_used`` ``0`` and ``level`` ``0`` (the retraction
record is budget-independent and still computed).

Level 2 packs in two stages -- the protected/pinned set first against the
full budget, then the compactable detail (gists included) against the
remaining budget -- because the ladder forbids compacting protected items no
matter their priority; within each stage the shipped builder's priority order
(score desc, trust desc, recency desc, input index asc) applies. A documented
limit: at level 2 the two stages do not dedup across stages (protection wins
over global dedup); at levels 0 and 1 the single shipped packing pass keeps
the builder's global dedup.

An item the shipped derivation would refuse (no non-empty string ``title``,
non-string ``content``, or a duplicated id) is not gisted -- it stays
compactable detail for level 2; duplicated ids feed the derivation first-wins
(input order), matching the shipped builder's dedup spirit. A malformed
``tags`` field raises the shipped derivation's own ``ValueError`` -- no
coercion is added here.

Exact refusals (all ``ValueError``):

* unknown mode: ``"compact_context mode must be 'deterministic' or
  'structure_aware', got <mode!r>"``;
* bad ``compactable_kinds``: ``"compact_context compactable_kinds must be an
  iterable of non-empty strings, got <value!r>"``;
* bad ``pinned``: ``"compact_context pinned must be an iterable of non-empty
  strings, got <value!r>"``.

``now`` pins the instant the bi-temporal reading is taken; the shipped
decisions use it only for the transaction stamp, which the compaction record
drops, so the recorded set and its markers are data-derived and the result is
byte-identical even when ``now`` is ``None``.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from rhizoma.memory.contradiction import decide_against_candidates, invalidations_from_decisions

# The shipped dedup normalization, imported -- never reimplemented -- so the
# drop-reason labeling reads the builder's own content rule. Precedent for a
# cross-module private: src/rhizoma/memory/contradiction.py reads memory.py's _parse_timestamp.
from rhizoma.context.context_builder import _normalized_content, build_context
from rhizoma.memory.memory_schema import derive_schemas

__all__ = [
    "DEFAULT_COMPACTABLE_KINDS",
    "MODES",
    "TAU_HARD",
    "TAU_SOFT",
    "compact_context",
]

MODES: Tuple[str, ...] = ("deterministic", "structure_aware")
DEFAULT_COMPACTABLE_KINDS: Tuple[str, ...] = ("episode",)

# The ladder thresholds of the S23(a) three-level deterministic ladder
# (the lcm-lossless-context reference): above TAU_SOFT the compactable
# detail collapses to gists; still above TAU_HARD it is pruned. Stated
# priors that give the ladder its shape, not fitted parameters.
TAU_SOFT: float = 0.9
TAU_HARD: float = 1.0

# The two shipped canonical signals in the record shape (see the module
# docstring for the citations).
_CANONICAL_SCHEMA_PREFIX = "schema:"
_CANONICAL_SOURCES = ("knowledge", "ontology")

# The kind keys, in reading order: ``kind`` first, ``layer`` as the fallback.
_KIND_KEYS = ("kind", "layer")

# The measurement budget: an unbounded budget drops nothing, so the packed
# cost it reports is the full usage of the item set under the shipped token
# counter.
_UNBOUNDED: int = 1 << 62


def _validate_mode(mode: object) -> str:
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(
            "compact_context mode must be 'deterministic' or 'structure_aware', "
            f"got {mode!r}"
        )
    return mode


def _validate_name_sequence(value: object, label: str) -> Tuple[str, ...]:
    """One validation for the two caller-supplied string sequences."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise ValueError(
            f"compact_context {label} must be an iterable of non-empty "
            f"strings, got {value!r}"
        )
    values = tuple(value)
    if any(not isinstance(item, str) or not item.strip() for item in values):
        raise ValueError(
            f"compact_context {label} must be an iterable of non-empty "
            f"strings, got {value!r}"
        )
    return values


def _kind_of(item: Mapping[str, Any]) -> Optional[str]:
    """The item's kind: ``kind`` first, ``layer`` as the fallback, or ``None``.

    The first string value among the kind keys, stripped and lowercased; an
    item declaring no usable kind declares no kind -- compaction never guesses.
    """
    for key in _KIND_KEYS:
        value = item.get(key)
        if isinstance(value, str):
            stripped = value.strip().lower()
            if stripped:
                return stripped
    return None


def _is_canonical(item: Mapping[str, Any], item_id: Any) -> bool:
    """The shipped canonical signals: the derivation id prefix and the
    durable provenance sources (module docstring, with citations)."""
    if isinstance(item_id, str) and item_id.startswith(_CANONICAL_SCHEMA_PREFIX):
        return True
    source = item.get("source")
    return isinstance(source, str) and source in _CANONICAL_SOURCES


def _classify(
    item: Mapping[str, Any],
    pinned_ids: frozenset,
    compactable_kinds: frozenset,
) -> str:
    """One classification per item, in the documented precedence:
    pinned -> canonical -> compactable -> protected."""
    item_id = item.get("id")
    if isinstance(item_id, str) and item_id in pinned_ids:
        return "pinned"
    if _is_canonical(item, item_id):
        return "canonical"
    kind = _kind_of(item)
    if kind is not None and kind in compactable_kinds:
        return "compactable"
    return "protected"


def _packed_usage(bundle_items: List[Mapping[str, Any]]) -> int:
    """The budget usage of *bundle_items*, measured by the shipped token
    counter: ``build_context``'s own packed cost (deduped, priority-ordered)
    under an unbounded budget -- exactly what the assembled text will cost."""
    return build_context(bundle_items, max_tokens=_UNBOUNDED).tokens_used


def _retracted_records(
    pool: List[Mapping[str, Any]], now: Optional[float]
) -> List[Dict[str, Any]]:
    """The shipped bi-temporal invalidation reading over the pool.

    Every pair inside the pool is decided through the shipped
    ``contradiction`` functions (no sidecar, no file, no clock in the verdict:
    the decisions read ``created_at`` and the lexical rules only). Only the
    binding verdicts (``INVALIDATING_VERDICTS``) record, always against the
    earlier memory -- the shipped rule. The last binding decision per id wins
    (the shipped resolution rule) and the entries are ordered by id asc. The
    clock-derived transaction stamp ``expired_at`` is dropped: the compaction
    record must stay byte-identical for identical inputs, and the sidecar
    entry shape keeps it (src/rhizoma/memory/contradiction.py).
    """
    decisions = []
    for index, item in enumerate(pool):
        decisions.extend(
            decide_against_candidates(item, pool[index + 1 :], now=now)
        )
    entries = invalidations_from_decisions(decisions, now=now)
    latest: Dict[Any, Dict[str, Any]] = {}
    for entry in entries:
        latest[entry["id"]] = entry
    records: List[Dict[str, Any]] = []
    for item_id in sorted(latest):
        entry = dict(latest[item_id])
        entry.pop("expired_at", None)
        records.append(entry)
    return records


def _derivation_rows(
    compactable_items: List[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    """The compactable items in the shape the shipped derivation accepts.

    An item the derivation would refuse (no non-empty string ``id``/``title``,
    non-string ``content``) is skipped -- it stays compactable detail for the
    pruning level instead of poisoning the call. Duplicated ids feed the
    derivation first-wins (input order); empty content is filtered by the
    derivation itself, and an untagged item simply earns no group there.
    """
    rows: List[Dict[str, Any]] = []
    seen_ids = set()
    for item in compactable_items:
        item_id = item.get("id")
        title = item.get("title")
        content = item.get("content")
        if not isinstance(item_id, str) or not item_id:
            continue
        if not isinstance(title, str) or not title.strip():
            continue
        if not isinstance(content, str):
            continue
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        rows.append(
            {
                "id": item_id,
                "title": title,
                "content": content,
                "tags": item.get("tags") or (),
            }
        )
    return rows


def _is_duplicate(
    item: Mapping[str, Any], included: List[Mapping[str, Any]]
) -> bool:
    """Whether an included item already carries *item*'s id or normalized
    content -- the shipped builder's own dedup rule, read through its
    normalization (imported, never reimplemented)."""
    item_id = item.get("id")
    if item_id is not None:
        for other in included:
            if other.get("id") == item_id:
                return True
    normalized = _normalized_content(str(item.get("content") or ""))
    if normalized:
        for other in included:
            if _normalized_content(str(other.get("content") or "")) == normalized:
                return True
    return False


def _with_reason(item: Mapping[str, Any], reason: str) -> Dict[str, Any]:
    """A copy of *item* carrying its drop reason (the input is never mutated)."""
    entry = dict(item)
    entry["reason"] = reason
    return entry


def _pruned_entry(item: Mapping[str, Any], reason: str) -> Dict[str, Any]:
    """The compact pruning record: id, kind, reason, derivation provenance."""
    item_id = item.get("id")
    kind = _kind_of(item)
    source_ids = item.get("source_ids")
    return {
        "id": item_id,
        "kind": kind,
        "reason": reason,
        "source_ids": list(source_ids)
        if isinstance(source_ids, (list, tuple))
        else [],
    }


def _result(
    mode: str,
    text: str,
    items: List[Dict[str, Any]],
    dropped: List[Dict[str, Any]],
    tokens_used: int,
    max_tokens: int,
    compaction: Dict[str, Any],
) -> Dict[str, Any]:
    """The result in its documented stable key order."""
    return {
        "mode": mode,
        "text": text,
        "items": items,
        "dropped": dropped,
        "tokens_used": tokens_used,
        "max_tokens": max_tokens,
        "compaction": compaction,
    }


def _empty_compaction(level: int = 0) -> Dict[str, Any]:
    return {"summarised": [], "pruned": [], "retracted": [], "level": level}


def compact_context(
    items: Iterable[Mapping[str, Any]],
    max_tokens: int,
    *,
    mode: str = "structure_aware",
    compactable_kinds: Iterable[str] = DEFAULT_COMPACTABLE_KINDS,
    pinned: Iterable[str] = (),
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Compact *items* into a strict token budget, in one of two modes.

    ``mode="deterministic"`` delegates to the shipped ``build_context`` and is
    byte-identical to it plus an empty compaction record. ``mode="structure_aware"``
    runs the S23(a) ladder: above ``TAU_SOFT`` the compactable items collapse
    to gists through the shipped ``memory_schema`` derivation; still above
    ``TAU_HARD`` the remaining compactable detail is pruned. Pinned, canonical
    and protected items are never compacted; over-budget protected/pinned
    items are reported in ``dropped`` with reason ``budget``. The three named
    mechanisms (summarise, prune, retract) are recorded with their provenance;
    retracted items are recorded, never deleted. See the module docstring for
    the full contract, the classification rule and the exact refusals. The
    input items are never mutated.
    """
    _validate_mode(mode)
    kinds = tuple(
        kind.strip().lower()
        for kind in _validate_name_sequence(compactable_kinds, "compactable_kinds")
    )
    pinned_ids = frozenset(
        _validate_name_sequence(pinned, "pinned")
    )
    pool = list(items)

    if mode == "deterministic":
        # The shipped packing, called on the same items and budget; its five
        # result fields are carried unchanged (the differential pin).
        bundle = build_context(pool, max_tokens=max_tokens)
        return _result(
            "deterministic",
            bundle.text,
            bundle.items,
            bundle.dropped,
            bundle.tokens_used,
            bundle.max_tokens,
            _empty_compaction(),
        )

    compactable_set = frozenset(kinds)
    retracted = _retracted_records(pool, now)

    if max_tokens <= 0:
        # The shipped degenerate shape: empty text, everything reported.
        dropped = [_with_reason(item, "budget") for item in pool]
        return _result(
            "structure_aware",
            "",
            [],
            dropped,
            0,
            max_tokens,
            {"summarised": [], "pruned": [], "retracted": retracted, "level": 0},
        )

    classes = [_classify(item, pinned_ids, compactable_set) for item in pool]
    usage = _packed_usage(pool)

    summarised: List[Dict[str, Any]] = []
    pruned: List[Dict[str, Any]] = []

    if usage <= TAU_SOFT * max_tokens:
        level = 0
        working: List[Mapping[str, Any]] = pool
        working_classes: List[str] = classes
    else:
        level = 1
        # Level 1: the compactable detail collapses to gists through the
        # shipped derivation -- never an invented summary.
        compactable_items = [
            item
            for item, classification in zip(pool, classes)
            if classification == "compactable"
        ]
        schemas = derive_schemas(_derivation_rows(compactable_items))
        gisted_ids = set()
        for record in schemas:
            summarised.append(
                {
                    "id": record.id,
                    "topic": record.topic,
                    "gist": record.gist,
                    "source_ids": list(record.source_ids),
                    "token_count": record.token_count,
                }
            )
            gisted_ids.update(record.source_ids)
        working = []
        working_classes = []
        for item, classification in zip(pool, classes):
            if (
                classification == "compactable"
                and isinstance(item.get("id"), str)
                and item["id"] in gisted_ids
            ):
                continue
            working.append(item)
            working_classes.append(classification)
        for record in schemas:
            working.append(
                {
                    "id": record.id,
                    "title": record.topic,
                    "content": record.gist,
                    "kind": "gist",
                    "source_ids": list(record.source_ids),
                }
            )
            working_classes.append("compactable")
        if _packed_usage(working) > TAU_HARD * max_tokens:
            level = 2

    if level == 2:
        # Two-stage packing: the protected/pinned set first against the full
        # budget (never compacted, never cut -- over-budget items are reported
        # in ``dropped`` with their reason), then the compactable detail
        # against the remaining budget (whatever it cannot carry is pruned).
        must_keep = [
            item
            for item, classification in zip(working, working_classes)
            if classification in ("pinned", "canonical", "protected")
        ]
        optional = [
            item
            for item, classification in zip(working, working_classes)
            if classification == "compactable"
        ]
        packed_must = build_context(must_keep, max_tokens=max_tokens)
        dropped = [
            _with_reason(
                item,
                "duplicate" if _is_duplicate(item, packed_must.items) else "budget",
            )
            for item in packed_must.dropped
        ]
        remaining = max_tokens - packed_must.tokens_used
        packed_optional = build_context(optional, max_tokens=remaining)
        for item in packed_optional.dropped:
            pruned.append(
                _pruned_entry(
                    item,
                    "duplicate"
                    if _is_duplicate(item, packed_optional.items)
                    else "budget",
                )
            )
        text = "\n\n".join(
            part
            for part in (packed_must.text, packed_optional.text)
            if part
        )
        return _result(
            "structure_aware",
            text,
            packed_must.items + packed_optional.items,
            dropped,
            packed_must.tokens_used + packed_optional.tokens_used,
            max_tokens,
            {
                "summarised": summarised,
                "pruned": pruned,
                "retracted": retracted,
                "level": level,
            },
        )

    # Levels 0 and 1: the measured usage fits the budget, so the single
    # shipped packing pass includes everything; the guard below reports
    # anything unexpected rather than dropping it silently.
    packed = build_context(working, max_tokens=max_tokens)
    dropped = []
    for item in packed.dropped:
        if _classify(item, pinned_ids, compactable_set) == "compactable":
            pruned.append(
                _pruned_entry(
                    item,
                    "duplicate" if _is_duplicate(item, packed.items) else "budget",
                )
            )
        else:
            dropped.append(
                _with_reason(
                    item,
                    "duplicate" if _is_duplicate(item, packed.items) else "budget",
                )
            )
    return _result(
        "structure_aware",
        packed.text,
        packed.items,
        dropped,
        packed.tokens_used,
        max_tokens,
        {
            "summarised": summarised,
            "pruned": pruned,
            "retracted": retracted,
            "level": level,
        },
    )