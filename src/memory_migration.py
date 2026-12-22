"""Deterministic migration adapter: external memory shapes -> canonical rows.

Spec: ``odd/tasks/memory-migration.md`` T1 (S1).

A migration layer ingests memories from other systems (plain JSON exports,
Markdown note front-matter, generic memory APIs). Each system names its fields
its own way. This module is the one deterministic place that maps those shapes
onto the canonical record shape used by ``memory_stack.Observation`` and the
``local_store`` rows (``RECORD_FIELDS``: id, title, content, source, tags,
valid_from, salience, valence, plus a ``metadata`` dict for everything else),
so the rest of the stack never learns the external vocabulary.

Shape, and why each piece is here:

* **Pure and stdlib-only.** No clock, no randomness, no I/O: the same input
  always yields the same output, byte for byte, so a migration run is
  reproducible and diffable. ``hashlib`` (stable, unlike the salted builtin
  ``hash()``) derives the id when the external record carries none.
* **Tag slugs reuse ``candidate_store.normalize_tag_slug``.** It is importable
  from the same package and is the canonical slug shared by the transactive
  tag surface and the derived ``#tag`` facet index; reusing it guarantees a
  migrated tag matches the same ``#tag`` queries a native tag would. The
  fallback local slug function below exists only for the (unshipped) case of
  this module being used outside the package; the import is preferred and
  documented as the choice.
* **Batch collapse reuses ``dedup``.** ``find_duplicates`` proposes and decides
  near-duplicate paraphrases with the same MinHash/LSH/jaccard rule the
  retrieval pool uses; the migration layer only decides *which* member of a
  group survives (the newer ``valid_from``, ties to the later arrival) and
  reports the rest.
* **Invalidation, never deletion.** A superseded record is not dropped: it is
  returned in the ``invalidated`` list with its full adapted record and a
  contradiction-shaped entry (``kind``/``superseded_by``), mirroring
  ``contradiction.invalidations_from_decisions`` conceptually. The sidecar I/O
  stays out of this module; the caller decides how to persist the marks.
* **Defensive by contract.** Unknown keys ride into ``metadata`` and never
  raise; the only refusal is a record with no content
  (``MissingContentError``), because a memory without content has nothing to
  migrate and silently inventing one would be a lie.
"""

import hashlib
from typing import Any, Dict, List, Optional, Tuple

from candidate_store import normalize_tag_slug
from dedup import (
    DEFAULT_DEDUP_THRESHOLD,
    find_duplicates,
    jaccard,
    normalize_tokens,
    shingles,
)

__all__ = [
    "MissingContentError",
    "MemoryMigrationError",
    "adapt_batch",
    "adapt_record",
    "CONSUMED_KEYS",
]


class MemoryMigrationError(Exception):
    """Base of the errors the migration adapter raises."""


class MissingContentError(MemoryMigrationError):
    """A record carries no content: there is nothing to migrate."""


# The external keys this adapter reads. Everything else a record carries is
# preserved verbatim in ``metadata``; the list is the contract between the
# external vocabulary and the canonical shape.
CONSUMED_KEYS: Tuple[str, ...] = (
    "id",
    "title",
    "name",
    "content",
    "text",
    "body",
    "source",
    "origin",
    "tags",
    "labels",
    "created_at",
    "timestamp",
    "date",
    "salience",
    "valence",
)

# The aliases tried in order for each canonical field. First non-empty wins;
# the order is part of the contract and must not be reshuffled.
_CONTENT_KEYS: Tuple[str, ...] = ("content", "text", "body")
_TITLE_KEYS: Tuple[str, ...] = ("title", "name")
_SOURCE_KEYS: Tuple[str, ...] = ("source", "origin")
_TAG_KEYS: Tuple[str, ...] = ("tags", "labels")
_TIME_KEYS: Tuple[str, ...] = ("created_at", "timestamp", "date")


def _first_present(raw: Dict[str, Any], keys: Tuple[str, ...]) -> Optional[Any]:
    """The value of the first key in *keys* present and non-empty in *raw*."""
    for key in keys:
        value = raw.get(key)
        if value is not None and value != "":
            return value
    return None


def _coerce_bounded(value: Any, low: float, high: float) -> float:
    """A finite number clamped into ``[low, high]``; anything else is ``low``'s
    neutral ``0.0``.

    ``Observation`` refuses non-finite or out-of-range affective values, so a
    migration must hand it a legal number: a non-numeric or unreadable external
    value becomes the neutral ``0.0`` rather than breaking the whole batch, and
    a numeric one outside the range is clamped to its nearest bound.
    """
    if isinstance(value, bool):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if number != number or number in (float("inf"), float("-inf")):
        return 0.0
    return max(low, min(high, number))


def _slug_tags(value: Any) -> Tuple[str, ...]:
    """The canonical tag slugs of one external tags/labels field.

    A single string is one tag; a list/tuple is many. Each is normalized with
    ``candidate_store.normalize_tag_slug`` (the canonical slug shared with the
    ``#tag`` query facet), empty slugs are skipped, and the order of first
    appearance is kept with duplicates removed, so the result is deterministic
    and hashable like ``Observation.tags``.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        items: List[Any] = [value]
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
    else:
        items = [value]
    slugs: List[str] = []
    seen = set()
    for item in items:
        slug = normalize_tag_slug(item)
        if slug and slug not in seen:
            seen.add(slug)
            slugs.append(slug)
    return tuple(slugs)


def _derive_id(content: str) -> str:
    """A deterministic id for a record that carries none.

    ``hashlib.blake2b`` over the content: stable across processes (unlike the
    salted builtin ``hash()``), so two runs over the same export derive the
    same id. The prefix marks the row as migration-derived.
    """
    digest = hashlib.blake2b(content.encode("utf-8"), digest_size=8).hexdigest()
    return f"migration-{digest}"


def adapt_record(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Map one external record onto the canonical row shape.

    Returns a dict with the ``Observation``/LocalStore fields — ``id``,
    ``title``, ``content``, ``source``, ``tags`` (tuple of canonical slugs),
    ``valid_from``, ``salience``, ``valence`` — plus ``metadata``: every key
    the adapter does not consume, preserved verbatim and sorted by key so the
    canonical JSON serialization is byte-stable.

    Raises ``MissingContentError`` when the record carries no content under
    any of the content aliases; that is the only refusal. Unknown keys never
    raise. The input mapping is never mutated.
    """
    if not isinstance(raw, dict):
        raise MissingContentError(
            f"memory migration record must be a mapping, got {type(raw).__name__}"
        )

    content = _first_present(raw, _CONTENT_KEYS)
    if not isinstance(content, str) or not content.strip():
        raise MissingContentError(
            "memory migration record has no content "
            f"(tried {', '.join(_CONTENT_KEYS)}); refusing to migrate it"
        )

    record_id = raw.get("id")
    if record_id is None or record_id == "":
        record_id = _derive_id(content)
    record_id = str(record_id)

    title = _first_present(raw, _TITLE_KEYS)
    title = str(title) if title is not None else record_id

    source = _first_present(raw, _SOURCE_KEYS)
    source = str(source) if source is not None else ""

    valid_from = _first_present(raw, _TIME_KEYS)
    if valid_from is not None and not isinstance(valid_from, str):
        valid_from = str(valid_from)

    metadata = {
        key: raw[key]
        for key in sorted(raw)
        if key not in CONSUMED_KEYS
    }

    return {
        "id": record_id,
        "title": title,
        "content": content,
        "source": source,
        "tags": _slug_tags(_first_present(raw, _TAG_KEYS)),
        "valid_from": valid_from,
        "salience": _coerce_bounded(raw.get("salience"), 0.0, 1.0),
        "valence": _coerce_bounded(raw.get("valence"), -1.0, 1.0),
        "metadata": metadata,
    }


def _survivor_key(record: Dict[str, Any], index: int) -> Tuple[str, int]:
    """Ordering key deciding which member of a duplication group survives.

    The newer ``valid_from`` wins — a migration ingests the newer memory as
    the one that supersedes the older paraphrase — and a tie (including both
    undated) goes to the later arrival, the ordering the caller can reproduce.
    """
    return (record.get("valid_from") or "", index)


def _similarity(left: Dict[str, Any], right: Dict[str, Any]) -> float:
    """Jaccard of the two records' content shingles, for the audit entry."""
    left_shingles = shingles(list(normalize_tokens(left.get("content"))))
    right_shingles = shingles(list(normalize_tokens(right.get("content"))))
    return jaccard(left_shingles, right_shingles)


def adapt_batch(
    records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Adapt a batch and collapse its near-duplicate paraphrases.

    Returns ``(kept, invalidated)``:

    * ``kept`` — the adapted canonical records that survive, in arrival order;
    * ``invalidated`` — one entry per superseded record, carrying the full
      adapted record (nothing is deleted) and a contradiction-shaped mark:
      ``id``, ``kind="superseded"``, ``superseded_by`` (the survivor's id),
      ``similarity`` and ``record``.

    The collapse reuses ``dedup.find_duplicates`` (MinHash + banded LSH
    proposal, explicit jaccard decision at ``DEFAULT_DEDUP_THRESHOLD``,
    transitive closure) — the same rule the retrieval pool uses, so a
    migration cannot disagree with a later search about what is a paraphrase.
    Within each group the survivor is decided here by ``_survivor_key``.

    Raises ``MissingContentError`` if any record lacks content: a batch with
    one un-migratable record fails loudly rather than silently importing a
    partial migration.
    """
    adapted = [adapt_record(record) for record in records or ()]
    if len(adapted) < 2:
        return adapted, []

    invalidated: List[Dict[str, Any]] = []
    superseded: set = set()
    for group in find_duplicates(adapted, threshold=DEFAULT_DEDUP_THRESHOLD):
        members = [group.winner_index, *group.suppressed_indices]
        survivor = max(members, key=lambda index: _survivor_key(adapted[index], index))
        for index in members:
            if index == survivor:
                continue
            superseded.add(index)
            invalidated.append(
                {
                    "id": adapted[index]["id"],
                    "kind": "superseded",
                    "superseded_by": adapted[survivor]["id"],
                    "similarity": _similarity(adapted[survivor], adapted[index]),
                    "record": adapted[index],
                }
            )

    kept = [record for index, record in enumerate(adapted) if index not in superseded]
    return kept, invalidated