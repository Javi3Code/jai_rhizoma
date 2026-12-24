"""Pluggable layered memory composition: ports, registry and stack.

Spec: ``odd/tasks/graph-mem-wiki-layers.md`` T4 (S4, S6) and
``odd/tasks/audit-improvements.md`` T4 (S1, the functional levels L0-L5).

This module is a seam, not a storage system. A memory layer is a
``MemoryPort``: a ``name``, ``read(key) -> tuple[Observation, ...]`` and
``write(items) -> int``. Any object with those members satisfies the protocol
structurally -- no base class, no import of this module needed by an adapter --
so a caller can inject its own implementation without coupling to a concrete
store. The standard library is the entire dependency list.

What the layers are: a cache-like hierarchy of hot and cold places, named by
``LAYER_ORDER`` and described by ``LAYERS``. ``brain_analogy`` is explicitly a
METAPHOR and never a biological claim: it says which familiar role a layer plays
so the names are readable, nothing more.

Configuration is inert by default. ``RHIZOMA_MEMORY_LAYERS`` (legacy
``JAI_CTX_MEMORY_LAYERS``) is a
comma-separated list of layer names; blank, ``off``, ``-`` and whitespace mean
"no layers", and then ``stack_from_env`` returns an empty stack without
resolving or touching any adapter. Parsing is deterministic: names are
lowercased and stripped, empty segments are skipped, duplicates keep their
first occurrence, and an unknown layer name raises ``ValueError`` instead of
being silently dropped -- a typo must not look like a working configuration.

Operations compose over the ports:

* ``promote(src, dst, items)`` reads source keys (or accepts ``Observation``
  items directly) and writes the collected observations to the destination in
  input order;
* ``evict(layer, keys)`` delegates to the adapter's optional ``evict(keys)``
  verb, because the minimal read/write protocol has no delete operation; an
  adapter without it fails loudly with ``MemoryStackError``;
* ``consolidate(dst, key, sources=None)`` reads ``key`` from the source layers
  in composition order (or the explicit order given), merges observations
  deduplicating by ``id`` with the first occurrence winning, and writes the
  merged tuple to ``dst``.

The module also ships the functional memory levels of S1: ``FUNCTIONAL_LEVELS``
names L0-L5 (working, short_term, long_term, knowledge, episodic, relational)
and one stdlib-only adapter per level lives below. They are *not* part of
``LAYER_ORDER`` and ``MemoryStack`` never composes them: they satisfy the same
``MemoryPort`` protocol, are registered only when a caller calls
``register_adapter`` explicitly, and the default registry stays empty, so an
unset environment changes nothing. Each adapter takes its clock, path and
documents by injection, so tests pin time and storage without touching the
process environment or the filesystem outside the injected path.

Durable handoff (``odd/tasks/memory-os.md`` T47, S3): which adapters persist.
The episodic adapter (L4) can opt into durability with a ``path`` keyword: its
append-only episode log loads at init from a versioned JSON document
(``{"version": 1, "episodes": [...]}``) and persists atomically (temp file
plus ``os.replace``) after every non-empty write, so a restart on the same
path sees the identical log. The long-term adapter (L2) has always persisted
this way at its required path. The working, short-term, knowledge and
relational adapters stay in-memory by design -- they are hot, volatile or
derived levels, and only the episodic log feeds consolidation. Without a
path the episodic adapter is inert: no file is ever created and every
existing behaviour is byte-identical. The intended host flow is: write
episodes (``EpisodicMemoryAdapter.write``) -> ``MemoryManager.consolidate``
(episode sources into the durable target layer, idempotent through its own
durable ledger) -> optional ``MemoryManager.reflect``. With both layers
durable, consolidation survives a process restart without re-seeding: the
reopened adapters and ledger produce the same records, provenance and
decisions, and re-consolidating the same episodes duplicates nothing.
"""

import json
import math
import os
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import (
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Set,
    Tuple,
    Union,
    runtime_checkable,
)

# The knob this module reads. It is always passed as a mapping by a caller;
# when the argument is omitted the process environment is the fallback.
# ``RHIZOMA_MEMORY_LAYERS`` is the head of the chain, with the legacy
# ``JAI_CTX_MEMORY_LAYERS`` as the second link (T1, S4).
MEMORY_LAYERS_ENV: str = "RHIZOMA_MEMORY_LAYERS"
MEMORY_LAYERS_LEGACY_ENV: str = "JAI_CTX_MEMORY_LAYERS"


@dataclass(frozen=True)
class Observation:
    """One memory item as a layer sees it: identity, text, provenance, time.

    Frozen so a stack can hand the same value between layers without a layer
    rewriting it behind the caller's back. ``tags`` is normalized to a tuple in
    ``__post_init__`` so a list passed by a caller cannot make the value
    unhashable later.

    Affective metadata (T31, S1/S5): ``salience`` in ``[0.0, 1.0]`` and
    ``valence`` in ``[-1.0, 1.0]`` are optional, defaulted to ``0.0`` and
    appended after the existing fields, so positional construction stays
    compatible. Both are validated in ``__post_init__``: a finite number only
    (bools refused), salience within ``[0.0, 1.0]``, valence within
    ``[-1.0, 1.0]``; an invalid value raises ``ValueError`` with the exact
    text ``"Observation <field> must be a finite number, got <value!r>"`` or
    ``"Observation <field> must be within [<low>, <high>], got <value!r>"``.
    Absent fields leave every existing observation and output unchanged.
    """

    id: str
    title: str
    content: str
    source: str = ""
    tags: Tuple[str, ...] = ()
    valid_from: Optional[str] = None
    salience: float = 0.0
    valence: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.tags, tuple):
            object.__setattr__(self, "tags", tuple(self.tags))
        object.__setattr__(
            self,
            "salience",
            _validate_affective(self.salience, "salience", low=0.0, high=1.0),
        )
        object.__setattr__(
            self,
            "valence",
            _validate_affective(self.valence, "valence", low=-1.0, high=1.0),
        )


def _validate_affective(
    value: object, field: str, *, low: float, high: float,
    subject: str = "Observation",
) -> float:
    """The one validation for every affective metadata field.

    Finite numbers only (``bool`` refused, as the adapters refuse it for their
    numeric knobs), inside ``[low, high]``; anything else is a loud
    ``ValueError`` naming the field and the offending value. Used by
    ``Observation`` and by ``memory_reflection`` for its candidate and record
    mappings, so there is exactly one interpretation of the ranges.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"{subject} {field} must be a finite number, got {value!r}"
        )
    number = float(value)
    if number < low or number > high:
        raise ValueError(
            f"{subject} {field} must be within [{low}, {high}], got {value!r}"
        )
    return number


@dataclass(frozen=True)
class LayerSpec:
    """What one layer is, in operational terms, with a labelled metaphor."""

    name: str
    residence: str
    volatility: str
    brain_analogy: str
    cost_hint: str


LAYER_ORDER: Tuple[str, ...] = ("l1", "l2", "ram", "gpu", "disk")

# The functional memory levels of S1 (audit T4): L0 working, L1 short-term,
# L2 long-term, L3 knowledge, L4 episodic, L5 relational. They name the
# shipped adapters below, never a ``MemoryStack`` composition, and stay
# disjoint from ``LAYER_ORDER``.
FUNCTIONAL_LEVELS: Tuple[str, ...] = (
    "working",
    "short_term",
    "long_term",
    "knowledge",
    "episodic",
    "relational",
)

LAYERS: Mapping[str, LayerSpec] = MappingProxyType(
    {
        "l1": LayerSpec(
            name="l1",
            residence="process-local hot slot, smallest and fastest",
            volatility="volatile: lost when the process exits",
            brain_analogy=(
                "METAPHOR ONLY: sensory memory -- a brief perceptual buffer of "
                "what just arrived; not a biological claim"
            ),
            cost_hint="cheapest to read, smallest capacity",
        ),
        "l2": LayerSpec(
            name="l2",
            residence="process-local warm cache, second tier beside l1",
            volatility="volatile: cleared on restart",
            brain_analogy=(
                "METAPHOR ONLY: working memory -- the small attended set "
                "currently in use; not a biological claim"
            ),
            cost_hint="cheap, one step slower than l1",
        ),
        "ram": LayerSpec(
            name="ram",
            residence="host memory staging tier",
            volatility="volatile: cleared on host restart",
            brain_analogy=(
                "METAPHOR ONLY: hippocampal consolidation -- a staging area that "
                "gathers items before they move to long-term storage; not a "
                "biological claim"
            ),
            cost_hint="moderate latency, larger than the cache tiers",
        ),
        "gpu": LayerSpec(
            name="gpu",
            residence="accelerator memory for bulk and parallel work",
            volatility="volatile: faster but smaller than host memory",
            brain_analogy=(
                "METAPHOR ONLY: fast parallel activation -- a hot workspace for "
                "bulk recall, not a distinct organ; not a biological claim"
            ),
            cost_hint="high bandwidth, capacity bounded by the device",
        ),
        "disk": LayerSpec(
            name="disk",
            residence="durable local storage across sessions",
            volatility="durable: survives process and host restarts",
            brain_analogy=(
                "METAPHOR ONLY: neocortical long-term store -- durable storage "
                "where consolidated items live; not a biological claim"
            ),
            cost_hint="cheapest per byte, slowest to read",
        ),
    }
)


class MemoryStackError(Exception):
    """A stack operation was asked of an adapter that cannot perform it."""


@runtime_checkable
class MemoryPort(Protocol):
    """What a memory layer exposes to the stack, and nothing more.

    Structural on purpose: an adapter satisfies it by having these members,
    never by inheriting from anything in this module.
    """

    @property
    def name(self) -> str:
        """The adapter's own name, advisory for diagnostics."""

    def read(self, key: str) -> Tuple[Observation, ...]:
        """Observations stored under *key*, in the adapter's own order."""

    def write(self, items: Iterable[Observation]) -> int:
        """Accept *items* and return how many were written."""


# --- functional memory adapters (L0-L5, audit T4 / S1) ----------------------


class WorkingMemoryAdapter:
    """L0 working memory: a bounded in-process store with LRU eviction.

    The store lives only for this process's lifetime and holds at most
    ``capacity`` observations. A write that overflows the capacity drops the
    least-recently-used entry first; reading an observation marks it recently
    used. Observations are addressed by ``id``: ``read(key)`` returns the
    observations written under that id, in write order.

    The executive surface (T39, S12) adds three explicit operations on top of
    the port protocol -- ``update``, ``inhibit``/``release`` and the
    ``active_ids`` query -- each with loud validation and exact error
    messages. An adapter that never sees an executive call behaves exactly as
    it shipped: no default, registry or ``MemoryStack`` behaviour changes.
    """

    def __init__(self, name: str = "working", *, capacity: int = 128) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(
                f"working memory capacity must be a positive integer, got {capacity!r}"
            )
        self._name = name
        self._capacity = capacity
        self._entries: "OrderedDict[int, Tuple[str, Observation]]" = OrderedDict()
        self._inhibited: Set[int] = set()
        self._seq = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return len(self._entries)

    def read(self, key: str) -> Tuple[Observation, ...]:
        matched: List[Observation] = []
        for entry_id in list(self._entries):
            entry_key, observation = self._entries[entry_id]
            if entry_key == key:
                if entry_id in self._inhibited:
                    continue
                self._entries.move_to_end(entry_id)
                matched.append(observation)
        return tuple(matched)

    def write(self, items: Iterable[Observation]) -> int:
        batch = tuple(items)
        for observation in batch:
            self._seq += 1
            self._entries[self._seq] = (observation.id, observation)
        while len(self._entries) > self._capacity:
            entry_id, _ = self._entries.popitem(last=False)
            self._inhibited.discard(entry_id)
        return len(batch)

    # --- executive operations (T39, S12) ----------------------------------

    def _require_stored_entry_ids(self, item_id: object, *, op: str) -> List[int]:
        """The stored entry ids addressed by *item_id*, or a loud refusal.

        One validation for every executive operation: a non-string or blank
        item id, and an id the store does not hold, are both ``ValueError``s
        raised before any mutation, so a rejected call touches nothing.
        """
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(
                f"working memory {op} needs a non-empty string item id, "
                f"got {item_id!r}"
            )
        entry_ids = [
            entry_id
            for entry_id, (stored_id, _) in self._entries.items()
            if stored_id == item_id
        ]
        if not entry_ids:
            raise ValueError(
                f"working memory {op}: no stored item with id {item_id!r}"
            )
        return entry_ids

    def update(self, item_id: str, item: Observation) -> None:
        """Replace the stored item with *item_id*, in place.

        The first stored entry with that id (the oldest one, when an id was
        written more than once) is replaced and keeps its position and its LRU
        recency: an update is a correction of what is held, not a fresh use,
        so the eviction order is unchanged. Capacity is unchanged -- the slot
        was already counted -- and the slot's inhibition state is preserved.

        Loud refusals, all before any mutation: a non-string or blank *item_id*
        (``"working memory update needs a non-empty string item id, got ..."``),
        an unknown id (``"working memory update: no stored item with id ..."``),
        a non-``Observation`` item (``"working memory update needs an
        Observation, got ..."``) and an item whose id does not match
        *item_id* (``"working memory update: item id ... does not match the
        requested id ..."``).
        """
        entry_ids = self._require_stored_entry_ids(item_id, op="update")
        if not isinstance(item, Observation):
            raise ValueError(
                f"working memory update needs an Observation, "
                f"got {type(item).__name__}"
            )
        if item.id != item_id:
            raise ValueError(
                f"working memory update: item id {item.id!r} does not match "
                f"the requested id {item_id!r}"
            )
        entry_id = entry_ids[0]
        stored_key, _ = self._entries[entry_id]
        self._entries[entry_id] = (stored_key, item)

    def inhibit(self, item_id: str) -> None:
        """Mark every stored entry with *item_id* as inhibited (idempotent).

        An inhibited entry is retained in storage -- it still counts toward
        capacity, still participates in the eviction order, and ``len`` still
        counts it -- but ``read`` excludes it while the inhibition holds and
        ``active_ids`` leaves it out. Inhibition is reversible suppression,
        like executive control, never deletion: ``release`` brings the item
        back exactly as it was. An unknown, non-string or blank id is a loud
        ``ValueError`` (``"working memory inhibit: no stored item with id
        ..."`` / ``"working memory inhibit needs a non-empty string item id,
        got ..."``) and touches nothing.
        """
        for entry_id in self._require_stored_entry_ids(item_id, op="inhibit"):
            self._inhibited.add(entry_id)

    def release(self, item_id: str) -> None:
        """Lift the inhibition on every stored entry with *item_id*.

        Idempotent: releasing a non-inhibited stored entry changes nothing.
        The same loud refusals as ``inhibit`` apply, with ``release`` in the
        message (``"working memory release: no stored item with id ..."``).
        """
        for entry_id in self._require_stored_entry_ids(item_id, op="release"):
            self._inhibited.discard(entry_id)

    def active_ids(self) -> Tuple[str, ...]:
        """The ids of the non-inhibited stored entries, oldest (LRU) first."""
        return tuple(
            observation.id
            for entry_id, (_, observation) in self._entries.items()
            if entry_id not in self._inhibited
        )


class ShortTermMemoryAdapter:
    """L1 short-term memory: TTL eviction against an injectable clock.

    Every written observation carries the expiry ``now + ttl_seconds``, where
    ``now`` comes from the injectable ``clock`` (any zero-argument callable
    returning POSIX seconds, ``time.time`` by default). An entry expires
    exactly when ``now >= write_time + ttl_seconds``; ``read`` never returns
    an expired entry and prunes expired entries from storage as it reads.
    """

    def __init__(
        self,
        name: str = "short_term",
        *,
        ttl_seconds: float = 300.0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or ttl_seconds <= 0
        ):
            raise ValueError(
                f"short-term memory ttl_seconds must be a positive number, "
                f"got {ttl_seconds!r}"
            )
        if clock is not None and not callable(clock):
            raise ValueError("short-term memory clock must be a callable")
        self._name = name
        self._ttl_seconds = float(ttl_seconds)
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self._entries: Dict[str, List[Tuple[Observation, float]]] = {}

    @property
    def name(self) -> str:
        return self._name

    def read(self, key: str) -> Tuple[Observation, ...]:
        now = self._clock()
        kept: List[Tuple[Observation, float]] = []
        live: List[Observation] = []
        for observation, expiry in self._entries.get(key, ()):
            if expiry > now:
                kept.append((observation, expiry))
                live.append(observation)
        if kept:
            self._entries[key] = kept
        else:
            self._entries.pop(key, None)
        return tuple(live)

    def write(self, items: Iterable[Observation]) -> int:
        batch = tuple(items)
        expiry = self._clock() + self._ttl_seconds
        for observation in batch:
            self._entries.setdefault(observation.id, []).append((observation, expiry))
        return len(batch)


def _observation_to_row(observation: Observation) -> Dict[str, object]:
    """One observation as a JSON-safe row; the inverse is ``_row_to_observation``."""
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


def _row_to_observation(row: object) -> Optional[Observation]:
    """A stored row as an ``Observation``, or ``None`` when the row is unusable."""
    if not isinstance(row, Mapping):
        return None
    identifier = row.get("id")
    title = row.get("title")
    content = row.get("content")
    if not isinstance(identifier, str) or not isinstance(title, str) or not isinstance(
        content, str
    ):
        return None
    tags = row.get("tags") or ()
    if not isinstance(tags, (list, tuple)):
        return None
    try:
        salience = _validate_affective(row.get("salience", 0.0), "salience", low=0.0, high=1.0)
        valence = _validate_affective(row.get("valence", 0.0), "valence", low=-1.0, high=1.0)
    except ValueError:
        # A row whose affective metadata is malformed is unusable, exactly
        # like a row with a malformed id: the damaged file costs the
        # long-term memory, never the caller.
        return None
    return Observation(
        id=identifier,
        title=title,
        content=content,
        source=str(row.get("source") or ""),
        tags=tuple(str(tag) for tag in tags),
        valid_from=row.get("valid_from"),
        salience=salience,
        valence=valence,
    )


# The long-term sidecar version (T16). Every persisted file stamps an additive
# ``sidecar_version`` key at the top; a file with no stamp is a legacy store and
# reads as version 1, so existing stores keep working byte-for-byte. A file
# stamped with a version this build does not know reads as empty state -- the
# adapter's standing rule for damage, never a raise; the loud refusal lives at
# the backup/restore gate.
LONG_TERM_SIDECAR_VERSION_KEY = "sidecar_version"
LONG_TERM_VERSION = 1


class LongTermMemoryAdapter:
    """L2 long-term memory: durable JSON persistence at an injectable path.

    Observations are addressed by ``id`` and round-trip through a JSON file at
    ``path``: a second adapter opened on the same path reads back exactly what
    the first wrote. The file is only touched on a non-empty write (atomic
    temp-file plus rename), never at construction, and an unreadable or damaged
    file reads as empty state instead of raising -- a damaged file costs the
    long-term memory, never the caller.
    """

    def __init__(self, name: str = "long_term", *, path: Union[str, Path]) -> None:
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError("long-term memory needs a non-empty path")
        self._name = name
        self._path = Path(path)
        self._data: Dict[str, Observation] = {}
        self._load()

    @property
    def name(self) -> str:
        return self._name

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._data = {}
            return
        loaded: Dict[str, Observation] = {}
        if isinstance(raw, dict):
            if LONG_TERM_SIDECAR_VERSION_KEY in raw:
                version = raw[LONG_TERM_SIDECAR_VERSION_KEY]
                if (
                    not isinstance(version, int)
                    or isinstance(version, bool)
                    or version != LONG_TERM_VERSION
                ):
                    # A file stamped with a version this build does not know
                    # reads as empty state -- the adapter's standing rule for
                    # damage, never a raise. The loud refusal lives at the
                    # backup/restore gate.
                    self._data = {}
                    return
            for key, row in raw.items():
                if key == LONG_TERM_SIDECAR_VERSION_KEY:
                    # The version stamp is metadata, not an observation.
                    continue
                observation = _row_to_observation(row)
                if observation is not None:
                    loaded[str(key)] = observation
        self._data = loaded

    def _persist(self) -> None:
        # The stamp is written first so a pathological observation id colliding
        # with the reserved key degrades to an unversioned (tolerated) file
        # rather than dropping the observation: the row wins the key, and an
        # unstamped file reads as version 1 exactly as a legacy store does.
        payload: Dict[str, object] = {
            LONG_TERM_SIDECAR_VERSION_KEY: LONG_TERM_VERSION
        }
        for key, observation in self._data.items():
            payload[key] = _observation_to_row(observation)
        text = json.dumps(payload, ensure_ascii=False) + "\n"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_name(self._path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self._path)

    def read(self, key: str) -> Tuple[Observation, ...]:
        observation = self._data.get(key)
        return (observation,) if observation is not None else ()

    def write(self, items: Iterable[Observation]) -> int:
        batch = tuple(items)
        if not batch:
            return 0
        for observation in batch:
            self._data[observation.id] = observation
        self._persist()
        return len(batch)


class KnowledgeAdapter:
    """L3 knowledge base: a read-only view over knowledge documents.

    Documents come from an in-memory mapping (``documents``: key -> text) or
    from files (``paths``; the document key is the file stem). ``read(key)``
    serves one observation per document; a missing or unreadable file reads as
    no document, and a changed file is seen on the next read -- the view is
    live, never a copy. The port's ``write`` refuses loudly: this level is
    documentation, and a read-only surface must never silently drop a write.
    """

    def __init__(
        self,
        name: str = "knowledge",
        *,
        documents: Optional[Mapping[str, str]] = None,
        paths: Optional[Iterable[Union[str, Path]]] = None,
    ) -> None:
        docs: Dict[str, str] = {}
        if documents is not None:
            for key, text in documents.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(
                        "knowledge documents need non-empty string keys"
                    )
                docs[key] = "" if text is None else str(text)
        files: Dict[str, Path] = {}
        if paths is not None:
            for raw in paths:
                if not isinstance(raw, (str, Path)) or not str(raw).strip():
                    raise ValueError(
                        "knowledge paths need non-empty strings or Path values"
                    )
                files[Path(raw).stem] = Path(raw)
        self._name = name
        self._documents = docs
        self._files = files

    @property
    def name(self) -> str:
        return self._name

    @staticmethod
    def _observation(key: str, text: str) -> Observation:
        return Observation(id=key, title=key, content=text, source="knowledge")

    def read(self, key: str) -> Tuple[Observation, ...]:
        if not isinstance(key, str):
            raise ValueError("knowledge read needs a string key")
        if key in self._documents:
            return (self._observation(key, self._documents[key]),)
        path = self._files.get(key)
        if path is None:
            return ()
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return ()
        return (self._observation(key, text),)

    def write(self, items: Iterable[Observation]) -> int:
        raise MemoryStackError(
            "knowledge level is read-only: documentation is served, never written"
        )


# The episodic document version (T47, S3). An unknown version raises loudly
# at load; never a silent empty start that would lose the episode log.
EPISODIC_VERSION: int = 1


class EpisodicMemoryAdapter:
    """L4 episodic memory: an append-only, timestamped experience log.

    Every write appends one entry per observation, stamped with the episode
    time from the injectable ``clock`` (ISO 8601 UTC); an observation that
    already carries ``valid_from`` keeps its own stamp. Entries are never
    edited or deleted. Episodes are addressed by the ``source`` of their
    observation, and ``read(key)`` returns that source's episodes newest-first.

    Durable handoff (T47, S3): the optional ``path`` keyword opts into
    persistence. With a path the whole log lives in a versioned JSON document
    (``{"version": 1, "episodes": [...]}``, ``EPISODIC_VERSION``) at that
    path: it loads at init, and every non-empty write persists the complete
    log atomically (temp file in the same directory plus ``os.replace``),
    serialized deterministically (sorted keys, stable order, ``ensure_ascii
    =False``) so two identical runs produce identical bytes. The file is only
    touched on a non-empty write (create-on-write): constructing on a missing
    path -- or writing an empty batch -- creates nothing.

    Union/order rule, on load and on write: the document's episode array IS
    the adapter's entry log, in append order. Loading replaces the in-memory
    log with exactly the document's episodes, in document order, and the
    sequence continues after them; new writes append after the loaded
    episodes and entries are never deleted, reordered or dropped -- the
    persisted document is always the full log, rewritten in full. Episodes
    never edited or deleted is the append-only invariant this persistence
    preserves across restarts.

    A missing file starts an empty adapter that creates the file on its first
    non-empty write. Everything else that goes wrong is loud, never a silent
    empty start that would lose episodes, and every message names the file
    and the reason (all ``ValueError``, the module's adapter convention):

    * unreadable file: ``"episodic memory file <path!r> could not be read: <exc>"``;
    * corrupt JSON: ``"episodic memory file <path!r> is not valid JSON: <exc>"``;
    * wrong shape: ``"episodic memory file <path!r> has an unexpected shape:"
      ...`` (top level must be an object; missing ``'episodes'`` section;
      ``'episodes'`` must be an array; each episode row is unusable when it
      cannot build an ``Observation`` under the same validation rules as a
      live write);
    * unknown version: ``"episodic memory file <path!r> has unsupported
      version <version!r>; this build reads version 1"``;
    * bad path: ``"episodic memory path must be a non-empty string or Path,
      or None for an in-memory adapter"``.

    Without a path the adapter is exactly the in-memory adapter it was before:
    no file is ever created.
    """

    def __init__(
        self,
        name: str = "episodic",
        *,
        clock: Optional[Callable[[], float]] = None,
        path: Optional[Union[str, Path]] = None,
    ) -> None:
        if clock is not None and not callable(clock):
            raise ValueError("episodic memory clock must be a callable")
        if path is not None and (
            not isinstance(path, (str, Path)) or not str(path).strip()
        ):
            raise ValueError(
                "episodic memory path must be a non-empty string or Path, "
                "or None for an in-memory adapter"
            )
        self._name = name
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self._path: Optional[Path] = Path(path) if path is not None else None
        self._entries: List[Tuple[int, Observation]] = []
        self._seq = 0
        if self._path is not None:
            self._load()

    @property
    def name(self) -> str:
        return self._name

    @property
    def path(self) -> Optional[Path]:
        """The durable path this adapter loads from and writes to, or ``None``."""
        return self._path

    def _load(self) -> None:
        """Load the episode log, or start empty when the file is missing.

        A missing file is the create-on-write start: an empty adapter, and no
        file is touched until the first non-empty write. Everything else that
        goes wrong is loud -- a corrupt file, an unknown version or a wrong
        shape raises ``ValueError`` naming the file and the reason, never a
        silent empty start that would lose the episodes. Loaded rows follow
        the same validation rules as live writes: ``_row_to_observation`` is
        the one interpretation of an observation row, and a row it cannot
        build is a loud shape error, never a silently dropped episode.
        """
        path = self._path
        assert path is not None  # only called when the path is set
        prefix = f"episodic memory file {str(path)!r}"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ValueError(f"{prefix} could not be read: {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"{prefix} is not valid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(
                f"{prefix} has an unexpected shape: "
                f"the top level must be an object, got {type(raw).__name__}"
            )
        version = raw.get("version")
        if version != EPISODIC_VERSION:
            raise ValueError(
                f"{prefix} has unsupported version {version!r}; "
                f"this build reads version {EPISODIC_VERSION}"
            )
        if "episodes" not in raw:
            raise ValueError(
                f"{prefix} has an unexpected shape: "
                "missing required section 'episodes'"
            )
        episodes_raw = raw["episodes"]
        if not isinstance(episodes_raw, list):
            raise ValueError(
                f"{prefix} has an unexpected shape: section 'episodes' "
                f"must be an array, got {type(episodes_raw).__name__}"
            )
        entries: List[Tuple[int, Observation]] = []
        for index, row in enumerate(episodes_raw):
            observation = _row_to_observation(row)
            if observation is None:
                raise ValueError(
                    f"{prefix} has an unexpected shape: "
                    f"episode {index} is unusable"
                )
            entries.append((len(entries) + 1, observation))
        # The union/order rule: the loaded log IS the document's episode
        # array, in document order, and the sequence continues after it.
        self._entries = entries
        self._seq = len(entries)

    def _persist(self) -> None:
        """Write the complete log atomically; deterministic and debris-free.

        The whole document (version plus every episode row in append order)
        is serialized deterministically -- sorted keys, stable order,
        ``ensure_ascii=False`` -- so two identical runs produce identical
        bytes, and it lands via a temp file in the same directory plus
        ``os.replace``: a concurrent reader sees either the previous log or
        the new one, never a half-written file. A write failure leaves no
        temp debris and is loud -- a durable log that silently loses a write
        is exactly the data loss the opt-in path exists to prevent.
        """
        path = self._path
        assert path is not None  # only called when the path is set
        payload = {
            "version": EPISODIC_VERSION,
            "episodes": [
                _observation_to_row(observation)
                for _, observation in self._entries
            ],
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_path, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(temp_path, path)
        except OSError:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise

    def read(self, key: str) -> Tuple[Observation, ...]:
        if not isinstance(key, str):
            raise ValueError("episodic read needs a string key")
        matched = [
            observation
            for _, observation in reversed(self._entries)
            if observation.source == key
        ]
        return tuple(matched)

    def write(self, items: Iterable[Observation]) -> int:
        batch = tuple(items)
        stamp = datetime.fromtimestamp(self._clock(), tz=timezone.utc).isoformat()
        for observation in batch:
            stamped = (
                observation
                if observation.valid_from is not None
                else dataclass_replace(observation, valid_from=stamp)
            )
            self._seq += 1
            self._entries.append((self._seq, stamped))
        if batch and self._path is not None:
            self._persist()
        return len(batch)


class RelationalMemoryAdapter:
    """L5 relational memory: relations between entity keys, recorded not inferred.

    Entities are keys; a relation is a recorded ``(source, relation, target)``
    triple added with ``link``. ``read(key)`` returns every relation the key
    participates in -- as source or as target -- as observations, in recording
    order. ``write`` registers observation ids as entity keys; relations are
    only ever recorded through ``link``, never inferred from content.
    """

    def __init__(self, name: str = "relational") -> None:
        self._name = name
        self._entities: Dict[str, bool] = {}
        self._relations: List[Tuple[str, str, str]] = []

    @property
    def name(self) -> str:
        return self._name

    def entities(self) -> Tuple[str, ...]:
        """The known entity keys, in registration order."""
        return tuple(self._entities)

    def link(self, source: str, relation: str, target: str) -> None:
        for value, label in ((source, "source"), (relation, "relation"), (target, "target")):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"relational link needs a non-empty {label}")
        self._entities.setdefault(source, True)
        self._entities.setdefault(target, True)
        self._relations.append((source, relation, target))

    @staticmethod
    def _relation_observation(source: str, relation: str, target: str) -> Observation:
        return Observation(
            id=f"{source}|{relation}|{target}",
            title=relation,
            content=f"{source} {relation} {target}",
            source=source,
        )

    def read(self, key: str) -> Tuple[Observation, ...]:
        if not isinstance(key, str):
            raise ValueError("relational read needs a string key")
        matched: List[Observation] = []
        for source, relation, target in self._relations:
            if key == source or key == target:
                matched.append(self._relation_observation(source, relation, target))
        return tuple(matched)

    def write(self, items: Iterable[Observation]) -> int:
        batch = tuple(items)
        for observation in batch:
            self._entities.setdefault(observation.id, True)
        return len(batch)


ADAPTERS: Dict[str, MemoryPort] = {}


def _normalize_name(name: object, *, context: str) -> str:
    """One normalization for every name this module accepts."""
    if not isinstance(name, str):
        raise ValueError(
            f"{context} needs a non-empty string name, got {type(name).__name__}"
        )
    key = name.strip().lower()
    if not key:
        raise ValueError(f"{context} needs a non-empty name")
    return key


def _validate_adapter(adapter: object) -> None:
    """A structural conformance check with a loud error, never a wrapper class."""
    if adapter is None:
        raise ValueError("a memory adapter must implement read(key) and write(items)")
    if not callable(getattr(adapter, "read", None)) or not callable(
        getattr(adapter, "write", None)
    ):
        raise ValueError(
            f"adapter {type(adapter).__name__} must implement callable read and write"
        )
    try:
        adapter_name = getattr(adapter, "name")
    except AttributeError:
        raise ValueError("a memory adapter must expose a name property") from None
    if not isinstance(adapter_name, str) or not adapter_name.strip():
        raise ValueError("a memory adapter must expose a non-empty name")


def register_adapter(name: str, adapter: MemoryPort) -> None:
    """Put *adapter* in the registry under a normalized layer name.

    Refuses a blank name, an object that cannot read and write, and a duplicate
    name. Refusal happens before any mutation, so a rejected registration
    leaves the registry and every adapter exactly as they were.
    """
    key = _normalize_name(name, context="register_adapter")
    _validate_adapter(adapter)
    if key in ADAPTERS:
        raise ValueError(
            f"memory adapter {key!r} already exists; refusing to shadow it"
        )
    ADAPTERS[key] = adapter


def resolve_adapter(name: str) -> MemoryPort:
    """The registered adapter for *name*, or a loud ``ValueError``."""
    key = _normalize_name(name, context="resolve_adapter")
    if key not in ADAPTERS:
        known = ", ".join(sorted(ADAPTERS)) or "(none)"
        raise ValueError(
            f"unknown memory adapter {key!r}; registered adapters: {known}"
        )
    return ADAPTERS[key]


def configured_adapters(env: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """The layer names configured in ``RHIZOMA_MEMORY_LAYERS``, then the legacy
    ``JAI_CTX_MEMORY_LAYERS``, in order.

    Blank, ``off``, ``-`` and whitespace-only values mean no layers. Otherwise
    the value is split on commas, each token is stripped and lowercased, empty
    tokens are skipped, duplicates keep their first occurrence, and a token
    outside ``LAYER_ORDER`` raises ``ValueError``. The caller's mapping is the
    only environment consulted when one is supplied.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    raw = source.get(MEMORY_LAYERS_ENV)
    if raw is None or not str(raw).strip():
        # Blank or absent at the head falls through to the legacy spelling
        # (S4); an explicit ``off``/``-`` at the head is an answer, not a gap.
        raw = source.get(MEMORY_LAYERS_LEGACY_ENV)
    if raw is None:
        return ()
    text = str(raw).strip().lower()
    if text in ("", "off", "-"):
        return ()
    ordered: List[str] = []
    seen = set()
    for segment in text.split(","):
        token = segment.strip().lower()
        if not token:
            continue
        if token not in LAYER_ORDER:
            known = ", ".join(LAYER_ORDER)
            raise ValueError(
                f"unknown memory layer {token!r} in {MEMORY_LAYERS_ENV}; "
                f"expected one of {known}"
            )
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return tuple(ordered)


class MemoryStack:
    """Adapters composed by layer name; no inheritance, no hidden state.

    The mapping passed to the constructor fixes the composition order, which
    is also the order ``consolidate`` reads sources in. Only layer names from
    ``LAYER_ORDER`` are composed. An empty stack has no adapters and every
    operation refuses before touching anything.
    """

    def __init__(self, adapters: Optional[Mapping[str, MemoryPort]] = None) -> None:
        composed: Dict[str, MemoryPort] = {}
        if adapters is not None:
            for raw_name, adapter in adapters.items():
                key = _normalize_name(raw_name, context="MemoryStack")
                if key not in LAYER_ORDER:
                    known = ", ".join(LAYER_ORDER)
                    raise ValueError(
                        f"unknown memory layer {key!r}; expected one of {known}"
                    )
                if key in composed:
                    raise ValueError(f"memory layer {key!r} was composed twice")
                _validate_adapter(adapter)
                composed[key] = adapter
        self._adapters: Dict[str, MemoryPort] = composed

    @property
    def layers(self) -> Tuple[str, ...]:
        """The composed layer names, in composition order."""
        return tuple(self._adapters)

    def __len__(self) -> int:
        return len(self._adapters)

    def __contains__(self, layer: object) -> bool:
        if not isinstance(layer, str):
            return False
        return layer.strip().lower() in self._adapters

    def _require(self, layer: str) -> Tuple[str, MemoryPort]:
        key = _normalize_name(layer, context="MemoryStack")
        if key not in self._adapters:
            known = ", ".join(self.layers) or "(none)"
            raise ValueError(
                f"layer {key!r} is not composed in this stack; "
                f"composed layers: {known}"
            )
        return key, self._adapters[key]

    def read(self, layer: str, key: str) -> Tuple[Observation, ...]:
        """Delegate a key read to the adapter composed at *layer*."""
        _, port = self._require(layer)
        return port.read(key)

    def write(self, layer: str, items: Iterable[Observation]) -> int:
        """Delegate an item write to the adapter composed at *layer*."""
        _, port = self._require(layer)
        return port.write(tuple(items))

    def promote(
        self,
        src: str,
        dst: str,
        items: Iterable[Union[Observation, str]],
    ) -> int:
        """Move *items* from *src* into *dst*, preserving order.

        An ``Observation`` item is written as-is; any other item is treated as
        a key and read from *src*. Both layers are validated before the first
        read, so a missing layer leaves the adapters untouched. The collected
        tuple is written to *dst* even when empty, and the destination's own
        write count is returned.
        """
        _, src_port = self._require(src)
        _, dst_port = self._require(dst)
        collected: List[Observation] = []
        for item in items:
            if isinstance(item, Observation):
                collected.append(item)
            else:
                collected.extend(src_port.read(item))
        return dst_port.write(tuple(collected))

    def evict(self, layer: str, keys: Iterable[str]) -> int:
        """Ask the adapter at *layer* to drop *keys*; return its count."""
        _, port = self._require(layer)
        evict = getattr(port, "evict", None)
        if not callable(evict):
            raise MemoryStackError(
                f"adapter for layer {layer!r} does not support eviction: "
                "it has no callable evict(keys)"
            )
        return evict(tuple(keys))

    def consolidate(
        self,
        dst: str,
        key: str,
        sources: Optional[Iterable[str]] = None,
    ) -> int:
        """Merge observations for *key* from sources into *dst*.

        With no explicit *sources*, every composed layer except *dst* is read
        in composition order. An explicit *sources* list is validated in full
        before the first read and then read in the given order. Observations
        are merged deduplicating by ``id`` with the first occurrence winning.
        With no source layers at all this returns ``0`` without touching an
        adapter; otherwise the merged tuple (possibly empty) is written to
        *dst* and its write count is returned.
        """
        dst_key, dst_port = self._require(dst)
        if sources is None:
            source_names = [
                name for name in self._adapters if name != dst_key
            ]
        else:
            source_names = []
            for raw in sources:
                source_key, _ = self._require(raw)
                source_names.append(source_key)
        if not source_names:
            return 0
        merged: List[Observation] = []
        seen_ids = set()
        for name in source_names:
            for obs in self._adapters[name].read(key):
                if obs.id in seen_ids:
                    continue
                seen_ids.add(obs.id)
                merged.append(obs)
        return dst_port.write(tuple(merged))


def stack_from_env(
    env: Optional[Mapping[str, str]] = None,
) -> MemoryStack:
    """Build a ``MemoryStack`` from ``RHIZOMA_MEMORY_LAYERS`` (legacy
    ``JAI_CTX_MEMORY_LAYERS``) and the registry.

    With no configured layers this returns an empty stack and resolves no
    adapter at all. A configured layer with no registered adapter raises
    ``ValueError`` naming the missing layer, leaving every registered adapter
    untouched.
    """
    configured = configured_adapters(env)
    if not configured:
        return MemoryStack({})
    adapters: Dict[str, MemoryPort] = {}
    for layer in configured:
        adapters[layer] = resolve_adapter(layer)
    return MemoryStack(adapters)
