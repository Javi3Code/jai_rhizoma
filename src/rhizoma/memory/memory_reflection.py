"""Observational reflection: the explicit "dreaming" pass over episodic traces.

Spec: ``odd/tasks/audit-improvements.md`` T10 -- S12 (when to remember, when
to modify a memory, how to keep memory from degrading: conflict resolution
between memories, temporal graphs, consultation of original records), S13
(dreaming: reviewing past experiences, reorganising information and
correcting errors), S14 (episodic trace -> semantic consolidation), S15
(memory evolution: knowing what deserves remembering, when a fact became
obsolete and how to resolve contradictions between past experiences) and S16
(light, optimised and tested). Decision D1 keeps the adopted subset light.

What this module is: the reflection step of S14's pipeline. An episode -- an
episodic trace, a mapping with structured observations or an ``Observation``
-- is read by an extractor that derives *candidate durable records* from the
episode's explicit structured fields only (``key``, ``value``, ``subject``,
``timestamp``); nothing is ever guessed out of unstructured text. Each
candidate is then classified against the current records that share its key
with the existing ``contradiction`` module -- its closed verdict vocabulary
(``complementary``, ``contradiction``, ``duplicate``, ``temporal_change``,
``unknown``) -- plus the temporal information the records carry, and resolved:

* a fact nothing current knows about is **promoted** to a durable record;
* the same fact under the same key is a **duplicate**: skipped, no duplicate
  record is ever written;
* a **complementary** fact (a different subject or slot) is merged into the
  anchor record, deterministically preserving both;
* a **contradiction** or a **temporal change** **supersedes**: the old
  record's validity window closes -- it is marked deprecated, given the
  superseding record as ``superseded_by`` and an ``invalid_at`` instant -- and
  the new record becomes current. Nothing is physically deleted: the old
  record is retained as history and the original episodic traces are never
  modified, so consultation of the original records always remains possible
  (S12's "consulta de registros originales", S15's "cuándo ha quedado
  obsoleto").
* an **unknown** or otherwise unclassifiable candidate is **flagged** for
  human review and never silently accepted as current -- the same
  conservatism ``contradiction`` applies: a false positive demotes the right
  memory, so ``unknown`` is the default and a human decides.

The lexical classification is not re-implemented here: this module is a thin
adapter over ``contradiction.decide`` (pair ordering, bi-temporal windows and
the C1-C5 verdict table live there), extended only with the temporal
information the task names -- when the lexical rules find no evidence, a
strictly later candidate is a ``temporal_change`` and anything else stays
``unknown``.

Provenance (S14): every derived record carries the originating episode ids
and the episode instant. The default extractor reads them from the episode's
explicit fields; an injected extractor may carry its own, and the pass stamps
the originating episode id when a candidate carries none.

Idempotency: a candidate whose episode ids are already recorded behind its
key -- in a current record or in retained history -- is skipped as
``already-reflected``, so reflecting the same episodes twice yields no
duplicate derived records and no duplicate supersessions. The host owns the
writes: ``reflect`` is a pure decision pass (it never mutates its inputs and
never touches a store), and a ``ReflectionReport`` names every promoted,
merged, superseded, skipped and flagged entry in a deterministic order that
does not depend on the order the episodes arrive in. The reflection instant
is injectable (a number or a zero-argument clock callable) and stamps records
that carry no timestamp of their own.

Affective metadata (T31, S1/S5): ``CandidateRecord`` and ``Record`` carry
optional ``salience`` (``[0.0, 1.0]``) and ``valence`` (``[-1.0, 1.0]``),
defaulted to ``0.0`` and appended after the existing fields. The values travel
only through the episode's explicit structured fields, are validated with the
same loud rule as every other field, and resolve deterministically: promoted
and superseding records carry the candidate's values, merged records aggregate
them with the documented rule -- salience = max of the two contributing
records, valence = mean of their valences -- and ``to_observation`` /
``to_mapping`` preserve them. With every value at its ``0.0`` default, every
outcome is exactly what it was before the fields existed.

Deliberate limits, stated so they are not mistaken for coverage (S16): there
is no background scheduler, no thread, no network and no LLM in this library.
The observer pass is an explicit, callable step the host may schedule
however it likes; extraction that needs a model is the host's, injected
through ``extractor`` (a callable or a ``CandidateExtractor``), and the
library depends on none. Standard library only: ``contradiction``,
``memory_stack`` and the rest of the shipped modules, with
``dependencies = []`` unchanged.
"""

import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

import rhizoma.memory.contradiction as contradiction
from rhizoma.memory.memory_stack import Observation, _validate_affective

__all__ = [
    "FLAG_REASONS",
    "REFLECTED_TAG",
    "SKIP_REASONS",
    "CandidateExtractor",
    "CandidateRecord",
    "Record",
    "ReflectionEntry",
    "ReflectionError",
    "ReflectionReport",
    "default_extractor",
    "reflect",
]

# The tag every derived record carries in its observation form, alongside its
# episode ids -- the same provenance shape ``memory_manager`` gives
# consolidated records.
REFLECTED_TAG: str = "reflected"

# The closed vocabulary of skip reasons: an episode already recorded behind
# its key (idempotency), the same fact already held (duplicate), or an older
# candidate that cannot supersede a newer current record (stale).
SKIP_REASONS: Tuple[str, ...] = ("already-reflected", "duplicate", "stale")

# The closed vocabulary of flag reasons: the lexical rules found no evidence
# and the temporal information could not order the pair, so a human reviews.
FLAG_REASONS: Tuple[str, ...] = ("unknown",)


class ReflectionError(Exception):
    """A reflection input or extractor output the pass refused to guess from."""


@dataclass(frozen=True)
class CandidateRecord:
    """One durable fact a reflection candidate asserts, with its provenance.

    ``key`` is the predicate key current records are grouped by, ``value`` the
    asserted value and ``content`` the lexical text classification reads (the
    value when there is none). ``timestamp`` is POSIX seconds, ``episode_ids``
    the originating episodic traces. ``salience`` (``[0.0, 1.0]``) and
    ``valence`` (``[-1.0, 1.0]``) are optional affective metadata (T31, S1/S5),
    defaulted to ``0.0`` and appended after the existing fields; the pass
    validates them loudly like every other explicit field.
    """

    key: str
    value: str
    content: Optional[str] = None
    subject: Optional[str] = None
    timestamp: Optional[float] = None
    episode_ids: Tuple[str, ...] = ()
    salience: float = 0.0
    valence: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.episode_ids, tuple):
            object.__setattr__(self, "episode_ids", tuple(self.episode_ids))

    @property
    def text(self) -> str:
        """The lexical text classification reads: content when present, else value."""
        return self.content or self.value


@dataclass(frozen=True)
class Record:
    """One durable record as reflection sees it: the fact, provenance and state.

    ``deprecated``/``superseded_by``/``invalid_at`` are the bi-temporal window
    of a superseded record: the fact stays retained as history (never deleted)
    while ``invalid_at`` marks where its window closes and ``superseded_by``
    names the record that took over. ``salience`` (``[0.0, 1.0]``) and
    ``valence`` (``[-1.0, 1.0]``) are optional affective metadata (T31,
    S1/S5), defaulted to ``0.0`` and appended after the existing fields; a
    promoted or superseding record carries the candidate's values, a merged
    record aggregates them with the documented rule -- salience = max of the
    two contributing records, valence = mean of their valences.
    """

    key: str
    value: str
    content: Optional[str] = None
    subject: Optional[str] = None
    timestamp: Optional[float] = None
    episode_ids: Tuple[str, ...] = ()
    record_id: Optional[str] = None
    deprecated: bool = False
    superseded_by: Optional[str] = None
    invalid_at: Optional[float] = None
    salience: float = 0.0
    valence: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.episode_ids, tuple):
            object.__setattr__(self, "episode_ids", tuple(self.episode_ids))

    @property
    def text(self) -> str:
        """The lexical text classification reads: content when present, else value."""
        return self.content or self.value

    def to_observation(self) -> Observation:
        """The record as a ``memory_stack`` Observation, ready for the manager.

        The tags carry the reflection marker and the originating episode ids;
        the id is the host's storage id when it gave one, else the key, so the
        manager's ``save``/``update`` can address the record directly.
        """
        return Observation(
            id=self.record_id or self.key,
            title=self.key,
            content=self.text,
            source=self.subject or "",
            tags=(REFLECTED_TAG, *self.episode_ids),
            valid_from=_iso(self.timestamp) if self.timestamp is not None else None,
            salience=self.salience,
            valence=self.valence,
        )

    def to_mapping(self) -> Dict[str, Any]:
        """The record as a plain mapping, for hosts that store records as dicts."""
        return {
            "id": self.record_id,
            "key": self.key,
            "value": self.value,
            "content": self.content,
            "subject": self.subject,
            "timestamp": self.timestamp,
            "episode_ids": list(self.episode_ids),
            "deprecated": self.deprecated,
            "superseded_by": self.superseded_by,
            "invalid_at": self.invalid_at,
            "salience": self.salience,
            "valence": self.valence,
        }


@dataclass(frozen=True)
class ReflectionEntry:
    """One candidate's resolved outcome.

    ``record`` is the resolved durable record (promoted, merged, or the new
    current record of a supersession); ``superseded`` is the closed old record
    of a supersession; ``reason`` is the closed-vocabulary reason of a skip or
    a flag. Entries never carry a mutated input: the superseded record is a
    new value with its window closed, and the inputs stay untouched.
    """

    key: str
    candidate: CandidateRecord
    record: Optional[Record] = None
    superseded: Optional[Record] = None
    reason: Optional[str] = None


@dataclass(frozen=True)
class ReflectionReport:
    """What one ``reflect`` call decided, in deterministic order.

    Every category is a tuple of ``ReflectionEntry`` in the order the
    candidates were resolved (sorted by ``(key, timestamp, value, episode
    ids)``, so the order does not depend on the order the episodes arrive
    in). ``counts`` summarises the five categories.
    """

    promoted: Tuple[ReflectionEntry, ...] = ()
    merged: Tuple[ReflectionEntry, ...] = ()
    superseded: Tuple[ReflectionEntry, ...] = ()
    skipped: Tuple[ReflectionEntry, ...] = ()
    flagged: Tuple[ReflectionEntry, ...] = ()

    @property
    def counts(self) -> Dict[str, int]:
        return {
            "promoted": len(self.promoted),
            "merged": len(self.merged),
            "superseded": len(self.superseded),
            "skipped": len(self.skipped),
            "flagged": len(self.flagged),
        }


@runtime_checkable
class CandidateExtractor(Protocol):
    """What an injected extractor is: one episode in, candidate records out.

    Structural on purpose -- any callable satisfying it works, so a host may
    extract with its own local model without the library depending on one.
    Candidates are ``CandidateRecord`` values or mappings with the same
    fields; the pass validates every one of them before resolving anything.
    """

    def __call__(
        self, episode: Any
    ) -> Iterable[Union[CandidateRecord, Mapping[str, Any]]]:
        ...


# --- instants, ids and validation ----------------------------------------------


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _parse_instant(value: Any) -> Optional[float]:
    """POSIX seconds for *value*, or ``None`` when it carries no instant.

    The one interpretation of a stored timestamp the project keeps -- ISO-8601
    text or a positive numeric epoch, as ``contradiction`` reads them -- so a
    reflection never invents a second reading of a date. Unsupported types are
    a loud error: an explicit field that is neither text nor number is a
    malformed input, never something to guess around.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if number > 0 else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            epoch = datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        except ValueError:
            try:
                epoch = float(text)
            except ValueError:
                return None
        return epoch if epoch > 0 else None
    raise ReflectionError(
        f"a timestamp must be ISO-8601 text or a number, got {type(value).__name__}"
    )


def _parse_field_instant(value: Any, *, context: str, field: str) -> Optional[float]:
    """The strict parse of an explicit timestamp field.

    ``None`` and blank text mean "no instant"; anything else must carry one,
    loudly, so a malformed date is never silently read as a missing one.
    """
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    instant = _parse_instant(value)
    if instant is None:
        raise ReflectionError(f"{context}: {field} {value!r} carries no instant")
    return instant


def _resolve_now(now: Any) -> float:
    """The reflection instant: a fixed number, a clock callable, or the wall clock.

    Resolved once per call so every decision of one pass carries the same
    instant -- the rule ``contradiction.decide_against_candidates`` follows.
    """
    if now is None:
        return time.time()
    if callable(now):
        raw = now()
        try:
            return float(raw)
        except (TypeError, ValueError) as exc:
            raise ReflectionError(
                f"the injected clock must return a number, got {raw!r}"
            ) from exc
    if isinstance(now, (int, float)) and not isinstance(now, bool):
        return float(now)
    raise ReflectionError(
        f"now must be a number, a callable clock or None, got {type(now).__name__}"
    )


def _episode_id(episode: Any) -> Optional[str]:
    """The episode's own id, when it carries one -- never an invented one."""
    if isinstance(episode, Observation):
        identifier = episode.id
    elif isinstance(episode, Mapping):
        identifier = episode.get("id")
    else:
        return None
    if isinstance(identifier, str) and identifier.strip():
        return identifier
    return None


def _normalize_episode_ids(value: Any, *, context: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ReflectionError(
            f"{context}: episode_ids must be a list or tuple when present, "
            f"got {value!r}"
        )
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ReflectionError(
                f"{context}: episode ids must be non-empty strings, got {item!r}"
            )
    return tuple(value)


def _candidate_from_mapping(item: Mapping, *, context: str) -> CandidateRecord:
    """One candidate as a mapping: explicit structured fields only."""
    if not isinstance(item, Mapping):
        raise ReflectionError(
            f"{context}: an observation must be a mapping, got {type(item).__name__}"
        )
    key = item.get("key")
    value = item.get("value")
    if not isinstance(key, str) or not key.strip():
        raise ReflectionError(
            f"{context}: a candidate needs a non-empty string key, got {key!r}"
        )
    if not isinstance(value, str) or not value.strip():
        raise ReflectionError(
            f"{context}: a candidate needs a non-empty string value, got {value!r}"
        )
    subject = item.get("subject")
    if subject is not None and not isinstance(subject, str):
        raise ReflectionError(
            f"{context}: subject must be a string or None, got {type(subject).__name__}"
        )
    content = item.get("content")
    if content is not None and not isinstance(content, str):
        raise ReflectionError(
            f"{context}: content must be a string or None, got {type(content).__name__}"
        )
    try:
        salience = _validate_affective(
            item.get("salience", 0.0), "salience", low=0.0, high=1.0,
            subject="candidate",
        )
        valence = _validate_affective(
            item.get("valence", 0.0), "valence", low=-1.0, high=1.0,
            subject="candidate",
        )
    except ValueError as exc:
        raise ReflectionError(f"{context}: {exc}") from exc
    return CandidateRecord(
        key=key,
        value=value,
        content=content,
        subject=subject,
        timestamp=_parse_field_instant(
            item.get("timestamp"), context=context, field="timestamp"
        ),
        episode_ids=_normalize_episode_ids(
            item.get("episode_ids"), context=context
        ),
        salience=salience,
        valence=valence,
    )


def _coerce_candidate(raw: Any, *, context: str) -> CandidateRecord:
    """One extractor output as a fully validated ``CandidateRecord``."""
    if isinstance(raw, CandidateRecord):
        candidate = raw
    elif isinstance(raw, Mapping):
        candidate = _candidate_from_mapping(raw, context=context)
    else:
        raise ReflectionError(
            f"{context}: a candidate must be a CandidateRecord or a mapping, "
            f"got {type(raw).__name__}"
        )
    if not isinstance(candidate.key, str) or not candidate.key.strip():
        raise ReflectionError(
            f"{context}: a candidate needs a non-empty string key, got {candidate.key!r}"
        )
    if not isinstance(candidate.value, str) or not candidate.value.strip():
        raise ReflectionError(
            f"{context}: a candidate needs a non-empty string value, "
            f"got {candidate.value!r}"
        )
    if candidate.content is not None and not isinstance(candidate.content, str):
        raise ReflectionError(
            f"{context}: content must be a string or None, "
            f"got {type(candidate.content).__name__}"
        )
    if candidate.subject is not None and not isinstance(candidate.subject, str):
        raise ReflectionError(
            f"{context}: subject must be a string or None, "
            f"got {type(candidate.subject).__name__}"
        )
    if candidate.timestamp is not None and (
        isinstance(candidate.timestamp, bool)
        or not isinstance(candidate.timestamp, (int, float))
    ):
        raise ReflectionError(
            f"{context}: timestamp must be a number or None, "
            f"got {candidate.timestamp!r}"
        )
    for episode_id in candidate.episode_ids:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ReflectionError(
                f"{context}: episode ids must be non-empty strings, "
                f"got {episode_id!r}"
            )
    try:
        _validate_affective(
            candidate.salience, "salience", low=0.0, high=1.0, subject="candidate"
        )
        _validate_affective(
            candidate.valence, "valence", low=-1.0, high=1.0, subject="candidate"
        )
    except ValueError as exc:
        raise ReflectionError(f"{context}: {exc}") from exc
    return candidate


def _coerce_record(item: Any) -> Record:
    """One current record -- a ``Record``, an ``Observation`` or a mapping.

    A mapping is keyed by ``key`` (falling back to ``id``, since a record the
    host stores through the manager is addressed by its id), carries its value
    under ``value`` or ``content``, its instant under ``timestamp`` or
    ``valid_from``, and its provenance under ``episode_ids``.
    """
    if isinstance(item, Record):
        return item
    if isinstance(item, Observation):
        if not isinstance(item.id, str) or not item.id.strip():
            raise ReflectionError("a current Observation record needs a non-empty id")
        if not isinstance(item.content, str) or not item.content.strip():
            raise ReflectionError(
                f"current Observation record {item.id!r} needs non-empty content"
            )
        return Record(
            key=item.id,
            value=item.content,
            content=item.content,
            timestamp=_parse_instant(item.valid_from),
            episode_ids=(item.id,),
            record_id=item.id,
            salience=item.salience,
            valence=item.valence,
        )
    if isinstance(item, Mapping):
        key = item.get("key")
        if key is None:
            key = item.get("id")
        if not isinstance(key, str) or not key.strip():
            raise ReflectionError(
                f"a current record needs a non-empty string key, got {key!r}"
            )
        value = item.get("value")
        if value is None:
            value = item.get("content")
        if not isinstance(value, str) or not value.strip():
            raise ReflectionError(
                f"current record {key!r} needs a non-empty string value, got {value!r}"
            )
        content = item.get("content")
        if content is not None and not isinstance(content, str):
            raise ReflectionError(
                f"current record {key!r}: content must be a string or None, "
                f"got {type(content).__name__}"
            )
        subject = item.get("subject")
        if subject is not None and not isinstance(subject, str):
            raise ReflectionError(
                f"current record {key!r}: subject must be a string or None, "
                f"got {type(subject).__name__}"
            )
        superseded_by = item.get("superseded_by")
        if superseded_by is not None and not isinstance(superseded_by, str):
            raise ReflectionError(
                f"current record {key!r}: superseded_by must be a string or None, "
                f"got {type(superseded_by).__name__}"
            )
        context = f"current record {key!r}"
        timestamp = _parse_field_instant(item.get("timestamp"), context=context, field="timestamp")
        if timestamp is None:
            timestamp = _parse_field_instant(
                item.get("valid_from"), context=context, field="valid_from"
            )
        try:
            salience = _validate_affective(
                item.get("salience", 0.0), "salience", low=0.0, high=1.0,
                subject="record",
            )
            valence = _validate_affective(
                item.get("valence", 0.0), "valence", low=-1.0, high=1.0,
                subject="record",
            )
        except ValueError as exc:
            raise ReflectionError(f"{context}: {exc}") from exc
        record_id_raw = item.get("id")
        return Record(
            key=key,
            value=value,
            content=content,
            subject=subject,
            timestamp=timestamp,
            episode_ids=_normalize_episode_ids(
                item.get("episode_ids"), context=context
            ),
            record_id=(
                record_id_raw
                if isinstance(record_id_raw, str) and record_id_raw.strip()
                else None
            ),
            deprecated=bool(item.get("deprecated", False)),
            superseded_by=superseded_by,
            invalid_at=_parse_field_instant(
                item.get("invalid_at"), context=context, field="invalid_at"
            ),
            salience=salience,
            valence=valence,
        )
    raise ReflectionError(
        f"a current record must be a Record, an Observation or a mapping, "
        f"got {type(item).__name__}"
    )


# --- the default deterministic extractor ----------------------------------------


def default_extractor(episode: Any) -> Tuple[CandidateRecord, ...]:
    """Derive candidates from an episode's explicit structured fields only.

    Three episode shapes are read, and nothing else:

    * a mapping with an ``observations`` field -- a list or tuple of mappings
      with ``key`` and ``value`` (required) and optional ``subject``,
      ``content`` and ``timestamp``;
    * a flat mapping carrying ``key``/``value`` -- one observation;
    * an ``Observation`` trace -- its own id is the key, its content the
      value, its ``valid_from`` the instant and its id the provenance.

    An episode with no observation fields at all yields no candidates: an
    unstructured trace is never guessed into a durable record. A malformed
    field -- a blank key or value, a timestamp that carries no instant -- is
    a loud ``ReflectionError``, because this is an explicit curation step and
    a silent guess is exactly what S12 warns against.

    Affective metadata (T31, S1/S5): a candidate carries ``salience``/``valence``
    ``0.0`` unless the episode's explicit structured fields carry them --
    an observation mapping with the keys, or an ``Observation`` trace's own
    fields -- validated with the same loud rule as every other explicit field.
    Episodes predating the fields keep the zero defaults byte for byte.
    """
    if isinstance(episode, Observation):
        if not isinstance(episode.id, str) or not episode.id.strip():
            raise ReflectionError("an Observation episode needs a non-empty id")
        if not isinstance(episode.content, str) or not episode.content.strip():
            raise ReflectionError(
                f"Observation episode {episode.id!r} needs non-empty content"
            )
        return (
            CandidateRecord(
                key=episode.id,
                value=episode.content,
                content=episode.content,
                timestamp=_parse_instant(episode.valid_from),
                episode_ids=(episode.id,),
                salience=episode.salience,
                valence=episode.valence,
            ),
        )
    if isinstance(episode, Mapping):
        identifier = episode.get("id")
        context = f"episode {identifier!r}"
        raw_observations = episode.get("observations")
        if raw_observations is not None:
            if not isinstance(raw_observations, (list, tuple)):
                raise ReflectionError(
                    f"{context}: observations must be a list or tuple, "
                    f"got {type(raw_observations).__name__}"
                )
            return tuple(
                _candidate_from_mapping(
                    item, context=f"{context} observation #{index}"
                )
                for index, item in enumerate(raw_observations)
            )
        if "key" in episode or "value" in episode:
            return (_candidate_from_mapping(episode, context=context),)
        return ()
    raise ReflectionError(
        f"an episode must be a mapping or an Observation, "
        f"got {type(episode).__name__}"
    )


# --- classification and resolution ----------------------------------------------


def _same_value(left: str, right: str) -> bool:
    """Value equality under the project's own token normalisation.

    ``contradiction``'s ``normalize_tokens`` already folds case, accents and
    punctuation for the dedup stage, so "Python" and "PYTHON" are one value
    here exactly as they are one value there -- one interpretation, reused.
    """
    tokens_left = contradiction.normalize_tokens(left)
    tokens_right = contradiction.normalize_tokens(right)
    return bool(tokens_left) and tokens_left == tokens_right


def _classify(old: Record, candidate: CandidateRecord, *, index: int, now: float) -> str:
    """The verdict for one (current record, candidate) pair.

    A thin adapter over ``contradiction.decide``: the pair is ordered with the
    current record earlier (reflection never reorders history), the texts are
    the records' lexical content and the instants their timestamps. When the
    lexical rules find no evidence -- ``unknown`` -- the temporal information
    the task names decides: a strictly later candidate is a ``temporal_change``
    and anything else stays ``unknown`` for a human.
    """
    earlier = {
        "id": old.record_id or old.key,
        "content": old.text,
        "created_at": old.timestamp,
    }
    later = {
        "id": f"reflection-candidate:{index}",
        "content": candidate.text,
        "created_at": candidate.timestamp,
    }
    verdict = contradiction.decide(earlier, later, now=now).verdict
    if verdict == "unknown":
        if (
            candidate.timestamp is not None
            and old.timestamp is not None
            and candidate.timestamp > old.timestamp
        ):
            return "temporal_change"
    return verdict


def _most_recent(records: Sequence[Record]) -> Record:
    """The current record that leads: latest instant first, then latest seen."""
    return max(
        enumerate(records),
        key=lambda pair: (
            pair[1].timestamp is not None,
            pair[1].timestamp or 0.0,
            pair[0],
        ),
    )[1]


def _replace(working: List[Record], old: Record, new: Record) -> None:
    for index, record in enumerate(working):
        if record is old:
            working[index] = new
            return


def _resolve_candidate(
    candidate: CandidateRecord,
    working: List[Record],
    *,
    index: int,
    now: float,
) -> Tuple[str, ReflectionEntry]:
    """Resolve one candidate against the working set; return ``(category, entry)``.

    ``working`` is the pass's own evolving view -- the host's current records
    plus everything this pass has already decided -- so candidates sharing a
    key resolve against what the same pass promoted or superseded, and a
    second identical candidate is never reflected twice. The host's inputs
    are never mutated: a superseded record leaves the working set replaced by
    a new closed-window value, and the caller's list stays exactly as it was.
    """
    key = candidate.key
    same_key = [record for record in working if record.key == key]

    # 1. Idempotency: episodes already recorded behind this key -- current or
    #    retained history -- are never reflected twice.
    if candidate.episode_ids and any(
        all(episode_id in record.episode_ids for episode_id in candidate.episode_ids)
        for record in same_key
    ):
        return (
            "skipped",
            ReflectionEntry(key=key, candidate=candidate, reason="already-reflected"),
        )

    current = [record for record in same_key if not record.deprecated]

    # 2. A new fact: nothing current shares the key. Promote it.
    if not current:
        record = Record(
            key=key,
            value=candidate.value,
            content=candidate.content,
            subject=candidate.subject,
            timestamp=candidate.timestamp if candidate.timestamp is not None else now,
            episode_ids=candidate.episode_ids,
            salience=candidate.salience,
            valence=candidate.valence,
        )
        working.append(record)
        return "promoted", ReflectionEntry(key=key, candidate=candidate, record=record)

    old = _most_recent(current)

    # 3. The same fact already holds: skip, no duplicate record.
    if _same_value(candidate.value, old.value):
        return "skipped", ReflectionEntry(key=key, candidate=candidate, reason="duplicate")

    # 4. An older candidate cannot supersede a newer current record.
    if (
        candidate.timestamp is not None
        and old.timestamp is not None
        and candidate.timestamp < old.timestamp
    ):
        return "skipped", ReflectionEntry(key=key, candidate=candidate, reason="stale")

    # 5. Classify through the existing contradiction rules plus temporal info.
    verdict = _classify(old, candidate, index=index, now=now)

    if verdict == "complementary":
        # Merge deterministically, preserving both: the anchor keeps its
        # identity and value, both lexical texts survive, both provenances
        # accumulate and the earliest instant leads. The affective metadata
        # aggregates with the documented T31 rule: salience = max of the two
        # contributing records, valence = mean of their valences.
        merged = Record(
            key=key,
            value=old.value,
            content="\n".join(
                text for text in (old.text, candidate.text) if text
            ),
            subject=old.subject,
            timestamp=min(
                (
                    instant
                    for instant in (old.timestamp, candidate.timestamp)
                    if instant is not None
                ),
                default=now,
            ),
            episode_ids=tuple(dict.fromkeys(old.episode_ids + candidate.episode_ids)),
            record_id=old.record_id,
            salience=max(old.salience, candidate.salience),
            valence=(old.valence + candidate.valence) / 2,
        )
        _replace(working, old, merged)
        return "merged", ReflectionEntry(key=key, candidate=candidate, record=merged)

    if verdict in contradiction.INVALIDATING_VERDICTS:
        # Supersede: the old record's window closes -- deprecated, named as
        # superseded and given an invalid_at instant -- and it is retained as
        # history. Nothing is physically deleted. The new current record
        # carries the candidate's affective metadata; the closed record keeps
        # its own (``replace`` preserves every field it does not name).
        new = Record(
            key=key,
            value=candidate.value,
            content=candidate.content,
            subject=candidate.subject,
            timestamp=candidate.timestamp if candidate.timestamp is not None else now,
            episode_ids=candidate.episode_ids,
            salience=candidate.salience,
            valence=candidate.valence,
        )
        closed = replace(
            old,
            deprecated=True,
            superseded_by=new.record_id or new.key,
            invalid_at=candidate.timestamp if candidate.timestamp is not None else now,
        )
        _replace(working, old, closed)
        working.append(new)
        return (
            "superseded",
            ReflectionEntry(key=key, candidate=candidate, record=new, superseded=closed),
        )

    if verdict == "duplicate":
        return (
            "skipped",
            ReflectionEntry(key=key, candidate=candidate, reason="duplicate"),
        )

    # 6. Unknown: flagged for human review, never silently accepted as current.
    return "flagged", ReflectionEntry(key=key, candidate=candidate, reason="unknown")


# --- the reflection pass ----------------------------------------------------------


def reflect(
    episodes: Iterable[Any],
    current_records: Iterable[Any],
    *,
    extractor: Optional[Callable[[Any], Iterable[Any]]] = None,
    now: Optional[Union[float, Callable[[], float]]] = None,
) -> ReflectionReport:
    """One explicit observational reflection pass over episodic traces.

    Reads *episodes* (episodic traces: mappings with structured observations,
    flat key/value mappings or ``Observation`` traces) through *extractor* --
    ``default_extractor`` unless the host injects its own -- derives candidate
    durable records, classifies each against *current_records* that share its
    key through ``contradiction`` and temporal information, and resolves every
    candidate: promote, skip, merge, supersede or flag, as documented on the
    module. The pass is pure and deterministic: it never mutates its inputs,
    never touches a store, and the report's order depends only on the data,
    never on the order the episodes arrive in. The host owns the writes --
    ``Record.to_observation``/``to_mapping`` hand the resolved records to the
    memory manager -- and idempotency lives in the episode provenance: the
    same episodes reflected again are skipped as ``already-reflected``.

    Args:
        episodes: The episodic traces to review (S13's dreaming input).
        current_records: The durable records that are current now -- ``Record``
            values, mappings with ``key``/``value`` (or ``id``) or
            ``Observation`` traces. Retained history may be passed too; it is
            never superseded again, only consulted for provenance.
        extractor: Callable (or ``CandidateExtractor``) turning one episode
            into candidate records. Omitted, the deterministic default runs;
            the library never depends on a model, so extraction that needs one
            is injected here by the host.
        now: The reflection instant -- a POSIX number or a zero-argument clock
            callable. Omitted, the wall clock is read once for the whole pass.
            Records the pass promotes or supersedes with carry no timestamp of
            their own are stamped with it.

    Returns:
        A ``ReflectionReport`` naming every promoted, merged, superseded,
        skipped and flagged entry in deterministic order, with ``counts``.

    Raises:
        ReflectionError: on a non-callable extractor, non-iterable inputs, a
            malformed episode or current record, or extractor output the pass
            cannot validate. Nothing is resolved before every input validates.
    """
    instant = _resolve_now(now)
    if extractor is None:
        extractor = default_extractor
    elif not callable(extractor):
        raise ReflectionError(
            f"the extractor must be callable, got {type(extractor).__name__}"
        )
    try:
        episode_batch = tuple(episodes)
    except TypeError as exc:
        raise ReflectionError(
            f"episodes must be an iterable of traces, got {episodes!r}"
        ) from exc
    try:
        current_batch = tuple(current_records)
    except TypeError as exc:
        raise ReflectionError(
            f"current_records must be an iterable of records, got {current_records!r}"
        ) from exc

    working = [_coerce_record(item) for item in current_batch]

    candidates: List[CandidateRecord] = []
    for episode in episode_batch:
        raw_candidates = extractor(episode)
        if raw_candidates is None:
            raw_candidates = ()
        try:
            raw_batch = tuple(raw_candidates)
        except TypeError as exc:
            raise ReflectionError(
                "the extractor must return an iterable of candidates for one "
                f"episode, got {raw_candidates!r}"
            ) from exc
        episode_id = _episode_id(episode)
        for raw in raw_batch:
            candidate = _coerce_candidate(raw, context="extractor output")
            if not candidate.episode_ids and episode_id is not None:
                candidate = replace(candidate, episode_ids=(episode_id,))
            candidates.append(candidate)

    # Deterministic resolution order: by key, then earliest instant first (so
    # the temporal evolution of one key reads oldest to newest), then value,
    # then provenance. The order never depends on the arrival order.
    candidates.sort(
        key=lambda item: (
            item.key,
            item.timestamp is None,
            item.timestamp or 0.0,
            item.value,
            item.episode_ids,
        )
    )

    promoted: List[ReflectionEntry] = []
    merged: List[ReflectionEntry] = []
    superseded: List[ReflectionEntry] = []
    skipped: List[ReflectionEntry] = []
    flagged: List[ReflectionEntry] = []
    for index, candidate in enumerate(candidates):
        category, entry = _resolve_candidate(candidate, working, index=index, now=instant)
        if category == "promoted":
            promoted.append(entry)
        elif category == "merged":
            merged.append(entry)
        elif category == "superseded":
            superseded.append(entry)
        elif category == "skipped":
            skipped.append(entry)
        else:
            flagged.append(entry)

    return ReflectionReport(
        promoted=tuple(promoted),
        merged=tuple(merged),
        superseded=tuple(superseded),
        skipped=tuple(skipped),
        flagged=tuple(flagged),
    )