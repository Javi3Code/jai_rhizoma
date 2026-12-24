"""Contradiction detection by bi-temporal invalidation.

Spec: ``odd/tasks/advanced-retrieval.md`` T11,
``docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md`` card P1-10 and
``docs/architecture-evolution/MEMORY_INTELLIGENCE.md`` §5.2 (rows C1-C5).

Two memories that disagree were returned side by side with no hierarchy, no
validity window and no record of why one stopped leading. The repair is
deterministic and lexical. It is not a graph database and it is not a model:

* ``VERDICTS`` is the closed vocabulary — ``complementary``, ``contradiction``,
  ``duplicate``, ``temporal_change``, ``unknown``. A decision outside it is a
  programming error, not a new reading.
* A *predicate key* is ``(subject_key, slot)``. ``subject_key`` is the token
  sequence naming who or what the memory is about — everything before the
  predicate verb, with function words, negations, exclusive quantifiers and
  change markers removed — and ``slot`` is one of the closed functional
  predicates in ``SLOTS`` (``endpoint``, ``language``, ``path``, ``version``)
  where two values cannot both hold. The slot is read from the text itself: a
  URL, a filesystem path, a version literal, a language name.
* The verdict follows §5.2's table in a fixed order: a different subject or a
  different slot is ``complementary`` (C3); the same value under the same
  predicate is ``duplicate`` (C4); a negated predicate over the same subject and
  object is ``contradiction`` (C1, the card's core lexical signal); otherwise a
  change marker in the later memory, an exclusive quantifier in either, or a
  later ``created_at`` decides between ``temporal_change`` (C2) and
  ``contradiction``; with none of those signals the answer is ``unknown`` (C5).
  ``unknown`` is the default on purpose: a false positive here demotes the right
  memory.
* **The reference pair of §5.2 resolves to ``temporal_change``.** A
  (``El usuario trabaja con Python.``) carries no negation and no exclusive
  quantifier, so it never claims exclusivity; B's ``ha migrado`` is a change
  marker, so the pair is a completed transition over the same subject and the
  same functional slot. A stays citable for the earlier period, which is the
  secondary ``complementary`` reading §5.2 names — a reading, never a second
  verdict. It is not a contradiction, and §5.2's falsifier (contradiction here
  with dates present) does not fire: dating the pair keeps the verdict.
* **Bi-temporal, not one timestamp.** ``valid_at``/``invalid_at`` are valid time
  (when the old fact started, when the new one took over) and ``expired_at`` is
  transaction time (when this decision was recorded). Nothing is deleted: an
  invalidated memory is scored ``0.0`` and stays in the pool for the audit.
* **The state lives in a sidecar**, ``invalidations.json`` beside the caches,
  never in ``engram.db`` — that store is opened read-only (``src/sources.py``)
  and a search must not write to it. The sidecar is read **once per search** and
  ``SmartRetrieval.smart_search`` never writes it; ``save_invalidations`` exists
  for the explicit curation step the caller owns.
* **Zero dependencies.** ``json``, ``os``, ``re``, ``time``, ``dataclasses``,
  ``pathlib`` and the project's own ``dedup.normalize_tokens`` — the token
  normalisation that already folds case, accents and punctuation for the dedup
  stage, reused instead of re-implemented.
* **Opt-in.** ``SmartRetrieval(invalidations=None)`` is the default and runs no
  such stage at all; the setting is only read when an ``InvalidationStage`` is
  constructed, so a stale variable in the environment changes nothing.

Deliberate limits, stated so they are not mistaken for coverage: the rules are
English/Spanish lexical patterns over a closed verb list, a closed language list
and four functional slots. A memory pair whose predicate is not in that
vocabulary is ``unknown`` — never guessed. Without dates the pair is ordered by
the call, so a decision is asymmetric when the change verb sits in only one of
the two memories; that asymmetry is why ``unknown`` is the default rather than a
forced verdict.
"""

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from rhizoma.core.dedup import normalize_tokens
from rhizoma.core.memory import MemoryFactors
from rhizoma.core.sources import TEMPORAL_METADATA_PREFIX
from rhizoma.core.stores import CACHE_DISABLE_VALUES

__all__ = [
    "EdgeDecision",
    "INVALIDATING_VERDICTS",
    "INVALIDATIONS_FILENAME",
    "INVALIDATIONS_VERSION",
    "InvalidationStage",
    "NAN_INVALIDATIONS_PATH",
    "Predicate",
    "RELATION_FOR_VERDICT",
    "SLOTS",
    "VERDICTS",
    "VERDICT_WEIGHTS",
    "decide",
    "decide_against_candidates",
    "invalidations_from_decisions",
    "load_invalidations",
    "normalize_tokens",
    "read_predicate",
    "resolve_invalidations",
    "resolve_invalidations_path",
    "save_invalidations",
]

# The closed vocabulary. Ordering is documentation, not precedence: the order of
# the rules lives in ``decide``.
VERDICTS: Tuple[str, ...] = (
    "complementary",
    "contradiction",
    "duplicate",
    "temporal_change",
    "unknown",
)

# The relation each verdict records, per §5.2's action column. ``unknown`` is the
# only verdict that records nothing at all.
RELATION_FOR_VERDICT: Dict[str, Optional[str]] = {
    "complementary": "related_to",
    "contradiction": "contradicts",
    "duplicate": "duplicate_of",
    "temporal_change": "supersedes",
    "unknown": None,
}

# The edge weight is not a calibrated confidence: it is 1.0 exactly when the
# verdict binds state (an invalidation may be recorded) and 0.0 otherwise. A
# finer number would be invented precision over a lexical rule.
VERDICT_WEIGHTS: Dict[str, float] = {
    "complementary": 0.0,
    "contradiction": 1.0,
    "duplicate": 0.0,
    "temporal_change": 1.0,
    "unknown": 0.0,
}

# The two verdicts that may close an old memory's window. ``duplicate`` delegates
# to the dedup stage (§5.1) and ``complementary`` moves nothing.
INVALIDATING_VERDICTS: Tuple[str, ...] = ("contradiction", "temporal_change")

# The closed list of functional predicates: two values of one slot cannot both be
# true for one subject. A predicate outside this list is not normalised, which is
# the card's ``unknown`` row.
SLOTS: Tuple[str, ...] = ("endpoint", "language", "path", "version")

# The sidecar is a cache sibling: one JSON file next to the embeddings and the
# rerank scores, never a table in ``engram.db``.
INVALIDATIONS_FILENAME = "invalidations.json"
NAN_INVALIDATIONS_PATH = "NAN_INVALIDATIONS_PATH"

# Bumping this version is how a future shape change invalidates a file instead of
# misreading it (the rerank cache does the same).
INVALIDATIONS_VERSION = 1

# Function words: never part of a subject or an object phrase.
_STOPWORDS = frozenset(
    {
        "a", "al", "algo", "and", "an", "are", "as", "at", "be", "by", "con",
        "de", "del", "el", "en", "es", "esta", "este", "esto", "estos", "estas",
        "for", "from", "fue", "ha", "habia", "han", "has", "he", "in", "is",
        "its", "la", "las", "lo", "los", "mi", "mis", "of", "o", "on", "or",
        "para", "per", "por", "que", "se", "ser", "son", "su", "sus", "the",
        "to", "un", "una", "unos", "unas", "was", "were", "with", "y", "ya",
    }
)

# C1's second half and the card's core lexical signal: the same subject with one
# memory asserting and the other denying the same predicate.
_NEGATIONS = frozenset({"no", "nunca", "tampoco", "jamas", "ni", "never", "not"})

# C1's first half: an exclusive quantifier is what makes two values of one
# predicate mutually exclusive. Without it, A merely states a fact that may still
# hold for the earlier period (which is exactly the reference pair).
_EXCLUSIVE_MARKERS = frozenset(
    {"solo", "solamente", "unicamente", "exclusivamente", "only", "exclusively"}
)

# C2: a completed transition. A marker here turns a value difference into a
# temporal change even when the dates are missing, because the verb itself
# states that the older value was replaced.
_CHANGE_MARKERS = frozenset(
    {
        "ahora", "actualmente", "cambio", "cambiado", "changed", "currently",
        "migracion", "migrado", "migrar", "migrated", "migro", "moved", "now",
        "nueva", "nuevo", "pasado", "switched", "ya",
    }
)

# The closed verb list that marks where the predicate starts. Everything before it
# names the subject; everything after it is the object phrase. A text with none of
# these has no predicate that normalises, so it decides nothing.
_VERB_CUES = frozenset(
    {
        "apunta", "changed", "codifica", "corre", "cambio", "deploya",
        "deploys", "despliega", "ejecuta", "escribe", "expose", "expone",
        "fija", "guarda", "instala", "migra", "migrado", "migrated", "migro",
        "moved", "programa", "programs", "punto", "reside", "runs", "switched",
        "tiene", "trabaja", "usa", "uses", "utiliza", "vive", "works", "writes",
    }
)

# The closed language list. A token outside it is not a language value, so a slot
# is never invented from an unknown word.
_LANGUAGE_VALUES = frozenset(
    {
        "bash", "c", "csharp", "css", "dart", "elixir", "erlang", "go",
        "haskell", "html", "java", "javascript", "julia", "kotlin", "lua",
        "perl", "php", "python", "r", "ruby", "rust", "scala", "sql", "swift",
        "typescript", "zig",
    }
)

# What never belongs to a subject phrase: function words plus the three signal
# vocabularies below, so "solo" or "no" cannot make two subjects differ.
_SUBJECT_DROP = _STOPWORDS | _NEGATIONS | _EXCLUSIVE_MARKERS | _CHANGE_MARKERS

_ENDPOINT_RE = re.compile(r"https?://[^\s,;\"'`)\]]+")
_PATH_RE = re.compile(r"(?:~|\.{1,2})?/[\w.\-/]+", re.UNICODE)
_VERSION_RE = re.compile(r"^v?\d+(?:\.\d+)+$")
_PORT_RE = re.compile(r"^\d{2,5}$")

# Date parsing is the one implementation of "ISO-8601 text or numeric epoch, and
# 0.0 when it is neither"; reusing the recency factor's keeps one interpretation
# of a stored timestamp in the project instead of a second, subtly different one.
_EPOCH = MemoryFactors()


def _resolve_now(now: Optional[float]) -> float:
    return time.time() if now is None else now


def _parse_instant(value: Any) -> Optional[float]:
    """POSIX seconds for *value*, or ``None`` when it carries no instant."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    epoch = _EPOCH._parse_timestamp(value)
    return epoch if epoch > 0 else None


def _content(item: Any) -> Any:
    return item.get("content") if isinstance(item, Mapping) else None


def _created_at(item: Any) -> Optional[float]:
    """The instant that orders a pair: ``created_at``, from the view or bare.

    ``updated_at`` is deliberately not consulted: bi-temporal ordering is about
    when a fact started, and an edit does not move that.
    """
    if not isinstance(item, Mapping):
        return None
    raw: Any = None
    view = item.get(TEMPORAL_METADATA_PREFIX)
    if view is not None:
        if isinstance(view, Mapping):
            raw = view.get("created_at")
        else:
            raw = getattr(view, "created_at", None)
    if raw is None:
        raw = item.get("created_at")
    return _parse_instant(raw)


@dataclass(frozen=True)
class Predicate:
    """One memory's predicate as the deterministic rules read it.

    ``subject_key`` is the entity phrase the memory is about, ``slot``/``value``
    the functional predicate and the value it asserts, ``obj`` the object phrase
    and the three flags the C1/C2 signals are read from. Everything here is
    lowercase, accent-folded tokens, so two spellings of one fact compare equal.
    """

    slot: Optional[str]
    value: Tuple[str, ...]
    cue: str
    subject_key: Tuple[str, ...]
    obj: Tuple[str, ...]
    negated: bool
    exclusive: bool
    change_marker: Optional[str]


def _read_slot(text: str, tokens: Sequence[str], cue_index: int) -> Tuple[Optional[str], Tuple[str, ...]]:
    """The closed functional slot the text asserts, and its value.

    Precedence is fixed (``endpoint``, ``path``, ``version``, ``language``) so a
    text that could be read two ways reads the same way on every run. A URL is
    checked before a path because ``https://host:8000/v1`` contains path-shaped
    text; without that order, every endpoint would be read as a path.
    """
    lowered = text.lower()

    endpoint = _ENDPOINT_RE.search(lowered)
    if endpoint:
        return "endpoint", (endpoint.group(0).rstrip(".,;"),)

    path = _PATH_RE.search(lowered)
    if path:
        return "path", (path.group(0).rstrip(".,;"),)

    after = tokens[cue_index + 1 :]
    for token in after:
        if _VERSION_RE.match(token):
            return "version", (token.lstrip("v"),)
    if "version" in tokens:
        for token in after:
            if token.isdigit():
                return "version", (token,)

    if "puerto" in tokens or "port" in tokens or "endpoint" in tokens:
        for token in after:
            if _PORT_RE.match(token):
                return "endpoint", (token,)

    for token in after:
        if token in _LANGUAGE_VALUES:
            return "language", (token,)
    return None, ()


def read_predicate(text: Any) -> Optional[Predicate]:
    """Read *text* as a predicate, or ``None`` when it does not normalise.

    Non-string content, empty content and a text with no verb from the closed
    list all return ``None``: no predicate means no comparison, which is a
    decision (``unknown``), never an exception in the retrieval path.
    """
    tokens = normalize_tokens(text)
    if not tokens:
        return None
    cue_index = next(
        (index for index, token in enumerate(tokens) if token in _VERB_CUES), None
    )
    if cue_index is None:
        return None

    subject_key = tuple(
        token for token in tokens[:cue_index] if token not in _SUBJECT_DROP
    )
    obj = tuple(
        token
        for token in tokens[cue_index + 1 :]
        if token not in _STOPWORDS and token not in _NEGATIONS
    )
    slot, value = _read_slot(text if isinstance(text, str) else "", tokens, cue_index)
    return Predicate(
        slot=slot,
        value=value,
        cue=tokens[cue_index],
        subject_key=subject_key,
        # Bounded so two long memories are compared by phrase, not by tail noise.
        obj=obj[:6],
        negated=any(token in _NEGATIONS for token in tokens),
        exclusive=any(token in _EXCLUSIVE_MARKERS for token in tokens),
        change_marker=next(
            (token for token in tokens if token in _CHANGE_MARKERS), None
        ),
    )


@dataclass(frozen=True)
class EdgeDecision:
    """One verdict about one ordered pair, with both windows and its readings.

    ``src_id`` is the earlier memory — the one a binding verdict closes — and
    ``dst_id`` the later one. ``valid_at``/``invalid_at`` are valid time,
    ``expired_at`` is transaction time; each is ``None`` when the pair carried no
    such instant, never an invented date. ``secondary`` carries §5.2's secondary
    reading (a temporal change also reads as complementary) and never votes.
    """

    src_id: Any
    dst_id: Any
    verdict: str
    relation: Optional[str]
    weight: float
    subject_key: Tuple[str, ...] = ()
    slot: Optional[str] = None
    valid_at: Optional[float] = None
    invalid_at: Optional[float] = None
    expired_at: Optional[float] = None
    secondary: Optional[str] = None

    def as_row(self) -> Dict[str, Any]:
        """The card's edge row: ``(src_id, dst_id, kind, weight, valid_at, invalid_at)``."""
        return {
            "src_id": self.src_id,
            "dst_id": self.dst_id,
            "kind": self.verdict,
            "weight": self.weight,
            "valid_at": self.valid_at,
            "invalid_at": self.invalid_at,
        }


def _decide_differing(earlier: Predicate, later: Predicate, before: Any, after: Any) -> str:
    """The verdict for two different values under one predicate key (C1/C2/C5).

    Order is fixed and part of the contract: a change marker in the later memory
    says the transition happened; an exclusive quantifier in either says the two
    values cannot both hold, which is a logical conflict even when the dates
    would also support a change; a later ``created_at`` alone is the temporal
    reading; nothing at all is ``unknown``.
    """
    if later.change_marker is not None:
        return "temporal_change"
    if earlier.exclusive or later.exclusive:
        return "contradiction"
    valid_before, valid_after = _created_at(before), _created_at(after)
    if valid_before is not None and valid_after is not None and valid_after > valid_before:
        return "temporal_change"
    return "unknown"


def decide(earlier: Any, later: Any, *, now: Optional[float] = None) -> EdgeDecision:
    """The verdict for one ordered pair: *earlier* before *later*.

    Ordering is the caller's job (``decide_against_candidates`` does it by
    ``created_at``); deciding never mutates either memory, so recording the
    outcome stays a separate, explicit step.
    """
    src_id = earlier.get("id") if isinstance(earlier, Mapping) else None
    dst_id = later.get("id") if isinstance(later, Mapping) else None
    subject_predicate = read_predicate(_content(earlier))
    other_predicate = read_predicate(_content(later))

    verdict = "unknown"
    if (
        src_id is not None
        and dst_id is not None
        and src_id != dst_id
        and subject_predicate is not None
        and other_predicate is not None
    ):
        verdict = _read_verdict(subject_predicate, other_predicate, earlier, later)

    valid_at = _created_at(earlier)
    invalid_at = _created_at(later)
    return EdgeDecision(
        src_id=src_id,
        dst_id=dst_id,
        verdict=verdict,
        relation=RELATION_FOR_VERDICT[verdict],
        weight=VERDICT_WEIGHTS[verdict],
        subject_key=subject_predicate.subject_key if subject_predicate else (),
        slot=subject_predicate.slot if subject_predicate else None,
        valid_at=valid_at,
        invalid_at=invalid_at,
        # Transaction time: when this reading was taken. Distinct from valid time
        # so a retroactive correction stays distinguishable from a real change.
        expired_at=_resolve_now(now),
        secondary="complementary" if verdict == "temporal_change" else None,
    )


def _read_verdict(
    subject_predicate: Predicate, other_predicate: Predicate, earlier: Any, later: Any
) -> str:
    """§5.2's rows, applied in a fixed order over two normalised predicates."""
    if not subject_predicate.subject_key:
        return "unknown"
    if subject_predicate.subject_key != other_predicate.subject_key:
        return "complementary"

    subject_slot = subject_predicate.slot
    other_slot = other_predicate.slot
    if subject_slot is not None and other_slot is not None and subject_slot != other_slot:
        return "complementary"
    if (subject_slot is None) != (other_slot is None):
        return "unknown"

    if subject_slot is not None and subject_predicate.value and other_predicate.value:
        if subject_predicate.value == other_predicate.value:
            return "duplicate"
        return _decide_differing(subject_predicate, other_predicate, earlier, later)

    if subject_predicate.obj and subject_predicate.obj == other_predicate.obj:
        if subject_predicate.negated != other_predicate.negated:
            return "contradiction"
        return "duplicate"
    return _decide_differing(subject_predicate, other_predicate, earlier, later)


def _order(reference: Any, candidate: Any) -> Tuple[Any, Any]:
    """*reference* and *candidate* as ``(earlier, later)``.

    ``created_at`` orders the pair whenever both memories carry one; on a tie, and
    when either lacks a date, the reference memory stays earlier, so the decision
    depends on the data and, absent dates, on nothing but the call.
    """
    reference_at, candidate_at = _created_at(reference), _created_at(candidate)
    if (
        reference_at is not None
        and candidate_at is not None
        and candidate_at < reference_at
    ):
        return candidate, reference
    return reference, candidate


def decide_against_candidates(
    reference: Any,
    candidates: Optional[Iterable[Any]],
    *,
    now: Optional[float] = None,
) -> List[EdgeDecision]:
    """One decision per candidate, each pair ordered by ``created_at``.

    The transaction instant is resolved once for the whole call, so every
    decision of one pool carries the same instant — the same rule the recency
    factor follows with its clock.
    """
    instant = _resolve_now(now)
    return [
        decide(*_order(reference, candidate), now=instant)
        for candidate in candidates or ()
    ]


def invalidations_from_decisions(
    decisions: Optional[Iterable[EdgeDecision]], *, now: Optional[float] = None
) -> List[Dict[str, Any]]:
    """The sidecar entries the binding verdicts justify, in decision order.

    Only ``contradiction`` and ``temporal_change`` record state, and they always
    record it against the **earlier** memory: that is the one whose window
    closes. Nothing here writes a file.
    """
    recorded_at = _resolve_now(now)
    entries: List[Dict[str, Any]] = []
    for decision in decisions or ():
        if decision.verdict not in INVALIDATING_VERDICTS:
            continue
        if decision.src_id is None:
            continue
        entries.append(
            {
                "id": decision.src_id,
                "kind": decision.verdict,
                "relation": decision.relation,
                "superseded_by": decision.dst_id,
                "weight": decision.weight,
                "valid_at": decision.valid_at,
                "invalid_at": decision.invalid_at,
                "expired_at": recorded_at,
            }
        )
    return entries


def resolve_invalidations_path(
    env: Optional[Mapping[str, str]] = None,
    embedding_cache_path: Optional[Any] = None,
) -> Optional[str]:
    """Turn ``NAN_INVALIDATIONS_PATH`` into the sidecar path, cache-style.

    explicit path  -> that path, verbatim
    "-" or "off"   -> None: no sidecar is read or written
    unset / blank  -> beside the embedding cache, when there is one on disk
                      (``~/.engram/smart-retrieval/invalidations.json`` by
                      default); the library default is an in-memory store, and a
                      library must not read a surprise file.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    value = (source.get(NAN_INVALIDATIONS_PATH) or "").strip()
    if value.lower() in CACHE_DISABLE_VALUES:
        return None
    if value:
        return value
    if not embedding_cache_path:
        return None
    return str(Path(str(embedding_cache_path)).with_name(INVALIDATIONS_FILENAME))


def load_invalidations(path: Optional[Any]) -> List[Dict[str, Any]]:
    """The sidecar entries at *path*; ``[]`` when it is missing or unreadable.

    A missing file, an unreadable one, invalid JSON, a shape that is not the
    documented one and an unknown ``version`` are all the same answer: no
    invalidations. A damaged sidecar must cost a stale score, never a search.
    """
    if not path:
        return []
    try:
        raw = Path(str(path)).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return []
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []
    if payload.get("version") != INVALIDATIONS_VERSION:
        return []
    entries = payload.get("invalidations")
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def save_invalidations(path: Optional[Any], entries: Iterable[Mapping[str, Any]]) -> Optional[str]:
    """Write the sidecar at *path*, atomically, and return the path written.

    Called by the curation step that owns the state, never by a search. A path of
    ``None`` writes nothing and returns ``None``.
    """
    if not path:
        return None
    payload = {
        "version": INVALIDATIONS_VERSION,
        "invalidations": [dict(entry) for entry in entries],
    }
    target = Path(str(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_name(target.name + ".tmp")
    scratch.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(scratch, target)
    return str(target)


def _in_force(entry: Mapping[str, Any], now: float) -> bool:
    """Whether a recorded invalidation has taken effect at *now*.

    ``invalid_at`` is when the superseding value became true, so an entry whose
    window has not opened yet leaves the older memory leading. An absent window
    means "took effect when recorded"; an unreadable one is not treated as
    unbounded — a broken date must not silently demote a memory.
    """
    raw = entry.get("invalid_at")
    if raw is None:
        return True
    invalid_at = _parse_instant(raw)
    if invalid_at is None:
        return False
    return invalid_at <= now


def resolve_invalidations(
    items: Optional[Iterable[Any]],
    entries: Optional[Iterable[Any]],
    *,
    now: Optional[float] = None,
) -> Dict[Any, Dict[str, Any]]:
    """The entries in force for the ids in *items*, keyed by id.

    Two filters are applied and both are part of the contract: the kind must be a
    binding verdict from the closed vocabulary (so a hand-edited file cannot
    invent one) and the id must be present in this pool. The last entry for an id
    wins, so appending a correction is enough to change the reading.
    """
    present = {
        item.get("id")
        for item in items or ()
        if isinstance(item, Mapping) and item.get("id") is not None
    }
    latest: Dict[Any, Dict[str, Any]] = {}
    for entry in entries or ():
        if not isinstance(entry, Mapping):
            continue
        if entry.get("kind") not in INVALIDATING_VERDICTS:
            continue
        target = entry.get("id")
        if target is None:
            continue
        latest[target] = dict(entry)

    instant = _resolve_now(now)
    return {
        target: entry
        for target, entry in latest.items()
        if target in present and _in_force(entry, instant)
    }


class InvalidationStage:
    """The opt-in stage: one sidecar read per search, one factor per candidate.

    The interface a retriever depends on is ``factors(items)``: given the
    post-fusion pool it returns the multiplier for each candidate — ``0.0`` for a
    memory whose invalidation is in force, ``1.0`` for everything else. That is
    the card's rule ("an invalidated item is scored 0.0, not deleted") expressed
    where the score is computed, so nothing has to be removed from the pool and
    the result contract does not grow a key.
    """

    def __init__(
        self,
        path: Optional[Any] = None,
        clock: Optional[Any] = None,
        env: Optional[Mapping[str, str]] = None,
        embedding_cache_path: Optional[Any] = None,
    ):
        """
        Args:
            path: Sidecar to read. Omitted, it is resolved from
                ``NAN_INVALIDATIONS_PATH`` and, unset, from the embedding cache's
                directory — in memory only when there is no cache on disk.
            clock: Callable returning POSIX seconds. Injectable so "in force" is
                a fact a test can pin rather than a race against the wall clock.
            env: Environment mapping to read the setting from. Defaults to
                ``os.environ``; tests pass their own.
            embedding_cache_path: The embedding cache this sidecar sits beside.
        """
        resolved = (
            resolve_invalidations_path(env, embedding_cache_path)
            if path is None
            else path
        )
        self.path: Optional[str] = str(resolved) if resolved else None
        self.clock = clock or time.time
        # How many times the sidecar has been read: one per search is the rule,
        # and a counter is the only way to observe it from outside.
        self.reads = 0

    def entries(self) -> List[Dict[str, Any]]:
        """The sidecar, read once for the caller that asks now."""
        self.reads += 1
        return load_invalidations(self.path)

    def resolve(self, items: Optional[Iterable[Any]], *, now: Optional[float] = None) -> Dict[Any, Dict[str, Any]]:
        """The invalidations in force for *items*, from one sidecar read."""
        instant = self.clock() if now is None else now
        return resolve_invalidations(items, self.entries(), now=instant)

    def factors(self, items: Optional[Iterable[Any]], *, now: Optional[float] = None) -> List[float]:
        """The score multiplier of each item, in arrival order."""
        items = list(items or ())
        in_force = self.resolve(items, now=now)
        return [0.0 if item.get("id") in in_force else 1.0 for item in items]

    def decisions(self, items: Optional[Iterable[Any]], *, now: Optional[float] = None) -> List[EdgeDecision]:
        """Every pairwise decision inside *items*, as data, for the audit.

        Reads no sidecar and writes none: this is how a caller inspects what the
        rules would say about a pool before recording anything.
        """
        pool = list(items or ())
        decisions: List[EdgeDecision] = []
        for index, item in enumerate(pool):
            decisions.extend(
                decide_against_candidates(item, pool[index + 1 :], now=now)
            )
        return decisions

    def name(self) -> str:
        """The effective configuration, so a run states what it read."""
        return f"InvalidationStage(path={self.path!r})"
