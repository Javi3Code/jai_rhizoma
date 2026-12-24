"""Interchangeable candidate stores: one ``Candidate``, one protocol, three adapters.

Spec: ``odd/tasks/advanced-retrieval.md`` T16 and
``docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md`` card P2-16.

The problem the card names is narrow and real: ``EngramSource`` was the only
implementation, and the MCP server built it with an ``import`` inside a
function, so a vector index, a caller's own pool, or a synthetic corpus for a
test could only be reached by editing the transport. This module makes the
candidate *source* a seam instead: ``CandidateStore`` is the contract,
``CANDIDATE_SOURCES`` is the registry, and ``NAN_CANDIDATE_SOURCE`` selects one
with ``engram`` still the default.

What it is not: a second read. ``EngramCandidateStore.search`` **delegates** to
``EngramSource.candidates`` -- the same OR-joined term query, the same
``deleted_at`` filter, the same ``keyword_score DESC, created_at DESC`` order,
the same ``last_error`` diagnosis -- so the shipped path returns exactly the
rows it returned before this module existed. Duplicating that read would have
been worse than having no protocol at all, which the card says outright.

No dependency, required or optional, and nothing loaded at import time:

* the standard library and the sibling ``sources`` module, nothing else;
* ``OPTIONAL_VECTOR_MODULES`` names the packages this module must never import
  (FAISS, HNSWlib, pgvector, Qdrant, Chroma). An adapter over any of them is a
  factory registered at runtime by the code that already depends on it, so the
  import lives in that factory and this module loads with nothing extra. There
  is deliberately no mandatory vector database;
* ``dependencies = []`` in ``pyproject.toml`` stays empty.

Contract, in one paragraph. ``search`` returns candidates best first: score
descending, and a tie keeps the store's own deterministic order (insertion
order for ``memory``, the SQL's ``created_at`` tie-break for ``engram``).
Scores are local signals, not comparable across stores -- ``engram``'s is a
term-match count over the memory's own text, and ``memory`` applies the same
term policy so a swap keeps the same numbers on the same rows. Empty is empty:
an empty query, a query with no term of three characters, ``top_k <= 0`` and an
unreadable store all return ``[]`` and never raise. ``last_error`` is how a
failure is reported -- a read that failed says why, a legitimately empty result
leaves it ``None`` -- exactly the distinction ``EngramSource`` already makes.

The write half is part of the protocol and honest per adapter: ``memory``
supports ``add``/``upsert``/``delete``; ``engram`` and ``caller`` are read-only
and refuse writes with ``ReadOnlyCandidateStoreError`` instead of accepting one
and dropping it. A store that would silently swallow a write is worse than one
that says no.
"""

import heapq
import os
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Union, runtime_checkable

from rhizoma.core.sources import TEMPORAL_METADATA_PREFIX, EngramSource


# The knob the card names, and the value it defaults to: unset, blank or
# ``engram`` leaves the shipped read in place.
CANDIDATE_SOURCE_ENV: str = "NAN_CANDIDATE_SOURCE"
DEFAULT_CANDIDATE_SOURCE: str = "engram"

# What this module must never import. Naming them here makes the rule testable
# instead of a promise in a docstring: an adapter for any of these is a factory
# registered at runtime, and its import lives there.
OPTIONAL_VECTOR_MODULES: Tuple[str, ...] = (
    "faiss",
    "faiss_cpu",
    "hnswlib",
    "pgvector",
    "psycopg",
    "psycopg2",
    "qdrant_client",
    "chromadb",
)

# The term policy is the one ``EngramSource.candidates`` applies inline, kept
# here because the in-memory and caller adapters score the same rows without a
# SQL query. ``tests/test_candidate_store.py`` pins the two equal on the same
# fixture: if either policy drifts, that test fails rather than a swapped store
# quietly returning different numbers.
STOP_TERMS: frozenset = frozenset(
    {"the", "a", "an", "of", "and", "or", "to", "in", "for", "on",
     "with", "is", "are", "how", "what", "de", "la", "el", "y", "en", "para"}
)
MIN_TERM_LENGTH: int = 3
MAX_TERMS: int = 8

# An id is whatever the store can express: Engram's rowid is an integer and
# wrapping it as a string would be a lie about the store's own identity.
CandidateId = Union[int, str]

# The canonical tag slug (perf-040 S3): the slug normalization shared by the
# transactive tag surface and the deterministic #tag query facets: lowercased,
# every run of non-alphanumeric characters collapsed to a single dash and
# trimmed, so "Deploy Ops", "deploy ops" and "deploy-ops" share one slug. One
# interpretation for the query parser (``rhizoma_core.parse_query_tags``) and
# the derived facet index (``local_store``): if the two drifted, a #tag query
# would silently stop matching the tags it names.
_TAG_SLUG_RE = re.compile(r"[^a-z0-9]+")


def normalize_tag_slug(value: Any) -> str:
    """The canonical slug of one tag: the shared tag-slug normalization.

    Lowercased with every run of non-alphanumeric characters collapsed to a
    single dash and trimmed. A tag that slugs to the empty string (punctuation
    only) is not a tag; callers skip it.
    """
    return _TAG_SLUG_RE.sub("-", str(value or "").lower()).strip("-")


class CandidateStoreError(Exception):
    """Base of the errors a store raises. Reads never raise; writes may."""


class ReadOnlyCandidateStoreError(CandidateStoreError):
    """A write was attempted on a store that cannot accept one."""


class DuplicateCandidateError(CandidateStoreError):
    """``add`` was given an id that already exists. ``upsert`` is the other verb."""


@dataclass(frozen=True)
class Candidate:
    """One candidate as a store sees it: identity, text, its own score, extras.

    ``score`` is the store's own signal -- a term-match count for the two
    keyword stores -- and is not comparable across stores or queries; ranking
    is done again upstream. ``metadata`` carries anything the store knows that
    is not text: the Engram adapter puts its recency view under
    ``TEMPORAL_METADATA_PREFIX`` so the pipeline's ``MemoryFactors`` keeps
    working across the swap. The dataclass is frozen; the mapping it holds is
    read-only by convention, never by enforcement, so a caller cannot be
    surprised by a store rewriting its metadata behind its back.

    ``title``/``content`` default to the empty string and are ``None`` only
    when the store itself returned ``NULL`` for that column. The Engram adapter
    passes the column through unchanged, so a transport that turns a candidate
    back into the row dict it came from (``candidate_row``) reproduces the
    source's own output byte for byte instead of quietly rewriting a ``NULL``
    into an empty string.

    ``tags`` (perf-040 S3) is the additive deterministic-facet field: the
    canonical tags the store knows for this candidate, defaulting to the empty
    tuple so every existing construction stays valid. The standalone
    LocalStore candidate path maps ``Observation.tags`` through it; the Engram
    candidate store path leaves it empty -- the Engram read carries no tag
    column -- and ``candidate_row`` surfaces the field on the row only when
    non-empty, so the default path's rows keep their exact historical shape.
    """

    id: CandidateId
    title: Optional[str] = ""
    content: Optional[str] = ""
    score: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    tags: Tuple[str, ...] = ()


@runtime_checkable
class CandidateStore(Protocol):
    """What the transport needs from a candidate source, and nothing more.

    Structural on purpose: an adapter living outside this repository satisfies
    it by having these members, not by importing a base class -- which is the
    whole point of the card. ``isinstance`` works on data members;
    ``issubclass`` does not, so conformance is checked per instance.
    """

    name: str
    last_error: Optional[str]

    def is_available(self) -> bool:
        """A facts-of-the-filesystem (or facts-of-the-object) answer. Never raises."""

    def search(self, query: str, top_k: int = 10) -> List[Candidate]:
        """Candidates matching *query*, best first. Never raises."""

    def add(self, candidates: Iterable[Candidate]) -> int:
        """Insert new candidates; refuse an existing id. Returns how many landed."""

    def upsert(self, candidates: Iterable[Candidate]) -> int:
        """Replace existing ids in place, append new ones. Returns how many were written."""

    def delete(self, ids: Iterable[CandidateId]) -> int:
        """Remove candidates by id. Returns how many were removed."""


def query_terms(query: str) -> Tuple[str, ...]:
    """The searchable terms of *query*, in the order they appear.

    Lowercased, alphanumeric core only, stop terms and one- and two-character
    words dropped, duplicates collapsed, capped at ``MAX_TERMS`` so a pasted
    paragraph cannot explode a query. The same policy as
    ``EngramSource.candidates``; a query with no surviving term yields ``()``,
    which every adapter answers with an empty result.
    """
    terms: List[str] = []
    seen: set = set()
    for raw in str(query or "").lower().split():
        term = "".join(ch for ch in raw if ch.isalnum())
        if not term or term in STOP_TERMS or term in seen or len(term) < MIN_TERM_LENGTH:
            continue
        seen.add(term)
        terms.append(term)
    return tuple(terms[:MAX_TERMS])


def keyword_score(terms: Sequence[str], title: str, content: str) -> float:
    """One point per (term, column) match, exactly the SQL's ``keyword_score``.

    ``EngramSource.candidates`` adds ``1`` for a ``title LIKE`` hit and ``1``
    for a ``content LIKE`` hit per term, so the maximum for one term is two.
    Reproduced here -- not re-derived -- for the adapters that have no SQL.
    """
    title_text = str(title or "").lower()
    content_text = str(content or "").lower()
    score = 0
    for term in terms:
        if term in title_text:
            score += 1
        if term in content_text:
            score += 1
    return float(score)


def _as_candidate(item: Union[Candidate, Mapping[str, Any]]) -> Candidate:
    """Accept a ``Candidate`` or a row dict, which is what callers already have.

    A mapping keeps every key this type does not own in ``metadata``, so a
    caller handing over the ``keyword_results`` rows it already holds does not
    lose the fields the pipeline reads.
    """
    if isinstance(item, Candidate):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(
            f"expected a Candidate or a mapping, got {type(item).__name__}"
        )
    if "id" not in item:
        raise ValueError("a candidate mapping must carry an 'id'")
    owned = {"id", "title", "content", "score", "keyword_score"}
    raw_score = item.get("score", item.get("keyword_score", 0.0))
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        score = 0.0
    return Candidate(
        id=item["id"],
        title=str(item.get("title") or ""),
        content=str(item.get("content") or ""),
        score=score,
        metadata={k: v for k, v in item.items() if k not in owned},
    )


def _candidate_item_shape(item: Any) -> None:
    """The validation half of ``_as_candidate``, without the construction.

    ``_search_list`` scores rows before it materialises them (memory-migration
    T4): a row that cannot enter the top-k never needs a ``Candidate`` object.
    The shape checks -- a ``Candidate``, or a mapping carrying an ``id`` --
    run per row here so a malformed row raises exactly where, and with the
    same message, ``_as_candidate`` would have raised it; the ``Candidate``
    itself is built only for the rows the selection keeps.
    """
    if isinstance(item, Candidate):
        return
    if not isinstance(item, Mapping):
        raise TypeError(
            f"expected a Candidate or a mapping, got {type(item).__name__}"
        )
    if "id" not in item:
        raise ValueError("a candidate mapping must carry an 'id'")


def _item_texts(item: Any) -> Tuple[Any, Any]:
    """The (title, content) of a scored row, raw -- ``keyword_score`` folds.

    A ``Candidate`` carries its own texts; a mapping hands over what it
    stored. ``keyword_score`` applies ``str(x or "")`` itself, the same
    normalization ``_as_candidate`` applies before scoring, so the score is
    the one the materialised candidate would have produced.
    """
    if isinstance(item, Candidate):
        return item.title, item.content
    return item.get("title"), item.get("content")


def _selection_key(row: Tuple[float, int, Any]) -> Tuple[float, int]:
    """The ranking key of a scored row: score descending, position ascending.

    The same total order the full sort used -- score descending, a tie keeping
    the store's own position -- so a bounded selection and the full sort pick
    the same rows in the same order (memory-migration T4).
    """
    return (-row[0], row[1])


def _row_id(item: Any) -> CandidateId:
    """The id of a scored row: a ``Candidate``'s own, or a mapping's ``id``."""
    return item.id if isinstance(item, Candidate) else item["id"]


def _indexed_selection(
    terms: Tuple[str, ...],
    top_k: int,
    *,
    validity_key: Any,
    cache: Optional[Tuple[Any, Any, Any]],
    get_rows: Callable[[], Iterable[Any]],
    get_id: Callable[[Any], CandidateId],
    get_texts: Callable[[Any], Tuple[Any, Any]],
    validate: Optional[Callable[[Any], None]] = None,
) -> Tuple[Optional[List[Tuple[float, int, Any]]], Optional[Tuple[Any, Any, Any]]]:
    """The opt-in indexed bound of the store-level candidate build, or a decline.

    Returns ``(selected, cache)``. ``selected`` is ``None`` when the path
    declines -- the caller then runs the untouched default loop, so every
    decline below is an exactness guarantee, not a failure path -- and
    otherwise the ``(score, position, row)`` triples the default path would
    return for these *terms* and *top_k*, in the default path's order. *cache*
    is the caller's single-slot index cache to store back: ``None`` or
    ``(validity_key, index, payload)``.

    The bound. The index's postings name the rows whose token set holds a
    query term; only those rows are scored -- with the default scorer's own
    arithmetic -- and ranked with the default's own ``(-score, position)`` key,
    zero-score drop and top-k slice, so the output is byte-identical to the
    default path wherever the bound covers every match. The bound is token-exact,
    like the core's ``_indexed_keyword_selection``: a row whose match is a proper
    substring of a document token (query "deploy" vs document "deployment") is
    outside the postings and the opt-in path does not return it. The default path
    is unaffected.

    The O(1) invalidation (ontological-perf T1b). The caller supplies a
    *validity_key* -- an O(1) signal of the source's content (a write counter and
    the pool size for the in-memory adapters, the store's write-counter
    fingerprint for ``LocalStore``). When the cached entry's key matches, the
    index and its scoring payload are reused and *get_rows* is never called, so a
    search over an unchanged source costs the postings union plus scoring the
    hits -- never a pass over the whole pool. A ``None`` *validity_key* (a source
    with no fingerprint, e.g. a legacy store) is never trusted: the cache is
    rebuilt every call, which is correct, if slower.

    The payload. On a rebuild, one pass over *get_rows()* builds the index and a
    per-id payload ``(position, row, score_title, score_content)`` whose two
    texts are the default scorer's own lowercased columns -- so scoring a hit is
    a substring check on the cached text, bit-for-bit the ``keyword_score`` the
    default path computes. The payload is derived data and is never persisted.

    Decline rules, each returning ``(None, cache)`` unchanged: the index module
    being unimportable; a query term the index tokenizer cannot represent as a
    single token (``tokenize(term) != [term]`` -- an index stopword, non-ASCII,
    a punctuation-fused term); a row with an unhashable id; a pool with
    duplicate ids (the index is keyed by id and cannot represent both); the
    index build refusing a row (``TypeError``/``ValueError``).
    """
    try:
        from rhizoma.core.keyword_index import KeywordIndex, tokenize
    except ImportError:
        return None, cache
    # The term gate: every term must be a single index token, or the bound
    # cannot represent the query and the default path runs instead.
    for term in terms:
        if tokenize(term) != [term]:
            return None, cache
    if validity_key is not None and cache is not None and cache[0] == validity_key:
        # O(1) hit: reuse the cached index and payload; never touch the source.
        index, payload = cache[1], cache[2]
    else:
        # Rebuild: one pass over the source (O(N), only on a key change). Shape
        # (the default's own per-row checks, in the default's order), id, and
        # the scorer's lowercased columns, kept as the id -> payload map the
        # candidate walk reads back.
        payload: Dict[Any, Tuple[int, Any, str, str]] = {}
        for position, row in enumerate(get_rows()):
            if validate is not None:
                validate(row)
            row_id = get_id(row)
            try:
                hash(row_id)
            except TypeError:
                return None, cache
            if row_id in payload:
                # The index is keyed by id; a duplicate id cannot be represented,
                # and the default path scores both rows independently.
                return None, cache
            title, content = get_texts(row)
            payload[row_id] = (
                position,
                row,
                str(title or "").lower(),
                str(content or "").lower(),
            )
        try:
            index = KeywordIndex(
                {"id": row_id, "title": score_title, "content": score_content}
                for row_id, (_position, _row, score_title, score_content) in (
                    payload.items()
                )
            )
        except (TypeError, ValueError):
            return None, cache
        cache = (validity_key, index, payload)
    # The candidate set: the union of the query terms' postings -- never the
    # full corpus. The walk reads the postings directly (S5 T3 / S3): the
    # per-term ``search`` ranked every term's hits only for this set to
    # discard the ranking, so the accessor replaces it with an
    # O(sum of the postings) walk. The term gate above guarantees each term
    # is a single index token, so the union is exactly the set of ids the
    # per-term search returned -- the scoring and ranking below are
    # untouched and the selection stays byte-identical. Each id is read back
    # to its (position, row, texts).
    candidate_ids: set = set()
    for term in terms:
        candidate_ids.update(index.postings(term))
    scored: List[Tuple[float, int, Any]] = []
    for row_id in candidate_ids:
        position, row, score_title, score_content = payload[row_id]
        # The default scorer's arithmetic on the cached lowercased columns: one
        # point per (term, column) substring hit, exactly ``keyword_score``.
        score = 0
        for term in terms:
            if term in score_title:
                score += 1
            if term in score_content:
                score += 1
        score = float(score)
        if score <= 0.0:
            continue
        scored.append((score, position, row))
    if not scored:
        return [], cache
    if len(scored) > top_k:
        scored = heapq.nsmallest(top_k, scored, key=_selection_key)
    else:
        scored.sort(key=_selection_key)
    return scored, cache


class _ScoredMixin:
    """The scoring half the two list-backed adapters share.

    Kept as a mixin rather than a base class so neither adapter inherits a
    constructor, a registry entry or a write policy it did not ask for.
    """

    # The opt-in indexed bound (ontological-perf T1, S1). Off by default: the
    # shipped per-row scan is then exactly what it was. On, the build bounds
    # the scored rows through ``keyword_index.KeywordIndex`` -- the postings
    # union per query term names the rows to score, never the whole corpus --
    # and scores/ranks them with the default's own rules, so the output is
    # byte-identical wherever the bound covers every match. The index is
    # imported lazily inside the opt-in branch, so the default path stays
    # stdlib-only and never loads the index.
    keyword_index: bool = False
    # Single-slot cache of the pool index: ``(validity_key, index, payload)``.
    # The validity key is an O(1) signal of the pool's content (the write
    # counter below plus the pool size); an entry is reused only while the key
    # matches, so a search over an unchanged pool never re-enumerates the rows.
    # See ``_indexed_selection`` for the bound and the payload it caches.
    _keyword_index_cache: Optional[Tuple[Any, Any, Any]] = None
    # The write-time mutation counter (ontological-perf T1b): the writable
    # adapter bumps it on every committed add / upsert / delete, and the opt-in
    # validity key reads it, so the cached index is rebuilt exactly when the
    # pool changes. The read-only caller adapter never bumps it (its validity
    # key rides the pool size instead).
    _mutation_count: int = 0

    def _scored_rows(self) -> Tuple[Any, ...]:
        """The rows to score, in the store's own tie-break order.

        The rows stay raw (a ``Candidate`` or a row mapping): ``_search_list``
        scores them and materialises a ``Candidate`` only for the rows the
        top-k selection keeps, so a large pool never pays a per-row
        conversion it would discard (memory-migration T4).
        """
        raise NotImplementedError

    def _pool_size(self) -> int:
        """The number of scored rows, in O(1) -- the opt-in validity signal.

        A cheap size read (the in-memory dict's length, the caller pool's
        length) that changes when the pool grows or shrinks, so the opt-in
        validity key can detect a pool change without enumerating the rows.
        """
        raise NotImplementedError

    def _search_list(self, query: str, top_k: int) -> List[Candidate]:
        terms = query_terms(query)
        if not terms or top_k is None or top_k <= 0:
            return []
        if self.keyword_index:
            # The opt-in indexed bound (ontological-perf T1b): the postings
            # union names the rows to score, never the whole corpus; the
            # scoring and ranking are the default's own, so the output is
            # byte-identical wherever the bound covers every match. The
            # validity key is the O(1) write counter plus pool size, so an
            # unchanged pool reuses the cached index without re-enumerating the
            # rows. A decline (``selected is None``) runs the loop below
            # untouched.
            selected, self._keyword_index_cache = _indexed_selection(
                terms, top_k,
                validity_key=(self._mutation_count, self._pool_size()),
                cache=self._keyword_index_cache,
                get_rows=self._scored_rows,
                get_id=_row_id, get_texts=_item_texts,
                validate=_candidate_item_shape,
            )
            if selected is not None:
                return [
                    replace(_as_candidate(item), score=score)
                    for score, _position, item in selected
                ]
        # Score-only pass: the per-row work is the term scan plus the shape
        # checks (in the same order ``_as_candidate`` raises them), and a
        # ``Candidate`` is built only for the rows the selection keeps.
        scored: List[Tuple[float, int, Any]] = []
        for position, item in enumerate(self._scored_rows()):
            _candidate_item_shape(item)
            title, content = _item_texts(item)
            score = keyword_score(terms, title, content)
            if score <= 0.0:
                continue
            scored.append((score, position, item))
        if not scored:
            return []
        if len(scored) > top_k:
            # Bounded selection: the ``top_k`` smallest ranking keys are
            # exactly the first ``top_k`` elements of the full sort, in the
            # same order -- ``heapq.nsmallest``'s documented equivalence --
            # so the ranking is byte-identical at O(n log k) instead of
            # O(n log n) (memory-migration T4).
            scored = heapq.nsmallest(top_k, scored, key=_selection_key)
        else:
            scored.sort(key=_selection_key)
        return [
            replace(_as_candidate(item), score=score)
            for score, _position, item in scored
        ]


class EngramCandidateStore:
    """``EngramSource`` behind the protocol: the same read, wrapped, read-only.

    ``search`` delegates to ``EngramSource.candidates`` -- one read, today's
    order, today's scores -- and mirrors the read's ``last_error`` so a caller
    that has swapped the store keeps the diagnosis the source already made.
    Writes raise ``ReadOnlyCandidateStoreError``: Engram is the system of record
    and this module has no business writing to it.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        source: Optional[EngramSource] = None,
    ) -> None:
        self.source = source if source is not None else EngramSource(db_path=db_path)
        self._last_error: Optional[str] = None

    @property
    def name(self) -> str:
        return "engram"

    @property
    def db_path(self) -> str:
        return self.source.db_path

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def is_available(self) -> bool:
        """The source's own offline check, and never a probe of any kind."""
        try:
            return bool(self.source.is_available())
        except Exception:  # a store asking "can I read?" must not raise
            return False

    def search(self, query: str, top_k: int = 10) -> List[Candidate]:
        # Only the protocol's own rule is decided here: a non-positive ``top_k``
        # asks for nothing (``LIMIT -1`` would mean "no limit" to sqlite). The
        # query's degenerate cases stay the source's: a query with no usable
        # term returns [] there without an SQL read, so re-deciding it here
        # would be the second read this module exists to avoid.
        if top_k is None or top_k <= 0:
            return []
        rows = self.source.candidates(query, top_k)
        try:
            candidates = [
                Candidate(
                    id=row["id"],
                    # Passed through, not normalised: a NULL title is what the
                    # store said, and ``candidate_row`` has to be able to give
                    # it back.
                    title=row.get("title"),
                    content=row.get("content"),
                    score=float(row.get("keyword_score") or 0.0),
                    metadata=(
                        {TEMPORAL_METADATA_PREFIX: row[TEMPORAL_METADATA_PREFIX]}
                        if TEMPORAL_METADATA_PREFIX in row
                        else {}
                    ),
                )
                for row in rows
            ]
        except Exception as exc:  # pragma: no cover - a row shape we did not expect
            self._last_error = f"candidate_decode_failed: {type(exc).__name__}: {exc}"
            return []
        # Mirror, not hide: the source recorded why a read returned nothing,
        # and that reason is the only way to tell "no matches" from "broken".
        self._last_error = self.source.last_error
        return candidates

    def _refuse(self, operation: str) -> None:
        self._last_error = f"read_only: {operation} refused on the engram store"
        raise ReadOnlyCandidateStoreError(
            f"engram candidate stores are read-only; {operation} was refused"
        )

    def add(self, candidates: Iterable[Candidate]) -> int:
        self._refuse("add")

    def upsert(self, candidates: Iterable[Candidate]) -> int:
        self._refuse("upsert")

    def delete(self, ids: Iterable[CandidateId]) -> int:
        self._refuse("delete")


class InMemoryCandidateStore(_ScoredMixin):
    """A dict of candidates: zero dependencies, deterministic, writable.

    This is the adapter a test, a benchmark or a caller-supplied pool wants:
    no sqlite file, no environment, no socket. Insertion order defines the
    tie-break, so the same sequence of writes always produces the same result
    order.
    """

    name: str = "memory"

    def __init__(
        self,
        candidates: Iterable[Union[Candidate, Mapping[str, Any]]] = (),
        *,
        keyword_index: bool = False,
    ) -> None:
        self.last_error: Optional[str] = None
        self.keyword_index = bool(keyword_index)
        self._keyword_index_cache: Optional[Tuple[Any, Any]] = None
        self._items: Dict[CandidateId, Candidate] = {}
        if candidates:
            self.add(candidates)

    def is_available(self) -> bool:
        return True

    def _scored_rows(self) -> Tuple[Candidate, ...]:
        return tuple(self._items.values())

    def _pool_size(self) -> int:
        return len(self._items)

    @property
    def candidates(self) -> Tuple[Candidate, ...]:
        """The stored candidates in insertion order. A copy: mutating it does nothing."""
        return tuple(self._items.values())

    def search(self, query: str, top_k: int = 10) -> List[Candidate]:
        return self._search_list(query, top_k)

    def add(self, candidates: Iterable[Candidate]) -> int:
        batch: List[Candidate] = []
        seen: set = set()
        for item in candidates:
            candidate = _as_candidate(item)
            if candidate.id in self._items or candidate.id in seen:
                raise DuplicateCandidateError(
                    f"candidate id {candidate.id!r} already exists; use upsert to replace it"
                )
            seen.add(candidate.id)
            batch.append(candidate)
        # Validated before applied: a batch that collides on its last id must
        # not leave its first ids behind.
        for candidate in batch:
            self._items[candidate.id] = candidate
        # The write counter follows the applied rows (ontological-perf T1b):
        # the opt-in validity key changes exactly when the pool does.
        self._mutation_count += len(batch)
        return len(batch)

    def upsert(self, candidates: Iterable[Candidate]) -> int:
        batch = [_as_candidate(item) for item in candidates]
        for candidate in batch:
            # A dict keeps the original position on re-assignment, so an
            # updated candidate keeps its place in the tie-break.
            self._items[candidate.id] = candidate
        # The write counter follows the written rows (ontological-perf T1b);
        # an in-place update changes the content, so it counts as a mutation.
        self._mutation_count += len(batch)
        return len(batch)

    def delete(self, ids: Iterable[CandidateId]) -> int:
        removed = 0
        for candidate_id in ids:
            if self._items.pop(candidate_id, None) is not None:
                removed += 1
        # The write counter follows the removed rows (ontological-perf T1b);
        # a no-op delete (nothing removed) leaves it untouched.
        self._mutation_count += removed
        return removed


class CallerCandidateStore(_ScoredMixin):
    """A caller's own pool, scored but never mutated.

    ``find_related`` already accepts a ``corpus``; this is the adapter that
    makes it a first-class source. The list is held by reference so a caller
    that appends between calls is seen, and it is only ever read -- no
    ``append``, no reorder, no in-place edit of a row.
    """

    name: str = "caller"

    def __init__(
        self,
        candidates: Iterable[Union[Candidate, Mapping[str, Any]]] = (),
        *,
        keyword_index: bool = False,
    ) -> None:
        self.last_error: Optional[str] = None
        self.keyword_index = bool(keyword_index)
        self._keyword_index_cache: Optional[Tuple[Any, Any]] = None
        self._candidates = (
            candidates
            if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes))
            else tuple(candidates)
        )

    def is_available(self) -> bool:
        return True

    def _scored_rows(self) -> Tuple[Any, ...]:
        # Read the caller's pool at search time, so a candidate the caller
        # appended between two searches is seen without a rebuild. The rows
        # stay raw: ``_search_list`` scores them and materialises a
        # ``Candidate`` only for the rows the top-k selection keeps, so a
        # large caller pool never pays a per-row conversion it discards
        # (memory-migration T4).
        return tuple(self._candidates)

    def _pool_size(self) -> int:
        # The caller pool's length: the O(1) validity signal. The pool is
        # read-only by contract, so an append between searches is the change
        # this detects (an in-place edit that keeps the size is out of contract).
        return len(self._candidates)

    def search(self, query: str, top_k: int = 10) -> List[Candidate]:
        return self._search_list(query, top_k)

    def _refuse(self, operation: str) -> None:
        self.last_error = f"read_only: {operation} refused on the caller store"
        raise ReadOnlyCandidateStoreError(
            f"caller candidate stores are read-only; {operation} was refused"
        )

    def add(self, candidates: Iterable[Candidate]) -> int:
        self._refuse("add")

    def upsert(self, candidates: Iterable[Candidate]) -> int:
        self._refuse("upsert")

    def delete(self, ids: Iterable[CandidateId]) -> int:
        self._refuse("delete")


# The registry. ``engram`` is the default and the only adapter that reads the
# system of record; ``memory`` and ``caller`` exist so a test, a benchmark or a
# caller-supplied pool needs no sqlite file. A vector-index adapter is not here
# on purpose: it would be a factory registered by the code that already depends
# on that client, keeping this module's import graph at the standard library.
CANDIDATE_SOURCES: Dict[str, Callable[..., CandidateStore]] = {
    "engram": EngramCandidateStore,
    "memory": InMemoryCandidateStore,
    "caller": CallerCandidateStore,
}


def register_candidate_source(
    name: str,
    factory: Callable[..., CandidateStore],
    *,
    replace: bool = False,
) -> None:
    """Add a source to the registry. Refuses to take over a shipped name.

    The seam for an optional adapter -- FAISS, HNSW, pgvector, Qdrant, a
    service the caller already runs. The factory owns that import, so the
    module load here stays free of it. ``replace=True`` is the explicit
    override, never the default: a plugin silently shadowing ``engram`` would
    be indistinguishable from a correct default.
    """
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("a candidate source needs a non-empty name")
    if not callable(factory):
        raise ValueError(f"the factory for {key!r} is not callable")
    if key in CANDIDATE_SOURCES and not replace:
        raise ValueError(
            f"candidate source {key!r} already exists; pass replace=True to override it"
        )
    CANDIDATE_SOURCES[key] = factory


def candidate_row(candidate: Candidate) -> Dict[str, Any]:
    """The row dict the ranking pipeline consumes, from one ``Candidate``.

    The transport reads candidates as objects and ranks rows, so this is the
    one conversion between the two, and its shape is ``EngramSource.candidates``
    own: ``id``, ``title``, ``content``, ``keyword_score``, then the store's
    metadata (the Engram adapter's ``_temporal`` view). Key order is part of the
    contract -- the pipeline copies a row's keys into the result dict, so the
    order here is the order a caller sees -- which is why a default-path run
    through the store is byte-identical to the same run without it. The one
    additive exception (perf-040 S3): a candidate carrying tags surfaces them
    as ``tags`` right after ``keyword_score``; a candidate without tags -- the
    Engram path and every default construction -- produces the exact
    historical row, key for key.
    """
    row: Dict[str, Any] = {
        "id": candidate.id,
        "title": candidate.title,
        "content": candidate.content,
        "keyword_score": float(candidate.score),
    }
    if candidate.tags:
        row["tags"] = list(candidate.tags)
    row.update(candidate.metadata)
    return row


def resolve_candidate_name(
    name: Optional[str] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    """The normalized registry name of the store to use, or a loud ``ValueError``.

    The explicit argument wins over the environment, an unset or blank value
    falls back to ``engram``, and an unknown value raises instead of quietly
    reading Engram -- a typo must not look like a working configuration. Split
    from ``resolve_candidate_source`` so a transport can ask *which* store it
    will use before it opens anything, and so a configuration error is reported
    as one rather than as a failed read.
    """
    environment = os.environ if environ is None else environ
    requested = name if name is not None else environment.get(CANDIDATE_SOURCE_ENV)
    key = str(requested or "").strip().lower() or DEFAULT_CANDIDATE_SOURCE
    if key not in CANDIDATE_SOURCES:
        known = ", ".join(sorted(CANDIDATE_SOURCES))
        raise ValueError(
            f"unknown candidate source {key!r} in {CANDIDATE_SOURCE_ENV}; expected one of {known}"
        )
    return key


def resolve_candidate_source(
    name: Optional[str] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    **kwargs: Any,
) -> CandidateStore:
    """Build the named store, or the one ``NAN_CANDIDATE_SOURCE`` names.

    Extra keyword arguments go to the factory (``db_path`` for ``engram``,
    ``candidates`` for the list-backed adapters); the default path is
    ``engram``, and an unknown name raises through ``resolve_candidate_name``.
    """
    return CANDIDATE_SOURCES[resolve_candidate_name(name, environ=environ)](**kwargs)


# --- source taxonomy and scope (audit S2) ---------------------------------

# The seven kinds the audit names for separating memory from knowledge: a
# source is one of these, and each needs its own retrieval rules, permissions
# and expiry. ``VISIBILITY_LEVELS`` is the permission axis a scope carries.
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

# The keys a normalized scope has, in contract order. Kept as one tuple so the
# extraction below and the result assembly below cannot drift apart.
_SCOPE_FIELDS: Tuple[str, ...] = (
    "kind",
    "project",
    "user",
    "agent",
    "visibility",
    "trust",
    "created_at",
    "expires_at",
)


def _normalize_identity(value: Any) -> Optional[str]:
    """A scope identity: stripped, empty or blank becomes ``None``."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_timestamp(value: Any) -> Optional[float]:
    """An epoch number or an ISO-8601 instant, as float epoch seconds.

    A naive ISO string is read as UTC -- the store's timestamps are UTC by
    contract -- and an unparseable value stays ``None`` rather than becoming a
    made-up instant: a scope must never invent a date the source did not give.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _extract_scope_mapping(value: Any) -> Mapping[str, Any]:
    """The scope mapping inside *value*: a scope itself, or an item's nested one.

    Accepts a ``Candidate`` (its ``metadata``), a scope mapping (recognized by
    its own keys), an item mapping carrying ``scope``, and an item mapping
    whose ``metadata`` carries ``scope`` or the scope keys themselves.
    """
    if isinstance(value, Candidate):
        value = value.metadata
    if not isinstance(value, Mapping):
        raise TypeError(
            f"expected a scope/item mapping, got {type(value).__name__}"
        )
    if any(key in value for key in _SCOPE_FIELDS):
        return value
    scope = value.get("scope")
    if isinstance(scope, Mapping):
        return scope
    meta = value.get("metadata")
    if isinstance(meta, Mapping):
        scope = meta.get("scope")
        if isinstance(scope, Mapping):
            return scope
        if any(key in meta for key in _SCOPE_FIELDS):
            return meta
    return {}


def normalize_scope(value: Any) -> Dict[str, Any]:
    """The normalized scope of *value*, with exactly the eight contract keys.

    *value* is a scope mapping, a ``Candidate``, or a candidate/item mapping
    carrying a nested ``scope`` and/or ``metadata`` (the scope may sit directly
    under ``metadata``). String identities are stripped and empty becomes
    ``None``; ``trust`` is a float clamped to ``[0.0, 1.0]``; ``created_at`` and
    ``expires_at`` accept epoch numbers or ISO-8601 strings (UTC) and normalize
    to float epoch seconds. An unknown ``kind`` or ``visibility`` raises
    ``ValueError`` naming the allowed values: a typo must not look like a
    working scope.
    """
    source = _extract_scope_mapping(value)
    kind = _normalize_identity(source.get("kind"))
    if kind is not None and kind not in SOURCE_KINDS:
        raise ValueError(
            f"unknown scope kind {kind!r}; expected one of "
            + ", ".join(repr(k) for k in SOURCE_KINDS)
        )
    visibility = _normalize_identity(source.get("visibility"))
    if visibility is not None and visibility not in VISIBILITY_LEVELS:
        raise ValueError(
            f"unknown scope visibility {visibility!r}; expected one of "
            + ", ".join(repr(v) for v in VISIBILITY_LEVELS)
        )
    raw_trust = source.get("trust")
    trust: Optional[float] = None
    if raw_trust is not None and not isinstance(raw_trust, bool):
        try:
            trust = float(raw_trust)
        except (TypeError, ValueError):
            trust = None
        if trust is not None:
            trust = min(1.0, max(0.0, trust))
    return {
        "kind": kind,
        "project": _normalize_identity(source.get("project")),
        "user": _normalize_identity(source.get("user")),
        "agent": _normalize_identity(source.get("agent")),
        "visibility": visibility,
        "trust": trust,
        "created_at": _normalize_timestamp(source.get("created_at")),
        "expires_at": _normalize_timestamp(source.get("expires_at")),
    }


def scope_matches(
    item: Any,
    scope_filter: Optional[Mapping[str, Any]] = None,
    *,
    now: Optional[float] = None,
) -> bool:
    """Whether *item* passes *scope_filter*, every provided field, wildcard else.

    *item* is a ``Candidate``, a row mapping or a scope mapping (the same shapes
    ``normalize_scope`` accepts). Filter fields: ``kind``, ``project``, ``user``,
    ``agent`` and ``visibility`` match exactly; ``min_trust`` requires the item's
    trust to be at least the value (an item without trust fails it); ``since``
    and ``until`` are inclusive on ``created_at`` and apply only when the item
    carries one; ``include_private`` and ``include_expired`` are booleans.
    ``None`` or an empty filter matches plain items.

    Expiry: an item whose ``expires_at`` is at or before *now* is excluded
    unless ``include_expired`` is true. ``now`` defaults to ``time.time()``.

    Permission: a ``private`` item matches only when the filter carries the same
    ``agent`` as the item's declared agent or the same ``user`` as the item's
    declared user; an item declaring neither identity matches only when
    ``include_private`` is true. ``shared``, ``public`` and no visibility are
    visible to any matching filter.
    """
    reference = time.time() if now is None else float(now)
    item_scope = normalize_scope(item)
    if scope_filter is None:
        scope_filter = {}
    if not isinstance(scope_filter, Mapping):
        raise TypeError(
            f"expected a scope filter mapping, got {type(scope_filter).__name__}"
        )

    # Exact fields: a provided value must equal the item's; absent is wildcard.
    for field in ("kind", "project", "user", "agent", "visibility"):
        wanted = scope_filter.get(field)
        if wanted is not None and item_scope[field] != wanted:
            return False

    min_trust = scope_filter.get("min_trust")
    if min_trust is not None:
        if item_scope["trust"] is None or item_scope["trust"] < float(min_trust):
            return False

    # Date window: inclusive, and only against an item that carries created_at.
    created = item_scope["created_at"]
    if created is not None:
        for bound, inclusive in (("since", "ge"), ("until", "le")):
            raw = scope_filter.get(bound)
            if raw is None:
                continue
            instant = _normalize_timestamp(raw)
            if instant is None:
                # A filter the code cannot read must not silently match all.
                return False
            if inclusive == "ge" and created < instant:
                return False
            if inclusive == "le" and created > instant:
                return False

    # Expiry: expires_at <= now is expired, unless the filter says otherwise.
    expires = item_scope["expires_at"]
    if expires is not None and expires <= reference:
        if not scope_filter.get("include_expired", False):
            return False

    # The private rule.
    if item_scope["visibility"] == "private":
        item_agent = item_scope["agent"]
        item_user = item_scope["user"]
        if item_agent is not None and scope_filter.get("agent") == item_agent:
            pass
        elif item_user is not None and scope_filter.get("user") == item_user:
            pass
        elif (
            item_agent is None
            and item_user is None
            and scope_filter.get("include_private", False)
        ):
            pass
        else:
            return False
    return True


class CompiledScopeFilter:
    """One scope filter compiled once per call, for hot loops over a pool.

    ``scope_matches`` re-reads and re-parses the filter on every row it is
    asked about: ``since``/``until`` go through ``_normalize_timestamp`` per
    call and the clock is read per call. A loop that filters a candidate pool
    row by row pays that per row. This class compiles the filter once --
    ``compile_scope_filter`` below -- and matches every row against the
    compiled structure: the per-row work is a constant number of lookups and
    comparisons, and the decisions are the same ones ``scope_matches`` makes,
    field for field (pinned by the equivalence test in
    ``tests/test_efficiency_invariants.py``).

    One instant per compile. ``scope_matches`` reads the clock per call, so a
    row-by-row loop could decide two rows of the same pool against two
    different instants; the compiled filter resolves one instant for the whole
    call -- the same reproducibility rule ``MemoryFactors`` states for its
    boost -- and an explicit *now* keeps the comparison against
    ``scope_matches(item, filter, now=X)`` exact.

    The scope-less fast path: a row that carries no scope shape at all (the
    common candidate row) normalizes to an all-``None`` scope, which an exact
    field or a stated ``min_trust`` always refuses and a date window, an
    expiry or the private rule never touches. The compile precomputes whether
    such a row can ever match, so a scope-less row's answer is the precomputed
    one after the shape check -- no scope dict built, no timestamp parsed for
    it.

    Deliberate boundaries:

    * Decisions, not a new rule: every branch mirrors ``scope_matches`` on the
      same fields, including its raise shapes. A junk ``min_trust`` raises on
      the first item that carries a trust (where ``scope_matches`` floats it),
      never at compile time -- a filter over a pool of trust-less rows must not
      raise where the public contract would not.
    * Unreadable ``since``/``until`` bounds are parsed once at compile and
      refused per dated row exactly where ``scope_matches`` refuses them; an
      undated row skips the window on both paths.
    * The compiled filter carries no lock and is stateless per call: reuse
      across calls is the caller's, and each compile resolves its own instant.
    """

    __slots__ = (
        "kind", "project", "user", "agent", "visibility",
        "min_trust_raw", "since", "until", "since_unreadable", "until_unreadable",
        "include_expired", "include_private", "now", "rejects_scopeless",
    )

    def __init__(self, scope_filter: Mapping[str, Any], *, now: Optional[float] = None):
        if not isinstance(scope_filter, Mapping):
            raise TypeError(
                f"expected a scope filter mapping, got {type(scope_filter).__name__}"
            )
        # Exact fields: the same values ``scope_matches`` compares against.
        self.kind = scope_filter.get("kind")
        self.project = scope_filter.get("project")
        self.user = scope_filter.get("user")
        self.agent = scope_filter.get("agent")
        self.visibility = scope_filter.get("visibility")
        # ``min_trust`` stays raw: ``scope_matches`` floats it per row and only
        # when an item carries a trust, so the float (and its raise) happens at
        # the same place here.
        self.min_trust_raw = scope_filter.get("min_trust")
        # Date bounds: parsed once; unreadable stays unreadable (refused per
        # dated row, exactly where ``scope_matches`` refuses it).
        raw_since = scope_filter.get("since")
        self.since = _normalize_timestamp(raw_since) if raw_since is not None else None
        self.since_unreadable = raw_since is not None and self.since is None
        raw_until = scope_filter.get("until")
        self.until = _normalize_timestamp(raw_until) if raw_until is not None else None
        self.until_unreadable = raw_until is not None and self.until is None
        self.include_expired = bool(scope_filter.get("include_expired", False))
        self.include_private = bool(scope_filter.get("include_private", False))
        self.now = time.time() if now is None else float(now)
        # A scope-less row normalizes to an all-``None`` scope: an exact field
        # with a stated value refuses it (``None != wanted``) and a stated
        # ``min_trust`` refuses it (an item without trust fails the cut). A
        # date window, an expiry and the private rule never touch it.
        self.rejects_scopeless = any(
            value is not None
            for value in (self.kind, self.project, self.user, self.agent, self.visibility)
        ) or self.min_trust_raw is not None

    def matches(self, item: Any) -> bool:
        """Whether *item* passes the compiled filter -- ``scope_matches``' answer.

        Same shapes as ``scope_matches`` (a ``Candidate``, a row mapping or a
        scope mapping), same raise shapes, same decisions; the difference is
        what the compile already paid: one instant, parsed bounds, and the
        scope-less answer precomputed.
        """
        # The scope-less fast path: no scope shape anywhere on the row (the
        # same negative condition ``_extract_scope_mapping`` ends on), so the
        # normalized scope is all ``None`` and the answer is precomputed.
        if isinstance(item, Mapping) and not isinstance(item, Candidate):
            if not any(key in item for key in _SCOPE_FIELDS) and not isinstance(
                item.get("scope"), Mapping
            ):
                meta = item.get("metadata")
                if not isinstance(meta, Mapping) or not (
                    isinstance(meta.get("scope"), Mapping)
                    or any(key in meta for key in _SCOPE_FIELDS)
                ):
                    return not self.rejects_scopeless

        item_scope = normalize_scope(item)
        if self.kind is not None and item_scope["kind"] != self.kind:
            return False
        if self.project is not None and item_scope["project"] != self.project:
            return False
        if self.user is not None and item_scope["user"] != self.user:
            return False
        if self.agent is not None and item_scope["agent"] != self.agent:
            return False
        if self.visibility is not None and item_scope["visibility"] != self.visibility:
            return False

        if self.min_trust_raw is not None:
            if item_scope["trust"] is None or item_scope["trust"] < float(
                self.min_trust_raw
            ):
                return False

        # Date window: inclusive, and only against an item that carries created_at.
        created = item_scope["created_at"]
        if created is not None:
            if self.since_unreadable or self.until_unreadable:
                return False
            if self.since is not None and created < self.since:
                return False
            if self.until is not None and created > self.until:
                return False

        # Expiry: expires_at <= now is expired, unless the filter says otherwise.
        expires = item_scope["expires_at"]
        if expires is not None and expires <= self.now:
            if not self.include_expired:
                return False

        # The private rule.
        if item_scope["visibility"] == "private":
            item_agent = item_scope["agent"]
            item_user = item_scope["user"]
            if item_agent is not None and self.agent == item_agent:
                pass
            elif item_user is not None and self.user == item_user:
                pass
            elif item_agent is None and item_user is None and self.include_private:
                pass
            else:
                return False
        return True


def compile_scope_filter(
    scope_filter: Optional[Mapping[str, Any]], *, now: Optional[float] = None
) -> Optional[CompiledScopeFilter]:
    """The compiled form of *scope_filter*, or ``None`` when there is no filter.

    ``None`` passes through: a search with no scope filter runs no per-row
    matching at all, and the caller keeps its previous behavior. A non-mapping
    raises ``TypeError`` here, once, where the per-row loop would have raised
    on the first row.
    """
    if scope_filter is None:
        return None
    return CompiledScopeFilter(scope_filter, now=now)


__all__ = [
    "SOURCE_KINDS",
    "VISIBILITY_LEVELS",
    "candidate_row",
    "resolve_candidate_name",
    "CANDIDATE_SOURCES",
    "CANDIDATE_SOURCE_ENV",
    "DEFAULT_CANDIDATE_SOURCE",
    "OPTIONAL_VECTOR_MODULES",
    "CallerCandidateStore",
    "Candidate",
    "CandidateId",
    "CandidateStore",
    "CandidateStoreError",
    "CompiledScopeFilter",
    "DuplicateCandidateError",
    "EngramCandidateStore",
    "InMemoryCandidateStore",
    "ReadOnlyCandidateStoreError",
    "compile_scope_filter",
    "keyword_score",
    "normalize_scope",
    "normalize_tag_slug",
    "query_terms",
    "register_candidate_source",
    "resolve_candidate_source",
    "scope_matches",
]
