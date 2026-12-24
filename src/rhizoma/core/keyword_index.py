"""Exact inverted index over the shipped keyword scoring path (P3b).

Why this exists: the shipped keyword fallback scores every query against the
whole corpus (``bench/run_benchmark.py::keyword_score`` over a full candidate
build), a linear scan measured by ``bench/scaling_bench.py`` crossing 200 ms p95
between 16k and 32k documents and 500 ms between 32k and 64k. This module is
the opt-in replacement for that scan: a token-to-posting inverted index whose
scores are **exactly** the shipped overlap coefficient, so an indexed corpus can
scale past 64k documents without moving a single number.

Exactness contract (the reason the differential tests exist)
    The score of any document in the index equals
    ``bench/run_benchmark.py::keyword_score(query, doc)`` bit for bit:

    * the tokenizer is the bench one -- ``[a-z0-9_]+`` regex tokens on the
      lowercased text, minus the bench STOPWORDS set (reproduced here verbatim
      and pinned equal by the tests);
    * the document text is ``f"{title} {content}"`` with missing fields defaulting
      to ``""``, exactly as ``keyword_score`` reads it;
    * the denominator is the number of *distinct* query tokens; duplicate query
      tokens and duplicate document tokens each count once;
    * a document with no tokens after stopword removal never enters the postings
      and therefore never scores -- consistent with ``keyword_score`` returning
      0.0 for an empty document set.

Ordering and tie-break (documented, and where the index differs from the
shipped keyword branch)
    Hits are ordered by ``(score desc, recency if provided, stringified id asc)``:

    * a document carrying a usable recency instant leads an undated one on a tie
      (the same dated-over-undated rule the keyword branch applies, which sorts
      undated rows as ``-inf``);
    * among dated ties the newer instant leads;
    * among undated ties the stringified id ascends. This is the one deliberate
      divergence from the keyword branch: there, undated ties keep the *arrival*
      order because the sort is stable; here the order must not depend on
      insertion order, so ids -- not arrival -- break the tie. Inserting the same
      documents in any order yields byte-identical search results.

Abstention
    A query whose tokens are all stopwords, an empty query, a punctuation-only
    query, and any query with zero overlap with the index all return ``[]`` --
    the same abstention the shipped keyword branch applies when the best raw
    keyword score is ``0.0``.

Recency values
    ``doc_instant`` reads, in order: a ``_temporal`` projected view (mapping or
    object with a callable ``effective()``; ``updated_at`` before ``created_at``),
    then the bare keys ``timestamp``, ``updated_at``, ``created_at``. A numeric
    value is an epoch; a string is ISO-8601 (``Z`` accepted) or a numeric string.
    Unparseable, non-positive, boolean and missing values are ``None``: absent,
    never an error -- the same posture as ``smart_retrieval._row_instant``.

What the index does NOT replicate
    * the keyword branch's post-score stages: invalidation multipliers, memory
      boosts, tiers, dedup, scope filters, explanation keys. It is the pure
      scoring path only; callers that need those keep using ``SmartRetrieval``.
    * arrival-order tie-breaks (see above).

Persistence
    Deliberately absent. The index is derived RNA: every posting is a
    tokenization of the caller's own documents, so a snapshot would duplicate the
    corpus with no new information, while the rebuild cost is one pass over the
    documents. Rebuild with ``KeywordIndex(documents)``; the module stays a pure
    in-memory structure with no file side effects.

Opt-in
    Nothing in the default retrieval path imports this module, and it is never
    imported by default: construct it explicitly. It ships in the wheel like
    every other ``src/`` module (``tests/test_packaging.py`` pins the
    registration) and depends on the stdlib only (``dependencies = []`` holds).
"""

from __future__ import annotations

import heapq
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Iterable, NamedTuple, Optional

__all__ = [
    "KeywordIndex",
    "SearchHit",
    "TOKEN_RE",
    "STOPWORDS",
    "tokenize",
    "doc_instant",
    "ranking_key",
]

# Reproduced verbatim from bench/run_benchmark.py -- the tokenizer the shipped
# keyword fallback scores with. The tests pin identity with the bench's own
# TOKEN_RE and STOPWORDS; changing one without the other breaks the exactness
# contract and the differential tests fail loudly.
TOKEN_RE = re.compile(r"[a-z0-9_]+")

STOPWORDS = frozenset(
    """the a an and or of to in on for with without how what why when
    is are was were be been it its this that these those from by as at
    de la el los las un una unos unas y o que como para con sin por
    en al del se su sus es son fue era""".split()
)


def tokenize(text: str) -> list[str]:
    """The bench tokenizer: lowercase ``[a-z0-9_]+`` tokens minus STOPWORDS."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class SearchHit(NamedTuple):
    """One indexed hit: the document id and its exact overlap-coefficient score."""

    id: Any
    score: float


def _parse_instant(value: Any) -> Optional[float]:
    """One recency value as a comparable epoch float, or ``None`` when absent.

    Numeric values are epochs; strings are ISO-8601 (``Z`` accepted, matching
    ``MemoryFactors._parse_timestamp``) or numeric strings. Booleans, unparseable
    text and non-positive instants are ``None``: absent recency, never an error.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
        return parsed if parsed > 0 else None
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except (ValueError, TypeError):
            try:
                parsed = float(value)
            except (ValueError, TypeError):
                return None
        return parsed if parsed > 0 else None
    return None


def doc_instant(doc: Mapping[str, Any]) -> Optional[float]:
    """The comparable recency instant of a document, or ``None``.

    Reads the projected ``_temporal`` view first (a mapping's ``updated_at``
    before ``created_at``, or an object with a callable ``effective()``), then
    falls back to the bare ``timestamp`` / ``updated_at`` / ``created_at`` keys,
    in that order -- the same precedence ``smart_retrieval._row_instant`` gives a
    plain mapping. An absent or unparseable value is ``None``, which the ordering
    treats as "no recency", never as a zero date.
    """
    value: Any = None
    temporal = doc.get("_temporal")
    if isinstance(temporal, Mapping):
        updated = temporal.get("updated_at")
        value = updated if updated is not None else temporal.get("created_at")
    elif temporal is not None:
        effective = getattr(temporal, "effective", None)
        if callable(effective):
            value = effective()
    if value is None:
        for key in ("timestamp", "updated_at", "created_at"):
            value = doc.get(key)
            if value is not None:
                break
    return _parse_instant(value)


def ranking_key(doc_id: Any, score: float, instant: Optional[float]) -> tuple:
    """The total ordering key: score desc, recency if provided, stringified id asc.

    Ascending order of this key is the hit order. ``str(doc_id)`` is unique per
    indexed id, so the key is a total order and the sort is deterministic no
    matter which order documents were inserted in -- the property the keyword
    branch's stable arrival-order tie-break does not offer. Exposed so an
    exhaustive reference (tests, bench) ranks with exactly the index's own
    tie-break instead of a reimplementation.
    """
    return (
        -score,
        0 if instant is not None else 1,
        -(instant if instant is not None else 0.0),
        str(doc_id),
    )


class KeywordIndex:
    """Exact inverted index for the keyword overlap-coefficient scoring path.

    Built from documents carrying at least ``{"id", "title", "content"}`` (plain
    mappings; ``title``/``content`` default to ``""`` exactly as ``keyword_score``
    reads them, and extra keys such as ``updated_at`` are read for recency only).

    ``add(documents)`` is idempotent per id: re-adding an id replaces its entry
    and removes its old postings before the new ones land, so a document edited
    in place never keeps stale postings. Within one ``add`` call a repeated id is
    processed in order, so the last occurrence wins.

    ``remove(doc_id)`` drops the id and every posting that named it; it returns
    whether the id was present. Unknown ids are ``False``, never an error.

    ``search(query, *, top_k=None)`` returns ``list[SearchHit]`` ordered by
    ``ranking_key`` -- score desc, recency if provided, stringified id asc --
    sliced to ``top_k`` when given (``None`` returns everything). Zero-overlap,
    empty and stopword-only queries return ``[]``, matching the shipped keyword
    branch's abstention. Input documents are never mutated.

    Malformed input fails loudly before any mutation: a batch that holds one bad
    document is validated in full first, so a rejected batch leaves the index
    exactly as it was.
    """

    __slots__ = ("_doc_tokens", "_instants", "_postings")

    def __init__(self, documents: Optional[Iterable[Mapping[str, Any]]] = None):
        # token -> set of ids holding it (the inverted index); id -> its token set
        # (so removal costs one pass over the document's own tokens); id -> recency.
        self._postings: dict[str, set] = {}
        self._doc_tokens: dict[Any, frozenset] = {}
        self._instants: dict[Any, float] = {}
        if documents is not None:
            self.add(documents)

    def __len__(self) -> int:
        return len(self._doc_tokens)

    def __contains__(self, doc_id: Any) -> bool:
        return doc_id in self._doc_tokens

    # --- construction ---------------------------------------------------------

    def add(self, documents: Iterable[Mapping[str, Any]]) -> None:
        """Index *documents*; re-adding an id replaces its entry and postings.

        Validation runs over the whole batch before any mutation, so a rejected
        batch leaves the index unchanged. A string is refused as a non-iterable
        of documents even though ``iter`` would accept it: characters are not
        mappings, and the caller meant one document, not a sequence of them.
        """
        if documents is None or isinstance(documents, (str, bytes)):
            raise TypeError(
                "keyword_index add() requires an iterable of documents, got "
                f"{type(documents).__name__}"
            )
        prepared = [self._prepare(doc) for doc in documents]
        for doc_id, tokens, instant in prepared:
            self._apply(doc_id, tokens, instant)

    @staticmethod
    def _prepare(doc: Any) -> tuple[Any, frozenset, Optional[float]]:
        """Validate one document and derive its postings and recency.

        Raises with the exact message the tests pin before anything is mutated;
        the document is only ever read, never stored or modified.
        """
        if not isinstance(doc, Mapping):
            raise TypeError(
                f"keyword_index document must be a mapping, got {type(doc).__name__}"
            )
        if "id" not in doc:
            raise ValueError("keyword_index document is missing required key 'id'")
        doc_id = doc["id"]
        try:
            hash(doc_id)
        except TypeError:
            raise TypeError(
                f"keyword_index document id must be hashable, got "
                f"{type(doc_id).__name__}"
            ) from None
        title = doc.get("title", "")
        if not isinstance(title, str):
            raise TypeError(
                f"keyword_index document {doc_id!r} field 'title' must be a "
                f"string, got {type(title).__name__}"
            )
        content = doc.get("content", "")
        if not isinstance(content, str):
            raise TypeError(
                f"keyword_index document {doc_id!r} field 'content' must be a "
                f"string, got {type(content).__name__}"
            )
        # The exact text keyword_score tokenizes: title, a space, content, with
        # missing fields defaulting to "".
        tokens = frozenset(tokenize(f"{title} {content}"))
        return doc_id, tokens, doc_instant(doc)

    def _apply(self, doc_id: Any, tokens: frozenset, instant: Optional[float]) -> None:
        """Replace one id's entry: old postings out, new postings in."""
        if doc_id in self._doc_tokens:
            self._drop_postings(doc_id)
        self._doc_tokens[doc_id] = tokens
        for token in tokens:
            self._postings.setdefault(token, set()).add(doc_id)
        if instant is not None:
            self._instants[doc_id] = instant
        else:
            self._instants.pop(doc_id, None)

    def _drop_postings(self, doc_id: Any) -> None:
        """Remove *doc_id* from every posting that names it."""
        tokens = self._doc_tokens.pop(doc_id, None)
        self._instants.pop(doc_id, None)
        if tokens is None:
            return
        for token in tokens:
            posting = self._postings.get(token)
            if posting is not None:
                posting.discard(doc_id)
                if not posting:
                    del self._postings[token]

    def remove(self, doc_id: Any) -> bool:
        """Drop *doc_id* and all its postings; ``False`` when it was not indexed."""
        if doc_id not in self._doc_tokens:
            return False
        self._drop_postings(doc_id)
        return True

    # --- querying --------------------------------------------------------------

    def postings(self, term: str) -> frozenset:
        """The ids holding *term*, as a fresh frozenset; empty when unknown.

        The raw postings accessor: a direct lookup of the index's own
        token-to-ids map, with no tokenization, no scoring and no ranking --
        the O(|postings|) walk a caller that only needs the candidate set
        (e.g. ``candidate_store._indexed_selection``) pays instead of a full
        ranked ``search`` per term. *term* must be the exact indexed token
        (what ``tokenize`` produces); a term the index does not hold simply
        names no postings. The internal posting set is never exposed: the
        returned frozenset is a copy, so a caller mutating it cannot corrupt
        the index.
        """
        if not isinstance(term, str):
            raise TypeError(
                f"keyword_index term must be a string, got {type(term).__name__}"
            )
        return frozenset(self._postings.get(term, ()))

    def search(self, query: str, *, top_k: Optional[int] = None) -> list[SearchHit]:
        """Exact overlap-coefficient hits for *query*, abstaining when there are none.

        The candidate set is the union of the query tokens' postings -- never the
        full corpus -- and each hit's score is ``hits / distinct_query_tokens``,
        the same rational number ``keyword_score`` divides, so the float is
        bit-identical. ``top_k`` must be ``None`` or a positive integer.

        Algorithm and complexity (measured on the dense synthetic corpus of
        ``bench/scaling_bench.py``, where one query token can name thousands of
        documents and the hit set dwarfs ``top_k``):

        1. Tokenize and de-duplicate the query -- O(|q|).
        2. Count the overlap per candidate: walk every query token's posting set
           once and increment that document's count -- O(sum of the query
           tokens' posting sizes). Documents with zero overlap never enter the
           count, so the work is proportional to the hit set, not the corpus.
        3. Rank, and only rank what can matter:

           * ``top_k`` is ``None`` or ``>= len(hits)``: sort the whole hit set by
             ``ranking_key`` -- O(h log h), the pre-optimization path, kept for
             the "return everything" case where a partial selection has nothing
             to save.
           * ``top_k`` is a positive integer smaller than the hit set: a
             size-``top_k`` min-heap over the overlap counts finds the
             ``top_k``-th largest count -- the score threshold a document must
             reach to hold a top slot (O(h log top_k), integer comparisons
             only, no ranking key built). Every document below the threshold is
             provably outside the result, so on a dense posting list the ranking
             keys are built only for the candidates that reach it. Then
             ``heapq.nsmallest`` picks the best ``top_k`` among those candidates
             by ``ranking_key`` -- O(c log top_k), c <= h.

        Exactness of the partial path (why the differential tests exist): the
        threshold filter removes only documents that cannot outrank the
        ``top_k``-th best -- at least ``top_k`` documents reach the threshold,
        and a lower count means a strictly lower score -- so the result is
        byte-identical to the full sort for every input: same ids, same scores,
        same order, every ``top_k`` value including ``None``. ``ranking_key`` is
        a total order whenever stringified ids are unique; when two distinct ids
        stringify equal (the one documented caveat), the heap key carries the
        candidate's position in the hit set, reproducing the stable sort's
        tie-break exactly.

        Complexity: counting O(sum |postings|); ranking O(h log h) on the full
        path, O(h log top_k + c log top_k) on the partial path with c <= h.
        """
        if not isinstance(query, str):
            raise TypeError(
                f"keyword_index query must be a string, got {type(query).__name__}"
            )
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0
        ):
            raise ValueError(
                f"keyword_index top_k must be a positive integer or None, got {top_k!r}"
            )
        query_tokens = list(dict.fromkeys(tokenize(query)))
        if not query_tokens:
            # Empty query, punctuation-only, stopwords-only: abstain, exactly as
            # the keyword branch abstains on a zero best score.
            return []
        hits: dict[Any, int] = {}
        for token in query_tokens:
            for doc_id in self._postings.get(token, ()):
                hits[doc_id] = hits.get(doc_id, 0) + 1
        if not hits:
            # Zero overlap with every indexed document: abstain.
            return []
        denominator = len(query_tokens)
        if top_k is not None and top_k < len(hits):
            # Partial selection: never sort the whole hit set when top_k is small.
            # 1) threshold = the top_k-th largest overlap count, via a min-heap
            #    of size top_k (integer comparisons only, no ranking key yet).
            count_heap: list[int] = []
            for count in hits.values():
                if len(count_heap) < top_k:
                    heapq.heappush(count_heap, count)
                elif count > count_heap[0]:
                    heapq.heapreplace(count_heap, count)
            threshold = count_heap[0]
            # 2) only candidates reaching the threshold can hold a top slot.
            candidates = [
                (doc_id, count)
                for doc_id, count in hits.items()
                if count >= threshold
            ]
            # 3) the best top_k among the candidates. The candidate's position
            #    rides along in the heap key so ranking_key ties (stringified-id
            #    collisions) keep the hit set's own order, exactly like the
            #    stable full sort below.
            selected = heapq.nsmallest(
                top_k,
                (
                    (
                        ranking_key(
                            doc_id, count / denominator, self._instants.get(doc_id)
                        ),
                        position,
                        doc_id,
                        count / denominator,
                    )
                    for position, (doc_id, count) in enumerate(candidates)
                ),
                key=lambda item: (item[0], item[1]),
            )
            return [SearchHit(doc_id, score) for _, _, doc_id, score in selected]
        ranked = sorted(
            (
                (ranking_key(doc_id, count / denominator, self._instants.get(doc_id)),
                 doc_id, count / denominator)
                for doc_id, count in hits.items()
            ),
            key=lambda item: item[0],
        )
        results = [SearchHit(doc_id, score) for _, doc_id, score in ranked]
        return results[:top_k] if top_k is not None else results
