"""Transactive memory: the who-knows-what index over the existing scopes (T38, S11).

Spec: ``odd/tasks/brain-memory.md`` T38 (S11 transactive memory --
who-knows-what index across the existing scopes, read-only queries; S2 zero
dependency, inert by default, registered in ``py-modules``).

What this is: the "social/transactive" surface -- a deterministic, read-only
index that answers "who knows about X" over memory records the caller already
curated, grouped by the scopes the repository already defines. It is a sibling
of the retention, activation, procedural and schema surfaces: one stdlib-only
module of frozen dataclasses and pure functions, ``dependencies`` stays ``[]``,
and nothing here is imported by any default retrieval path.

What it is not: it is not a permission engine. The index is read-only over the
existing scopes -- agent, project, user -- and it does not hide or expose
anything across scope boundaries by itself: authorisation stays the caller's
existing scope filter (``candidate_store.scope_matches`` and friends), and the
``scope_kind`` argument of ``who_knows`` only narrows a question, it never
grants access. It is never in a query path automatically: there is no
environment knob to flip, no result-contract key it writes, and no retrieval
stage imports this module. An unset environment changes nothing because this
module reads no environment at all. A caller opts in by building an index from
the records it wants indexed and calling the query functions.

The scope vocabulary. ``SCOPE_KINDS`` is the closed vocabulary
``("agent", "project", "user")`` -- the scope identity fields
``candidate_store.normalize_scope`` already carries on every normalized scope.
It is deliberately not ``candidate_store.SOURCE_KINDS``: that tuple is the
source taxonomy (``personal``, ``technical``, ...), a different axis, and its
``personal`` entry is a source kind, not a scope identity.
``candidate_store.VISIBILITY_LEVELS`` is the permission axis, which this index
never reads.

The record. A ``KnowsRecord`` is a frozen dataclass:

* ``id`` -- non-empty string, unique across the index;
* ``owner`` -- non-empty string: the scope name/agent/project/user id that
  knows the topics;
* ``scope_kind`` -- one of ``SCOPE_KINDS``;
* ``topics`` -- a tuple of non-empty strings (default ``()``);
* ``tags`` -- a tuple of non-empty strings (default ``()``);
* ``title``/``content`` -- optional strings (default ``""``) read for keyword
  overlap;
* ``salience`` -- optional finite number in ``[0.0, 1.0]`` (default ``None``),
  carried as data: the scoring below never reads it.

Every violation raises ``ValueError`` with the exact message pinned by
``tests/test_memory_transactive.py``; nothing is silently coerced.

The index. ``build_index(records)`` accepts only ``KnowsRecord`` values (a
mapping is refused loudly with its position -- there is no mapping input
form), refuses a duplicated record id, and never mutates its input. The
returned ``TransactiveIndex`` is frozen and read-only: its records are sorted
by ``(owner, id)`` and its topic/tag slug maps hold sorted owner tuples, so
the index is one documented total order -- two insertion orders cannot
disagree. Topic and tag normalization is the documented slug rule (lowercased,
every run of non-alphanumeric characters collapsed to ``-`` and trimmed -- the
same convention ``memory_schema`` documents, duplicated here deliberately so
the module shares nothing with the bench): ``"Deploy Ops"``, ``"deploy ops"``
and ``"deploy-ops"`` share one slug. The slug maps are real mappings that
refuse writes.

The scoring, pinned. ``who_knows(index, query, *, scope_kind=None, limit=None)``
ranks owners by the documented evidence of their records: one point for each
topic exact match (the query's slug equals a record topic's slug), one point
for each tag exact match, and one point per distinct overlapping keyword
token (the query's tokens intersecting the record's title+content tokens under
the documented tokenizer -- lowercase ``[a-z0-9_]+`` tokens minus a small
stopword list, the same convention the sibling surfaces use). A record's score
is its points over ``SCORE_CAP_POINTS`` (4) capped at ``1.0``; an owner's score
is the strongest single record's evidence (max aggregation, the same rule the
activation surface pins). Only owners with positive evidence are returned; the
order is score desc, then owner asc -- one documented total order. An empty or
whitespace-only query is the empty result; anything invalid raises loudly. The
``scope_kind`` filter narrows the records read and never leaks across kinds;
``limit`` cuts the ranked order.

The helpers. ``topic_holders(index, topic)`` gives the sorted owners of one
exact normalized topic (an unsluggable topic is no topic: the empty result).
``scope_summary(index)`` gives one deterministic row per scope kind -- the
sorted owners and the sorted topic slugs recorded under that kind, as data,
every kind present even when empty. ``owners_for_scope_kind(index, scope_kind)``
gives the sorted owners recorded under one kind.

The constants are stated priors, not fitted parameters: a topic exact match
worth two points, a tag exact match one, an overlapping keyword token one and
a cap of four points give the surface its shape and are documented as such.
"""

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, Mapping, Optional, Set, Tuple
from types import MappingProxyType

__all__ = [
    "OVERLAP_POINT_PER_TOKEN",
    "SCORE_CAP_POINTS",
    "SCOPE_KINDS",
    "TAG_EXACT_POINTS",
    "TOPIC_EXACT_POINTS",
    "KnowsRecord",
    "ScopeSummaryRow",
    "TransactiveIndex",
    "build_index",
    "owners_for_scope_kind",
    "scope_summary",
    "topic_holders",
    "who_knows",
]

# The closed scope vocabulary: the scope identity fields candidate_store's
# normalized scope already carries (agent/project/user). Deliberately not
# candidate_store.SOURCE_KINDS -- that tuple is the source taxonomy, a
# different axis -- and candidate_store.VISIBILITY_LEVELS is the permission
# axis this index never reads.
SCOPE_KINDS: Tuple[str, ...] = ("agent", "project", "user")

# The stated priors of the scoring: a topic exact match is worth two points, a
# tag exact match one, an overlapping keyword token one, and four points reach
# the 1.0 cap. Documented defaults that give the surface its shape, not
# parameters fitted to any dataset.
TOPIC_EXACT_POINTS: int = 2
TAG_EXACT_POINTS: int = 1
OVERLAP_POINT_PER_TOKEN: int = 1
SCORE_CAP_POINTS: int = 4

# The tokenisation convention, matching the sibling surfaces and the bench
# keyword baseline: lowercase alphanumeric tokens minus a small stopword list.
# Deliberately ordinary -- the same class of scorer the KeywordProvider
# fallback uses -- and stdlib-only. Duplicated on purpose: this module shares
# nothing with the bench.
_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_STOPWORDS = frozenset(
    """the a an and or of to in on for with without how what why when
    is are was were be been it its this that these those from by as at
    de la el los las un una unos unas y o que como para con sin por
    en al del se su sus es son fue era""".split()
)

# The normalization shared by topics, tags and queries: a slug is lowercased
# with every run of non-alphanumeric characters collapsed to a single dash and
# trimmed, so "Deploy Ops", "deploy ops" and "deploy-ops" share one slug.
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _tokens(text: str) -> Set[str]:
    """The documented tokenizer: lowercase alphanumeric tokens minus stopwords."""
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def _slug(value: str) -> str:
    """The normalized slug of one already-stripped topic, tag or query."""
    return _SLUG_RE.sub("-", value.lower()).strip("-")


def _require_scope_kind(value: object, *, context: str) -> None:
    """One validation for a scope kind: ``SCOPE_KINDS`` or the loud refusal."""
    if value not in SCOPE_KINDS:
        raise ValueError(
            f"{context} scope_kind must be one of "
            + ", ".join(repr(k) for k in SCOPE_KINDS)
            + f", got {value!r}"
        )


@dataclass(frozen=True)
class KnowsRecord:
    """One "who knows" fact: an owner, a scope kind, topics, tags and text.

    Frozen so an index build hands the same value between callers without one
    rewriting it behind another's back. Every field is validated in
    ``__post_init__`` with the exact messages pinned by the contract tests:
    non-empty ``id``/``owner``; ``scope_kind`` from ``SCOPE_KINDS``; tuples of
    non-empty ``topics``/``tags``; optional string ``title``/``content``; an
    optional ``salience`` (a finite number in ``[0.0, 1.0]`` or ``None``).
    ``salience`` is carried as data -- the scoring never reads it.
    """

    id: str
    owner: str
    scope_kind: str
    topics: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()
    title: str = ""
    content: str = ""
    salience: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(
                f"KnowsRecord id must be a non-empty string, got {self.id!r}"
            )
        if not isinstance(self.owner, str) or not self.owner.strip():
            raise ValueError(
                f"KnowsRecord owner must be a non-empty string, got {self.owner!r}"
            )
        if self.scope_kind not in SCOPE_KINDS:
            raise ValueError(
                "KnowsRecord scope_kind must be one of "
                + ", ".join(repr(k) for k in SCOPE_KINDS)
                + f", got {self.scope_kind!r}"
            )
        if not isinstance(self.topics, tuple) or any(
            not isinstance(topic, str) or not topic.strip() for topic in self.topics
        ):
            raise ValueError(
                f"KnowsRecord topics must be a tuple of non-empty strings, "
                f"got {self.topics!r}"
            )
        if not isinstance(self.tags, tuple) or any(
            not isinstance(tag, str) or not tag.strip() for tag in self.tags
        ):
            raise ValueError(
                f"KnowsRecord tags must be a tuple of non-empty strings, "
                f"got {self.tags!r}"
            )
        if not isinstance(self.title, str):
            raise ValueError(
                f"KnowsRecord title must be a string, got {self.title!r}"
            )
        if not isinstance(self.content, str):
            raise ValueError(
                f"KnowsRecord content must be a string, got {self.content!r}"
            )
        if self.salience is not None:
            if (
                isinstance(self.salience, bool)
                or not isinstance(self.salience, (int, float))
            ):
                raise ValueError(
                    "KnowsRecord salience must be a finite number or None, "
                    f"got {self.salience!r}"
                )
            if self.salience < 0.0 or self.salience > 1.0:
                raise ValueError(
                    "KnowsRecord salience must be within [0.0, 1.0], "
                    f"got {self.salience!r}"
                )


@dataclass(frozen=True)
class TransactiveIndex:
    """The read-only who-knows-what index: records plus the two slug maps.

    Built only through ``build_index`` in normal use; the fields are validated
    here too so a hand-built index cannot drift from the documented shape.
    ``records`` is a tuple of ``KnowsRecord`` sorted by ``(owner, id)``;
    ``topic_owners`` and ``tag_owners`` map each normalized slug to the sorted
    tuple of owners whose records carry it. ``build_index`` wraps the maps in
    real read-only mappings, so an index cannot be edited behind a caller's
    back.
    """

    records: Tuple[KnowsRecord, ...]
    topic_owners: Mapping[str, Tuple[str, ...]]
    tag_owners: Mapping[str, Tuple[str, ...]]

    def __post_init__(self) -> None:
        if not isinstance(self.records, tuple) or any(
            not isinstance(record, KnowsRecord) for record in self.records
        ):
            raise ValueError(
                "TransactiveIndex records must be a tuple of KnowsRecord, "
                f"got {self.records!r}"
            )
        if not isinstance(self.topic_owners, Mapping):
            raise ValueError(
                "TransactiveIndex topic_owners must be a mapping of slug to "
                f"owners, got {self.topic_owners!r}"
            )
        if not isinstance(self.tag_owners, Mapping):
            raise ValueError(
                "TransactiveIndex tag_owners must be a mapping of slug to "
                f"owners, got {self.tag_owners!r}"
            )


@dataclass(frozen=True)
class ScopeSummaryRow:
    """One scope kind's data: the sorted owners and topic slugs under it."""

    scope_kind: str
    owners: Tuple[str, ...]
    topics: Tuple[str, ...]


def build_index(records: Iterable[KnowsRecord]) -> TransactiveIndex:
    """The deterministic build of the who-knows-what index.

    Only ``KnowsRecord`` values are accepted -- a foreign element is refused
    loudly with its position, a mapping included (there is no mapping input
    form): an index must be built from the validated record shape, not from a
    coercion. A duplicated record id raises loudly: the ids must identify
    distinct facts. The input is never mutated; the records are ordered by
    ``(owner, id)`` and the slug maps hold sorted owner tuples under sorted
    keys, so the index is a function of the data, never of the insertion
    order. Empty input is the empty index.
    """
    if isinstance(records, (str, bytes)) or not hasattr(records, "__iter__"):
        raise ValueError(
            f"build_index needs an iterable of KnowsRecord, got {records!r}"
        )
    try:
        values = tuple(records)
    except TypeError as exc:
        raise ValueError(
            f"build_index needs an iterable of KnowsRecord, got {records!r}"
        ) from exc
    for position, record in enumerate(values):
        if not isinstance(record, KnowsRecord):
            raise ValueError(
                f"build_index needs KnowsRecord values, "
                f"got {type(record).__name__} at position {position}"
            )
    seen_ids: Set[str] = set()
    for record in values:
        if record.id in seen_ids:
            raise ValueError(
                f"build_index: duplicate record id {record.id!r}; "
                "record ids must be unique"
            )
        seen_ids.add(record.id)
    ordered = tuple(sorted(values, key=lambda record: (record.owner, record.id)))

    topic_owners: Dict[str, Set[str]] = {}
    tag_owners: Dict[str, Set[str]] = {}
    for record in ordered:
        for topic in record.topics:
            slug = _slug(topic.strip())
            if not slug:
                continue
            topic_owners.setdefault(slug, set()).add(record.owner)
        for tag in record.tags:
            slug = _slug(tag.strip())
            if not slug:
                continue
            tag_owners.setdefault(slug, set()).add(record.owner)
    return TransactiveIndex(
        records=ordered,
        topic_owners=MappingProxyType(
            {
                slug: tuple(sorted(owners))
                for slug, owners in sorted(topic_owners.items())
            }
        ),
        tag_owners=MappingProxyType(
            {
                slug: tuple(sorted(owners))
                for slug, owners in sorted(tag_owners.items())
            }
        ),
    )


def who_knows(
    index: TransactiveIndex,
    query: str,
    *,
    scope_kind: Optional[str] = None,
    limit: Optional[int] = None,
) -> Tuple[Tuple[str, float], ...]:
    """The ranked owners that know about *query*, best evidence first.

    The documented evidence per record: one point for each topic exact match
    (the query's slug equals the record topic's slug), one for each tag exact
    match, one per distinct overlapping keyword token (the query's tokenizer
    output intersecting the record's title+content tokens). A record scores its
    points over ``SCORE_CAP_POINTS`` capped at ``1.0``; an owner scores the
    strongest single record (max aggregation). Only owners with positive
    evidence are returned, ordered by score desc then owner asc. An empty or
    whitespace-only query is the empty result. ``scope_kind`` narrows the
    records read (``None`` reads every kind) and never leaks across kinds;
    ``limit`` cuts the ranked order. This is a read-only question over an
    existing index: authorisation stays the caller's scope filter, and nothing
    here ever runs on a default retrieval path.
    """
    if not isinstance(index, TransactiveIndex):
        raise ValueError(
            f"who_knows needs a TransactiveIndex, got {type(index).__name__}"
        )
    if not isinstance(query, str):
        raise ValueError(f"who_knows query must be a string, got {query!r}")
    if scope_kind is not None and scope_kind not in SCOPE_KINDS:
        raise ValueError(
            "who_knows scope_kind must be one of "
            + ", ".join(repr(k) for k in SCOPE_KINDS)
            + f" or None, got {scope_kind!r}"
        )
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
    ):
        raise ValueError(
            f"who_knows limit must be a positive integer or None, got {limit!r}"
        )
    if not query.strip():
        return ()

    query_slug = _slug(query)
    query_tokens = _tokens(query)
    scores: Dict[str, float] = {}
    for record in index.records:
        if scope_kind is not None and record.scope_kind != scope_kind:
            continue
        points = 0
        if query_slug:
            if any(query_slug == _slug(topic.strip()) for topic in record.topics):
                points += TOPIC_EXACT_POINTS
            if any(query_slug == _slug(tag.strip()) for tag in record.tags):
                points += TAG_EXACT_POINTS
        record_tokens = _tokens(record.title) | _tokens(record.content)
        points += OVERLAP_POINT_PER_TOKEN * len(query_tokens & record_tokens)
        if points <= 0:
            continue
        score = min(1.0, points / SCORE_CAP_POINTS)
        # Max aggregation: the strongest single record wins for the owner.
        scores[record.owner] = max(scores.get(record.owner, 0.0), score)
    ordered = sorted(scores.items(), key=lambda row: (-row[1], row[0]))
    if limit is not None:
        ordered = ordered[:limit]
    return tuple(ordered)


def topic_holders(index: TransactiveIndex, topic: str) -> Tuple[str, ...]:
    """The sorted owners of one exact normalized topic; ``()`` when none.

    The topic is normalized by the documented slug rule before the match, so
    ``"DEPLOY-OPS"``, ``"deploy ops"`` and ``"Deploy Ops"`` read the same
    holders. A topic whose slug is empty is no topic: the empty result. The
    holders cover every scope kind -- this index does not hide or expose
    across scope boundaries by itself; authorisation stays the caller's scope
    filter.
    """
    if not isinstance(index, TransactiveIndex):
        raise ValueError(
            f"topic_holders needs a TransactiveIndex, got {type(index).__name__}"
        )
    if not isinstance(topic, str):
        raise ValueError(f"topic_holders topic must be a string, got {topic!r}")
    slug = _slug(topic.strip())
    if not slug:
        return ()
    return tuple(index.topic_owners.get(slug, ()))


def scope_summary(index: TransactiveIndex) -> Tuple[ScopeSummaryRow, ...]:
    """One deterministic row per scope kind: the owners and topics under it.

    Every kind of ``SCOPE_KINDS`` is present, in vocabulary order, even when
    empty: ``owners`` the sorted owner ids with at least one record of that
    kind, ``topics`` the sorted topic slugs recorded under that kind. The rows
    are data about the index -- nothing here authorises or hides anything; the
    caller's own scope filter decides who may read what.
    """
    if not isinstance(index, TransactiveIndex):
        raise ValueError(
            f"scope_summary needs a TransactiveIndex, got {type(index).__name__}"
        )
    rows = []
    for kind in SCOPE_KINDS:
        owners: Set[str] = set()
        topics: Set[str] = set()
        for record in index.records:
            if record.scope_kind != kind:
                continue
            owners.add(record.owner)
            for topic in record.topics:
                slug = _slug(topic.strip())
                if slug:
                    topics.add(slug)
        rows.append(
            ScopeSummaryRow(
                scope_kind=kind,
                owners=tuple(sorted(owners)),
                topics=tuple(sorted(topics)),
            )
        )
    return tuple(rows)


def owners_for_scope_kind(index: TransactiveIndex, scope_kind: str) -> Tuple[str, ...]:
    """The sorted owner ids recorded under one scope kind; ``()`` when none."""
    if not isinstance(index, TransactiveIndex):
        raise ValueError(
            f"owners_for_scope_kind needs a TransactiveIndex, "
            f"got {type(index).__name__}"
        )
    _require_scope_kind(scope_kind, context="owners_for_scope_kind")
    owners = {
        record.owner for record in index.records if record.scope_kind == scope_kind
    }
    return tuple(sorted(owners))