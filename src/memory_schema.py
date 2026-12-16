"""Schema/generalization: deterministic episode->schema gist extraction (T37, S10).

Spec: ``odd/tasks/brain-memory.md`` T37 (S10 schema/generalization --
deterministic episode->schema gist extraction measured for compression vs
coverage; S2 zero dependency, inert by default, registered in ``py-modules``).

What this is: the "schema" surface -- a deterministic, pure function that
extracts gist-level schema records from explicit structured episode fields, so
a group of episodes about one topic collapses into one citable gist whose
compression and coverage can be measured. It is a sibling of the retention,
activation and procedural surfaces: one stdlib-only module of frozen
dataclasses and pure functions, ``dependencies`` stays ``[]``, and nothing
here is imported by any default retrieval path.

It is explicitly a curation surface -- explicit curation only, never an
inference engine: the extraction runs over the explicit structured fields a
caller already curated (id, title, content, tags) -- there is no LLM, no
model, no network, no learning step and no environment knob. An unset
environment changes nothing because this module reads no environment at all.
Nothing here sits on the default retrieval path; a caller opts in by calling
``derive_schemas`` with the episodes it wants generalized.

The record. A ``SchemaRecord`` is a frozen dataclass:

* ``id``, ``topic``, ``gist`` -- non-empty strings;
* ``source_ids`` -- a non-empty tuple of non-empty strings, the episode ids
  the gist was derived from;
* ``tags`` -- a tuple of non-empty strings (default ``()``);
* ``token_count`` -- an optional derived non-negative integer (default
  ``None``): the gist's token count, set by ``derive_schemas``.

Every violation raises ``ValueError`` with the exact message pinned by
``tests/test_memory_schema.py``; nothing is silently coerced.

The episodes. ``derive_schemas`` accepts either form: a ``Mapping`` with the
keys ``id``, ``title`` and ``content`` (plus an optional ``tags``), or an
object exposing those attributes -- ``memory_stack.Observation`` is the
shipped episode shape and qualifies, as does any other attribute-form object
with ``id``/``title``/``content``. ``title`` is required provenance and is not
read for the gist or the coverage; ``source`` is never read. Episodes whose
``content`` is empty or whitespace-only are filtered out; anything else malformed
(a non-string ``id``/``title``/``content``, a non-string tag, a duplicated
episode id) raises loudly with its position.

The grouping rule, pinned. Every episode joins one group per tag it carries.
A tag is grouped by its slug -- lowercased, every run of non-alphanumeric
characters collapsed to ``-`` and trimmed -- so ``"Deploy Ops"``,
``"deploy ops"`` and ``"deploy-ops"`` share one group; the group's ``topic``
is the lexicographically smallest raw tag in it and its ``tags`` field the
sorted unique raw tags. Whitespace-only tags and tags whose slug is empty are
no tags. An episode without any usable tag is skipped -- there is no default
bucket: a schema must earn its topic.

The gist rule, pinned. Within a group the members are read in ``id`` asc
order, so the gist never depends on the insertion order. Every member's
content is tokenized with the small lowercase tokenizer documented below
(lowercase alphanumeric tokens minus a small stopword list -- the same
convention ``memory_procedural`` uses, duplicated here deliberately so the
module shares nothing with the bench). Tokens are ordered by frequency desc,
ties by first-seen position over the id-ordered members, cut at
``max_gist_tokens`` and joined with single spaces. A group below
``min_support`` episodes is skipped, and a group whose members carry no
tokenizable content at all derives no gist (there is nothing to collapse).

The schema id is ``schema:<topic-slug>``; ``source_ids`` are the sorted member
ids; the returned schemas are ordered by ``(topic, id)`` -- one documented
total order, so two runs or two insertion orders cannot disagree. The input is
never mutated and empty input is the empty tuple.

The measurements. ``gist_coverage(episodes, schema)`` is the deterministic
fraction in ``[0.0, 1.0]`` of the source episodes' content token occurrences
that the gist's token set covers -- occurrence-weighted, so a token repeated
five times counts five times; ``gist_coverage_all`` maps the same measure over
a tuple of schemas in order. ``compression_ratio(episodes, schema)`` is the
schema's gist token count over the sources' total content token count. Both
helpers are bounded at ``0.0`` when the sources carry no tokens at all (no
evidence to cover, no division by zero) and never raise on such a boundary;
for derived schemas the ratio is bounded by ``1.0`` because a gist is a subset
of its sources' tokens -- the helpers do not clamp above ``1.0`` for a
hand-built record, they report what the data says.

The tokenization convention: ``[a-z0-9_]+`` tokens of the lowercased text minus
the same small English/Spanish stopword list ``memory_procedural`` documents
(the, a, an, ... era, son, fue). Deliberately ordinary -- the same class of
scorer the KeywordProvider fallback uses -- and stdlib-only.

The constants are stated priors, not fitted parameters: ``min_support=2`` (a
schema needs at least two episodes to be a pattern) and ``max_gist_tokens=6``
(a gist is short by construction) give the surface its shape and are documented
as such.
"""

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

__all__ = [
    "DEFAULT_MAX_GIST_TOKENS",
    "DEFAULT_MIN_SUPPORT",
    "SchemaRecord",
    "compression_ratio",
    "derive_schemas",
    "gist_coverage",
    "gist_coverage_all",
]

# The stated priors of the extraction: a schema needs at least two episodes to
# be a pattern, and a gist is short by construction. Documented defaults that
# give the surface its shape, not parameters fitted to any dataset.
DEFAULT_MIN_SUPPORT: int = 2
DEFAULT_MAX_GIST_TOKENS: int = 6

# The tokenisation convention, matching the bench keyword baseline
# (bench/run_benchmark.py): lowercase alphanumeric tokens minus a small
# stopword list. Deliberately ordinary -- the same class of scorer the
# KeywordProvider fallback uses -- and stdlib-only. Duplicated from
# memory_procedural on purpose: this module shares nothing with the bench.
_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_STOPWORDS = frozenset(
    """the a an and or of to in on for with without how what why when
    is are was were be been it its this that these those from by as at
    de la el los las un una unos unas y o que como para con sin por
    en al del se su sus es son fue era""".split()
)

# The grouping normalization: a tag's slug is lowercased with every run of
# non-alphanumeric characters collapsed to a single dash and trimmed, so
# "Deploy Ops", "deploy ops" and "deploy-ops" share one group.
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _tokens(text: str) -> List[str]:
    """The documented tokenizer: lowercase alphanumeric tokens minus stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def _slug(tag: str) -> str:
    """The grouping slug of one already-stripped tag."""
    return _SLUG_RE.sub("-", tag.lower()).strip("-")


def _episode_rows(episodes: object, *, context: str) -> List[Dict[str, Any]]:
    """The input as validated episode rows; empty content filtered, input untouched.

    Every element must be a ``Mapping`` or an object exposing ``id``, ``title``
    and ``content`` attributes (``memory_stack.Observation`` and any
    attribute-form episode qualify); a foreign element is refused loudly with
    its position instead of being coerced or skipped. A non-iterable input (a
    string included) is refused with its own message. Episodes whose content is
    empty or whitespace-only are filtered out -- empty content is not an error,
    it is no evidence. A duplicated episode id raises loudly: the source ids of
    a schema must identify distinct episodes.
    """
    if isinstance(episodes, (str, bytes)) or not hasattr(episodes, "__iter__"):
        raise ValueError(
            f"{context} needs an iterable of Observation or mapping episodes, "
            f"got {episodes!r}"
        )
    try:
        values = tuple(episodes)
    except TypeError as exc:
        raise ValueError(
            f"{context} needs an iterable of Observation or mapping episodes, "
            f"got {episodes!r}"
        ) from exc
    rows: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for position, episode in enumerate(values):
        if isinstance(episode, Mapping):
            data: Mapping[str, Any] = episode
        elif (
            hasattr(episode, "id")
            and hasattr(episode, "title")
            and hasattr(episode, "content")
        ):
            data = {
                "id": episode.id,
                "title": episode.title,
                "content": episode.content,
                "tags": getattr(episode, "tags", ()),
            }
        else:
            raise ValueError(
                f"{context} needs Observation or mapping episodes, "
                f"got {type(episode).__name__} at position {position}"
            )
        episode_id = data.get("id")
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError(
                f"{context} episode at position {position} needs a non-empty "
                f"string id, got {episode_id!r}"
            )
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(
                f"{context} episode at position {position} needs a non-empty "
                f"string title, got {title!r}"
            )
        content = data.get("content")
        if not isinstance(content, str):
            raise ValueError(
                f"{context} episode at position {position} needs a string "
                f"content, got {content!r}"
            )
        if not content.strip():
            # Empty content is filtered, never an error: no evidence to read.
            continue
        tags = data.get("tags")
        if tags is None:
            tags = ()
        elif isinstance(tags, (str, bytes)) or not hasattr(tags, "__iter__"):
            raise ValueError(
                f"{context} episode at position {position} tags must be a "
                f"sequence of strings, got {tags!r}"
            )
        else:
            tags = tuple(tags)
            if any(not isinstance(tag, str) for tag in tags):
                raise ValueError(
                    f"{context} episode at position {position} tags must be a "
                    f"sequence of strings, got {tags!r}"
                )
        if episode_id in seen_ids:
            raise ValueError(
                f"{context}: duplicate episode id {episode_id!r}; "
                "episode ids must be unique"
            )
        seen_ids.add(episode_id)
        rows.append(
            {"id": episode_id, "title": title, "content": content, "tags": tags}
        )
    return rows


@dataclass(frozen=True)
class SchemaRecord:
    """One derived schema: the gist of a tag group and the episodes behind it.

    Frozen so a curation pass hands the same value between callers without one
    rewriting it behind another's back. Every field is validated in
    ``__post_init__`` with the exact messages pinned by the contract tests:
    non-empty ``id``/``topic``/``gist``; a non-empty tuple of non-empty
    ``source_ids``; a tuple of non-empty ``tags``; an optional derived
    ``token_count`` (a non-negative integer or ``None``).
    """

    id: str
    topic: str
    gist: str
    source_ids: Tuple[str, ...]
    tags: Tuple[str, ...] = ()
    token_count: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(
                f"SchemaRecord id must be a non-empty string, got {self.id!r}"
            )
        if not isinstance(self.topic, str) or not self.topic.strip():
            raise ValueError(
                f"SchemaRecord topic must be a non-empty string, "
                f"got {self.topic!r}"
            )
        if not isinstance(self.gist, str) or not self.gist.strip():
            raise ValueError(
                f"SchemaRecord gist must be a non-empty string, got {self.gist!r}"
            )
        if (
            not isinstance(self.source_ids, tuple)
            or not self.source_ids
            or any(
                not isinstance(source_id, str) or not source_id.strip()
                for source_id in self.source_ids
            )
        ):
            raise ValueError(
                "SchemaRecord source_ids must be a non-empty tuple of "
                f"non-empty strings, got {self.source_ids!r}"
            )
        if not isinstance(self.tags, tuple) or any(
            not isinstance(tag, str) or not tag.strip() for tag in self.tags
        ):
            raise ValueError(
                f"SchemaRecord tags must be a tuple of non-empty strings, "
                f"got {self.tags!r}"
            )
        if self.token_count is not None and (
            isinstance(self.token_count, bool)
            or not isinstance(self.token_count, int)
            or self.token_count < 0
        ):
            raise ValueError(
                "SchemaRecord token_count must be a non-negative integer or "
                f"None, got {self.token_count!r}"
            )


def derive_schemas(
    episodes: object,
    *,
    min_support: int = DEFAULT_MIN_SUPPORT,
    max_gist_tokens: int = DEFAULT_MAX_GIST_TOKENS,
) -> Tuple[SchemaRecord, ...]:
    """The deterministic episode->schema gist extraction, S10's mechanism.

    Episodes (mapping or attribute form, see the module docstring) are grouped
    by tag slug; groups below ``min_support`` episodes are skipped, as are
    untagged episodes and groups whose content carries no tokenizable content.
    Each surviving group yields one ``SchemaRecord``: ``id`` ``schema:<slug>``,
    ``topic`` the group's smallest raw tag, ``source_ids`` the sorted member
    ids and a gist built by frequency desc then first-seen position over the
    members in ``id`` asc order, cut at ``max_gist_tokens``. The result is
    ordered by ``(topic, id)`` -- one documented total order -- the input is
    never mutated, and empty input is the empty tuple. ``min_support`` must be
    a non-negative integer and ``max_gist_tokens`` a positive integer; both are
    validated loudly.
    """
    if (
        isinstance(min_support, bool)
        or not isinstance(min_support, int)
        or min_support < 0
    ):
        raise ValueError(
            "derive_schemas min_support must be a non-negative integer, "
            f"got {min_support!r}"
        )
    if (
        isinstance(max_gist_tokens, bool)
        or not isinstance(max_gist_tokens, int)
        or max_gist_tokens < 1
    ):
        raise ValueError(
            "derive_schemas max_gist_tokens must be a positive integer, "
            f"got {max_gist_tokens!r}"
        )
    rows = _episode_rows(episodes, context="derive_schemas")

    # Grouping: one group per tag slug; every episode joins each group its tags
    # reach. Whitespace-only tags and empty slugs are no tags.
    groups: Dict[str, List[Dict[str, Any]]] = {}
    group_tags: Dict[str, Set[str]] = {}
    for row in rows:
        for tag in row["tags"]:
            stripped = tag.strip()
            if not stripped:
                continue
            slug = _slug(stripped)
            if not slug:
                continue
            groups.setdefault(slug, []).append(row)
            group_tags.setdefault(slug, set()).add(stripped)

    schemas: List[SchemaRecord] = []
    for slug in sorted(groups):
        members = sorted(groups[slug], key=lambda row: row["id"])
        if len(members) < min_support:
            continue
        # The gist order is pinned over the id-ordered members, so the
        # insertion order of the episodes can never move a token.
        frequencies: Dict[str, int] = {}
        first_seen: Dict[str, Tuple[int, int]] = {}
        for member_position, row in enumerate(members):
            for token_position, token in enumerate(_tokens(row["content"])):
                frequencies[token] = frequencies.get(token, 0) + 1
                if token not in first_seen:
                    first_seen[token] = (member_position, token_position)
        if not frequencies:
            # No tokenizable content in the whole group: no gist to derive.
            continue
        ordered = sorted(
            frequencies,
            key=lambda token: (-frequencies[token], first_seen[token]),
        )
        gist_tokens = ordered[:max_gist_tokens]
        schemas.append(
            SchemaRecord(
                id=f"schema:{slug}",
                topic=min(group_tags[slug]),
                gist=" ".join(gist_tokens),
                source_ids=tuple(sorted(row["id"] for row in members)),
                tags=tuple(sorted(group_tags[slug])),
                token_count=len(gist_tokens),
            )
        )
    schemas.sort(key=lambda record: (record.topic, record.id))
    return tuple(schemas)


def gist_coverage(episodes: object, schema: object) -> float:
    """The fraction in ``[0.0, 1.0]`` of source content tokens the gist covers.

    The sources are the episodes whose id is in ``schema.source_ids`` (with
    non-empty content -- empty content was filtered at derivation). Every
    source content token occurrence counts once, and one is covered when its
    token is in the gist's token set; the answer is the covered fraction. The
    documented boundary: sources that carry no tokens at all (stopword-only
    content, or an unknown source id) give exactly ``0.0`` -- no evidence to
    cover, never a division by zero. The episodes input is validated like
    ``derive_schemas``'; a non-``SchemaRecord`` schema is refused loudly.
    """
    if not isinstance(schema, SchemaRecord):
        raise ValueError(
            f"gist_coverage needs a SchemaRecord, got {type(schema).__name__}"
        )
    rows = _episode_rows(episodes, context="gist_coverage")
    source_ids = set(schema.source_ids)
    gist_tokens = set(_tokens(schema.gist))
    total = 0
    covered = 0
    for row in rows:
        if row["id"] not in source_ids:
            continue
        for token in _tokens(row["content"]):
            total += 1
            if token in gist_tokens:
                covered += 1
    return covered / total if total else 0.0


def gist_coverage_all(episodes: object, schemas: object) -> Tuple[float, ...]:
    """``gist_coverage`` over a tuple of schemas, one fraction per schema, in order.

    Every element must be a ``SchemaRecord`` -- a foreign element is refused
    loudly with its position -- and a non-iterable input is refused with its
    own message. An empty ``schemas`` tuple is the empty tuple.
    """
    if isinstance(schemas, (str, bytes)) or not hasattr(schemas, "__iter__"):
        raise ValueError(
            f"gist_coverage_all needs an iterable of SchemaRecord, got {schemas!r}"
        )
    try:
        values = tuple(schemas)
    except TypeError as exc:
        raise ValueError(
            f"gist_coverage_all needs an iterable of SchemaRecord, got {schemas!r}"
        ) from exc
    for position, schema in enumerate(values):
        if not isinstance(schema, SchemaRecord):
            raise ValueError(
                f"gist_coverage_all needs SchemaRecord values, "
                f"got {type(schema).__name__} at position {position}"
            )
    return tuple(gist_coverage(episodes, schema) for schema in values)


def compression_ratio(episodes: object, schema: object) -> float:
    """The schema's gist token count over its sources' total content tokens.

    The compression half of S10's measurement: how much of the source material
    the gist stands in for. Bounded at ``0.0`` when the sources carry no tokens
    at all (the documented boundary, never a division by zero); for derived
    schemas it is bounded by ``1.0`` because a gist is a subset of its sources'
    tokens. The helpers do not clamp above ``1.0`` for a hand-built record --
    they report what the data says. The episodes input is validated like
    ``derive_schemas``'; a non-``SchemaRecord`` schema is refused loudly.
    """
    if not isinstance(schema, SchemaRecord):
        raise ValueError(
            f"compression_ratio needs a SchemaRecord, got {type(schema).__name__}"
        )
    rows = _episode_rows(episodes, context="compression_ratio")
    source_ids = set(schema.source_ids)
    total = sum(
        len(_tokens(row["content"])) for row in rows if row["id"] in source_ids
    )
    if total == 0:
        return 0.0
    return len(_tokens(schema.gist)) / total