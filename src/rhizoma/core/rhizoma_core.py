"""
Rhizoma core retrieval — surgical enhancement of Engram memory search.

The engine was ``smart_retrieval.SmartRetrieval``; the T1 rebrand renames the
module to ``rhizoma_core`` and adds the ``RhizomaCore`` alias, while the legacy
module name stays importable as a re-export shim (S4).
"""

import heapq
import math
import os
import re
import warnings
from typing import Any, Dict, List, Mapping, Optional, Tuple

from rhizoma.core.candidate_store import (
    CompiledScopeFilter,
    compile_scope_filter,
    normalize_scope,
    normalize_tag_slug,
    scope_matches as _scope_rule,
)
from rhizoma.core.providers import Provider, NaNProvider, KeywordProvider, OpenAIProvider
from rhizoma.core.provider_config import (
    LOCAL_ONLY_ENV,
    PROVIDER_REGISTRY,
    missing_semantic_provider_message,
    resolve_strict_mode,
)
from rhizoma.core.stores import (
    EmbeddingStore,
    RerankStore,
    resolve_ann_sidecar_path,
    resolve_rerank_cache_path,
)
from rhizoma.core.fusion import RRFFusion, WeightedFusion
from rhizoma.core.parallel_scoring import (
    MIN_PARALLEL_ITEMS,
    parallel_map_chunks,
    resolve_parallel_workers,
)
from rhizoma.core.tiering import tiers
from rhizoma.core.memory import MemoryFactors
from rhizoma.memory.memory_graph import (
    EXPANSION_MIN_WEIGHT,
    EXPANSION_PER_FACT,
    EXPANSION_TOTAL_FACTOR,
)
from rhizoma.core.sources import TEMPORAL_METADATA_PREFIX, EngramSource
from rhizoma.core.late_interaction import (
    RERANKER_ENV,
    LateInteractionReranker,
    normalize_reranker,
    resolve_reranker,
    supports_token_vectors,
)

__all__ = [
    "SmartRetrieval",
    "RhizomaCore",
    "NaNProvider",
    "KeywordProvider",
    "OpenAIProvider",
    "Provider",
    "resolve_explain",
    "resolve_scope_filter",
    "resolve_ann_settings",
    "resolve_keyword_index",
    "parse_query_tags",
    "EXPLAIN_ENV",
    "ANN_ENV",
    "KEYWORD_INDEX_ENV",
    "SCORE_PARTS_KEY",
    "SCORE_PARTS_FIELDS",
]


# The opt-in explanation flag (T19 / P2-18). The result contract is frozen at ten
# keys, so this is a variable rather than a new default: a debugging aid that
# moves the shape of every answer is one nobody can leave on.
EXPLAIN_ENV: str = "NAN_EXPLAIN"

# The key the explanation travels under, and the components it carries, in a
# fixed order: the three signals that entered fusion, fusion's own output, the
# two multipliers applied to it, and the score they produced. Every value is a
# number the stages already computed -- nothing is estimated, and nothing about
# the query, the caller or an endpoint is echoed.
SCORE_PARTS_KEY: str = "score_parts"
SCORE_PARTS_FIELDS: tuple = (
    "keyword",
    "semantic",
    "rerank",
    "fusion",
    "memory_boost",
    "invalidation",
    "hybrid",
)


def resolve_explain(
    env: Optional[Dict[str, str]] = None, explicit: Optional[bool] = None
) -> bool:
    """Whether a result may carry ``score_parts``.

    Only the literal ``1`` (surrounding whitespace ignored) turns it on. Every
    other value -- unset, blank, ``0``, ``true``, ``yes``, a typo -- leaves it
    off instead of raising: ``NAN_STRATEGY`` decides what runs and must fail
    loudly, while this decides what is *reported* about a run that already
    happened, so a mistyped diagnostic must not cost a query. An explicit
    argument wins over the environment, as it does for ``reranker``.
    """
    if explicit is not None:
        return bool(explicit)
    source = os.environ if env is None else env
    return str(source.get(EXPLAIN_ENV, "")).strip() == "1"


# The opt-in IVF approximate nearest-neighbor switch (perf-040 T4 / S4). Same
# knob rule as ``NAN_EXPLAIN``: only the literal ``1`` turns it on, and an
# explicit constructor argument wins over the environment. The overrides tune
# the approximation itself; junk values warn on stderr and fall back to the
# defaults (the ``RHIZOMA_PARALLEL_SCORING`` rule), never raise.
ANN_ENV: str = "RHIZOMA_ANN"
ANN_NPROBE_ENV: str = "RHIZOMA_ANN_NPROBE"
ANN_K_ENV: str = "RHIZOMA_ANN_K"
ANN_MIN_POOL_ENV: str = "RHIZOMA_ANN_MIN_POOL"

# The pool size the ANN path engages above: at or below it the exact scan is
# cheaper than building the index, so the switch stays out of the way.
ANN_DEFAULT_MIN_POOL: int = 64


def _resolve_ann_int(
    env: Dict[str, str], name: str, default: Optional[int]
) -> Optional[int]:
    raw = str(env.get(name, "")).strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = None
    if value is None or value <= 0:
        warnings.warn(
            f"{name}={raw!r} is not a positive integer; the default "
            f"({default!r}) stays in place.",
            RuntimeWarning,
            stacklevel=3,
        )
        return default
    return value


def resolve_ann_settings(
    env: Optional[Dict[str, str]] = None,
    explicit: Optional[bool] = None,
) -> Tuple[bool, Optional[int], Optional[int], int]:
    """Resolve the opt-in ANN settings: ``(enabled, nprobe, k, min_pool)``.

    ``enabled`` follows the knob rule -- only the literal ``1`` (whitespace
    ignored) in ``RHIZOMA_ANN`` turns it on, and an explicit argument wins.
    ``nprobe`` and ``k`` stay ``None`` when unset, meaning the index picks
    its own default (sqrt of the cell count, and sqrt of the pool clamped).
    ``min_pool`` is the pool size the ANN path engages above, default
    ``ANN_DEFAULT_MIN_POOL``. A malformed override warns and keeps the
    default instead of raising: like ``NAN_EXPLAIN``, a mistyped diagnostic
    must not cost a query.
    """
    source = os.environ if env is None else env
    if explicit is not None:
        enabled = bool(explicit)
    else:
        enabled = str(source.get(ANN_ENV, "")).strip() == "1"
    nprobe = _resolve_ann_int(source, ANN_NPROBE_ENV, None)
    k = _resolve_ann_int(source, ANN_K_ENV, None)
    min_pool = _resolve_ann_int(source, ANN_MIN_POOL_ENV, ANN_DEFAULT_MIN_POOL)
    return enabled, nprobe, k, min_pool


# The opt-in exact-index ranking of the keyword branch (P3b), exposed as a
# shipped-transport surface on the ``RHIZOMA_ANN`` pattern, field for field:
# only the literal ``1`` (surrounding whitespace ignored) turns it on, and an
# explicit constructor argument wins over the environment. No legacy alias:
# the knob is new, and the default (off) is the shipped path, byte for byte.
KEYWORD_INDEX_ENV: str = "RHIZOMA_KEYWORD_INDEX"


def resolve_keyword_index(
    env: Optional[Dict[str, str]] = None, explicit: Optional[bool] = None
) -> bool:
    """Whether the keyword branch may rank through the exact inverted index.

    The knob rule of ``RHIZOMA_ANN`` field for field: only the literal ``1``
    (whitespace ignored) in ``RHIZOMA_KEYWORD_INDEX`` turns it on, and an
    explicit argument wins over the environment. Every other value -- unset,
    blank, ``0``, ``true``, ``yes``, a typo -- leaves it off instead of
    raising: the shipped exhaustive loop is the default path, and a mistyped
    diagnostic must not cost a query.
    """
    if explicit is not None:
        return bool(explicit)
    source = os.environ if env is None else env
    return str(source.get(KEYWORD_INDEX_ENV, "")).strip() == "1"


# The filter-only keys an S3 scope filter may carry beside the eight normalized
# scope fields (audit S3 / T2). They are not part of a scope -- ``normalize_scope``
# owns the eight -- so they are validated alongside it and carried through verbatim
# into the mapping ``scope_matches`` reads.
_SCOPE_FILTER_ONLY_KEYS: Tuple[str, ...] = (
    "min_trust",
    "since",
    "until",
    "include_private",
    "include_expired",
)


def resolve_scope_filter(
    scope: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """The validated, normalized scope filter, or ``None`` when unset or empty.

    ``None`` and an empty mapping mean "no filter" and stay exactly that: the
    caller's behavior is byte-for-byte unchanged. Otherwise the filter is
    validated through ``candidate_store.normalize_scope`` -- an unknown kind or
    visibility, or a non-mapping, raises here, before any candidate is read or
    ranked, because a typo must not look like a working filter -- and the
    normalized scope fields are merged with the filter-only keys
    (``min_trust``, ``since``, ``until``, ``include_private``,
    ``include_expired``), which ``scope_matches`` reads from the same mapping.
    The matching itself stays ``scope_matches``' (T1); this function only
    decides *which* mapping it is asked with.
    """
    if scope is None or not scope:
        return None
    normalized = normalize_scope(scope)
    merged: Dict[str, Any] = dict(normalized)
    for key in _SCOPE_FILTER_ONLY_KEYS:
        if key in scope:
            merged[key] = scope[key]
    return merged


# The deterministic TAG facet syntax (perf-040 S3): a ``#tag`` token is a
# standalone word -- the ``#`` at the start of the query or after whitespace --
# carrying at least one non-whitespace, non-``#`` character. A lone ``#`` or an
# attached ``#`` (``foo#bar``) is not a tag token and stays in the query text.
_TAG_TOKEN_RE = re.compile(r"(?<!\S)#([^\s#]+)")


def parse_query_tags(query: str) -> Tuple[str, Tuple[str, ...]]:
    """``(semantic query, tag slugs)`` of *query*, the ``#tag`` tokens parsed out.

    Every ``#tag`` token is stripped from the query text (whitespace collapsed)
    and collected as a canonical slug -- the shared tag-slug normalization via
    ``candidate_store.normalize_tag_slug``, so "#Deploy-Ops" and "#deploy-ops"
    are one tag (both slug to "deploy-ops") -- deduplicated in order of first
    appearance. A ``#tag`` token is one whitespace-delimited word: "#Deploy
    Ops" is the tag "#Deploy" (slug "deploy") plus the plain query word "Ops".
    A query without a tag token comes back as the very same string and an
    empty tuple: the default path is byte-identical, and the caller's semantic
    stages see exactly the text they saw before.
    """
    text = str(query or "")
    tags: List[str] = []
    seen: set = set()

    def _take(match: "re.Match") -> str:
        slug = normalize_tag_slug(match.group(1))
        if slug and slug not in seen:
            seen.add(slug)
            tags.append(slug)
        return " "

    stripped = _TAG_TOKEN_RE.sub(_take, text)
    if not tags:
        return text, ()
    return re.sub(r"\s+", " ", stripped).strip(), tuple(tags)


def _row_carries_query_tags(row: Any, tags: Tuple[str, ...]) -> bool:
    """Whether candidate *row* carries every tag in *tags* (AND).

    The row's ``tags`` are normalized with the same slug rule the query parser
    uses, so a stored "Deploy Ops" answers "#deploy-ops". A row that carries no
    tags at all fails the filter: the tagged subset is exactly the rows whose
    tags match, never the untagged majority -- the Engram candidate path, which
    carries no tags, therefore answers a ``#tag`` query with the empty subset.
    """
    if not isinstance(row, Mapping):
        return False
    raw = row.get("tags")
    if not raw:
        return False
    row_slugs = {
        normalize_tag_slug(tag) for tag in raw if isinstance(tag, str)
    }
    return all(tag in row_slugs for tag in tags)


def _filter_pool_by_query_tags(
    rows: Any, tags: Tuple[str, ...]
) -> List[Any]:
    """The deterministic facet filter (perf-040 S3) over one pool (S5/S4).

    Same decisions as applying ``_row_carries_query_tags`` row by row --
    byte-identical, including the untagged-row rejection and the AND
    combination of the query tags -- but the query tag set is precomputed
    once per pool and each row's slug set is normalized once per pool,
    instead of re-normalizing the row's tags on every per-row check.
    An empty tag tuple is the call sites' "no #tag in this query" case:
    the pool comes back unchanged, the fast path the ``if query_tags:``
    guards already took.
    """
    if not tags:
        return list(rows)
    required = frozenset(tags)
    kept: List[Any] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        raw = row.get("tags")
        if not raw:
            continue
        row_slugs = {
            normalize_tag_slug(tag) for tag in raw if isinstance(tag, str)
        }
        if required <= row_slugs:
            kept.append(row)
    return kept


# The project's one interpretation of a stored timestamp (ISO-8601 text or
# numeric epoch), reused from the recency factor instead of re-implemented --
# the same reuse ``contradiction`` makes for its own date reading.
_TIMESTAMP_READER = MemoryFactors()


def _row_instant(item: Mapping[str, Any]) -> Optional[float]:
    """The comparable recency instant of a candidate row, or ``None``.

    Reads the projected ``_temporal`` view exactly like ``MemoryFactors.boost``
    does (``updated_at`` before ``created_at``, in the ``TemporalFields``
    projection or in a plain mapping), then falls back to the bare
    ``timestamp`` / ``updated_at`` / ``created_at`` keys a caller may carry on
    the row. An absent or unparseable value is ``None``: the keyword tie-break
    keeps the previous arrival order instead of inventing a date.
    """
    value: Any = None
    temporal = item.get(TEMPORAL_METADATA_PREFIX)
    if isinstance(temporal, Mapping):
        updated = temporal.get("updated_at")
        value = updated if updated is not None else temporal.get("created_at")
    elif temporal is not None:
        effective = getattr(temporal, "effective", None)
        if callable(effective):
            value = effective()
    if value is None:
        for key in ("timestamp", "updated_at", "created_at"):
            value = item.get(key)
            if value is not None:
                break
    if value is None:
        return None
    try:
        parsed = _TIMESTAMP_READER._parse_timestamp(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


# The five numeric keys the contract funnel converts per row (E14/S24): the
# ordering-key scan runs the same conversion the funnel would, so a
# non-numeric score raises at the same point the per-row construction raised
# before the selection moved ahead of it.
_NUMERIC_RESULT_KEYS = (
    "keyword_score", "semantic_score", "rerank_score", "fusion_score", "hybrid_score",
)


def _selection_take(k_top: Optional[int], n: int) -> int:
    """How many rows a partial top-k selection returns: ``rows[:k_top]``'s count.

    The selection must reproduce the caller's slice exactly -- ``None`` keeps
    everything, a negative ``k_top`` drops the last ``-k_top`` rows, and a
    ``k_top`` past the pool keeps the pool -- so the count is the slice's, and
    ``heapq.nlargest`` then returns that many rows in the stable sort's order.
    """
    if k_top is None:
        return n
    if k_top < 0:
        return max(n + k_top, 0)
    return min(k_top, n)


def scope_matches(
    item: Any,
    scope_filter: Optional[Mapping[str, Any]] = None,
    *,
    compiled: Optional[CompiledScopeFilter] = None,
    now: Optional[float] = None,
) -> bool:
    """The per-row scope decision (E14/S24): the compiled filter's matcher when
    one is stated, else the public rule.

    The hot loops compile the filter once per call (``compile_scope_filter``)
    and decide every row through this seam, so the expensive per-row work --
    bound parsing, clock reads, scope normalization -- is paid once per call
    instead of once per row. With no compiled filter stated this is exactly
    ``candidate_store.scope_matches``. The seam stays a module attribute
    because the defect bank injects its scope faults into it
    (``bench/defect_bank.py``): a fault there must break the shipped loops.
    """
    if compiled is not None:
        return compiled.matches(item)
    return _scope_rule(item, scope_filter, now=now)


class SmartRetrieval:
    """
    Main class. Two components: smart_search and find_related.
    
    Uses embeddings and reranking to enhance keyword search results.
    Provides graceful fallback to KeywordProvider if semantic provider is unavailable.
    """

    def __init__(
        self, 
        provider: Optional[Provider] = None,
        fusion: Optional[Any] = None,
        store: Optional[EmbeddingStore] = None,
        rerank_store: Optional[RerankStore] = None,
        rerank_depth: int = 20,
        top_k: int = 10,
        memory_factors: Optional[MemoryFactors] = None,
        dedup: Optional[Any] = None,
        invalidations: Optional[Any] = None,
        relationships: Optional[Any] = None,
        reranker: Optional[str] = None,
        explain: Optional[bool] = None,
        smart_threshold: float = 0.6,
        soft_threshold: float = 0.3,
        strict: Optional[bool] = None,
        keyword_index: Optional[bool] = None,
        ann: Optional[bool] = None
    ):
        """
        Args:
            provider: Provider instance. If None, tries NaNProvider first,
                     falls back to KeywordProvider automatically.
            fusion: Fusion strategy. Defaults to ``WeightedFusion()``, whose
                weights are the constants ``fusion.DEFAULT_W_KEYWORD`` /
                ``DEFAULT_W_SEMANTIC`` / ``DEFAULT_W_RERANK`` (0.2 keyword + 0.5
                semantic + 0.3 rerank). RRF is available and measured: on this
                70-document corpus the default wins recall@1 (0.600 vs 0.473),
                recall@5 (0.787 vs 0.647) and nDCG@5, and RRF takes only
                recall@10 (0.887 vs 0.860). An earlier build measured RRF low
                enough to look catastrophic, but that figure came from a
                rerank-window bug and is retracted; see
                bench/results/fusion_comparison.md.
            store: EmbeddingStore for caching.
            rerank_store: RerankStore for caching rerank scores. When omitted it
                follows the embedding cache: ``NAN_RERANK_CACHE_PATH`` wins, and
                otherwise the scores live next to the embeddings (in memory when
                that store is in memory), so one configuration and the same ``-``
                / ``off`` tokens govern both.
            rerank_depth: How many docs to send to reranker.
            top_k: Max number of results to return.
            memory_factors: For recency/trust boosting. Its clock is read once
                per search, before the boost loop.
            dedup: Candidate deduplication stage, applied after fusion and before
                tiers, so the tier distribution is computed over the pool that is
                actually returned. ``None`` (the default) runs no such stage: the
                output of a default search is exactly what it was before
                ``dedup`` existed. Inject ``dedup.SemanticDedup()`` to collapse
                near-duplicate candidates, keeping the highest ``hybrid_score`` of
                each group. Like ``fusion`` it is an object with one method
                (``keep_indices``), so a caller can supply its own rule. It applies
                to the semantic path only: the keyword fallback has no fusion stage
                to sit behind and is left untouched.
            invalidations: Bi-temporal invalidation stage, applied inside the boost
                loop so an invalidated memory scores ``0.0`` instead of being
                deleted. ``None`` (the default) runs no such stage: with it, the
                output of a default search is exactly what it was before the
                stage existed. Inject ``contradiction.InvalidationStage()`` to
                read the ``invalidations.json`` sidecar once per search; the
                stage filters entries by id and by whether the superseding window
                has opened, and never writes the file (``smart_search`` must not
                create state). Because the factor multiplies the ordering score
                before dedup and before tiers, an invalidated memory sinks to the
                end of the pool and drops out of a narrow ``top_k`` by scoring,
                not by removal. Like ``fusion`` and ``dedup`` it is an object with
                one method (``factors``), so a caller can supply its own rule. It
                applies to the semantic path, and -- since T22 -- to the keyword
                fallback too, where it scales the keyword score the ordering key
                holds: an explicitly invalidated record must lose to its current
                replacement there as well.
            relationships: Lightweight relationship sidecar (T17 / P2-15),
                extending ``find_related`` with **one** budgeted expansion hop.
                ``None`` (the default) runs no expansion: every result is a direct
                neighbour, in the same order, with the same keys as before.
                Inject ``memory_graph.MemoryGraph`` to read the recorded relations
                of the direct neighbours and append the ones the budget allows —
                ``weight >= 0.5``, at most ``3`` per fact and ``2·top_k`` in
                total, never a second hop. An expanded item keeps the four result
                keys (``id``, ``title``, ``content``, ``similarity``) because
                ``expansion_source`` would change the contract §5.8 freezes;
                attribution travels in ``related_diagnostics["expansion"]``
                instead. Like ``fusion``, ``dedup`` and ``invalidations`` it is an
                object with one method (``expand``), so a caller can supply its
                own rule, and it applies to the semantic path only.
            reranker: Which engine produces ``rerank_score``: ``"provider"``
                (the shipped path, and the default when ``NAN_RERANKER`` is
                unset or blank) or ``"maxsim"`` (the optional late-interaction
                reranker in ``late_interaction.py``). An explicit argument wins
                over the environment. With ``"provider"`` the engine *is* the
                provider, so the rerank call, its cache key and every score are
                byte-identical to what they were before this parameter existed.
                With ``"maxsim"`` the scores come from per-token vectors through
                ``LateInteractionReranker``, which is only used when the provider
                declares ``token_vectors``; a provider that embeds whole texts
                cannot support it, so the selection degrades to ``"provider"``
                with a ``RuntimeWarning`` that names the variable and the missing
                capability -- never silently, and never as a change to a result
                key. An unknown value raises, like ``NAN_STRATEGY``.
            explain: Whether each result carries ``score_parts``, the components
                that produced its ``hybrid_score`` (T19 / P2-18). ``None`` (the
                default) resolves ``NAN_EXPLAIN``, and only the literal ``1``
                turns it on; an explicit argument wins over the environment.
                Off, a result has exactly the ten keys of the frozen contract,
                which is why the key is stripped in ``_apply_contract_keys``
                even from a candidate a caller passed in carrying one. On, the
                returned dicts grow one extra object mapping ``keyword``,
                ``semantic``, ``rerank``, ``fusion``, ``memory_boost``,
                ``invalidation`` and ``hybrid`` to numbers the stages already
                computed -- ``hybrid == fusion × memory_boost × invalidation``,
                with ``fusion`` stated *before* the two multipliers (the result's
                own ``fusion_score`` key keeps its pre-existing post-boost
                meaning). On the keyword and degraded paths no fused stage runs,
                so the multipliers are ``1.0`` and ``fusion`` equals the keyword
                score the ordering key already holds. A search that returns
                before ranking anything (no candidate content, or no vector from
                the store at all) has no components to report, so it returns the
                ten keys untouched even with the flag on. It changes no ordering,
                no score and no other key: this is explainability, not a
                retrieval improvement.
            smart_threshold: DEPRECATED and unused. Kept only so existing callers keep
                working. Tier assignment is now derived from the per-query score
                distribution in ``tiering.tiers`` -- a fixed absolute cut was the
                documented failure mode this replaced.
            soft_threshold: DEPRECATED and unused, for the same reason.
            strict: Whether losing the semantic provider is an error instead of a
                degradation (T1). ``None`` (the default) resolves
                ``RHIZOMA_STRICT``, then the legacy ``JAI_CTX_STRICT`` and
                ``NAN_STRICT``, and only the
                literal ``1`` turns it on; an explicit argument wins over both.
                Off -- which is what an interactive or MCP caller gets -- nothing
                moves: an unavailable provider still falls back to
                ``KeywordProvider`` with
                ``_auto_fallback_reason="no_semantic_provider"``, and a provider
                failure mid-search still returns the keyword-ordered pool with
                ``degraded_reason``. On, ``_auto_select_provider`` raises instead
                of settling for keyword ranking and ``smart_search`` re-raises a
                failed stage, because a measurement run must not record a
                non-ranking arm as a result. ``find_related`` keeps its own
                contract either way: it returns ``[]`` with a recorded reason,
                which is an answer, not a ranking.
            keyword_index: Whether the keyword branch may rank through the
                exact inverted index (``keyword_index.py``, P3b) instead of the
                exhaustive per-row loop. ``None`` (the default) resolves
                ``RHIZOMA_KEYWORD_INDEX`` -- the same knob rule as ``ann`` and
                ``RHIZOMA_ANN``: only the literal ``1`` turns it on, and an
                explicit argument wins over the environment. Off -- the shipped
                default -- the exhaustive loop is the shipped path, byte for
                byte: nothing imports the index unless this is on and the
                keyword branch runs. On, the branch builds (or
                reuses a content-keyed cache of) a ``KeywordIndex`` over the
                eligible candidate rows and takes the ``k_top``-th best overlap
                score from it as the selection boundary -- every output value
                and ordering key still comes from the rows themselves, so the
                output is byte-identical to the default path (same ids, order,
                scores, contract keys, abstention, scope filtering,
                invalidation stage and recency tie-break) for every input.
                The indexed path **declines to ``None``** -- and the untouched
                default loop runs -- for any input the boundary cannot cover:
                a non-numeric score, a row the index refuses, an invalidation
                factor outside ``{0.0, 1.0}``, or fewer hits or selected
                candidates than ``top_k`` slots (the tail fill then needs the
                whole pool ordered, which is the default path's exact job). The
                index is cached on the retriever keyed by the pool's posting
                content (``id``/``title``/``content`` per row -- the only
                fields the postings depend on; recency fields stay out of the
                key because the branch reads instants from the rows itself), so
                repeated searches over one pool build it once. A new pool
                replaces the cache entry. The index is derived data: it is never
                persisted, and a stale entry is impossible because the key is
                recomputed from the current pool on every search.
            ann: Whether the semantic stage may rank through the opt-in IVF
                approximate nearest-neighbor index (``ann_index.py``,
                perf-040 T4 / S4) instead of the exact cosine scan.
                ``None`` (the default) resolves ``RHIZOMA_ANN``, and only the
                literal ``1`` turns it on; an explicit argument wins over the
                environment. Off -- the shipped default -- the exact scan is
                byte-identical to what it was before this parameter existed.
                On, and only when the pool exceeds ``RHIZOMA_ANN_MIN_POOL``
                (64 by default), the semantic stage scores through
                ``IvfAnnIndex``: the ``nprobe`` cells nearest the query are
                scanned exactly and every other row keeps ``0.0`` -- an
                unmeasured score, disclosed, never hidden. The same gate
                covers the ``find_related`` corpus scan (ontological-perf
                T2 / S1): off, it is the exact hoisted scan byte for byte;
                on and above the threshold it scores through the index and
                discloses through ``ann_last_diagnostics`` exactly like
                ``smart_search`` does. The overrides
                ``RHIZOMA_ANN_NPROBE`` and ``RHIZOMA_ANN_K`` tune the probe
                width and the cell count; unset, the index picks sqrt of the
                cell count and sqrt of the pool respectively. The final
                ranking contract is unchanged -- same keys, same order
                semantics, same fusion/rerank/tier stages -- and
                ``ann_last_diagnostics`` states what the last ANN search
                scanned (cells, scored count, pool size). The index is
                cached on the retriever keyed by the pool's content
                fingerprint, so repeated searches over one pool build it
                once; it is derived data and is persisted only when the opt-in
                sidecar path resolves (T5 follow-up). The recall
                cost of the approximation is measured, not assumed: see
                ``bench/ann_parity_bench.py``.
        """
        # Whether a lost semantic provider is an error (T1). Resolved before the
        # provider so auto-selection can honour it.
        self.strict: bool = (
            resolve_strict_mode() if strict is None else bool(strict)
        )
        # Set by _auto_select_provider() when it could not get a semantic
        # provider and had to settle for keyword ranking. Explicitly requested
        # providers (NAN_PROVIDER=keyword) are a choice, not a degradation.
        self._auto_fallback_reason: Optional[str] = None
        # Filled by find_related() on every exit path: an empty return must be
        # explainable, because "[] with no reason" is indistinguishable from a
        # failed read in the telemetry log. Keys: reason, n_corpus,
        # provider_called (+ error_type for provider_error).
        self.related_diagnostics: Dict[str, Any] = {}
        self.provider = provider or self._auto_select_provider()
        self.fusion = fusion or WeightedFusion()
        self.store = store or EmbeddingStore()
        self.rerank_store = (
            rerank_store
            if rerank_store is not None
            else RerankStore(
                cache_path=resolve_rerank_cache_path(
                    os.environ.get("NAN_RERANK_CACHE_PATH"),
                    embedding_cache_path=getattr(self.store, "cache_path", None),
                )
            )
        )
        self.rerank_depth = rerank_depth
        self.top_k = top_k
        self.memory_factors = memory_factors or MemoryFactors()
        self.dedup = dedup
        self.invalidations = invalidations
        # The relationship sidecar (T17 / P2-15): ``None`` runs no expansion at
        # all, so the output of a default search is exactly what it was before
        # the feature existed. Inject ``memory_graph.MemoryGraph`` to extend
        # ``find_related`` with one budgeted hop over recorded relations.
        self.relationships = relationships
        # Which engine produces rerank_score (T15 / P2-14). ``provider`` keeps the
        # engine identical to the provider, so the one rerank call below, its
        # cache identity and every score are exactly what they were; ``maxsim``
        # is taken only when the provider declares the capability it needs.
        requested_reranker = (
            normalize_reranker(reranker)
            if str(reranker or "").strip()
            else resolve_reranker(os.environ)
        )
        self.reranker_fallback_reason: Optional[str] = None
        self.rerank_engine: Any = self.provider
        if requested_reranker == "maxsim":
            if supports_token_vectors(self.provider):
                self.rerank_engine = LateInteractionReranker(provider=self.provider)
            else:
                # Loud and explicit, and still a degradation rather than a
                # failure: the provider rerank is the shipped path, so a search
                # keeps working, and the reason is readable on the instance.
                requested_reranker = "provider"
                self.reranker_fallback_reason = "provider_without_token_vectors"
                warnings.warn(
                    f"{RERANKER_ENV}=maxsim needs a provider that declares "
                    f"token_vectors, and provider {self.provider.name()!r} does "
                    "not; the provider's own rerank stays in place and no score "
                    f"moves. Set {RERANKER_ENV}=provider to silence this.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        self.reranker = requested_reranker
        # The opt-in score explanation (T19 / P2-18). Resolved once here, from
        # the argument or NAN_EXPLAIN, so one retriever cannot explain one
        # result and hide the next; the MCP builds a retriever per call, so a
        # per-call environment still decides.
        self.explain = resolve_explain(explicit=explain)
        self.smart_threshold = smart_threshold
        self.soft_threshold = soft_threshold
        # The opt-in exact-index ranking of the keyword branch (P3b), resolved
        # from ``RHIZOMA_KEYWORD_INDEX`` when the argument is ``None`` -- the
        # ``ann``/``RHIZOMA_ANN`` shape, knob rule field for field. Off by
        # default: the shipped exhaustive loop is then exactly what it was.
        # On, the branch ranks through ``keyword_index.KeywordIndex`` whenever
        # the pool verifies as exact-index-shaped, and declines to the default
        # loop otherwise (see ``_indexed_keyword_selection``).
        self.keyword_index = resolve_keyword_index(explicit=keyword_index)
        # Single-slot cache of the pool index: ``(content_key, KeywordIndex)``.
        # The key is recomputed from the current pool every search, so an entry
        # can only ever match a pool whose postings are identical -- there is no
        # invalidation path, because nothing about the index outlives its key.
        self._keyword_index_cache: Optional[Tuple[Any, Any]] = None
        # The opt-in IVF ANN (perf-040 T4 / S4). Off by default: the exact
        # cosine scan is then exactly what it was. On, the semantic stage
        # scores through ``ann_index.IvfAnnIndex`` above the pool threshold;
        # ``ann_last_diagnostics`` discloses what the last ANN search scanned.
        (
            self.ann,
            self.ann_nprobe,
            self.ann_k,
            self.ann_min_pool,
        ) = resolve_ann_settings(explicit=ann)
        self.ann_last_diagnostics: Optional[Dict[str, Any]] = None
        # Single-slot cache of the ANN index: ``(pool_fingerprint, IvfAnnIndex)``.
        # The key is recomputed from the current pool every search, so an entry
        # can only ever match a pool whose vectors are identical.
        self._ann_cache: Optional[Tuple[Any, Any]] = None
        
        # Stats for degradation tracking
        self._degraded_count = 0
        self._total_calls = 0

    def _auto_select_provider(self) -> Provider:
        """Pick best available provider automatically.

        Falling back to keyword ranking is recorded in ``_auto_fallback_reason``
        instead of passing silently: without it a keyword-only run looked
        identical to a healthy semantic run (0 ms latency, ``tier: keyword``,
        ``degraded: 0.0%``) while reporting raw term counts as ``top_score``.
        Losing the semantic layer must stay visible.

        With ``strict`` on it raises instead, naming the variables to set: the
        keyword pool is a legitimate answer for a human and a poison for a
        measurement, because an arm that never ranked would be published as a
        zero-gain result.

        The local-only guard (S9 / T16) is the one construction failure that
        degrades instead of breaking retrieval: a configuration the guard
        refuses -- a configured non-loopback endpoint, or a credential on the
        unconfigured remote default -- raises ``ValueError`` from the
        resolution here, and auto-selection settles for the keyword pool with
        ``_auto_fallback_reason="local_only_rejected"``, the same graceful
        degradation as a missing key, because the semantic arm can never run
        under the guard and keyword retrieval must stay available. Explicit
        construction keeps raising the named error: the guard is a refusal at
        the boundary (T6/T12), never something auto-selection talks down.
        Under ``strict`` even the degradation raises, like every other lost
        semantic arm. Only the guard's own named error degrades -- a
        configuration typo elsewhere (a malformed timeout, say) keeps raising:
        the check is ``LOCAL_ONLY_ENV`` in the error, which every guard path
        produces via ``provider_config.local_only_rejection``.
        """
        factory = PROVIDER_REGISTRY.get("nan", NaNProvider)
        try:
            semantic = factory()
        except ValueError as exc:
            if self.strict or LOCAL_ONLY_ENV not in str(exc):
                raise
            self._auto_fallback_reason = "local_only_rejected"
            return KeywordProvider()
        if semantic.is_available():
            return semantic
        if self.strict:
            raise RuntimeError(missing_semantic_provider_message())
        self._auto_fallback_reason = "no_semantic_provider"
        return KeywordProvider()

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        if len(v1) != len(v2) or not v1:
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(v1, v2))
        norm_a = math.sqrt(sum(a * a for a in v1))
        norm_b = math.sqrt(sum(b * b for b in v2))
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return max(0.0, min(1.0, dot_product / (norm_a * norm_b)))

    def _hoisted_cosine_pair(
        self,
        query_vec: List[float],
        query_norm: float,
        vec: List[float],
        doc_norm: float,
    ) -> float:
        """One cosine score from PRECOMPUTED norms -- the hoisted pair math.

        ontological-perf T2 / S1: the per-pair expression is exactly the one
        in ``_score_candidate_pool``'s hoisted loop -- same sum order, same
        ``sqrt``-free division and clamp -- so a score computed here is
        byte-identical to ``_cosine_similarity``'s for the same operands.
        Callers hoist the norms once per query/pool (``query_norm`` once per
        query, ``doc_norm`` once per document) and pass them in; the check
        order matches the shipped helper's: shape first, then zero norms, then
        the dot product.
        """
        if len(vec) != len(query_vec) or not query_vec:
            return 0.0
        if query_norm == 0 or doc_norm == 0:
            return 0.0
        dot_product = sum(a * b for a, b in zip(query_vec, vec))
        return max(0.0, min(1.0, dot_product / (query_norm * doc_norm)))

    def _score_candidate_pool(
        self, query_vec: List[float], doc_vecs: List[List[float]], n: int
    ) -> List[float]:
        """Cosine scores of the candidate pool, sequentially or via dynamic chunks.

        E15 / S25: ``RHIZOMA_PARALLEL_SCORING`` (the repo's env-chain head)
        asks for a thread fan-out of the semantic scoring loop over the
        candidate pool. Accepted values: an unset/blank environment, ``1``, or
        a positive integer worker count; any other value is a ``RuntimeWarning``
        on stderr and stays sequential (the shipped knob rule). Default
        unset/``1`` is the shipped path byte for byte: the same cosine values
        on the same operands in declaration order, so the numbers and the
        tie-breaks do not move when the switch is on.
        Pools below ``MIN_PARALLEL_ITEMS`` stay sequential even with the switch
        on -- the thread handoff does not pay below one default chunk. The
        process executor is never enabled here; the measured verdict on threads
        versus processes for this loop lives in ``bench/parallel_scoring_bench.py``
        and ``docs/benchmark.md`` §34.

        perf-040 T1 / S1: the norms are hoisted out of the per-pair loop.
        The shipped ``_cosine_similarity`` recomputed BOTH norms for every
        (query, doc) pair -- the query norm n times for a pool of n. Here the
        query norm is computed once per query and each document norm once per
        pool, and the per-pair work is a dot product plus one division by the
        precomputed norms. The float expression is exactly the one in
        ``_cosine_similarity`` -- same sum order, same ``sqrt``, same division
        and clamp -- so every score stays byte-identical to the shipped loop;
        the differential pin lives in ``tests/test_perf_norm_cache.py``.
        """
        workers = resolve_parallel_workers()
        # Hoisted norms (perf-040 T1 / S1): identical expressions to
        # ``_cosine_similarity``'s, so the bits are identical too.
        query_norm = math.sqrt(sum(a * a for a in query_vec))
        doc_norms = [
            math.sqrt(sum(b * b for b in vec)) for vec in doc_vecs[:n]
        ]

        def score_pair(i: int) -> float:
            vec = doc_vecs[i]
            return self._hoisted_cosine_pair(
                query_vec, query_norm, vec, doc_norms[i]
            )

        if workers > 1 and n >= MIN_PARALLEL_ITEMS:
            return parallel_map_chunks(range(n), score_pair, workers=workers)
        return [score_pair(i) for i in range(n)]

    def _semantic_pool_scores(
        self, query_vec: List[float], doc_vecs: List[List[float]], n: int
    ) -> List[float]:
        """Semantic scores of the candidate pool: exact scan, or opt-in IVF ANN.

        perf-040 T4 / S4, extended by ontological-perf T2 / S1 to the
        ``find_related`` corpus scan as well. With ``self.ann`` off -- the shipped default -- or the
        pool at or below ``self.ann_min_pool``, this is
        ``_score_candidate_pool`` and nothing else: the shipped path, byte for
        byte. On and above the threshold, the semantic stage scores through
        ``ann_index.IvfAnnIndex``: only the ``nprobe`` cells nearest the query
        are scanned exactly (the same hoisted-norm expression, so a scanned
        vector's score is the exact scan's score bit for bit), and every other
        row keeps ``0.0`` -- an unmeasured score, disclosed through
        ``ann_last_diagnostics``, never hidden. The final ranking contract is
        unchanged: the same keys, the same order semantics, and the same
        fusion/rerank/tier stages downstream. The index is cached on the
        retriever keyed by the pool's float64 content fingerprint, so repeated
        searches over one pool build it once; a new pool replaces the entry.
        It is derived data: persisted only when the opt-in sidecar path
        resolves (T5 follow-up), and never persisted otherwise -- the default
        path does no I/O.
        """
        if not self.ann or n <= self.ann_min_pool:
            return self._score_candidate_pool(query_vec, doc_vecs, n)
        from rhizoma.core.ann_index import IvfAnnIndex, pool_fingerprint

        vecs = doc_vecs[:n]
        key = pool_fingerprint(vecs)
        if self._ann_cache is None or self._ann_cache[0] != key:
            # T5 follow-up (wiring): the opt-in build-cost persistence. The
            # sidecar resolves from ``RHIZOMA_ANN_SIDECAR_PATH``, or the
            # embedding cache's directory when that is unset; ``None`` -- the
            # shipped default -- hands ``IvfAnnIndex`` no sidecar, so the
            # default ANN path stays byte-identical and does no I/O.
            self._ann_cache = (
                key,
                IvfAnnIndex(
                    vecs,
                    k=self.ann_k,
                    sidecar_path=resolve_ann_sidecar_path(
                        os.environ.get("RHIZOMA_ANN_SIDECAR_PATH"),
                        embedding_cache_path=getattr(self.store, "cache_path", None),
                    ),
                ),
            )
        index = self._ann_cache[1]
        nprobe = self.ann_nprobe
        if nprobe is None:
            # Unset: probe sqrt of the cell count, clamped to the pool.
            nprobe = max(1, min(index.k, int(math.isqrt(index.k))))
        result = index.query(query_vec, nprobe=nprobe)
        scores = [0.0] * n
        for idx, score in zip(result.indices, result.scores):
            scores[idx] = score
        self.ann_last_diagnostics = {
            "nprobe": nprobe,
            "n_cells": index.k,
            "cells_scanned": list(result.scanned_cells),
            "n_scored": result.n_scored,
            "n_pool": n,
            "k": index.k,
        }
        return scores

    def _apply_contract_keys(self, r: Dict[str, Any]) -> Dict[str, Any]:
        """Ensures every result dict carries all required keys.

        The temporal view is separated here, before the defaults are merged: a
        candidate carries ``created_at``/``updated_at`` under
        ``TEMPORAL_METADATA_PREFIX`` only so ``MemoryFactors.boost`` has a real
        instant to decay against, and the result contract does not grow a key, so
        the view must not survive into a returned dict. Dropping it in this one
        funnel covers every exit path — semantic, keyword fallback, degraded —
        including a caller that passes candidates in already projected.

        ``score_parts`` is dropped here for the same reason (T19 / P2-18): the
        flag is the only thing that may add it, so a candidate that arrives
        carrying one cannot leak it into an output whose contract is the ten
        keys. The explained paths attach it *after* this funnel, never before.

        ``tags`` is dropped here for the same reason (perf-040 S3): a candidate
        row may carry its tags for the pre-ranking facet filter, and the result
        contract does not grow a key, so the facet key must not survive into a
        returned dict.
        """
        new_r = {
            k: v for k, v in r.items()
            if k != SCORE_PARTS_KEY
            and k != "tags"
            and not str(k).startswith(TEMPORAL_METADATA_PREFIX)
        }
        
        defaults = {
            "id": None,
            "title": "",
            "content": "",
            "keyword_score": 0.0,
            "semantic_score": 0.0,
            "rerank_score": 0.0,
            "fusion_score": 0.0,
            "hybrid_score": 0.0,
            "provider": "",
            "tier": "",
        }
        for k, v in defaults.items():
            if k not in new_r:
                new_r[k] = v
        
        # Ensure numeric types are correct
        new_r["keyword_score"] = float(new_r["keyword_score"])
        new_r["semantic_score"] = float(new_r["semantic_score"])
        new_r["rerank_score"] = float(new_r["rerank_score"])
        new_r["fusion_score"] = float(new_r["fusion_score"])
        new_r["hybrid_score"] = float(new_r["hybrid_score"])
        
        return new_r

    def _keyword_result_row(
        self, r: Dict[str, Any], factor: float
    ) -> Dict[str, Any]:
        """One keyword-branch result row: contract keys, provider, tier, ordering key.

        The single construction both the exhaustive loop and the indexed fast
        path run over their rows, so the two paths cannot drift on any key.

        The ordering key is the keyword score scaled by the opt-in invalidation
        factor. With the stage off the factor is ``1.0`` and the multiplication
        is exact, so this is byte-identical to the bare keyword score;
        ``keyword_score`` itself never moves. No semantic, fusion or boost stage
        runs on this path, so the explanation says exactly that: one signal,
        the invalidation multiplier the stage produced (``1.0`` when it is off),
        and a fused score equal to the pre-multiplier keyword score.
        """
        new_r = self._apply_contract_keys(r)
        new_r["provider"] = self.provider.name()
        new_r["tier"] = "keyword"
        new_r["hybrid_score"] = new_r["keyword_score"] * factor
        new_r["fusion_score"] = new_r["hybrid_score"]
        if self._auto_fallback_reason:
            new_r["degraded_reason"] = self._auto_fallback_reason
        return self._explained(new_r, {
            "keyword": new_r["keyword_score"],
            "semantic": 0.0,
            "rerank": 0.0,
            "fusion": new_r["keyword_score"],
            "memory_boost": 1.0,
            "invalidation": factor,
            "hybrid": new_r["hybrid_score"],
        })

    @staticmethod
    def _keyword_order_key(pair: Tuple[Dict[str, Any], Optional[float]]) -> Tuple[float, float]:
        """The keyword branch's ordering key: score, then recency.

        The primary sort key is the ordering score (the keyword score itself
        while the invalidation stage is off, which is the default); on ties the
        more recent record leads, read from the row's own temporal view. Rows
        without a usable instant sort as ``-inf``: among themselves they keep
        the previous arrival order (the sort is stable), and a dated row
        outranks an undated one on a tie. One key function for the exhaustive
        sort and the indexed selection sort, so neither path can drift.
        """
        return (
            pair[0]["hybrid_score"],
            pair[1] if pair[1] is not None else float("-inf"),
        )

    def _indexed_keyword_selection(
        self,
        query: str,
        keyword_results: List[Dict[str, Any]],
        instants: List[Optional[float]],
        factors: List[float],
        k_top: int,
    ) -> Optional[List[Tuple[Dict[str, Any], Optional[float], float]]]:
        """The opt-in indexed ranking of the keyword branch, or ``None``.

        ``None`` means *decline*: the caller runs the untouched default loop,
        so every decline below is an exactness guarantee, not a failure path.
        The fast path engages only for pools it can verify as exact-index-
        shaped, and then returns ``(row, instant, factor)`` triples for the
        ``k_top`` rows the default path would return, in the default path's
        order.

        Exactness argument. The index supplies one number the default path can
        be proven against without: ``threshold``, the ``k_top``-th best overlap
        score of the pool (``index.search(query, top_k=k_top)`` ranks by score
        first, so its last hit carries exactly that score whatever the tie
        order). Every output value and ordering key still comes from the rows
        themselves -- ``keyword_score``, the row's own instant, the invalidation
        factor -- exactly as the default path reads them, so the indexed path
        cannot move a score. What the threshold does is delimit the selection:
        with ``k_top > 0``, a threshold above zero and at least ``k_top`` rows
        at ``keyword_score >= threshold`` with a non-zero factor (the guard
        below), the rows of the default top ``k_top`` all sit at or above the
        threshold -- the ``k_top``-th best hybrid score is at least the
        threshold, and a factor-``0.0`` row's hybrid is ``0.0``, below it -- so
        the default top ``k_top`` is a subset of the selected rows, and the
        stable selection sort under the branch's own key (ordering score, then
        recency with undated rows as ``-inf``, arrival order on equal keys)
        reproduces the default sort's order over that subset. No property of
        how the rows were scored is assumed: a pool of foreign scores simply
        selects through the same threshold, and any pool that cannot clear the
        guard declines.

        Decline rules, each mapping to a case the selection cannot cover:
        ``k_top <= 0`` (the default path's slice semantics stay its own); an
        invalidation factor outside ``{0.0, 1.0}`` (the ordering key would
        differ from the raw score the threshold delimits by); the index module
        being unimportable; a row the index refuses (non-string title/content,
        unhashable id); a non-numeric score (the default path raises in the
        contract funnel, and declining keeps the same error); fewer hits than
        ``k_top`` or fewer selected candidates than ``k_top`` (the tail fill
        then needs the whole pool ordered, which is the default path's exact
        job).

        Lifecycle. The index is built from the eligible rows and cached on the
        retriever under a key of ``(id, title, content)`` per row -- the only
        fields the postings depend on. The cache is a single slot replaced
        whenever the pool content changes; because the key is recomputed from
        the current pool on every search, no entry can outlive its pool, and
        no explicit invalidation exists or is needed. The index is derived
        data and is never persisted.
        """
        if k_top <= 0:
            return None
        for factor in factors:
            if factor != 0.0 and factor != 1.0:
                return None
        try:
            from rhizoma.core.keyword_index import KeywordIndex
        except ImportError:
            return None
        # The pool identity: the posting fields only. Recency fields stay out
        # of the key -- the branch reads instants from the rows itself, and the
        # index never supplies them to this path.
        key = tuple(
            (r.get("id"), r.get("title", ""), r.get("content", ""))
            for r in keyword_results
        )
        cache = self._keyword_index_cache
        if cache is not None and cache[0] == key:
            index = cache[1]
        else:
            try:
                index = KeywordIndex(keyword_results)
            except (TypeError, ValueError):
                return None
            self._keyword_index_cache = (key, index)
        # The k_top best hits carry the threshold as their last score: the
        # partial-selection search is O(hits log k_top), never a full sort.
        top_hits = index.search(query, top_k=k_top)
        if len(top_hits) < k_top:
            return None
        threshold = top_hits[k_top - 1].score
        effs: List[float] = []
        for r in keyword_results:
            raw = r.get("keyword_score")
            try:
                eff = 0.0 if raw is None else float(raw)
            except (TypeError, ValueError):
                # The default path raises here (the contract funnel floats
                # every score); declining keeps the same error.
                return None
            effs.append(eff)
        selected = [
            i
            for i in range(len(keyword_results))
            if effs[i] >= threshold and factors[i] != 0.0
        ]
        if len(selected) < k_top:
            return None
        # Stable selection sort in pool order under the branch's own key: equal
        # keys keep arrival order, dated ties order by recency, exactly as the
        # exhaustive sort restricted to these rows would.
        selected.sort(
            key=lambda i: (
                effs[i],
                instants[i] if instants[i] is not None else float("-inf"),
            ),
            reverse=True,
        )
        return [
            (keyword_results[i], instants[i], factors[i])
            for i in selected[:k_top]
        ]

    @staticmethod
    def _expansion_id_key(row: Mapping[str, Any]) -> Tuple[int, float, str]:
        """The expansion tie-break key: id ascending, never raising.

        Numeric ids compare numerically (``bool`` excluded: it is an ``int``,
        and a row carrying ``True`` as an id is a caller shape this must not
        reinterpret); everything else -- including ``None`` -- compares by its
        string form, so a mixed-type corpus still orders deterministically and
        two rows with equal cosine always rank the same way.
        """
        rid = row.get("id")
        if isinstance(rid, (int, float)) and not isinstance(rid, bool):
            return (0, float(rid), "")
        return (1, 0.0, "" if rid is None else str(rid))

    def _expand_candidate_pool(
        self,
        query: str,
        keyword_results: List[Dict[str, Any]],
        scope_filter: Optional[Dict[str, Any]],
        expansion_corpus: Optional[List[Dict[str, Any]]],
        expansion_limit: Optional[int],
        query_tags: Tuple[str, ...] = (),
    ) -> List[Dict[str, Any]]:
        """The opt-in expansion merge, or *keyword_results* untouched.

        Off unless a corpus is stated and the provider is semantic: a
        ``KeywordProvider``/``None`` provider, a ``None`` corpus or a limit of
        0 or less return the input list exactly. A non-integer
        ``expansion_limit`` raises here, before any work -- a typo must not look
        like a working expansion -- while every provider failure inside (embed
        or cosine raising) degrades to the untouched list, never raising: the
        shipped semantic stages then run on the unexpanded pool and their own
        degradation path keeps the ``degraded_reason`` contract.

        The selection is the documented S13 one: the already-resolved scope
        filter runs on the corpus rows FIRST (a filtered-out row is never
        embedded or scored), ids already present in ``keyword_results`` are
        excluded, the survivors are ranked by cosine against the query --
        corpus contents embedded through the shipped ``EmbeddingStore`` cache
        with ``role="document"``, the query with the shipped query role, so a
        repeated ask is a content-hash cache hit and no new endpoint is
        contacted -- and the top ``expansion_limit`` (default: the retriever's
        ``rerank_depth``) are appended, tie-broken by id ascending. A merged
        row carries exactly ``id``, ``title`` and ``content``: the shipped
        stages read a missing ``keyword_score`` as ``0.0`` and the contract
        funnel fills the frozen defaults, so no result-contract key is invented
        or dropped.
        """
        if expansion_corpus is None:
            return keyword_results
        if self.provider is None or isinstance(self.provider, KeywordProvider):
            return keyword_results
        limit = self.rerank_depth if expansion_limit is None else int(expansion_limit)
        if limit <= 0:
            return keyword_results
        try:
            corpus_rows = list(expansion_corpus)
            if scope_filter is not None:
                # One compile per call (E14/S24): the same decisions as
                # ``scope_matches``, at a constant number of lookups per row.
                compiled_scope = compile_scope_filter(scope_filter)
                corpus_rows = [
                    item for item in corpus_rows
                    if scope_matches(item, scope_filter, compiled=compiled_scope)
                ]
            if query_tags:
                # The deterministic facet filter (perf-040 S3) runs on the
                # corpus rows too: a tagged query never expands with a row the
                # tag subset excludes, exactly like the scope filter above.
                # S5/S4: one precomputed slug pass per pool, byte-identical
                # to the per-row predicate.
                corpus_rows = _filter_pool_by_query_tags(corpus_rows, query_tags)
            existing_ids = {r.get("id") for r in keyword_results}
            candidates = [
                row for row in corpus_rows if row.get("id") not in existing_ids
            ]
            if not candidates:
                return keyword_results

            contents = [row.get("content", "") for row in candidates]
            query_vecs = self.store.vectors(self.provider, [query], role="query")
            if not query_vecs or not query_vecs[0]:
                return keyword_results
            query_vec = query_vecs[0]

            corpus_vecs = self.store.vectors(self.provider, contents, role="document")
            if not corpus_vecs:
                return keyword_results

            # Hoisted norms (ontological-perf T2 / S1): the same expressions
            # as ``_score_candidate_pool``'s, so the bits are identical too.
            # The query norm is computed once per query and each document
            # norm once per pool; the per-pair work is the shared hoisted
            # expression, byte-identical to the shipped per-pair formula.
            query_norm = math.sqrt(sum(a * a for a in query_vec))
            corpus_norms = [
                math.sqrt(sum(b * b for b in vec)) for vec in corpus_vecs
            ]

            scored: List[Tuple[Dict[str, Any], float]] = []
            for i, row in enumerate(candidates):
                vec = corpus_vecs[i] if i < len(corpus_vecs) else []
                if not vec:
                    continue
                scored.append(
                    (row, self._hoisted_cosine_pair(query_vec, query_norm, vec, corpus_norms[i]))
                )
            # Cosine descending, id ascending on ties: one deterministic
            # order for equal scores (see _expansion_id_key). Partial
            # selection (S5/S1): ``heapq.nsmallest`` is documented
            # equivalent to ``sorted(..., key=...)[:limit]`` -- the same
            # key and the same stable order for equal keys -- at
            # O(N log limit) instead of a full O(N log N) sort.
            selected = heapq.nsmallest(
                limit,
                scored,
                key=lambda pair: (-pair[1], self._expansion_id_key(pair[0])),
            )

            merged = [
                {
                    "id": row.get("id"),
                    "title": row.get("title", ""),
                    "content": row.get("content", ""),
                }
                for row, _ in selected
            ]
            return list(keyword_results) + merged
        except Exception:
            # A provider failure during expansion costs the expansion, never
            # the query: the shipped stages run on the unexpanded pool and,
            # if they fail too, their own degradation path answers.
            return keyword_results

    def _explained(self, result: Dict[str, Any], parts: Dict[str, Any]) -> Dict[str, Any]:
        """Attach the explanation to *result*, or return it untouched.

        The single place the flag is consulted for a result shape, so "no key
        unless ``NAN_EXPLAIN=1``" is one branch instead of one per exit path.
        Values are coerced through ``float`` so what a caller serialises is
        always a JSON number, and the key order is ``SCORE_PARTS_FIELDS``'s so
        two runs over the same data produce the same bytes.
        """
        if not self.explain:
            return result
        result[SCORE_PARTS_KEY] = {
            name: float(parts[name]) for name in SCORE_PARTS_FIELDS
        }
        return result

    def smart_search(
        self, 
        query: str, 
        keyword_results: Optional[List[Dict[str, Any]]] = None, 
        top_k: Optional[int] = None,
        scope: Optional[Mapping[str, Any]] = None,
        expansion_corpus: Optional[List[Dict[str, Any]]] = None,
        expansion_limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Enhanced search combining keyword + semantic results.

        ``#tag`` tokens (perf-040 S3) are deterministic facets, parsed out of
        *query* before any ranking stage runs: the tokens are stripped from the
        semantic query text and the pool is restricted to the rows carrying
        every named tag (multiple tags combine with AND), in the same slot as
        the scope filter below -- a filtered-out row never reaches scoring or
        output, and a tag that matches nothing returns ``[]`` without error.
        A query without a ``#tag`` token is untouched, byte for byte.

        ``scope`` (audit S3 / T2) is the optional agent-contextual filter --
        agent, project, user, kind, date window, trust, permissions -- applied
        through ``candidate_store.scope_matches``'s compiled form
        (``compile_scope_filter``) before any ranking stage runs: a
        filtered-out candidate never reaches scoring or output, and a filter
        that excludes everything returns ``[]`` without error. ``None``
        or an empty mapping leaves the behavior unchanged; an unknown
        kind/visibility raises through ``resolve_scope_filter``.

        ``expansion_corpus`` / ``expansion_limit`` (E3 / S13) are the optional
        semantic candidate expansion, off by default: with ``expansion_corpus``
        ``None`` -- or a ``KeywordProvider``/``None`` provider -- or an
        ``expansion_limit`` of 0 or less, the function behaves exactly as it
        did before the arguments existed, byte for byte. With a corpus, a
        semantic provider and a positive limit, the same resolved scope filter
        runs on the corpus rows FIRST (a filtered-out row is never embedded or
        scored, so the corpus cannot leak ids the scope excludes), the corpus
        contents are embedded through the shipped ``EmbeddingStore`` cache with
        ``role="document"`` and the query with the shipped query role, and the
        top ``expansion_limit`` rows by cosine -- excluding ids already present
        in ``keyword_results``, ties broken by id ascending -- are merged into
        the candidate list as rows carrying exactly ``id``, ``title`` and
        ``content`` before the shipped ranking stages run, which stay
        unchanged. The stages read a missing ``keyword_score`` as ``0.0``, so a
        merged row competes on the semantic signal alone; no temporal view is
        carried, so the recency boost is the identity on it; and
        ``_apply_contract_keys`` fills the frozen defaults, so a merged row
        neither invents nor drops a result-contract key. ``expansion_limit``
        ``None`` (the default) uses the retriever's ``rerank_depth`` (20 by
        default); a non-integer value raises loudly, like a scope typo. A
        provider failure during expansion (embed or cosine raising) degrades
        exactly like the shipped semantic degradation path: the unexpanded
        ranking is returned, the shipped ``degraded_reason`` contract holds and
        nothing raises. Cost bound: in the worst case the first call embeds
        ``len(expansion_corpus)`` texts (fewer once ids already in
        ``keyword_results`` are excluded) and every later call is a cache hit
        by content hash; no new endpoint is contacted -- the same provider and
        store the shipped semantic path uses. Empty candidates stay ``[]``:
        expansion augments an existing pool, it never creates a ranking from
        nothing.
        """
        self._total_calls += 1
        k_top = top_k or self.top_k

        # The deterministic TAG facets (perf-040 S3): #tag tokens are parsed
        # out of the query before any ranking stage runs, in the same slot as
        # the scope filter below. The stripped query feeds every semantic
        # stage (embed, rerank), and the key-set filter restricts the pool to
        # the tagged subset -- multiple tags combine with AND -- so a tagged
        # query scans the subset, never the whole pool. A tag-free query comes
        # back as the very same string and this step moves nothing.
        query, query_tags = parse_query_tags(query)
        if query_tags:
            # S5/S4: one precomputed slug pass per pool instead of a per-row
            # re-normalization; same decisions as the per-row predicate,
            # byte-identical.
            keyword_results = _filter_pool_by_query_tags(
                keyword_results or (), query_tags
            )

        # The scope filter runs before the empty check and before every
        # ranking stage: whatever it excludes never reaches scoring, on any
        # branch (keyword fallback, semantic, degraded).
        scope_filter = resolve_scope_filter(scope)
        if scope_filter is not None:
            # One compile per call (E14/S24): the filter's bounds and its
            # instant are resolved once, and every row is matched against the
            # compiled structure -- the same decisions ``scope_matches`` makes,
            # at a constant number of lookups per row instead of a re-parse.
            compiled_scope = compile_scope_filter(scope_filter)
            keyword_results = [
                item for item in (keyword_results or ())
                if scope_matches(item, scope_filter, compiled=compiled_scope)
            ]

        if not keyword_results:
            return []

        # Opt-in semantic candidate expansion (E3 / S13). With the corpus
        # absent the helper returns the list untouched, so the default path is
        # byte-identical; with it present the merged pool feeds the shipped
        # ranking stages below, which stay unchanged. The parsed #tag slugs
        # travel with it: a tagged query never expands with an untagged corpus
        # row (perf-040 S3).
        keyword_results = self._expand_candidate_pool(
            query, keyword_results, scope_filter, expansion_corpus,
            expansion_limit, query_tags
        )

        # If provider is KeywordProvider, we just rank the results (already keyword-scored)
        if isinstance(self.provider, KeywordProvider):
            # Abstention on zero-overlap queries (T30, measured in
            # bench/memory_eval.py's abstention slice): when every *scored*
            # candidate has no lexical overlap with the query, the best keyword
            # score is 0.0 -- the same "lexical signal is not conclusive"
            # threshold ``gating.should_use_semantics`` uses (``top_score <=
            # 0.0``). This branch used to return up to ``top_k`` rows, all
            # scored 0.0, serving confident-looking junk; it now abstains and
            # returns []. The rule reads the raw keyword score (the ordering
            # signal before the opt-in invalidation multiplier, matching the
            # gating threshold) and counts *scored* candidates only: a row that
            # presents no numeric ``keyword_score`` carries no lexical
            # measurement to judge, so a pool with no scored rows keeps the
            # previous output instead of abstaining. It runs after the scope
            # filter above so scope semantics are unchanged, and never touches
            # positive-score ordering, tie-break or the result contract.
            scored = []
            for r in keyword_results:
                raw = r.get("keyword_score")
                if raw is None:
                    continue
                try:
                    scored.append(float(raw))
                except (TypeError, ValueError):
                    continue
            if scored and max(scored) <= 0.0:
                return []
            # Bi-temporal invalidation (opt-in), the same stage and the same
            # multiplier the semantic branch runs: an invalidated memory is
            # scored 0.0 and stays in the pool, never filtered out. With
            # ``invalidations=None`` (the default) the factor is 1.0 for every
            # candidate and this step moves nothing.
            invalidation_factors = [1.0] * len(keyword_results)
            if self.invalidations is not None:
                invalidation_factors = list(
                    self.invalidations.factors(
                        [
                            {"id": r.get("id"), "content": r.get("content", "")}
                            for r in keyword_results
                        ]
                    )
                )
            # The tie-break instants, read from the rows before the contract
            # funnel strips the temporal view: ``None`` when the row carries no
            # usable instant, which keeps the previous arrival order.
            instants = [_row_instant(r) for r in keyword_results]

            # The opt-in indexed fast path (P3b integration). It engages only
            # for pools it can verify as exact-index-shaped and returns the
            # rows the default path would return, in the default path's order;
            # on any decline it returns ``None`` and the loop below runs
            # untouched, which is the shipped path byte for byte.
            if self.keyword_index:
                selected = self._indexed_keyword_selection(
                    query, keyword_results, instants, invalidation_factors, k_top
                )
                if selected is not None:
                    ranked = [
                        (self._keyword_result_row(r, factor), instant)
                        for r, instant, factor in selected
                    ]
                    # The same stable sort the exhaustive path runs -- over the
                    # selected rows it is order-preserving, so the output is the
                    # default path's output, keys included.
                    ranked.sort(key=self._keyword_order_key, reverse=True)
                    return [new_r for new_r, _ in ranked[:k_top]]

            # The ordering key per row, and the contract funnel's numeric
            # conversion run here for the same reason the shipped path ran it
            # per row before selection: a non-numeric score must raise inside
            # the try below -- so the degradation handler owns it -- exactly
            # where the per-row construction raised. The selection key carries
            # the recency tie-break and the arrival position, so the partial
            # top-k reproduces the stable sort's order exactly: the keyword
            # score itself while the invalidation stage is off, which is the
            # default, and on ties the more recent record leads (the measured
            # failure was a superseded fact beating its current replacement on
            # a tie because stable arrival order won). Rows without a usable
            # instant sort as ``-inf``: among themselves they keep the previous
            # arrival order, and a dated row outranks an undated one on a tie.
            # The result dicts are built only for the selected rows (E14/S24):
            # the pool scan is the key scan plus a partial selection, not a
            # dict per row and a full-pool sort.
            keyword_decorated: List[Tuple[float, float, int]] = []
            for position, (r, factor) in enumerate(
                zip(keyword_results, invalidation_factors)
            ):
                for key in _NUMERIC_RESULT_KEYS:
                    if key in r:
                        float(r[key])
                score = float(r["keyword_score"]) if "keyword_score" in r else 0.0
                instant = instants[position]
                keyword_decorated.append((
                    score * factor,
                    instant if instant is not None else float("-inf"),
                    -position,
                ))

            take = _selection_take(k_top, len(keyword_results))
            selected = heapq.nlargest(
                take, range(len(keyword_decorated)), key=keyword_decorated.__getitem__
            )
            return [
                self._keyword_result_row(
                    keyword_results[position], invalidation_factors[position]
                )
                for position in selected
            ]

        # Attempt semantic enhancement
        try:
            contents = [r.get("content", "") for r in keyword_results]
            if not contents:
                return [self._apply_contract_keys(r) for r in keyword_results]

            # 1. Embed query and docs. The roles are stated, not implied: the
            # query carries the task (and therefore the query-side instruction
            # when one is configured), the candidates carry content. Annotating
            # the documents too would erase the asymmetry the instruction exists
            # to create.
            query_vecs = self.store.vectors(self.provider, [query], role="query")
            if not query_vecs:
                return [self._apply_contract_keys(r) for r in keyword_results]
            query_vec = query_vecs[0]

            doc_vecs = self.store.vectors(self.provider, contents, role="document")
            if not doc_vecs:
                return [self._apply_contract_keys(r) for r in keyword_results]

            # 2. Rerank only the HEAD of the first stage, chosen by first-stage
            # relevance. Selecting `range(rerank_depth)` reranked the first N in
            # arrival order: with 70 candidates every document past that window was
            # pinned at rerank 0.0 no matter how relevant, which silently penalised
            # most of the corpus and cost ~0.4 recall@1 against the same fusion
            # computed over the full pool.
            keyword_scores = [float(r.get("keyword_score", 0.0)) for r in keyword_results]
            # The semantic scoring loop (E15/S25): the same per-pool cosine
            # scan the shipped path ran, behind the ``RHIZOMA_PARALLEL_SCORING``
            # switch -- sequential and byte-identical unless asked otherwise.
            # The opt-in IVF ANN (perf-040 T4 / S4) sits in front of it: with
            # the flag off (the default) this is the shipped call, byte for
            # byte; on and above the pool threshold it scores through the
            # index, disclosing what it scanned in ``ann_last_diagnostics``.
            semantic_scores = self._semantic_pool_scores(
                query_vec, doc_vecs, len(keyword_results)
            )
            prelim = [0.5 * k + 0.5 * s for k, s in zip(keyword_scores, semantic_scores)]
            depth = max(1, min(len(contents), int(self.rerank_depth)))
            # Partial selection for the rerank window (E14/S24): the top
            # *depth* by prelim, ties in arrival order -- the decorated key
            # makes the selection's tie-break the stable sort's own, at O(n log
            # depth) instead of a full-pool sort. The window contents and their
            # order are identical, so the rerank map and every score below are.
            subset_indices = heapq.nlargest(
                depth, range(len(prelim)), key=lambda i: (prelim[i], -i)
            )

            rerank_map: Dict[int, float] = {}
            subset_contents = [contents[i] for i in subset_indices]
            if subset_contents:
                # The one ranking rerank in the module. It goes through the
                # score cache: the endpoint can only move a number by being
                # asked a different question, and every such difference is in
                # the key (endpoint, model, query, every document's content).
                # The cache is asked with the *engine*, never with the provider
                # directly: with reranker="provider" the two are the same object,
                # so nothing changes; with "maxsim" the engine states its own
                # rerank_fingerprint() and a provider's cached score can never be
                # replayed as a MaxSim score.
                rerank_results = self.rerank_store.scores(
                    self.rerank_engine, query, subset_contents
                )
                for item in rerank_results:
                    rerank_map[subset_indices[item["index"]]] = item["score"]

            rerank_scores = [rerank_map.get(i, 0.0) for i in range(len(keyword_results))]

            # 4. Fusion
            fusion_scores = self.fusion.fuse(keyword_scores, semantic_scores, rerank_scores)

            # 5. Apply Memory Factors and compute boosted hybrid scores.
            # One instant for the whole search, resolved before the loop: reading
            # the clock per item decayed two candidates of the same query against
            # two different times, so nothing about the ordering was reproducible.
            # boost() reads the projected ``_temporal`` view (updated_at first,
            # created_at second) that EngramSource put on the candidate; that view
            # is stripped again by _apply_contract_keys below.
            now = self.memory_factors.now()
            # Bi-temporal invalidation (opt-in): one sidecar read for the whole
            # search, resolved here and multiplied into the same score the boost
            # already scales. An invalidated memory scores 0.0 and stays in the
            # pool — the card's rule, and the reason nothing grows a result key.
            # With invalidations=None the multiplier is 1.0 for every candidate
            # and this step moves nothing.
            invalidation_factors = [1.0] * len(keyword_results)
            if self.invalidations is not None:
                invalidation_factors = list(
                    self.invalidations.factors(
                        [
                            {"id": r.get("id"), "content": r.get("content", "")}
                            for r in keyword_results
                        ]
                    )
                )
            # One pass per row instead of two (T2): the boost/invalidation
            # product and the dedup view are built in the same loop -- the view
            # reads the boosted score, and this loop is its only producer. The
            # arithmetic order is untouched (fusion * boost * invalidation), so
            # every score stays bit-identical; with dedup=None (the default) the
            # view list is never built and the loop body is what it was.
            boosted_scores = []
            memory_boosts = []
            dedup_views = None if self.dedup is None else []
            for i, r in enumerate(keyword_results):
                boost = self.memory_factors.boost(r, now=now)
                memory_boosts.append(boost)
                boosted = fusion_scores[i] * boost * invalidation_factors[i]
                boosted_scores.append(boosted)
                if dedup_views is not None:
                    dedup_views.append(
                        {
                            "id": r.get("id"),
                            "content": r.get("content", ""),
                            "hybrid_score": boosted,
                        }
                    )

            # 6. Candidate deduplication (opt-in), after fusion and before tiers:
            # two paraphrases of one memory must not occupy two slots of top_k,
            # and the tier distribution must describe the pool that is returned.
            # With dedup=None the survivor list is the whole pool, so this step
            # moves nothing on the default path.
            survivor_indices = list(range(len(keyword_results)))
            if dedup_views is not None:
                survivor_indices = list(self.dedup.keep_indices(dedup_views))

            # 7. Tiers, over the surviving pool only.
            survivor_tiers = tiers([boosted_scores[i] for i in survivor_indices])

            # 8. The ordering key per survivor plus the contract funnel's
            # numeric conversion, before selection: a junk numeric key anywhere
            # in the pool still degrades exactly where the shipped path
            # degraded (the guard raises inside the try, the degradation handler
            # below floats the keyword score and raises as before). The
            # decorated key's arrival position reproduces the stable sort's
            # tie-break exactly, and the result dicts are built only for the
            # selected rows (E14/S24).
            survivor_decorated: List[Tuple[float, int]] = []
            for position, i in enumerate(survivor_indices):
                r = keyword_results[i]
                for key in _NUMERIC_RESULT_KEYS:
                    if key in r:
                        float(r[key])
                survivor_decorated.append((boosted_scores[i], -position))

            take = _selection_take(k_top, len(survivor_indices))
            selected = heapq.nlargest(
                take, range(len(survivor_decorated)), key=survivor_decorated.__getitem__
            )

            enhanced_results = []
            for position in selected:
                i = survivor_indices[position]
                r = keyword_results[i]
                new_r = self._apply_contract_keys(r)
                new_r["provider"] = self.provider.name()
                new_r["semantic_score"] = semantic_scores[i]
                new_r["rerank_score"] = rerank_scores[i]
                # hybrid_score is the documented ordering key and equals fusion_score;
                # keeping the raw fusion here made the two diverge whenever
                # MemoryFactors applied a boost.
                new_r["fusion_score"] = boosted_scores[i]
                new_r["hybrid_score"] = boosted_scores[i]
                new_r["tier"] = survivor_tiers[position]
                # The components, read from the lists the stages above filled:
                # nothing is recomputed, so an explanation cannot disagree with
                # the number it explains.
                new_r = self._explained(new_r, {
                    "keyword": keyword_scores[i],
                    "semantic": semantic_scores[i],
                    "rerank": rerank_scores[i],
                    "fusion": fusion_scores[i],
                    "memory_boost": memory_boosts[i],
                    "invalidation": invalidation_factors[i],
                    "hybrid": boosted_scores[i],
                })
                enhanced_results.append(new_r)

            return enhanced_results

        except Exception as e:
            if self.strict:
                # Strict mode: the caller must learn that nothing ranked. The
                # original exception is re-raised untouched, so the message that
                # names the missing variable (``missing_credential_message``)
                # reaches whoever has to fix it instead of being flattened into a
                # ``degraded_reason`` type name.
                raise
            self._degraded_count += 1
            degraded = []
            for r in keyword_results:
                new_r = self._apply_contract_keys({
                    **r,
                    "provider": self.provider.name(),
                    "tier": "keyword",
                    "semantic_score": 0.0,
                    "rerank_score": 0.0,
                    "hybrid_score": float(r.get("keyword_score", 0.0)),
                    "degraded_reason": type(e).__name__,
                })
                # A degraded result is still a result, and the stage it never
                # reached is the reason its score is the keyword score: the
                # explanation states the identity multipliers rather than
                # leaving the reader to infer them from a missing key.
                degraded.append(self._explained(new_r, {
                    "keyword": new_r["keyword_score"],
                    "semantic": 0.0,
                    "rerank": 0.0,
                    "fusion": new_r["hybrid_score"],
                    "memory_boost": 1.0,
                    "invalidation": 1.0,
                    "hybrid": new_r["hybrid_score"],
                }))
            return degraded

    # The closed reason vocabulary find_related() reports. Anything outside it
    # would make the log unqueryable, so new branches must reuse a name here.
    RELATED_REASONS = (
        "content_unresolved",
        "keyword_provider",
        "no_candidates",
        "no_corpus_content",
        "empty_target_embedding",
        "empty_corpus_embedding",
        "only_self",
        "provider_error",
        # A caller asking for zero results is an explainable empty, never a
        # provider failure: nothing was attempted, so nothing can have broken.
        "top_k_zero",
    )

    def _empty(
        self, reason: str, error_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Record *why* find_related() is returning nothing, then return [].

        The reason vocabulary is closed: a name outside ``RELATED_REASONS``
        would make the log unqueryable, so inventing one is a programming error
        that fails loudly here instead of becoming a silently new log value.
        """
        if reason not in self.RELATED_REASONS:
            raise ValueError(
                f"unknown find_related empty reason {reason!r}; "
                f"expected one of {', '.join(self.RELATED_REASONS)}"
            )
        self.related_diagnostics["reason"] = reason
        if error_type is not None:
            # The type name identifies the failure; the message may carry
            # endpoints, payloads or credentials and must never be stored.
            self.related_diagnostics["error_type"] = error_type
        return []

    def find_related(
        self, 
        obs_id: int, 
        content: Optional[str] = None, 
        corpus: Optional[List[Dict[str, Any]]] = None, 
        top_k: int = 5,
        scope: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Auto-discover semantically related memories.

        Every exit path leaves ``related_diagnostics`` filled (see
        ``_empty``), so a caller can record *why* the result was empty
        instead of guessing. The return contract is unchanged: an empty list.

        ``scope`` (audit S3 / T2) filters *corpus* -- the caller's rows and,
        on the tool path, the pool the transport resolved from the candidate
        source -- through ``candidate_store.scope_matches``'s compiled form
        before any embedding or similarity is computed: a filtered-out
        candidate never reaches scoring or output, and a filter that excludes
        everything is the explainable ``no_candidates`` empty, never an error.
        ``None`` or an empty mapping leaves the behavior unchanged.
        """
        scope_filter = resolve_scope_filter(scope)
        if scope_filter is not None:
            # One compile per call (E14/S24): the same decisions as
            # ``scope_matches``, at a constant number of lookups per row.
            compiled_scope = compile_scope_filter(scope_filter)
            corpus = [
                item for item in (corpus or ())
                if scope_matches(item, scope_filter, compiled=compiled_scope)
            ]

        self.related_diagnostics = {
            "reason": None,
            "n_corpus": len(corpus) if corpus else 0,
            "provider_called": False,
        }

        # A width below 1 is a caller choice, decided before any provider is
        # touched: reporting it as provider_error invented a failure that never
        # happened and hid the real reason from the telemetry log.
        if top_k < 1:
            return self._empty("top_k_zero")

        # A KeywordProvider can never rank a semantic neighbourhood, and there
        # is nothing to embed without content: both are structural, not failures.
        if isinstance(self.provider, KeywordProvider):
            return self._empty("keyword_provider")
        if content is None:
            return self._empty("content_unresolved")

        try:
            # Past this point a provider call is attempted, successful or not.
            self.related_diagnostics["provider_called"] = True
            # What the caller is looking *for*: a query, so it gets the task
            # instruction, while the corpus below stays documents.
            target_vecs = self.store.vectors(self.provider, [content], role="query")
            if not target_vecs or not target_vecs[0]:
                return self._empty("empty_target_embedding")
            target_vec = target_vecs[0]

            corpus_contents = [r.get("content", "") for r in corpus] if corpus else []
            if not corpus_contents:
                return self._empty("no_candidates")
            if not any(corpus_contents):
                return self._empty("no_corpus_content")

            corpus_vecs = self.store.vectors(
                self.provider, corpus_contents, role="document"
            )
            # An all-empty corpus embedding ranks nothing: reporting it as a
            # neighbourhood of 0.0 similarities would invent a result.
            if not corpus_vecs or all(not vec for vec in corpus_vecs):
                return self._empty("empty_corpus_embedding")

            # The semantic scan (ontological-perf T2 / S1): the same hoisted-
            # norm cosine the candidate pool scores with -- byte-identical to
            # the shipped per-pair formula -- behind the opt-in IVF ANN gate:
            # with the flag off (the default) this is the exact scan, byte for
            # byte; on and above the pool threshold it scores through the
            # index, disclosing what it scanned in ``ann_last_diagnostics``.
            # Unmeasured rows keep 0.0, disclosed, never hidden.
            sims = self._semantic_pool_scores(
                target_vec, corpus_vecs, len(corpus_vecs)
            )

            related = []
            for i, r in enumerate(corpus):
                if r.get("id") == obs_id:
                    continue
                
                related.append({
                    "id": r.get("id"),
                    "title": r.get("title", ""),
                    "content": r.get("content", ""),
                    "similarity": sims[i]
                })

            if not related:
                # Every candidate was the observation itself.
                return self._empty("only_self")

            # Partial selection (S5/S1): ``heapq.nlargest`` is documented
            # equivalent to ``sorted(..., key=..., reverse=True)[:top_k]``
            # -- the same key and the same stable order for equal
            # similarities -- at O(N log top_k) instead of a full
            # O(N log N) sort. The pool the relationship hop reads stays
            # the full candidate list, so its by-id lookup sees exactly
            # the rows it saw before.
            direct = heapq.nlargest(
                top_k, related, key=lambda x: x["similarity"]
            )
            # One budgeted hop from the direct neighbours (T17 / P2-15). With
            # ``relationships=None`` this returns [] and the result is exactly
            # the direct neighbourhood, key for key.
            return direct + self._expand_related(direct, related)

        except Exception as e:
            return self._empty("provider_error", type(e).__name__)

    def _expand_related(
        self, direct: List[Dict[str, Any]], pool: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """The additions one relationship hop allows, appended after *direct*.

        The budget is §5.5's: ``weight >= 0.5``, ``EXPANSION_PER_FACT`` additions
        per direct fact, ``EXPANSION_TOTAL_FACTOR * len(direct)`` in total and a
        single hop — the adjacency read is asked for the direct ids only, so what
        it adds is never expanded again. An addition keeps the four keys
        ``find_related`` already returns: its ``similarity`` is the one the stage
        above computed for it, nothing is invented, and the attribution the design
        would attach as ``expansion_source`` travels in
        ``related_diagnostics["expansion"]`` instead, because the result dictionary
        is a frozen contract (§5.8).

        A neighbour missing from *pool* is skipped — ``find_related`` has no row
        store, so a relation to a memory it was not given cannot be followed.
        Every failure of the layer is recorded and swallowed (§5.9): the direct
        neighbourhood is still a complete answer.
        """
        if self.relationships is None or not direct:
            return []

        facts = [item.get("id") for item in direct if item.get("id") is not None]
        try:
            expansion = self.relationships.expand(facts)
        except Exception as e:
            # A damaged sidecar costs an expansion, never the query.
            self.related_diagnostics["expansion"] = {
                "facts": len(facts),
                "candidates": 0,
                "added": 0,
                "error_type": type(e).__name__,
            }
            return []

        direct_ids = set(facts)
        by_id = {item.get("id"): item for item in pool}
        added: List[Dict[str, Any]] = []
        for relation in getattr(expansion, "added", ()) or ():
            if relation.dst_id in direct_ids:
                continue
            item = by_id.get(relation.dst_id)
            if item is None:
                continue
            added.append(item)

        self.related_diagnostics["expansion"] = {
            "facts": len(facts),
            "candidates": len(getattr(expansion, "candidates", ()) or ()),
            "added": len(added),
            "per_fact": EXPANSION_PER_FACT,
            "total": EXPANSION_TOTAL_FACTOR * len(facts),
            "min_weight": EXPANSION_MIN_WEIGHT,
        }
        return added

    def stats(self) -> Dict[str, Any]:
        return {
            "total_calls": self._total_calls,
            "degraded_count": self._degraded_count,
            "degradation_rate": self._degraded_count / self._total_calls if self._total_calls > 0 else 0.0
        }


# The T1 rebrand alias: ``RhizomaCore`` names the same engine the legacy
# ``smart_retrieval`` module shipped as ``SmartRetrieval``. The class name stays
# importable under both names (S4).
RhizomaCore = SmartRetrieval
