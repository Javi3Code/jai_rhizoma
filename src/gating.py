"""Gating: is the lexical signal enough, and the explicit plan that says so.

Two layers, deliberately separate:

1. ``should_use_semantics`` — the pure gate. Given the keyword scores of one
   candidate pool it answers "is the lexical signal conclusive?". No state, no
   environment, no clock. Its signature has not moved since it was written and
   ``GatedFusion`` still calls it exactly like before.
2. ``decide_plan`` / ``plan_for_strategy`` — the explicit, deterministic plan.
   Same fact, but a named decision: a ``RetrievalPlan`` with a rule id, a
   strategy, the fusion that strategy means and why it was chosen. Before this
   layer the only decision in the tree was a wrapper a fusion happened to be, so
   nothing could be logged, compared or ablated.

The default is unchanged: no setting means ``weighted``, and ``gated`` is a
strategy this module can name (T6 / P0-4) rather than a hidden default.

Rule table: docs/architecture-evolution/ADAPTIVE_RETRIEVAL.md §3, ``R0``..``R8``,
first true rule wins and a later rule never reopens an earlier decision. The
thresholds are the document's initial values, not measured truths.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# The gate's thresholds. Public because a caller may want the same numbers the
# gate uses, and because a threshold in a function body is not auditable.
DEFAULT_MIN_MARGIN: float = 0.1
DEFAULT_MIN_TOP_SCORE: float = 0.1


def should_use_semantics(
    keyword_scores: List[float], 
    min_margin: float = 0.1, 
    min_top_score: float = 0.1
) -> bool:
    """
    Determines if semantic search should be fused with keyword results.
    
    The decision is based on the confidence of the keyword signal:
    If there is a clear winner (high top score and significant margin 
    over the rest), we stick to keyword order.
    If the distribution is flat or scores are low, we open the gate for semantics.
    """
    if not keyword_scores:
        return True

    top_score = max(keyword_scores)
    
    if top_score <= 0.0:
        return True

    if len(keyword_scores) <= 1:
        return False

    # Calculate margin: top_score - mean(all_others)
    sum_others = sum(keyword_scores) - top_score
    mean_others = sum_others / (len(keyword_scores) - 1)
    
    margin = top_score - mean_others
    
    # Rule: Use semantics if (top_score is low) OR (margin is low)
    # We want to stick to keyword if (top_score is high) AND (margin is high).
    is_confident = (top_score >= min_top_score) and (margin >= min_margin)
    
    return not is_confident


# --- strategies the plan can name ------------------------------------------
# The document's strategy vocabulary. ``Gated`` is this repository's addition:
# the measured-and-rejected wrapper, kept selectable and never a default.

STRATEGY_KEYWORD_ONLY = "KeywordOnly"
STRATEGY_HYBRID_WEIGHTED = "HybridWeighted"
STRATEGY_RRF = "RRF"
STRATEGY_TEMPORAL_RERANK = "TemporalRerank"
STRATEGY_GRAPH_EXPANSION = "GraphExpansion"
STRATEGY_CANDIDATE_EXPANSION = "CandidateExpansion"
STRATEGY_GATED = "Gated"

# The names the environment accepts. ``weighted`` is the shipped default; the
# other three are strategies the plan can decide on and an operator can force.
DEFAULT_STRATEGY: str = "weighted"
STRATEGY_CHOICES: Tuple[str, ...] = ("weighted", "rrf", "gated", "keyword")

# The rule ids the table defines, plus the id an explicitly configured strategy
# gets: no rule fired, the environment named the strategy.
ROUTER_RULE_IDS: Tuple[str, ...] = (
    "R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8",
)
EXPLICIT_RULE_ID: str = "explicit"

# Closed vocabulary for ``RetrievalPlan.fallback_reason``. A name outside it
# would make the log unqueryable, so a new branch reuses one of these or adds
# itself here first. The graph name is the document's own (§7).
ROUTER_REASONS: Tuple[str, ...] = (
    "graph_provider_unavailable",
)

# The retriever's own default (``SmartRetrieval(rerank_depth=20)``), restated
# here only so a plan can carry the depth it was decided for.
DEFAULT_RERANK_DEPTH: int = 20

# The plan's thresholds, as the document states them (§3 table).
PARAPHRASE_IDENTIFIER_MAX: float = 0.3
PARAPHRASE_DEFINITION_MIN: float = 0.6
AMBIGUITY_MIN: float = 0.5
WIDE_WINDOW_MIN_TOP_K: int = 20


@dataclass(frozen=True)
class RetrievalPlan:
    """One decision, serialisable and comparable.

    ``strategy`` is the decision after degradation (a ``GraphExpansion`` request
    with no graph reports ``HybridWeighted`` and says why), ``fusion_strategy``
    is the name the transport turns into a fusion, and ``fusion_name`` is what
    that fusion prints — so a log line cannot drift from the object it built.

    The cost estimates are ``None`` on purpose: no latency prior is wired into
    this decision, and an invented number in a plan is worse than an absent one.
    What is measured lives in the benchmark artifacts, not in this dataclass.
    """

    strategy: str
    fusion_strategy: str
    fusion_name: str
    rerank_depth: int
    top_k: int
    estimated_calls: Optional[int]
    estimated_latency_ms: Optional[float]
    allow_candidate_expansion: bool
    rule_id: str
    fallback_reason: Optional[str]


@dataclass(frozen=True)
class _Enactment:
    """What a strategy means here: the fusion, the flag, and any degradation."""

    fusion: str
    allow_candidate_expansion: bool = False
    fallback_reason: Optional[str] = None
    fallback_strategy: Optional[str] = None


# Strategies this build can enact. ``TemporalRerank`` needs no fusion swap: the
# recency boost runs on every path already. ``GraphExpansion`` has no provider in
# the tree, so it degrades to the measured floor and says so (§7).
_ENACTMENTS: Dict[str, _Enactment] = {
    STRATEGY_KEYWORD_ONLY: _Enactment("keyword"),
    STRATEGY_HYBRID_WEIGHTED: _Enactment("weighted"),
    STRATEGY_RRF: _Enactment("rrf"),
    STRATEGY_TEMPORAL_RERANK: _Enactment("weighted"),
    STRATEGY_CANDIDATE_EXPANSION: _Enactment("weighted", allow_candidate_expansion=True),
    STRATEGY_GRAPH_EXPANSION: _Enactment(
        "weighted",
        fallback_reason="graph_provider_unavailable",
        fallback_strategy=STRATEGY_HYBRID_WEIGHTED,
    ),
    STRATEGY_GATED: _Enactment("gated"),
}

# Which plan strategy an explicitly configured name means.
_EXPLICIT_STRATEGIES: Dict[str, str] = {
    "weighted": STRATEGY_HYBRID_WEIGHTED,
    "rrf": STRATEGY_RRF,
    "gated": STRATEGY_GATED,
    "keyword": STRATEGY_KEYWORD_ONLY,
}


def _read(features: Any, key: str, default: Any) -> Any:
    """Read one feature from a mapping or from an object with attributes.

    T6's callers pass a mapping; the query analyser of a later unit passes its
    ``QueryFeatures`` dataclass. One reader keeps the rules table from growing
    two access paths.
    """
    if features is None:
        return default
    if isinstance(features, Mapping):
        value = features.get(key, default)
    else:
        value = getattr(features, key, default)
    return default if value is None else value


def _flag(features: Any, key: str, default: bool) -> bool:
    return bool(_read(features, key, default))


def _number(features: Any, key: str, default: float = 0.0) -> float:
    try:
        return float(_read(features, key, default))
    except (TypeError, ValueError):
        return default


def _cues(features: Any, key: str) -> Sequence[Any]:
    value = _read(features, key, ())
    if value is None or value is False:
        return ()
    if isinstance(value, str):
        # A single cue named as a string is one cue, not a string of characters.
        return (value,) if value else ()
    try:
        return tuple(value)
    except TypeError:
        return ()


@dataclass(frozen=True)
class RouterRule:
    """One row of the table: id, strategy, threshold and its condition."""

    rule_id: str
    strategy: str
    threshold: str
    matches: Callable[[Any, int], bool]


# First true rule wins; ``R8`` is the catch-all floor. Order is the document's,
# and it is the contract: R7 (wide window) only decides when nothing else did.
ROUTER_RULES: Tuple[RouterRule, ...] = (
    RouterRule(
        "R0",
        STRATEGY_KEYWORD_ONLY,
        "no semantic provider available",
        lambda features, top_k: not _flag(features, "has_provider", True),
    ),
    RouterRule(
        "R1",
        STRATEGY_KEYWORD_ONLY,
        f"identifier and paraphrase_score < {PARAPHRASE_IDENTIFIER_MAX}",
        lambda features, top_k: _flag(features, "has_identifier", False)
        and _number(features, "paraphrase_score") < PARAPHRASE_IDENTIFIER_MAX,
    ),
    RouterRule(
        "R2",
        STRATEGY_TEMPORAL_RERANK,
        "at least one temporal cue and timestamp metadata",
        lambda features, top_k: bool(_cues(features, "temporal_cues"))
        and _flag(features, "has_timestamp", False),
    ),
    RouterRule(
        "R3",
        STRATEGY_GRAPH_EXPANSION,
        "at least one relational cue and a graph provider",
        lambda features, top_k: bool(_cues(features, "relational_cues"))
        and _flag(features, "has_graph", False),
    ),
    RouterRule(
        "R4",
        STRATEGY_CANDIDATE_EXPANSION,
        "at least one breadth cue",
        lambda features, top_k: bool(_cues(features, "breadth_cues")),
    ),
    RouterRule(
        "R5",
        STRATEGY_HYBRID_WEIGHTED,
        f"paraphrase_score >= {PARAPHRASE_DEFINITION_MIN}",
        lambda features, top_k: _number(features, "paraphrase_score")
        >= PARAPHRASE_DEFINITION_MIN,
    ),
    RouterRule(
        "R6",
        STRATEGY_HYBRID_WEIGHTED,
        f"ambiguity >= {AMBIGUITY_MIN}",
        lambda features, top_k: _number(features, "ambiguity") >= AMBIGUITY_MIN,
    ),
    RouterRule(
        "R7",
        STRATEGY_RRF,
        f"top_k >= {WIDE_WINDOW_MIN_TOP_K}",
        lambda features, top_k: int(top_k or 0) >= WIDE_WINDOW_MIN_TOP_K,
    ),
    RouterRule(
        "R8",
        STRATEGY_HYBRID_WEIGHTED,
        "no earlier rule matched",
        lambda features, top_k: True,
    ),
)

def _fusion_name(fusion_strategy: str) -> str:
    """The name the fusion for *fusion_strategy* prints.

    Imported lazily because ``fusion`` imports this module: the name has to come
    from the object itself, or a plan could announce a fusion it did not build.
    """
    from fusion import GatedFusion, KeywordOnlyFusion, RRFFusion, WeightedFusion

    builders = {
        "weighted": WeightedFusion,
        "rrf": RRFFusion,
        "keyword": KeywordOnlyFusion,
        "gated": lambda: GatedFusion(RRFFusion()),
    }
    if fusion_strategy not in builders:
        raise ValueError(
            f"unknown plan fusion {fusion_strategy!r}; expected "
            + " | ".join(sorted(builders))
        )
    return builders[fusion_strategy]().name()


def _plan(
    strategy: str,
    top_k: int,
    rerank_depth: int,
    rule_id: str,
) -> RetrievalPlan:
    """Enact one strategy: degrade where this build cannot, and say why."""
    if strategy not in _ENACTMENTS:
        raise ValueError(
            f"unknown plan strategy {strategy!r}; expected "
            + " | ".join(sorted(_ENACTMENTS))
        )
    enactment = _ENACTMENTS[strategy]
    reported = enactment.fallback_strategy or strategy
    reason = enactment.fallback_reason
    if reason is not None and reason not in ROUTER_REASONS:
        raise ValueError(
            f"unknown fallback reason {reason!r}; expected one of "
            + " | ".join(ROUTER_REASONS)
        )
    return RetrievalPlan(
        strategy=reported,
        fusion_strategy=enactment.fusion,
        fusion_name=_fusion_name(enactment.fusion),
        rerank_depth=int(rerank_depth),
        top_k=int(top_k),
        estimated_calls=None,
        estimated_latency_ms=None,
        allow_candidate_expansion=enactment.allow_candidate_expansion,
        rule_id=rule_id,
        fallback_reason=reason,
    )


def decide_plan(
    features: Any,
    top_k: int,
    rerank_depth: int = DEFAULT_RERANK_DEPTH,
) -> RetrievalPlan:
    """The first true rule of ``ROUTER_RULES`` decides the whole plan.

    Deterministic by construction: same features and same ``top_k`` mean the
    same plan, because nothing here reads the clock, the environment or a
    network. ``features`` is a mapping of the query analyser's signals
    (``has_provider``, ``has_identifier``, ``paraphrase_score``,
    ``temporal_cues``, ``has_timestamp``, ``relational_cues``, ``has_graph``,
    ``breadth_cues``, ``ambiguity``); anything absent is the conservative
    default, so an empty mapping is a decision too — ``R8``.
    """
    for rule in ROUTER_RULES:
        if rule.matches(features, top_k):
            return _plan(rule.strategy, top_k, rerank_depth, rule.rule_id)
    # R8 is the catch-all, so this line is unreachable while the table holds one.
    raise ValueError("ROUTER_RULES has no catch-all rule")


def normalize_strategy(value: str, variable: str = "NAN_STRATEGY") -> str:
    """One accepted strategy name, or a loud error naming the variable.

    A silent fallback would make the setting a lie and the run unreproducible,
    which is the rule the cache and pool settings already follow.
    """
    name = str(value or "").strip()
    if name not in STRATEGY_CHOICES:
        raise ValueError(
            f"unknown {variable}={value!r}; expected " + " | ".join(STRATEGY_CHOICES)
        )
    return name


def resolve_strategy(env: Mapping[str, str]) -> str:
    """The strategy the environment asks for.

    ``NAN_STRATEGY`` is the plan's own setting and wins. ``NAN_FUSION`` is the
    pre-T6 spelling and stays honoured, so an existing deployment keeps its exact
    behaviour; unset means the shipped default, ``weighted``.
    """
    requested = (env.get("NAN_STRATEGY") or "").strip()
    if requested:
        return normalize_strategy(requested, "NAN_STRATEGY")
    legacy = (env.get("NAN_FUSION") or "").strip()
    if legacy:
        return normalize_strategy(legacy, "NAN_FUSION")
    return DEFAULT_STRATEGY


def plan_for_strategy(
    strategy: str,
    top_k: int,
    rerank_depth: int = DEFAULT_RERANK_DEPTH,
) -> RetrievalPlan:
    """The plan an explicitly configured strategy means.

    No rule fires here: the environment named the strategy, so the plan carries
    ``EXPLICIT_RULE_ID``. ``gated`` is reachable this way only — never by default.
    """
    name = normalize_strategy(strategy, "NAN_STRATEGY")
    return _plan(_EXPLICIT_STRATEGIES[name], top_k, rerank_depth, EXPLICIT_RULE_ID)
