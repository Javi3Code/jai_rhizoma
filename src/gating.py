"""Flat shim: ``gating`` moved to ``rhizoma.core.gating`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import gating`` /
``from gating import ...`` keeps working, unchanged.
"""

from rhizoma.core import gating as _gating_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_gating_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_gating_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from gating import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "AMBIGUITY_MIN", "AdaptiveRouter", "Any", "Callable",
    "DEFAULT_MIN_MARGIN", "DEFAULT_MIN_TOP_SCORE",
    "DEFAULT_RERANK_DEPTH", "DEFAULT_ROUTER", "DEFAULT_STRATEGY",
    "Dict", "EXPLICIT_RULE_ID", "List", "Mapping", "Optional",
    "PARAPHRASE_DEFINITION_MIN", "PARAPHRASE_IDENTIFIER_MAX",
    "Protocol", "QueryFeatures", "ROUTER_CHOICES", "ROUTER_ENV",
    "ROUTER_REASONS", "ROUTER_RULES", "ROUTER_RULE_IDS",
    "ROUTER_VERSION", "RetrievalPlan", "RouterDecision", "RouterRule",
    "RuleRouter", "STRATEGY_CANDIDATE_EXPANSION", "STRATEGY_CHOICES",
    "STRATEGY_GATED", "STRATEGY_GRAPH_EXPANSION",
    "STRATEGY_HYBRID_WEIGHTED", "STRATEGY_KEYWORD_ONLY", "STRATEGY_RRF",
    "STRATEGY_TEMPORAL_RERANK", "Sequence", "Tuple",
    "WIDE_WINDOW_MIN_TOP_K", "analyze_query", "asdict", "dataclass",
    "decide_plan", "explicit_strategy", "normalize_strategy", "os",
    "plan_for_query", "plan_for_strategy", "resolve_router",
    "resolve_strategy", "should_use_semantics"
]
