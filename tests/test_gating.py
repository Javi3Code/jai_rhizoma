"""The explicit retrieval plan: gating becomes a decision, not a fusion side effect.

Spec: odd/tasks/advanced-retrieval.md, T6; docs/architecture-evolution/
IMPROVEMENT_PROPOSALS.md card P0-4; the rule table itself is
docs/architecture-evolution/ADAPTIVE_RETRIEVAL.md §3.

Before this change `should_use_semantics` was reachable only through
``GatedFusion``, which only existed under ``NAN_FUSION=gated``: the default path
consulted no decision at all, so there was no plan, no rule id and no strategy to
log. The plan is now explicit, deterministic and serialisable, the MCP builds its
fusion from it, and ``gated`` is a strategy the plan can name instead of the one
hidden wrapper a fusion happened to be.

The default stays ``weighted``. These tests pin that too: a decision layer that
silently moved the default would change every measured number in the record.
"""

import dataclasses
import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (os.path.join(REPO, "src"), os.path.join(REPO, "tools", "mcp")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import gating
import jai_context_retrieval_mcp as mcp
from fusion import KeywordOnlyFusion, RRFFusion, WeightedFusion
from providers import KeywordProvider
from smart_retrieval import SmartRetrieval
from stores import EmbeddingStore, RerankStore

# The strategy names the environment accepts (the three already measured plus
# the keyword-only path the plan can decide on).
EXPECTED_STRATEGIES = ("weighted", "rrf", "gated", "keyword")

# The closed result contract (_apply_contract_keys, src/smart_retrieval.py).
CONTRACT_KEYS = {
    "id",
    "title",
    "content",
    "keyword_score",
    "semantic_score",
    "rerank_score",
    "fusion_score",
    "hybrid_score",
    "provider",
    "tier",
}


def _candidates(n=5):
    return [
        {
            "id": i,
            "title": f"memory {i}",
            "content": f"memory body {i}",
            "keyword_score": float(n - i),
        }
        for i in range(n)
    ]


# --- the decision table ----------------------------------------------------
# One test per rule the card names, through the public entry point only.


def test_lexical_identifier_decides_keyword_only():
    """R1: an identifier with no definition particle is a lexical question."""
    plan = gating.decide_plan(
        {"has_identifier": True, "paraphrase_score": 0.0}, top_k=10
    )

    assert plan.rule_id == "R1"
    assert plan.strategy == "KeywordOnly"
    assert plan.fusion_strategy == "keyword"
    assert plan.fusion_name == KeywordOnlyFusion().name()
    assert plan.fallback_reason is None


def test_definition_without_identifier_decides_hybrid_weighted():
    """R5: a definition question is semantic, and weighted is the floor."""
    plan = gating.decide_plan({"paraphrase_score": 0.6}, top_k=10)

    assert plan.rule_id == "R5"
    assert plan.strategy == "HybridWeighted"
    assert plan.fusion_strategy == "weighted"
    assert plan.fusion_name == WeightedFusion().name()


def test_ambiguous_query_decides_hybrid_weighted():
    """R6: ambiguity keeps the measured default fusion."""
    plan = gating.decide_plan({"ambiguity": 0.5}, top_k=10)

    assert plan.rule_id == "R6"
    assert plan.strategy == "HybridWeighted"
    assert plan.fusion_strategy == "weighted"


def test_ambiguous_query_below_threshold_falls_through():
    assert gating.decide_plan({"ambiguity": 0.49}, top_k=10).rule_id == "R8"


def test_no_provider_decides_keyword_only():
    """R0: without a provider there is nothing to fuse semantically."""
    plan = gating.decide_plan({"has_provider": False}, top_k=10)

    assert plan.rule_id == "R0"
    assert plan.strategy == "KeywordOnly"
    assert plan.fusion_strategy == "keyword"


def test_temporal_cue_with_metadata_decides_temporal_rerank():
    """R2: only fires when the candidates carry a timestamp."""
    plan = gating.decide_plan(
        {"temporal_cues": ["desde"], "has_timestamp": True}, top_k=10
    )

    assert plan.rule_id == "R2"
    assert plan.strategy == "TemporalRerank"
    # The recency boost already runs on every path; no fusion swap is implied.
    assert plan.fusion_strategy == "weighted"


def test_temporal_cue_without_metadata_continues_to_the_floor():
    """R2 is inert without the field: the query keeps going."""
    plan = gating.decide_plan({"temporal_cues": ["desde"]}, top_k=10)

    assert plan.rule_id == "R8"
    assert plan.strategy == "HybridWeighted"


def test_relational_cue_with_graph_degrades_loudly():
    """R3: there is no graph store, so the plan says so and keeps the floor."""
    plan = gating.decide_plan(
        {"relational_cues": ["utilizan"], "has_graph": True}, top_k=10
    )

    assert plan.rule_id == "R3"
    assert plan.fallback_reason == "graph_provider_unavailable"
    assert plan.strategy == "HybridWeighted"
    assert plan.fusion_strategy == "weighted"


def test_relational_cue_without_graph_is_not_a_decision():
    assert gating.decide_plan({"relational_cues": ["utilizan"]}, top_k=10).rule_id == "R8"


def test_breadth_cue_decides_candidate_expansion():
    plan = gating.decide_plan({"breadth_cues": ["todos"]}, top_k=10)

    assert plan.rule_id == "R4"
    assert plan.strategy == "CandidateExpansion"
    assert plan.allow_candidate_expansion is True
    assert plan.fusion_strategy == "weighted"


def test_empty_features_take_the_documented_default():
    """No signal is a decision too: R8, the measured default."""
    plan = gating.decide_plan({}, top_k=10)

    assert plan.rule_id == "R8"
    assert plan.strategy == "HybridWeighted"
    assert plan.fusion_strategy == "weighted"
    assert plan.allow_candidate_expansion is False
    assert plan.fallback_reason is None
    assert plan.estimated_calls is None
    assert plan.estimated_latency_ms is None


def test_wide_window_asks_for_rrf():
    """R7: a wide window is the one case RRF wins."""
    plan = gating.decide_plan({}, top_k=20)

    assert plan.rule_id == "R7"
    assert plan.strategy == "RRF"
    assert plan.fusion_strategy == "rrf"
    assert plan.fusion_name == RRFFusion().name()
    assert gating.decide_plan({}, top_k=19).rule_id == "R8"


def test_the_first_true_rule_wins_and_is_never_reopened():
    features = {
        "has_identifier": True,
        "paraphrase_score": 0.1,
        "ambiguity": 0.9,
        "breadth_cues": ["todos"],
        "relational_cues": ["utilizan"],
        "temporal_cues": ["desde"],
        "has_timestamp": True,
        "has_graph": True,
    }

    assert gating.decide_plan(features, top_k=20).rule_id == "R1"


# --- determinism and serialisability ---------------------------------------


def test_identical_features_produce_identical_plans():
    features = {"has_identifier": True, "paraphrase_score": 0.2}

    first = gating.decide_plan(features, top_k=10)
    second = gating.decide_plan(dict(features), top_k=10)
    reordered = gating.decide_plan(
        dict(reversed(list(features.items()))), top_k=10
    )

    assert first == second == reordered
    assert dataclasses.asdict(first) == dataclasses.asdict(second)


def test_the_plan_is_serialisable():
    plan = gating.decide_plan({"has_identifier": True}, top_k=10)
    payload = dataclasses.asdict(plan)

    assert json.loads(json.dumps(payload)) == payload
    assert payload["rule_id"] == "R1"


def test_features_may_be_an_object_with_attributes():
    """T12's QueryFeatures will arrive as a dataclass, not a mapping."""

    class Features:
        has_identifier = True
        paraphrase_score = 0.1

    plan = gating.decide_plan(Features(), top_k=10)

    assert plan.rule_id == "R1"


# --- the environment binding ----------------------------------------------


def test_default_strategy_is_still_weighted():
    assert gating.DEFAULT_STRATEGY == "weighted"
    assert tuple(gating.STRATEGY_CHOICES) == EXPECTED_STRATEGIES
    assert gating.resolve_strategy({}) == "weighted"
    assert gating.plan_for_strategy("weighted", top_k=10).fusion_name == (
        WeightedFusion().name()
    )


def test_gated_is_a_plan_strategy_now():
    plan = gating.plan_for_strategy("gated", top_k=10)

    assert plan.strategy == "Gated"
    assert plan.fusion_strategy == "gated"
    assert "Gated(" in plan.fusion_name


def test_unknown_strategy_fails_loudly():
    with pytest.raises(ValueError, match="NAN_STRATEGY"):
        gating.resolve_strategy({"NAN_STRATEGY": "bogus"})

    with pytest.raises(ValueError, match="weighted"):
        gating.plan_for_strategy("bogus", top_k=10)


def test_the_legacy_setting_is_still_honoured_and_loses_to_the_new_one():
    assert gating.resolve_strategy({"NAN_FUSION": "rrf"}) == "rrf"
    assert gating.resolve_strategy({"NAN_STRATEGY": "gated", "NAN_FUSION": "rrf"}) == "gated"
    with pytest.raises(ValueError, match="NAN_FUSION"):
        gating.resolve_strategy({"NAN_FUSION": "bogus"})


# --- the MCP transport builds the fusion from the plan ---------------------


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for name in (
        "NAN_STRATEGY",
        "NAN_FUSION",
        "NAN_TELEMETRY_PATH",
        "NAN_RERANK_CACHE_PATH",
        "NAN_ENGRAM_DB",
        "NAN_EMBED_API_KEY",
        "NAN_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAN_PROVIDER", "keyword")
    monkeypatch.setenv("NAN_CACHE_PATH", str(tmp_path / "embeddings.json"))
    return tmp_path


def test_default_mcp_path_reproduces_todays_behaviour(clean_env):
    """No setting means the measured default: weighted, depth 20, top_k 10."""
    retriever = mcp.get_smart_retrieval()

    assert isinstance(retriever.fusion, WeightedFusion)
    assert retriever.fusion.name() == WeightedFusion().name()
    assert retriever.rerank_depth == 20
    assert retriever.top_k == 10

    results = retriever.smart_search(
        "memory", keyword_results=_candidates(), top_k=10
    )
    expected = SmartRetrieval(
        provider=KeywordProvider(),
        fusion=WeightedFusion(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        rerank_depth=20,
        top_k=10,
    ).smart_search("memory", keyword_results=_candidates(), top_k=10)

    assert results == expected
    assert len(results) == 5
    assert all(set(r) == CONTRACT_KEYS for r in results)


def test_mcp_accepts_the_plan_strategy(clean_env, monkeypatch):
    monkeypatch.setenv("NAN_STRATEGY", "rrf")
    assert isinstance(mcp.get_smart_retrieval().fusion, RRFFusion)

    monkeypatch.setenv("NAN_STRATEGY", "gated")
    assert mcp.get_smart_retrieval().fusion.name().startswith("Gated(")


def test_mcp_keeps_the_legacy_fusion_setting(clean_env, monkeypatch):
    monkeypatch.setenv("NAN_FUSION", "gated")
    assert mcp.get_smart_retrieval().fusion.name().startswith("Gated(")


def test_mcp_refuses_an_unknown_strategy(clean_env, monkeypatch):
    monkeypatch.setenv("NAN_STRATEGY", "bogus")

    with pytest.raises(ValueError, match="NAN_STRATEGY"):
        mcp.get_smart_retrieval()


# --- preservation: the pure gate is untouched ------------------------------


def test_should_use_semantics_keeps_its_contract():
    """The gate itself, its signature and its defaults do not move."""
    assert gating.should_use_semantics([]) is True
    assert gating.should_use_semantics([0.0]) is True
    assert gating.should_use_semantics([5.0]) is False
    assert gating.should_use_semantics([5.0, 1.0, 1.0, 1.0]) is False
    assert gating.should_use_semantics([1.0, 1.0, 1.0]) is True
    assert gating.should_use_semantics([0.05, 0.04, 0.03]) is True
