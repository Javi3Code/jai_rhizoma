"""Per-query routing: deterministic query features, and the plan they decide.

Spec: odd/tasks/advanced-retrieval.md, T12 (P1-11); docs/architecture-evolution/
IMPROVEMENT_PROPOSALS.md card P1-11; the extractor table and the five frozen
reference queries are docs/architecture-evolution/ADAPTIVE_RETRIEVAL.md §2 and §3;
the rule table the features feed is §3 and has lived in ``src/gating.py`` since T6.

Before this change a strategy was chosen once per process from ``NAN_STRATEGY``,
identical for every query: nothing extracted an identifier, a quoted term, a
temporal expression or a breadth cue anywhere in the tree. ``src/query_features.py``
now analyzes the query with regex and word counting only — no network, no model,
no cache, no clock — and ``RuleRouter`` feeds the result to the existing
``decide_plan``, so one query carries one explicit ``rule_id`` and one strategy.

Two invariants these tests pin, because either would silently falsify the record:

* the shipped default did not move — ``NAN_ROUTER`` unset is today's path, and
  ``NAN_STRATEGY`` / ``NAN_FUSION`` still win over anything the rules infer;
* the result contract and the tool surface did not grow a key or a tool.
"""

import dataclasses
import json
import os
import socket
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (os.path.join(REPO, "src"), os.path.join(REPO, "tools", "mcp")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import gating
import query_features
import sources
import jai_context_retrieval_mcp as mcp
from fusion import KeywordOnlyFusion, RRFFusion, WeightedFusion
from providers import KeywordProvider
from smart_retrieval import SmartRetrieval
from stores import EmbeddingStore, RerankStore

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

# ADAPTIVE_RETRIEVAL.md §3, verbatim: "Su mapeo se congela como test". Each row is
# (query, routing signals, rule_id, reported strategy, fusion strategy). R3's row
# is the documented degradation — no graph store exists in this build — so the
# no-graph case is the one that runs here; the graph case has its own test.
REFERENCE_QUERIES = (
    ("¿Qué significa configurar la API key?", {}, "R5", "HybridWeighted", "weighted"),
    ("¿Dónde está definida NAN_API_KEY?", {}, "R1", "KeywordOnly", "keyword"),
    (
        "¿Qué cambió en la configuración desde octubre?",
        {"has_timestamp": True},
        "R2",
        "TemporalRerank",
        "weighted",
    ),
    ("¿Qué proyectos utilizan el mismo proveedor?", {}, "R5", "HybridWeighted", "weighted"),
    (
        "Encuentra todos los recuerdos relacionados con este proyecto.",
        {},
        "R4",
        "CandidateExpansion",
        "weighted",
    ),
)


def _candidates(n=3):
    return [
        {
            "id": i,
            "title": f"memory {i}",
            "content": f"memory body {i}",
            "keyword_score": float(n - i),
        }
        for i in range(n)
    ]


def _dated_candidates(n=3):
    """The same pool, carrying the temporal view ``EngramSource`` projects."""
    out = _candidates(n)
    for i, item in enumerate(out):
        item[sources.TEMPORAL_METADATA_PREFIX] = sources.TemporalFields(
            created_at=f"2024-01-0{i + 1}T03:04:05"
        )
    return out


def _router():
    return gating.RuleRouter()


def _decide(query, top_k=10, **signals):
    return _router().decide(query, top_k, **signals)


# --- the analyser: one extractor per signal --------------------------------


@pytest.mark.parametrize(
    "query, signals, expected_rule, expected_strategy, expected_fusion", REFERENCE_QUERIES
)
def test_reference_query_row_places_features_in_the_rule_table(
    query, signals, expected_rule, expected_strategy, expected_fusion
):
    """§3's frozen table: features -> first true rule -> strategy."""
    decision = _decide(query, top_k=10, **signals)

    assert decision.rule_id == expected_rule
    assert decision.plan.rule_id == expected_rule
    assert decision.strategy == expected_strategy
    assert decision.plan.strategy == expected_strategy
    assert decision.plan.fusion_strategy == expected_fusion


def test_the_analyser_separates_a_plain_acronym_from_a_code_identifier():
    """`API key` is prose; `NAN_API_KEY` is a token the first stage can match.

    This distinction is what makes row 1 of §3 R5 and row 2 R1, so it is pinned:
    only a code-shaped token (a separator-bearing snake/dotted/flag form) counts.
    """
    prose = query_features.analyze("¿Qué significa configurar la API key?")
    code = query_features.analyze("¿Dónde está definida NAN_API_KEY?")

    assert prose.has_identifier is False
    assert prose.identifiers == ()
    assert code.has_identifier is True
    assert code.identifiers == ("NAN_API_KEY",)


@pytest.mark.parametrize(
    "query, expected",
    (
        ("NAN_API_KEY", ("NAN_API_KEY",)),
        ("config.yaml", ("config.yaml",)),
        ("--dry-run", ("--dry-run",)),
        ("snake_case_token", ("snake_case_token",)),
        ("la API key del proveedor", ()),
        ("HTTP2", ()),
        ("palabras normales", ()),
    ),
)
def test_identifier_shapes(query, expected):
    assert query_features.analyze(query).identifiers == expected


def test_quoted_terms_are_extracted_verbatim():
    features = query_features.analyze(
        'busca "configuración exacta" y tambien `NAN_CACHE_PATH`'
    )

    assert features.has_quoted_term is True
    assert features.quoted_terms == ("configuración exacta", "NAN_CACHE_PATH")


def test_temporal_relational_and_breadth_cues_are_named():
    temporal = query_features.analyze("¿Qué cambió en la configuración desde octubre?")
    relational = query_features.analyze("¿Qué proyectos utilizan el mismo proveedor?")
    breadth = query_features.analyze(
        "Encuentra todos los recuerdos relacionados con este proyecto."
    )

    assert temporal.temporal_cues == ("desde", "octubre")
    assert temporal.query_class == "temporal"
    assert relational.relational_cues == ("utilizan", "mismo")
    assert relational.query_class == "relational"
    assert breadth.breadth_cues == ("todos",)
    assert breadth.expected_candidate_count == "high"


def test_the_candidate_band_follows_the_query_shape():
    """A band, not a promise: only CandidateExpansion (R4) can widen the pool."""
    assert query_features.analyze("¿Dónde está definida NAN_API_KEY?").expected_candidate_count == "low"
    assert query_features.analyze("configuracion del proveedor local").expected_candidate_count == "medium"
    assert query_features.analyze("enumera todos los proveedores").expected_candidate_count == "high"


def test_an_empty_query_has_no_terms_and_maximum_ambiguity():
    for query in ("", "   ", None):
        features = query_features.analyze(query)

        assert features.n_terms == 0
        assert features.ambiguity == 1.0
        assert features.query_class == "unknown"
        assert features.paraphrase_score == 0.0
        assert features.expected_candidate_count == "low"
        assert features.analyzer_version == query_features.ANALYZER_VERSION


def test_analysis_is_deterministic_and_versioned():
    for query, _, _, _, _ in REFERENCE_QUERIES:
        first = query_features.analyze(query)
        second = query_features.analyze(query)

        assert first == second
        assert dataclasses.asdict(first) == dataclasses.asdict(second)
        payload = dataclasses.asdict(first)
        # Tuples serialise as JSON arrays, so the round trip is compared as text:
        # the payload must survive it unchanged, key for key.
        assert json.dumps(json.loads(json.dumps(payload))) == json.dumps(payload)
        assert first.analyzer_version == query_features.ANALYZER_VERSION


def test_the_analyser_makes_no_network_call(monkeypatch):
    """No LLM and no service in the hot path: a socket is a defect, not a cost."""

    def _boom(*args, **kwargs):
        raise AssertionError("the query analyser opened a socket")

    monkeypatch.setattr(socket, "socket", _boom)

    for query, _, _, _, _ in REFERENCE_QUERIES:
        _decide(query, top_k=10)


# --- the router: first true rule, and its degradations ---------------------


def test_a_relational_query_without_a_graph_continues_to_the_floor():
    """§3: "sin grafo, R5" — and the plan still names why R3 did not run."""
    decision = _decide("¿Qué proyectos utilizan el mismo proveedor?", has_graph=False)

    assert decision.rule_id == "R5"
    assert decision.plan.strategy == "HybridWeighted"
    assert decision.plan.fallback_reason is None


def test_a_relational_query_with_a_graph_degrades_and_says_so():
    decision = _decide(
        "¿Qué proyectos utilizan el mismo proveedor?", has_graph=True
    )

    assert decision.rule_id == "R3"
    assert decision.plan.strategy == "HybridWeighted"
    assert decision.plan.fallback_reason == "graph_provider_unavailable"
    assert decision.plan.fusion_strategy == "weighted"


def test_r2_needs_the_metadata_and_says_nothing_when_it_is_absent():
    """The documented inert case: without a timestamp the temporal rule is dead."""
    with_metadata = _decide("¿Qué cambió en la configuración desde octubre?", has_timestamp=True)
    without = _decide("¿Qué cambió en la configuración desde octubre?", has_timestamp=False)

    assert with_metadata.rule_id == "R2"
    assert with_metadata.plan.strategy == "TemporalRerank"
    assert without.rule_id == "R8"
    assert without.plan.strategy == "HybridWeighted"


def test_no_provider_still_decides_keyword_only():
    decision = _decide("¿Qué significa configurar la API key?", has_provider=False)

    assert decision.rule_id == "R0"
    assert decision.plan.strategy == "KeywordOnly"


def test_an_unclassifiable_query_takes_the_documented_fallback():
    """Nothing to route: the measured floor, with no rule pretending otherwise."""
    decision = _decide("xyzzy")

    assert decision.rule_id == "R8"
    assert decision.plan.strategy == "HybridWeighted"
    assert decision.plan.fusion_strategy == "weighted"


def test_an_empty_query_decides_on_its_ambiguity():
    decision = _decide("")

    assert decision.rule_id == "R6"
    assert decision.plan.strategy == "HybridWeighted"
    assert decision.features.ambiguity == 1.0


def test_the_decision_is_deterministic_and_serialisable():
    query = "¿Dónde está definida NAN_API_KEY?"

    first = _decide(query)
    second = _decide(query)

    assert first == second
    payload = first.as_dict()
    assert json.dumps(json.loads(json.dumps(payload))) == json.dumps(payload)
    assert payload["rule_id"] == "R1"
    assert payload["strategy"] == "KeywordOnly"
    assert payload["router_version"] == gating.ROUTER_VERSION
    assert payload["plan"]["fusion_strategy"] == "keyword"
    assert payload["features"]["analyzer_version"] == query_features.ANALYZER_VERSION


# --- the environment binding: explicit wins, off by default ----------------


def test_the_router_is_off_by_default_and_loud_on_an_unknown_value():
    assert gating.DEFAULT_ROUTER == "off"
    assert gating.resolve_router({}) == "off"
    assert gating.resolve_router({"NAN_ROUTER": "  "}) == "off"
    assert gating.resolve_router({"NAN_ROUTER": "ON"}) == "on"

    with pytest.raises(ValueError, match="NAN_ROUTER"):
        gating.resolve_router({"NAN_ROUTER": "sometimes"})


def test_the_router_off_reproduces_todays_plan():
    plan = gating.plan_for_query("¿Dónde está definida NAN_API_KEY?", top_k=10, env={})

    assert plan.rule_id == gating.EXPLICIT_RULE_ID
    assert plan.strategy == "HybridWeighted"
    assert plan.fusion_strategy == "weighted"
    assert plan.top_k == 10
    assert plan.rerank_depth == gating.DEFAULT_RERANK_DEPTH


def test_the_router_on_routes_by_the_query():
    plan = gating.plan_for_query(
        "¿Dónde está definida NAN_API_KEY?", top_k=10, env={"NAN_ROUTER": "on"}
    )

    assert plan.rule_id == "R1"
    assert plan.fusion_strategy == "keyword"


def test_an_explicit_strategy_still_wins_over_an_inferred_rule():
    routed = {"NAN_ROUTER": "on"}

    rrf = gating.plan_for_query(
        "¿Dónde está definida NAN_API_KEY?", top_k=10, env={**routed, "NAN_STRATEGY": "rrf"}
    )
    legacy = gating.plan_for_query(
        "¿Dónde está definida NAN_API_KEY?", top_k=10, env={**routed, "NAN_FUSION": "gated"}
    )

    assert rrf.rule_id == gating.EXPLICIT_RULE_ID
    assert rrf.fusion_strategy == "rrf"
    assert legacy.rule_id == gating.EXPLICIT_RULE_ID
    assert legacy.fusion_strategy == "gated"

    with pytest.raises(ValueError, match="NAN_STRATEGY"):
        gating.plan_for_query("x", top_k=10, env={**routed, "NAN_STRATEGY": "bogus"})


# --- the MCP path: one plan per query, same contract -----------------------


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for name in (
        "NAN_ROUTER",
        "NAN_STRATEGY",
        "NAN_FUSION",
        "NAN_TELEMETRY_PATH",
        "NAN_RERANK_CACHE_PATH",
        "NAN_ENGRAM_DB",
        "NAN_EMBED_API_KEY",
        "NAN_API_KEY",
        "NAN_POOL_WIDTH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAN_PROVIDER", "keyword")
    monkeypatch.setenv("NAN_CACHE_PATH", str(tmp_path / "embeddings.json"))
    return tmp_path


SEMANTIC_ENV = {"NAN_PROVIDER": "nan", "NAN_EMBED_API_KEY": "sk-test-not-used"}


@pytest.mark.parametrize(
    "query, signals, expected_rule, expected_strategy",
    [(query, signals, rule, strategy) for query, signals, rule, strategy, _ in REFERENCE_QUERIES],
)
def test_the_mcp_plans_each_reference_query(
    clean_env, query, signals, expected_rule, expected_strategy
):
    """The transport's own plan for the same five queries, provider available."""
    candidates = (
        _dated_candidates()
        if query.startswith("¿Qué cambió")
        else _candidates()
    )

    plan = mcp.query_plan(
        query,
        keyword_results=candidates,
        top_k=10,
        env={**SEMANTIC_ENV, "NAN_ROUTER": "on"},
    )

    assert plan.rule_id == expected_rule
    assert plan.strategy == expected_strategy


def test_the_mcp_reads_the_pools_temporal_metadata(clean_env):
    """R2 fires on the pool's own view, so the decision needs no extra read."""
    routed = {**SEMANTIC_ENV, "NAN_ROUTER": "on"}
    query = "¿Qué cambió en la configuración desde octubre?"

    assert mcp.query_plan(query, keyword_results=_dated_candidates(), env=routed).rule_id == "R2"
    assert mcp.query_plan(query, keyword_results=_candidates(), env=routed).rule_id == "R8"


def test_the_mcp_default_path_still_builds_the_weighted_fusion(clean_env):
    retriever = mcp.get_smart_retrieval()

    assert isinstance(retriever.fusion, WeightedFusion)
    assert retriever.rerank_depth == 20
    assert retriever.top_k == 10
    assert mcp.query_plan("¿Dónde está definida NAN_API_KEY?", env={}).rule_id == (
        gating.EXPLICIT_RULE_ID
    )


def test_the_mcp_builds_the_fusion_the_plan_names(clean_env):
    plan = mcp.query_plan(
        "¿Dónde está definida NAN_API_KEY?",
        keyword_results=_candidates(),
        env={**SEMANTIC_ENV, "NAN_ROUTER": "on"},
    )
    explicit = mcp.query_plan(
        "¿Dónde está definida NAN_API_KEY?", env={**SEMANTIC_ENV, "NAN_STRATEGY": "rrf"}
    )

    assert plan.rule_id == "R1"
    assert isinstance(mcp.get_smart_retrieval(plan=plan).fusion, KeywordOnlyFusion)
    assert isinstance(mcp.get_smart_retrieval(plan=explicit).fusion, RRFFusion)


def test_run_smart_search_keeps_the_contract_with_the_router_on(clean_env, monkeypatch):
    monkeypatch.setenv("NAN_ROUTER", "on")
    monkeypatch.setenv("NAN_USE_ENGRAM_CANDIDATES", "false")

    first, error = mcp.run_smart_search("memory 1", keyword_results=_candidates(), top_k=10)
    second, error_again = mcp.run_smart_search("memory 1", keyword_results=_candidates(), top_k=10)

    assert error is None and error_again is None
    assert first == second
    assert all(set(item) == CONTRACT_KEYS for item in first)


def test_run_smart_search_with_the_router_off_is_todays_output(clean_env, monkeypatch):
    """Preservation: the shipped default path, unchanged by this unit."""
    monkeypatch.setenv("NAN_USE_ENGRAM_CANDIDATES", "false")

    routed_off, error = mcp.run_smart_search(
        "memory 1", keyword_results=_candidates(), top_k=10
    )
    expected = SmartRetrieval(
        provider=KeywordProvider(),
        fusion=WeightedFusion(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        rerank_depth=20,
        top_k=10,
    ).smart_search("memory 1", keyword_results=_candidates(), top_k=10)

    assert error is None
    assert routed_off == expected
    assert all(set(item) == CONTRACT_KEYS for item in routed_off)


def test_an_unknown_router_setting_fails_the_tool_loudly(clean_env, monkeypatch):
    monkeypatch.setenv("NAN_ROUTER", "bogus")

    with pytest.raises(ValueError, match="NAN_ROUTER"):
        mcp.run_smart_search("memory 1", keyword_results=_candidates(), top_k=10)


def test_the_tool_surface_and_its_output_shape_did_not_grow(clean_env, monkeypatch):
    """No new tool, and the payload stays a JSON list of contract-keyed dicts."""
    monkeypatch.setenv("NAN_ROUTER", "on")
    monkeypatch.setenv("NAN_USE_ENGRAM_CANDIDATES", "false")

    response = mcp.handle_call(
        "smart_search", {"query": "memory 1", "keyword_results": _candidates(), "top_k": 10}
    )
    payload = json.loads(response["content"][0]["text"])

    assert all(set(item) == CONTRACT_KEYS for item in payload)
    with pytest.raises(ValueError, match="not found"):
        mcp.handle_call("route_query", {})


def test_the_provider_probe_agrees_with_the_providers_themselves(clean_env, monkeypatch):
    """The probe is a fact the router needs; it must not invent its own answer."""
    from providers import NaNProvider, OpenAIProvider

    # Compare on the auto-selection path: an explicit NAN_PROVIDER is a choice,
    # not an availability answer, and the last two lines cover it.
    monkeypatch.delenv("NAN_PROVIDER", raising=False)

    for extra in ({}, {"NAN_EMBED_API_KEY": "sk-test"}, {"NAN_API_KEY": "sk-shared"}):
        for name, value in extra.items():
            monkeypatch.setenv(name, value)

        assert mcp.semantic_provider_available() is (
            NaNProvider().is_available() or OpenAIProvider().is_available()
        )

        for name in extra:
            monkeypatch.delenv(name, raising=False)

    # An explicit keyword provider is not "unavailable": it is the chosen path.
    monkeypatch.setenv("NAN_API_KEY", "sk-shared")
    assert mcp.semantic_provider_available() is True
    monkeypatch.setenv("NAN_PROVIDER", "keyword")
    assert mcp.semantic_provider_available() is False
