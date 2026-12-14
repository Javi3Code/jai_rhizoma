"""
T13 (P1-12) — provider/strategy quality feedback telemetry.

The event schema gains *optional*, versioned fields so a log line can say which
strategy, rule and fusion produced a result, which is what lets a difference in
recall or latency be attributed without reading the code. Everything here is
additive:

* an event built without the new fields keeps exactly its old key set, so an
  old log and an old reader are unaffected;
* the new names are a closed vocabulary — a name outside it is never written,
  which is also why no arbitrary value (a credential, say) can reach the file;
* every value is validated against a closed vocabulary or is a non-negative
  integer, so no estimate is ever invented (tokens exist only when a provider
  reports them);
* privacy is unchanged: the query is still truncated to 200 characters.

Must work standalone: no network, no repo writes.
"""

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(REPO, "src"))
sys.path.append(os.path.join(REPO, "tools", "mcp"))

import telemetry  # noqa: E402
from telemetry import (  # noqa: E402
    EVENT_SCHEMA_VERSION,
    EXTRA_FIELDS,
    RULE_ID_VOCABULARY,
    STRATEGY_VOCABULARY,
    Telemetry,
    compact_jsonl,
    event_fields,
    report_stats,
)

# The key set a smart_search event had before T13. Nothing may be added to it
# for a call that supplies no quality fields.
LEGACY_SMART_SEARCH_KEYS = {
    "tool",
    "provider",
    "n_results",
    "latency_ms",
    "degraded",
    "degraded_reason",
    "query",
    "query_len",
    "source",
    "n_candidates",
    "top_score",
    "tiers",
}


def _base_event(**kwargs):
    """One ordinary smart_search payload, with the legacy arguments only."""
    params = dict(
        tool="smart_search",
        query="hello world",
        source="candidates",
        n_candidates=4,
        results=[{"hybrid_score": 0.8, "tier": "strong"}],
        provider="nan",
        degraded=False,
        degraded_reason=None,
        latency_ms=12.5,
    )
    params.update(kwargs)
    return event_fields(**params)


def _write_log(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


class TestOptionalQualityFields:
    def test_fields_are_written_when_given(self):
        event = _base_event(
            extra={
                "strategy": "HybridWeighted",
                "rule_id": "R8",
                "fusion_name": "Weighted(k=0.2, s=0.5, r=0.3)",
                "outcome": "ok",
                "rerank_calls": 0,
                "cache_hits": 3,
            }
        )
        assert event["schema_version"] == EVENT_SCHEMA_VERSION
        assert event["strategy"] == "HybridWeighted"
        assert event["rule_id"] == "R8"
        assert event["fusion_name"] == "Weighted(k=0.2, s=0.5, r=0.3)"
        assert event["outcome"] == "ok"
        assert event["rerank_calls"] == 0
        assert event["cache_hits"] == 3
        # The legacy fields are untouched by the addition.
        assert event["n_results"] == 1
        assert event["query"] == "hello world"

    def test_legacy_key_set_is_unchanged_without_extras(self):
        assert set(_base_event()) == LEGACY_SMART_SEARCH_KEYS
        assert "schema_version" not in _base_event()
        # An empty/absent extra mapping is the old call, exactly.
        assert set(_base_event(extra={})) == LEGACY_SMART_SEARCH_KEYS
        assert set(_base_event(extra=None)) == LEGACY_SMART_SEARCH_KEYS

    def test_extra_fields_is_a_closed_name_vocabulary(self):
        assert "strategy" in EXTRA_FIELDS
        assert "rule_id" in EXTRA_FIELDS
        assert "outcome" in EXTRA_FIELDS
        assert "fusion_name" in EXTRA_FIELDS
        assert "rerank_calls" in EXTRA_FIELDS
        assert "cache_hits" in EXTRA_FIELDS
        # A raw query must never travel through the extra channel.
        assert "query" not in EXTRA_FIELDS
        assert "query_len" not in EXTRA_FIELDS

    def test_unknown_name_is_never_written(self):
        event = _base_event(
            extra={
                "api_key": "sk-live-0123456789",
                "authorization": "Bearer sk-live-0123456789",
                "notes": "free text",
                "strategy": "HybridWeighted",
            }
        )
        assert "api_key" not in event
        assert "authorization" not in event
        assert "notes" not in event
        assert event["strategy"] == "HybridWeighted"

    def test_base_field_wins_over_an_extra_of_the_same_name(self):
        # n_candidates is both a legacy field and in the vocabulary: the value
        # measured on the call must win over one a caller hands in.
        event = _base_event(n_candidates=4, extra={"n_candidates": 999})
        assert event["n_candidates"] == 4


class TestValueValidation:
    @pytest.mark.parametrize("bad", ["MadeUp", "", "hybridweighted", None, 7, " R8 "])
    def test_strategy_outside_the_vocabulary_is_dropped(self, bad):
        event = _base_event(extra={"strategy": bad, "rule_id": "R8"})
        assert "strategy" not in event
        assert event["rule_id"] == "R8"  # a bad value never invalidates the rest

    @pytest.mark.parametrize("bad", ["R9", "r8", "explicit ", "", None, 8])
    def test_rule_id_outside_the_vocabulary_is_dropped(self, bad):
        assert "rule_id" not in _base_event(extra={"rule_id": bad})

    @pytest.mark.parametrize("bad", ["Ok", "success", "", None, True])
    def test_outcome_outside_the_vocabulary_is_dropped(self, bad):
        assert "outcome" not in _base_event(extra={"outcome": bad})

    @pytest.mark.parametrize(
        "name", ["rerank_calls", "cache_hits", "tokens_in", "tokens_out"]
    )
    @pytest.mark.parametrize("bad", [-1, 1.5, "3", None, True])
    def test_counters_must_be_non_negative_integers(self, name, bad):
        assert name not in _base_event(extra={name: bad})

    @pytest.mark.parametrize(
        "name", ["rerank_calls", "cache_hits", "tokens_in", "tokens_out"]
    )
    def test_counters_accept_a_zero(self, name):
        # Zero is a measurement ("the provider reported no rerank call"), not
        # an absence, so it is kept.
        assert _base_event(extra={name: 0})[name] == 0

    @pytest.mark.parametrize(
        "bad",
        ["x" * 200, "Gated(Weighted(\n))", "", None, 3, ["a"]],
    )
    def test_fusion_name_is_a_bounded_single_line_string(self, bad):
        assert "fusion_name" not in _base_event(extra={"fusion_name": bad})

    @pytest.mark.parametrize("bad", [None, [], "strategy", 3])
    def test_a_non_mapping_extra_is_ignored_and_never_raises(self, bad):
        event = _base_event(extra=bad)
        assert set(event) == LEGACY_SMART_SEARCH_KEYS

    def test_query_is_still_truncated_with_extras(self):
        event = _base_event(
            query="x" * 500,
            extra={"strategy": "RRF", "outcome": "ok"},
        )
        assert len(event["query"]) == 200
        assert event["query_len"] == 500
        assert event["strategy"] == "RRF"


class TestVocabularyMatchesThePlan:
    """The copy in telemetry must not drift from the vocabulary gating decides."""

    def test_every_strategy_a_plan_can_name_is_in_the_vocabulary(self):
        import gating

        reachable = {rule.strategy for rule in gating.ROUTER_RULES}
        for choice in gating.STRATEGY_CHOICES:
            plan = gating.plan_for_strategy(choice, top_k=5, rerank_depth=5)
            reachable.add(plan.strategy)
        assert reachable <= set(STRATEGY_VOCABULARY), sorted(
            reachable - set(STRATEGY_VOCABULARY)
        )

    def test_rule_id_vocabulary_is_the_router_table_plus_explicit(self):
        import gating

        assert set(RULE_ID_VOCABULARY) == set(gating.ROUTER_RULE_IDS) | {
            gating.EXPLICIT_RULE_ID
        }


class TestBackwardCompatibleReporting:
    """Old lines (no new keys) and new lines must aggregate together."""

    def _mixed_log(self, tmp_path):
        log = tmp_path / "events.jsonl"
        _write_log(
            log,
            [
                # Written before T13: no strategy, no schema_version.
                {"ts": "2026-01-01T10:00:00Z", "tool": "smart_search",
                 "query": "old one", "n_results": 2, "latency_ms": 100.0,
                 "degraded": False, "top_score": 0.5},
                {"ts": "2026-01-01T10:01:00Z", "tool": "smart_search",
                 "query": "old two", "n_results": 0, "latency_ms": 200.0,
                 "degraded": True, "top_score": None},
                # Written after T13.
                {"ts": "2026-01-02T10:00:00Z", "tool": "smart_search",
                 "query": "new one", "n_results": 3, "latency_ms": 50.0,
                 "degraded": False, "top_score": 0.9,
                 "schema_version": EVENT_SCHEMA_VERSION,
                 "strategy": "HybridWeighted", "rule_id": "R8", "outcome": "ok"},
                {"ts": "2026-01-02T10:01:00Z", "tool": "smart_search",
                 "query": "new two", "n_results": 2, "latency_ms": 70.0,
                 "degraded": False, "top_score": 0.7,
                 "schema_version": EVENT_SCHEMA_VERSION,
                 "strategy": "RRF", "rule_id": "R3", "outcome": "ok"},
            ],
        )
        return log

    def test_old_lines_are_still_counted(self, tmp_path):
        stats = report_stats(self._mixed_log(tmp_path))
        assert stats["total_calls"] == 4
        assert stats["days"] == 2
        assert stats["by_tool"]["smart_search"] == 4

    def test_report_groups_by_strategy(self, tmp_path):
        stats = report_stats(self._mixed_log(tmp_path))
        by_strategy = stats["by_strategy"]
        assert by_strategy["HybridWeighted"]["calls"] == 1
        assert by_strategy["RRF"]["calls"] == 1
        # An event written before the schema carried a strategy belongs to a
        # bucket that says so instead of being dropped from the totals.
        assert by_strategy["unknown"]["calls"] == 2
        assert sum(b["calls"] for b in by_strategy.values()) == stats["total_calls"]
        assert by_strategy["HybridWeighted"]["avg_latency_ms"] == pytest.approx(50.0)
        assert by_strategy["unknown"]["empty_rate"] == pytest.approx(0.5)

    def test_report_on_an_old_only_log_still_works(self, tmp_path):
        log = tmp_path / "events.jsonl"
        _write_log(
            log,
            [{"ts": "2026-01-01T10:00:00Z", "tool": "smart_search",
              "query": "only old", "n_results": 1, "latency_ms": 10.0}],
        )
        stats = report_stats(log)
        assert stats["total_calls"] == 1
        assert stats["by_strategy"] == {
            "unknown": {
                "calls": 1,
                "empty": 0,
                "degraded": 0,
                "empty_rate": 0.0,
                "avg_latency_ms": 10.0,
                "avg_top_score": None,
            }
        }

    def test_report_on_a_missing_log_keeps_its_empty_shape(self, tmp_path):
        # An empty selection must not grow a strategy bucket, and the legacy
        # empty shape (total_calls 0, per_tool {}) is unchanged beside it.
        stats = report_stats(tmp_path / "missing.jsonl")
        assert stats["total_calls"] == 0
        assert stats["per_tool"] == {}
        assert stats["by_strategy"] == {}

    def test_compact_keeps_groups_and_reports_their_strategies(self, tmp_path):
        summary = compact_jsonl(self._mixed_log(tmp_path))
        assert len(summary["groups"]) == 4  # still one group per query
        group = summary["groups"][("smart_search", "new one")]
        assert group["strategies"] == ["HybridWeighted"]
        assert group["calls"] == 1
        assert group["avg_latency_ms"] == pytest.approx(50.0)
        old_group = summary["groups"][("smart_search", "old one")]
        assert old_group["strategies"] == []

    def test_archived_groups_still_carry_the_legacy_fields(self, tmp_path):
        log = self._mixed_log(tmp_path)
        archive = telemetry.write_compact_archive(log, keep_days=0)
        assert archive is not None
        records = [
            json.loads(line)
            for line in open(archive, encoding="utf-8").read().strip().split("\n")
            if line
        ]
        for record in records:
            for key in ("tool", "group", "calls", "avg_latency_ms", "empty"):
                assert key in record


class TestNoLeakage:
    def test_a_secret_cannot_reach_the_file_through_extra(self, tmp_path):
        log = tmp_path / "events.jsonl"
        secret = "sk-live-0123456789abcdef"
        event = _base_event(
            extra={
                "api_key": secret,
                "authorization": f"Bearer {secret}",
                "token": secret,
                "notes": secret,
                "strategy": "HybridWeighted",
            }
        )
        Telemetry(log_path=log).log_event(event)
        raw = log.read_text(encoding="utf-8")
        assert secret not in raw
        record = json.loads(raw.strip())
        assert "api_key" not in record
        assert record["strategy"] == "HybridWeighted"

    def test_the_stored_query_stays_truncated(self, tmp_path):
        log = tmp_path / "events.jsonl"
        Telemetry(log_path=log).log_event(
            _base_event(query="y" * 1000, extra={"strategy": "RRF", "outcome": "ok"})
        )
        record = json.loads(log.read_text(encoding="utf-8").strip())
        assert len(record["query"]) == 200
        assert record["strategy"] == "RRF"


class TestTransportWiring:
    """The MCP path must fill the fields from the plan it actually built."""

    @pytest.fixture
    def offline_env(self, tmp_path, monkeypatch):
        """Keyword provider, both caches off, telemetry inside tmp_path."""
        monkeypatch.setenv("NAN_PROVIDER", "keyword")
        monkeypatch.setenv("NAN_CACHE_PATH", "-")
        monkeypatch.setenv("NAN_RERANK_CACHE_PATH", "-")
        monkeypatch.setenv("NAN_USE_ENGRAM_CANDIDATES", "false")
        monkeypatch.setenv("NAN_TELEMETRY_MODE", "test")
        monkeypatch.delenv("NAN_ROUTER", raising=False)
        monkeypatch.delenv("NAN_STRATEGY", raising=False)
        monkeypatch.delenv("NAN_FUSION", raising=False)
        log = tmp_path / "events.jsonl"
        monkeypatch.setenv("NAN_TELEMETRY_PATH", str(log))
        return log

    @staticmethod
    def _one_event(log):
        events = [
            json.loads(line)
            for line in log.read_text(encoding="utf-8").strip().split("\n")
            if line
        ]
        assert len(events) == 1
        return events[0]

    def test_smart_search_event_states_its_plan(self, offline_env):
        import jai_context_retrieval_mcp as mcp

        results, error = mcp.run_smart_search(
            "hello world",
            keyword_results=[{"id": 1, "content": "hello world", "keyword_score": 0.9}],
            top_k=5,
        )
        assert error is None and results
        event = self._one_event(offline_env)
        assert event["schema_version"] == EVENT_SCHEMA_VERSION
        assert event["strategy"] == "HybridWeighted"
        assert event["rule_id"] == "explicit"  # NAN_ROUTER is off: no rule fired
        assert event["fusion_name"].startswith("Weighted(")
        assert event["outcome"] == "ok"
        # Legacy fields keep working next to the new ones.
        assert event["provider"] == "keyword"
        assert event["query"] == "hello world"

    def test_routed_smart_search_event_states_the_rule(self, offline_env, monkeypatch):
        import jai_context_retrieval_mcp as mcp

        monkeypatch.setenv("NAN_ROUTER", "on")
        results, error = mcp.run_smart_search(
            "¿Dónde está definida NAN_CACHE_PATH?",
            keyword_results=[{"id": 1, "content": "NAN_CACHE_PATH", "keyword_score": 0.9}],
            top_k=5,
        )
        assert error is None
        event = self._one_event(offline_env)
        assert event["rule_id"] in RULE_ID_VOCABULARY
        assert event["rule_id"] != "explicit"
        assert event["strategy"] in STRATEGY_VOCABULARY

    def test_empty_result_is_logged_as_an_empty_outcome(self, offline_env):
        import jai_context_retrieval_mcp as mcp

        results, error = mcp.run_smart_search("nothing", keyword_results=[], top_k=5)
        assert error is None and results == []
        event = self._one_event(offline_env)
        assert event["outcome"] == "empty"
        assert event["n_results"] == 0

    def test_find_related_event_keeps_its_old_shape(self, offline_env):
        import jai_context_retrieval_mcp as mcp

        results, error = mcp.run_find_related(
            obs_id=1,
            corpus=[{"id": 1, "content": "a"}, {"id": 2, "content": "b"}],
            top_k=5,
        )
        assert error is None
        event = self._one_event(offline_env)
        assert event["tool"] == "find_related"
        assert "schema_version" not in event
        assert "strategy" not in event


class TestProviderReportedCounters:
    """Counters exist only when something measured them; nothing is estimated."""

    def test_counter_fields_come_from_the_reported_stats(self):
        import jai_context_retrieval_mcp as mcp

        plan = type(
            "P",
            (),
            {
                "strategy": "HybridWeighted",
                "fusion_name": "Weighted(k=0.2, s=0.5, r=0.3)",
                "rule_id": "R8",
            },
        )()
        retriever = type(
            "R",
            (),
            {"last_stats": {"rerank_calls": 2, "cache_hits": 7, "tokens_in": 120}},
        )()
        fields = mcp._quality_fields(
            plan, [{"id": 1}], degraded_reason=None, retriever=retriever
        )
        assert fields["rerank_calls"] == 2
        assert fields["cache_hits"] == 7
        assert fields["tokens_in"] == 120
        assert fields["outcome"] == "ok"

    def test_no_counter_fields_without_reported_stats(self):
        import jai_context_retrieval_mcp as mcp

        plan = type(
            "P",
            (),
            {
                "strategy": "HybridWeighted",
                "fusion_name": "Weighted(k=0.2, s=0.5, r=0.3)",
                "rule_id": "R8",
            },
        )()
        for retriever in (None, type("R", (), {})()):
            fields = mcp._quality_fields(
                plan, [{"id": 1}], degraded_reason=None, retriever=retriever
            )
            for name in ("rerank_calls", "cache_hits", "tokens_in", "tokens_out"):
                assert name not in fields

    def test_reported_stats_outside_the_vocabulary_are_ignored(self):
        import jai_context_retrieval_mcp as mcp

        retriever = type(
            "R",
            (),
            {"last_stats": {"rerank_calls": -3, "cache_hits": "many", "extra": 1}},
        )()
        fields = mcp._quality_fields(None, [], degraded_reason=None, retriever=retriever)
        assert fields == {"outcome": "empty"}

    def test_a_degraded_call_reports_a_degraded_outcome(self):
        import jai_context_retrieval_mcp as mcp

        fields = mcp._quality_fields(
            None, [{"id": 1}], degraded_reason="engram_unavailable"
        )
        assert fields["outcome"] == "degraded"
