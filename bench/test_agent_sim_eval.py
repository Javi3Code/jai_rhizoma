"""Tests for bench/agent_sim_eval.py: the own agent-simulation scenario (S6).

Small, fast, deterministic: the scenario is built from a seed, the metric
computations are checked against the scenario's own construction, and the CLI
tests run the tool with every endpoint variable stripped -- the instrument is
offline by construction (keyword retrieval path only, no provider, no API
key, stdlib only), and these tests prove it stays that way. No test touches
the network. The library checks share one cached scenario per (seed, size) so
the suite stays bounded; the CLI checks run at a small ``--sizes`` value.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.append(str(BENCH_DIR))

from agent_sim_eval import (  # noqa: E402
    build_scenario,
    evaluate_consolidation,
    evaluate_contradictions,
    evaluate_context,
    evaluate_isolation,
    evaluate_retrieval,
    main,
)

# Every endpoint knob the providers or the bench read: the agent-simulation
# instrument must not depend on any of them, and a leftover variable must not
# decide a test.
_ENDPOINT_ENV_VARS = (
    "NAN_API_KEY",
    "NAN_BASE_URL",
    "NAN_EMBED_BASE_URL",
    "NAN_RERANK_BASE_URL",
    "NAN_INVALIDATIONS_PATH",
    "NAN_MEMORY_GRAPH_PATH",
    "JAI_CTX_PROVIDER",
    "JAI_CTX_EMBED_API_KEY",
    "RHIZOMA_PROVIDER",
    "RHIZOMA_EMBED_API_KEY",
)


def _clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if k not in _ENDPOINT_ENV_VARS}
    env.update(extra or {})
    return env


_SCENARIO_CACHE = {}


def _scenario(seed=42, size=10000):
    """One cached scenario per (seed, size): the suite stays bounded."""
    key = (seed, size)
    if key not in _SCENARIO_CACHE:
        _SCENARIO_CACHE[key] = build_scenario(seed, size)
    return _SCENARIO_CACHE[key]


def _stable(report):
    """The report with its clock-read fields removed, for determinism checks.

    Latency and the generation stamp are machine measurements; every other
    number in the report is a function of the scenario and must be identical
    run over run for one seed.
    """
    volatile = {"generated_at", "latency_ms"}

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in volatile}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return strip(report)


def test_scenario_is_deterministic_per_seed():
    """Same seed and size, same scenario byte for byte; a new seed differs."""
    first = _scenario(42, 10000)
    second = build_scenario(42, 10000)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    other = build_scenario(7, 10000)
    assert json.dumps(first, sort_keys=True) != json.dumps(other, sort_keys=True)


def test_scenario_structure_and_ground_truth():
    """The five families, the exact document count, and the query ground truth."""
    scenario = _scenario(42, 10000)
    assert len(scenario["documents"]) == 10000
    assert len(scenario["agents"]) == 5
    assert scenario["days"] == 30
    agents = set(scenario["agents"])
    for doc in scenario["documents"]:
        assert doc["scope"]["agent"] in agents
        assert 1 <= doc["day"] <= 30
    counts = {}
    for doc in scenario["documents"]:
        counts[doc["family"]] = counts.get(doc["family"], 0) + 1
    # Seven structural documents per agent (2 stale + 2 contradiction +
    # 2 identity + 1 pending), the rest filler.
    assert counts["stale"] == 10
    assert counts["contradiction"] == 10
    assert counts["identity"] == 10
    assert counts["pending"] == 5
    assert counts["filler"] == 10000 - 35

    by_id = {doc["id"]: doc for doc in scenario["documents"]}
    assert len(scenario["queries"]) == 20
    kinds = {}
    for query in scenario["queries"]:
        kinds[query["kind"]] = kinds.get(query["kind"], 0) + 1
        assert query["agent"] in agents
        assert query["relevant_ids"]
        for rid in query["relevant_ids"]:
            assert rid in by_id, rid
            # The gold of every query belongs to the querying agent: the
            # isolation measurement reads this ground truth.
            assert by_id[rid]["scope"]["agent"] == query["agent"], (
                f"gold {rid} of query {query['text']!r} belongs to another agent"
            )
    assert kinds == {"current": 5, "past": 5, "identity": 5, "pending": 5}


def test_contradiction_resolution_through_existing_components():
    """contradiction.decide reproduces every expected verdict and state.

    Fifteen pairs (stale, contradiction, identity per agent): the verdict AND
    the invalidation state must both be correct at the pinned instant, per
    family and overall.
    """
    result = evaluate_contradictions(_scenario(42, 10000))
    assert len(result["pairs"]) == 15
    assert result["resolved"] == 1.0
    assert result["by_family"] == {"stale": 1.0, "contradiction": 1.0, "identity": 1.0}
    for row in result["pairs"]:
        assert row["verdict_correct"], row
        assert row["state_correct"], row
        assert row["ok"], row


def test_retrieval_and_agent_isolation():
    """Every gold fact is retrieved; the obsolete one is recoverable; no leak.

    The retrieval hit holds on every query kind; the past-fact queries recover
    their obsolete document inside the window; on every chain query the current
    fact outranks the obsolete one (the recency tie-break); and no returned id
    of any scoped query belongs to another agent.
    """
    scenario = _scenario(42, 10000)
    rows = evaluate_retrieval(scenario, top_k=10)
    assert len(rows) == 20
    assert all(row["retrieval_hit"] for row in rows), [
        row["query"] for row in rows if not row["retrieval_hit"]
    ]
    past = [row for row in rows if row["kind"] == "past"]
    assert len(past) == 5
    assert all(row["obsolete_recovered"] for row in past), [
        row["query"] for row in past if not row["obsolete_recovered"]
    ]
    chain = [row for row in rows if row["current_id"] is not None]
    assert len(chain) == 10  # the current + past rows of the stale chains
    assert all(row["current_outranks_obsolete"] for row in chain), [
        row["query"] for row in chain if not row["current_outranks_obsolete"]
    ]
    isolation = evaluate_isolation(rows, scenario)
    assert isolation == {"queries": 20, "leakage_count": 0, "passed": True}


def test_consolidation_quality():
    """MemoryManager.consolidate: promotion, idempotency, provenance, coverage.

    The thirty days' structural records become episodes per agent; the
    consolidation promotes one durable record per agent, a second consolidation
    changes nothing, every episode id and content survives, and each record's
    source is its own agent key.
    """
    scenario = _scenario(42, 10000)
    with tempfile.TemporaryDirectory() as scratch:
        result = evaluate_consolidation(scenario, Path(scratch) / "ledger.json")
    assert result["promoted"] == 5
    assert result["idempotent"] is True
    assert result["provenance_complete"] is True
    assert result["content_coverage"] == 1.0
    assert result["isolation"] is True
    assert result["episodes"] == 35  # seven structural documents per agent
    assert result["records"] == 5


def test_context_pressure():
    """The budget bites: retrieved items are dropped, none exceeds it.

    Every bundle fits the budget; the drop count is positive (the corpus volume
    really pressures the context window); and every considered item is either
    included or dropped -- nothing vanishes.
    """
    scenario = _scenario(42, 10000)
    rows = evaluate_retrieval(scenario, top_k=10)
    context = evaluate_context(rows, budget=120)
    assert context["budget"] == 120
    assert context["items_dropped_total"] > 0, context
    assert all(row["tokens_used"] <= 120 for row in context["per_query"])
    assert (
        context["items_included_total"] + context["items_dropped_total"] == 200
    )


def test_cli_runs_offline_and_is_deterministic():
    """The documented offline path: no key, no network, JSON on stdout.

    Runs at a small ``--sizes`` value to keep the suite bounded; the invariants
    it checks (gold retrieved, contradictions resolved, isolation passed, the
    honesty labels) are the ones the instrument reports at any size.
    """
    first = subprocess.run(
        [sys.executable, "bench/agent_sim_eval.py", "--seed", "42", "--sizes", "200"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 0, f"the offline agent sim failed:\n{first.stderr}"
    report = json.loads(first.stdout)
    assert report["seed"] == 42
    assert len(report["runs"]) == 1
    run = report["runs"][0]
    assert run["size"] == 200
    metrics = run["metrics"]
    for key in (
        "retrieval_accuracy@1",
        "retrieval_accuracy@5",
        "retrieval_accuracy@10",
        "old_info_recovered@1",
        "old_info_recovered@5",
        "old_info_recovered@10",
        "current_outranks_obsolete",
        "contradiction_resolved",
        "consolidation_quality",
        "tokens_consumed",
        "latency_ms",
        "agent_isolation",
    ):
        assert key in metrics, f"missing metric {key}"
    assert metrics["retrieval_accuracy@10"] == 1.0
    assert metrics["contradiction_resolved"] == 1.0
    assert metrics["agent_isolation"]["passed"] is True
    assert metrics["agent_isolation"]["leakage_count"] == 0
    # The honesty labels travel with the report: own-scenario only.
    assert "own-scenario" in run["scenario"]["label"]
    assert run["scenario"]["disclaimer"]

    # Same seed, same stable numbers: only the clock differs between runs.
    second = subprocess.run(
        [sys.executable, "bench/agent_sim_eval.py", "--seed", "42", "--sizes", "200"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    assert _stable(json.loads(second.stdout)) == _stable(report)


def test_cli_refuses_bad_sizes():
    """A non-positive or non-integer size is a loud refusal, exit code 2."""
    assert main(["--sizes", "0"]) == 2
    assert main(["--sizes", "abc"]) == 2