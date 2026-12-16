"""Tests for bench/memory_eval.py: the own LongMemEval-inspired scenario.

Small, fast, deterministic: the scenario is built from a seed, the metric
arithmetic is checked against hand-computed values, and the CLI tests run the
tool with every endpoint variable stripped -- the scenario is offline by
construction (keyword retrieval path only, no provider, no API key, stdlib
only), and these tests prove it stays that way. No test touches the network.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.append(str(BENCH_DIR))

# Every endpoint knob the providers or the bench read: the memory eval must not
# depend on any of them, and a leftover variable must not decide a test.
_ENDPOINT_ENV_VARS = (
    "NAN_API_KEY",
    "NAN_BASE_URL",
    "NAN_EMBED_BASE_URL",
    "NAN_EMBED_API_KEY",
    "NAN_RERANK_BASE_URL",
    "NAN_RERANK_API_KEY",
    "NAN_INVALIDATIONS_PATH",
    "NAN_MEMORY_GRAPH_PATH",
    "JAI_CTX_PROVIDER",
    "JAI_CTX_EMBED_API_KEY",
)


def _clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if k not in _ENDPOINT_ENV_VARS}
    env.update(extra or {})
    return env


def _stable(report):
    """The report with its clock-read fields removed, for determinism checks.

    Latency and the generation stamp are machine measurements; every other
    number in the report is a function of the scenario and must be identical
    run over run for one seed.
    """
    volatile = {"generated_at", "latency_ms", "p50_latency_ms", "p95_latency_ms"}

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in volatile}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return strip(report)


def test_scenario_is_deterministic_per_seed():
    """Same seed, same scenario: the measurement's inputs are repeatable."""
    from memory_eval import build_scenario

    first = build_scenario(42)
    again = build_scenario(42)
    assert first == again, "the same seed produced two different scenarios"

    other = build_scenario(7)
    assert other["documents"] != first["documents"], "a different seed must pick different names"
    assert len(other["documents"]) == len(first["documents"])
    assert [q["text"] for q in other["queries"]] != [q["text"] for q in first["queries"]]
    assert other["sessions"] == first["sessions"]


def test_scenario_structure_and_ground_truth():
    """The scenario carries the documented shape: ids, sessions, families."""
    from memory_eval import build_scenario

    scenario = build_scenario(42)
    ids = {doc["id"] for doc in scenario["documents"]}
    assert len(ids) == len(scenario["documents"]), "document ids must be unique"
    assert scenario["sessions"] == 6
    assert len(scenario["queries"]) == 4
    for query in scenario["queries"]:
        assert set(query["relevant_ids"]) <= ids
        assert set(query["obsolete_ids"]) <= ids
        assert not (set(query["relevant_ids"]) & set(query["obsolete_ids"])), (
            "a fact cannot be both current and obsolete for one query"
        )
    families = {}
    for pair in scenario["pairs"]:
        families[pair["family"]] = families.get(pair["family"], 0) + 1
        assert pair["earlier_id"] in ids and pair["later_id"] in ids
        assert pair["earlier_id"] != pair["later_id"]
    assert families == {
        "temporal_change": 4,
        "contradiction": 1,
        "duplicate": 1,
        "complementary": 1,
        "unknown": 1,
    }


def test_metric_arithmetic_matches_hand_computation():
    """The metric primitives are plain arithmetic, checked by hand."""
    from memory_eval import missed_count, recovered_at_k

    # current_fact_hit / obsolete_recovered share one primitive: was any judged
    # id returned within the top-k window?
    assert recovered_at_k([3], [1, 3, 2], 1) is False
    assert recovered_at_k([3], [1, 3, 2], 2) is True
    assert recovered_at_k([3], [3], 1) is True
    assert recovered_at_k([2, 3], [3, 4], 5) is True
    assert recovered_at_k([], [1, 2], 5) is False, "no judged target is never a hit"
    assert recovered_at_k([1], [], 5) is False, "an empty ranking recovers nothing"

    # missed: judged relevant items the window did not return.
    assert missed_count([1, 2], [1], 1) == 1
    assert missed_count([1, 2], [1, 2], 5) == 0
    assert missed_count([1, 2], [3], 5) == 2
    assert missed_count([], [1], 5) == 0


def test_conflict_resolution_through_existing_components():
    """The contradiction/invalidation components resolve every family pair.

    Every expected verdict is reproduced by ``contradiction.decide``, the
    binding verdicts record an invalidation against the earlier memory that is
    in force at the pinned instant, and the non-binding verdicts record nothing.
    """
    from memory_eval import build_scenario, evaluate_conflicts

    scenario = build_scenario(42)
    result = evaluate_conflicts(scenario)
    assert result["conflict_resolved"] == 1.0, result["conflicts"]
    for entry in result["conflicts"]:
        assert entry["verdict_correct"], entry
        assert entry["state_correct"], entry
        if entry["expected_verdict"] in ("contradiction", "temporal_change"):
            assert entry["invalidation_recorded"], entry
            assert entry["invalidation_in_force"], entry
            assert entry["invalidation_target"] == entry["earlier_id"], entry
            assert entry["superseded_by"] == entry["later_id"], entry
        else:
            assert not entry["invalidation_recorded"], entry
            assert not entry["invalidation_in_force"], entry
    # The factor view: an invalidated memory is scored 0.0, not deleted.
    factors = result["factors"]
    for entry in result["conflicts"]:
        if entry["expected_verdict"] in ("contradiction", "temporal_change"):
            assert factors[entry["earlier_id"]] == 0.0, entry
            assert factors[entry["later_id"]] == 1.0, entry
    assert all(value == 1.0 for key, value in factors.items()
               if key not in {e["earlier_id"] for e in result["conflicts"]})


def test_temporal_relevance_orders_current_above_obsolete():
    """``memory.MemoryFactors`` at the pinned instant: the current fact outranks."""
    from memory_eval import build_scenario, evaluate_temporal

    scenario = build_scenario(42)
    result = evaluate_temporal(scenario)
    assert len(result["chains"]) == 4
    for chain in result["chains"]:
        assert chain["ordering_correct"], chain
        assert 0.0 < chain["obsolete_boost"] <= 1.0
        assert 0.0 < chain["current_boost"] <= 1.0
        assert chain["current_boost"] > chain["obsolete_boost"], chain


def test_graph_supersede_expansion_recovers_the_current_fact():
    """``memory_graph``: the recorded supersedes edge expands to the successor."""
    from memory_eval import build_scenario, evaluate_conflicts, evaluate_graph

    scenario = build_scenario(42)
    conflicts = evaluate_conflicts(scenario)
    graph_result = evaluate_graph(scenario, conflicts["decisions"])
    assert graph_result["supersede_edges"] == 4
    assert graph_result["edges_recorded"] == 5  # 4 supersedes + 1 contradicts
    assert graph_result["supersede_expansion_recovered"] == 4


def test_cli_runs_offline_and_is_deterministic():
    """The documented offline path: no key, no network, JSON on stdout."""
    first = subprocess.run(
        [sys.executable, "bench/memory_eval.py", "--seed", "42"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 0, f"the offline memory eval failed:\n{first.stderr}"
    report = json.loads(first.stdout)

    # Every required metric is present and shaped.
    metrics = report["metrics"]
    for key in ("current_fact_hit@1", "current_fact_hit@5", "current_fact_hit@10",
                "obsolete_recovered@1", "obsolete_recovered@5", "obsolete_recovered@10",
                "conflict_resolved", "missed", "missed_mean",
                "tokens_consumed", "tokens_consumed_mean",
                "p50_latency_ms", "p95_latency_ms"):
        assert key in metrics, f"missing metric {key}"
    assert 0.0 <= metrics["conflict_resolved"] <= 1.0
    assert metrics["p95_latency_ms"] >= metrics["p50_latency_ms"] >= 0.0
    assert report["scenario"]["sessions"] == 6
    assert report["corpus"]["documents"] == len(build_scenario_docs(42))
    assert "LongMemEval" in report["scenario"]["label"]
    assert "not LongMemEval" in report["scenario"]["label"]

    # Same seed, same stable numbers: only the clock differs between runs.
    second = subprocess.run(
        [sys.executable, "bench/memory_eval.py", "--seed", "42"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    assert _stable(json.loads(second.stdout)) == _stable(report)


def build_scenario_docs(seed):
    from memory_eval import build_scenario

    return build_scenario(seed)["documents"]


def test_cli_writes_the_out_file_and_needs_no_key():
    """--out writes the same JSON to a file instead of stdout only."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "memory_eval.json"
        proc = subprocess.run(
            [sys.executable, "bench/memory_eval.py", "--seed", "42", "--out", str(out)],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["seed"] == 42
        assert len(report["per_query"]) == 4


def test_cli_refuses_a_non_positive_top_k():
    """The ranking window must be a positive integer; anything else is refused."""
    proc = subprocess.run(
        [sys.executable, "bench/memory_eval.py", "--top-k", "0"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "top" in (proc.stderr + proc.stdout).lower()


def test_pool_rows_carry_the_production_temporal_view():
    """The evaluated pool has the shape of real ``EngramSource`` candidates.

    Every pool row carries the ``_temporal`` projection -- a
    ``sources.TemporalFields`` built from the document's own ``created_at`` /
    ``updated_at`` -- so the evaluated path ranks rows exactly the way the
    production keyword path does; the rest of the row shape is unchanged.
    """
    from memory_eval import _pool, build_scenario
    from sources import TEMPORAL_METADATA_PREFIX, TemporalFields

    scenario = build_scenario(42)
    query = scenario["queries"][0]["text"]
    rows = _pool(scenario, query)
    assert len(rows) == len(scenario["documents"])
    docs = {doc["id"]: doc for doc in scenario["documents"]}
    for row in rows:
        temporal = row.get(TEMPORAL_METADATA_PREFIX)
        assert isinstance(temporal, TemporalFields), (
            "the pool row must carry the same projection EngramSource attaches"
        )
        view = docs[row["id"]].get("_temporal") or {}
        assert temporal.created_at == view.get("created_at")
        assert temporal.updated_at == view.get("updated_at")
        assert set(row) == {
            "id", "title", "content", "scope", "keyword_score",
            TEMPORAL_METADATA_PREFIX,
        }


def test_keyword_retrieval_prefers_the_current_fact_over_the_obsolete_one():
    """The measured failure and its repair, through the evaluated path.

    The superseded fact no longer leads the query that asks for the current
    language: the current fact comes back first on every query and the
    obsolete one is ranked below it, still retrievable inside the window.
    """
    from memory_eval import (
        _pool,
        aggregate,
        build_scenario,
        evaluate_retrieval,
    )
    from providers import KeywordProvider
    from smart_retrieval import SmartRetrieval

    scenario = build_scenario(42)
    retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)
    rows = evaluate_retrieval(scenario, 10, retriever)
    for row in rows:
        assert row["retrieved"][0] == row["relevant"][0], row
        assert row["obsolete"][0] in row["retrieved"], row
        assert row["retrieved"].index(row["relevant"][0]) < row["retrieved"].index(
            row["obsolete"][0]
        ), row
    metrics = aggregate(rows, 10)
    assert metrics["current_fact_hit@1"] == 1.0
    assert metrics["obsolete_recovered@1"] == 0.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All memory eval tests passed.")