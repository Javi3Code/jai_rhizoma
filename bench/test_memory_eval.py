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

    # The per-ability breakdown (T27) rides beside the pinned metrics, and the
    # scenario stays our own deterministic construction, not LongMemEval (S18).
    slices = report["ability_slices"]
    for ability in (
        "information_extraction",
        "multi_session_reasoning",
        "temporal_reasoning",
        "knowledge_update",
        "abstention",
    ):
        assert ability in slices, f"missing ability slice {ability}"
    assert "not LongMemEval" in slices["note"]
    assert "S18" in slices["note"]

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


def test_abstention_queries_are_zero_overlap_and_deterministic():
    """The abstention slice: queries no document of the corpus can support.

    Every token of every abstention query (after stopword removal, the same
    tokenization ``keyword_score`` reads) must be disjoint from the corpus
    vocabulary, so the keyword overlap coefficient is exactly 0.0 against every
    document. The construction is seeded like the scenario: same seed, same
    queries; a different seed draws different held-out words.
    """
    from memory_eval import build_abstention_queries, build_scenario
    from run_benchmark import tokenize

    scenario = build_scenario(42)
    corpus_tokens = set()
    for doc in scenario["documents"]:
        corpus_tokens.update(tokenize(f"{doc['title']} {doc['content']}"))

    queries = build_abstention_queries(42)
    assert len(queries) == 6, "the slice needs a stable number of queries"
    assert queries == build_abstention_queries(42), "same seed must build the same queries"

    other = build_abstention_queries(7)
    assert [q["text"] for q in other] != [q["text"] for q in queries], (
        "a different seed must draw different held-out words"
    )

    for query in queries:
        assert query["zero_overlap_verified"] is True
        text_tokens = set(tokenize(query["text"]))
        assert text_tokens, "an abstention query must be a real query"
        assert len(text_tokens) >= 3, query
        assert not (text_tokens & corpus_tokens), (
            f"the query leaks corpus tokens: {sorted(text_tokens & corpus_tokens)} in {query['text']!r}"
        )


def test_abstention_slice_measures_the_shipped_keyword_path_honestly():
    """What the shipped retrieval does on zero-overlap queries (T30 measured).

    The evaluated path is ``SmartRetrieval`` + ``KeywordProvider`` exactly as
    the scenario measures it. The documented criterion: retrieval presents no
    confident match when the ranking is empty or every returned row carries
    ``keyword_score == 0.0`` -- the same "lexical signal is not conclusive"
    threshold ``gating.should_use_semantics`` uses (``top_score <= 0.0``).
    Measured improvement (T30): the keyword branch now abstains on a
    zero-overlap query -- when the best candidate keyword score is ``<= 0.0``
    it returns ``[]`` after scope filtering -- so ``strict_empty_ranking_rate``
    is 1.0 (it was 0.0 before T30, when the branch returned up to ``top_k``
    zero-score rows) and ``abstention_rate`` stays 1.0.
    """
    from memory_eval import build_scenario, evaluate_abstention
    from providers import KeywordProvider
    from smart_retrieval import SmartRetrieval

    scenario = build_scenario(42)
    retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)
    result = evaluate_abstention(scenario, 10, retriever)

    assert result["queries"] == 6
    assert result["abstention_correct_count"] == 6
    assert result["abstention_rate"] == 1.0, result
    assert result["strict_empty_ranking_rate"] == 1.0, (
        "T30: the keyword branch abstains on zero-overlap queries"
    )
    for row in result["rows"]:
        assert row["empty_ranking"] is True, row
        assert row["returned_count"] == 0, row
        assert row["returned_ids"] == [], row
        assert row["top_keyword_score"] == 0.0, row
        assert row["top_hybrid_score"] == 0.0, row
        assert row["abstention_correct"] is True, row
    assert "keyword_score" in result["criterion"]
    assert "should_use_semantics" in result["criterion"]
    # The finding records the measured improvement, not the old junk behaviour.
    assert "T30" in result["finding"]
    assert "0.0 -> 1.0" in result["finding"]


def test_ability_mapping_covers_the_five_abilities_and_every_family():
    """The per-ability breakdown maps families + the new slice, labelled honestly.

    The five LongMemEval ability names are the reporting shape only: the
    scenario is our own deterministic construction (S17/S18), every scenario
    family appears in the mapping exactly once (mapped or explicitly unmapped),
    and the abstention slice sits inside the breakdown under its own key.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    slices = report["ability_slices"]
    abilities = (
        "information_extraction",
        "multi_session_reasoning",
        "temporal_reasoning",
        "knowledge_update",
        "abstention",
    )
    for ability in abilities:
        assert ability in slices, f"missing ability slice {ability}"
    assert "not LongMemEval" in slices["note"]
    assert "S18" in slices["note"]

    mapping = slices["mapping"]
    mapped = set()
    for ability in abilities:
        mapped.update(mapping[ability]["families"])
    mapped.update(mapping["unmapped_families"]["families"])
    assert mapped == {
        "temporal_change",
        "contradiction",
        "duplicate",
        "complementary",
        "unknown",
    }, "every scenario family must appear in the mapping exactly once"
    assert mapping["abstention"]["families"] == [], (
        "the abstention slice is built from queries, not from a corpus family"
    )


def test_ability_slice_numbers_derive_from_the_reported_structures():
    """The slice numbers are plain arithmetic over the report's own structures.

    Nothing is recomputed behind the slice's back: each ability number equals
    the value the same report's ``conflicts``/``temporal``/``per_query`` rows
    give when counted by hand, so the breakdown cannot drift from the pinned
    evidence it summarises.
    """
    from memory_eval import recovered_at_k, run_memory_eval

    report = run_memory_eval(42)
    slices = report["ability_slices"]
    rows = report["per_query"]
    conflicts = report["conflicts"]

    # information_extraction: the current fact of each chain query, retrieved.
    ie = slices["information_extraction"]
    assert ie["queries"] == 4
    assert ie["current_fact_hit@1"] == sum(
        1.0 for row in rows if recovered_at_k(row["relevant"], row["retrieved"], 1)
    ) / 4

    # multi_session_reasoning: the duplicate and complementary pairs resolved.
    msr = slices["multi_session_reasoning"]
    msr_pairs = [c for c in conflicts if c["family"] in ("duplicate", "complementary")]
    assert msr["pairs"] == 2
    assert msr["resolved"] == sum(1 for c in msr_pairs if c["state_correct"])
    assert msr["rate"] == msr["resolved"] / 2

    # temporal_reasoning: the migrated fact outranks its obsolete predecessor.
    tr = slices["temporal_reasoning"]
    chains = report["temporal"]
    assert tr["chains"] == 4
    assert tr["ordering_correct"] == sum(1 for ch in chains if ch["ordering_correct"])
    assert tr["verdict_rate"] == sum(
        1 for c in conflicts if c["family"] == "temporal_change" and c["verdict_correct"]
    ) / 4

    # knowledge_update: the binding families invalidated in force, and the
    # obsolete fact no longer leading the query that asks for the current one.
    ku = slices["knowledge_update"]
    ku_pairs = [
        c for c in conflicts if c["family"] in ("temporal_change", "contradiction")
    ]
    assert ku["pairs"] == 5
    assert ku["invalidation_state_correct"] == sum(
        1 for c in ku_pairs if c["verdict_correct"] and c["state_correct"]
    )
    assert ku["obsolete_recovered@1"] == sum(
        1.0 for row in rows if recovered_at_k(row["obsolete"], row["retrieved"], 1)
    ) / 4

    # abstention: the slice's own measured rate, carried into the breakdown.
    assert slices["abstention"]["abstention_rate"] == (
        slices["abstention"]["abstention_correct_count"] / slices["abstention"]["queries"]
    )


# --- the metamemory calibration slice (T32) --------------------------------------


def test_calibration_slice_meets_its_documented_shape():
    """The T32 slice: ECE, accuracy, bins and the abstention check, labelled.

    The slice is our own deterministic scenario measurement (S17/S18): the
    label must say it is a scenario metric and not LongMemEval, and every
    documented key must be present.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    cal = report["calibration"]
    for key in (
        "label",
        "n_bins",
        "confidence_ece",
        "confidence_accuracy",
        "confidence_bins",
        "pairs",
        "abstention_confidence",
        "method",
    ):
        assert key in cal, f"missing calibration key {key}"
    assert cal["n_bins"] == 10
    assert 0.0 <= cal["confidence_ece"] <= 1.0
    assert 0.0 <= cal["confidence_accuracy"] <= 1.0
    assert "not LongMemEval" in cal["label"]
    assert "scenario metric" in cal["label"]
    assert "S18" in cal["label"]


def test_calibration_numbers_derive_from_the_reported_pairs():
    """No claim without data: the ECE and the bins are arithmetic over ``pairs``.

    Every pair's confidence comes from the ranked rows of its own query --
    enriched read-only with the ``_temporal`` projection the ranking's recency
    tie-break itself read -- and its correctness is the gold top-1 verdict, so
    the slice cannot drift from the pinned evidence: the same pairs recomputed
    through ``metamemory`` give the same numbers, and the accuracy equals the
    pinned ``current_fact_hit@1``.

    Measured before/after the T32 continuation (seed 42): the raw-margin-only
    signal read confidence 0.0 on every chain query (the current and the
    obsolete fact tie on keyword_score and the recency tie-break decides the
    order), giving confidence_ece 1.0 against accuracy 1.0. With the recency
    evidence term the tied winner -- 70 days newer than its runner-up, past the
    documented 30-day saturation -- carries confidence 3/7 (the structural
    keyword overlap 3/7 of the current fact), so confidence_ece is 4/7: the
    ranking is systematically under-confident, not wrong.
    """
    from memory_eval import run_memory_eval
    from metamemory import expected_calibration_error, reliability_bins

    report = run_memory_eval(42)
    cal = report["calibration"]
    pairs = [(p["confidence"], p["correct"]) for p in cal["pairs"]]
    assert len(pairs) == 4, "one pair per chain query"
    assert cal["confidence_ece"] == expected_calibration_error(pairs, n_bins=cal["n_bins"])
    assert cal["confidence_bins"] == list(
        reliability_bins(pairs, n_bins=cal["n_bins"])
    )
    assert cal["confidence_accuracy"] == sum(
        1 for _, correct in pairs if correct
    ) / len(pairs)
    # The pinned evidence: current_fact_hit@1 == 1.0, so every gold top-1 is right.
    assert cal["confidence_accuracy"] == 1.0
    for pair in cal["pairs"]:
        assert 0.0 <= pair["confidence"] <= 1.0
        assert pair["correct"] in (0, 1)
        assert pair["query"]
    # The T32 continuation's measured result: the recency evidence lifts every
    # tied chain query above the zero-margin floor, to the structural overlap
    # 3/7, and the ECE drops from 1.0 to 4/7 (under-confidence, not error).
    for pair in cal["pairs"]:
        assert pair["confidence"] > 0.0, pair
        assert abs(pair["confidence"] - 3.0 / 7.0) < 1e-12, pair
    assert abs(cal["confidence_ece"] - 4.0 / 7.0) < 1e-12, cal["confidence_ece"]


def test_abstention_confidence_is_zero_on_zero_overlap_queries():
    """The abstention check: confidence reads 0.0 where the corpus supports nothing.

    The abstention queries have zero overlap with the corpus, the keyword
    branch abstains (T30) and the ranking comes back empty, so
    ``confidence_from_results`` reads the abstention floor: every abstention
    query reports confidence exactly 0.0.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    abst = report["calibration"]["abstention_confidence"]
    assert abst["queries"] == 6
    assert abst["mean_confidence"] == 0.0
    assert abst["max_confidence"] == 0.0
    assert abst["check_passed"] is True
    assert "0.0" in abst["check"]


def test_calibration_is_deterministic_across_runs():
    """The calibration slice is a function of the scenario: same seed, same data."""
    from memory_eval import run_memory_eval

    first = run_memory_eval(42)
    second = run_memory_eval(42)
    assert first["calibration"] == second["calibration"]


def test_existing_metric_keys_and_values_are_untouched_by_the_slices():
    """The slices add a new key; the pinned metrics keep their exact shape.

    T27 extends the report without changing it: ``metrics`` carries exactly the
    documented keys with the same values the base measurement produced (seed
    42), and the new ability numbers live only under ``ability_slices``.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    metrics = report["metrics"]
    assert set(metrics) == {
        "current_fact_hit@1",
        "current_fact_hit@5",
        "current_fact_hit@10",
        "obsolete_recovered@1",
        "obsolete_recovered@5",
        "obsolete_recovered@10",
        "missed",
        "missed_mean",
        "tokens_consumed",
        "tokens_consumed_mean",
        "p50_latency_ms",
        "p95_latency_ms",
        "conflict_resolved",
    }, "no new key may fold into the pinned metrics"
    assert metrics["current_fact_hit@1"] == 1.0
    assert metrics["current_fact_hit@5"] == 1.0
    assert metrics["current_fact_hit@10"] == 1.0
    assert metrics["obsolete_recovered@1"] == 0.0
    assert metrics["obsolete_recovered@5"] == 1.0
    assert metrics["obsolete_recovered@10"] == 1.0
    assert metrics["missed"] == 0
    assert metrics["missed_mean"] == 0.0
    assert metrics["tokens_consumed"] == 432
    assert metrics["tokens_consumed_mean"] == 108.0
    assert metrics["conflict_resolved"] == 1.0
    assert metrics["p95_latency_ms"] >= metrics["p50_latency_ms"] >= 0.0


def test_report_is_deterministic_including_the_new_slices():
    """Seed 42 fixes identical non-latency numbers across runs, slices included."""
    from memory_eval import run_memory_eval

    first = run_memory_eval(42)
    second = run_memory_eval(42)
    assert _stable(first) == _stable(second)
    assert first["ability_slices"] == second["ability_slices"]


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


# --- the prospective memory slice (T33) ----------------------------------------


def test_prospective_slice_meets_its_documented_shape():
    """The T33 slice: intentions at the pinned instant, labelled honestly.

    The slice is our own deterministic scenario measurement (S17/S18): the
    label must say it is a scenario metric and not LongMemEval, the disclaimer
    must carry the exact quality-claim boundary, and every documented key must
    be present.
    """
    from memory_eval import NOW_ISO, run_memory_eval

    report = run_memory_eval(42)
    assert "prospective" in report, "the prospective slice rides as a top-level key"
    pro = report["prospective"]
    for key in (
        "label",
        "disclaimer",
        "method",
        "now",
        "intention_count",
        "metrics",
        "gold_due_ids",
        "due_ids",
        "expected_due_order",
        "event",
        "triggered_ids",
        "upcoming_ids",
        "rows",
    ):
        assert key in pro, f"missing prospective key {key}"
    assert set(pro["metrics"]) == {
        "due_recall",
        "due_precision",
        "event_trigger_accuracy",
        "completion_idempotence",
        "determinism",
    }
    assert pro["now"] == NOW_ISO, "the slice reads the scenario's pinned instant"
    assert "not LongMemEval" in pro["label"]
    assert "S18" in pro["label"]
    assert "T33" in pro["label"]
    assert (
        "deterministic scenario metrics, not a quality claim"
        in pro["disclaimer"].lower()
    )


def test_prospective_metrics_are_exact_and_pinned():
    """Every prospective metric is exact over the seeded scenario (seed 42).

    The gold due set is the three pending time-triggered intentions due at or
    before the pinned instant -- including the boundary one due exactly at now
    and the equal-due pair that pins the (due, created, id) total order; the
    future one is upcoming, not due; the event surface returns exactly the
    matching pending event intention; completion is idempotent; the order is
    insertion-order independent.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    pro = report["prospective"]
    metrics = pro["metrics"]
    assert metrics["due_recall"] == 1.0
    assert metrics["due_precision"] == 1.0
    assert metrics["event_trigger_accuracy"] == 1.0
    assert metrics["completion_idempotence"] is True
    assert metrics["determinism"] is True
    assert pro["due_ids"] == [
        "prospective-due-past",
        "prospective-due-past-b",
        "prospective-due-exact",
    ]
    assert pro["expected_due_order"] == pro["due_ids"]
    assert pro["gold_due_ids"] == [
        "prospective-due-exact",
        "prospective-due-past",
        "prospective-due-past-b",
    ]
    assert pro["event"] == "deploy-freeze"
    assert pro["triggered_ids"] == ["prospective-event-match"]
    assert pro["upcoming_ids"] == ["prospective-due-future"]


def test_prospective_rows_derive_from_the_seeded_intentions():
    """No claim without data: the rows are plain facts about the seeded intentions.

    Each row's ``expected_due`` is the documented rule (pending, time-triggered,
    ``due_at <= now``) recomputed from the intention itself, and
    ``observed_due`` is membership in the slice's measured ``due_ids``, so the
    slice cannot drift from the evidence it reports.
    """
    from datetime import datetime

    from memory_eval import build_prospective_intentions, run_memory_eval

    report = run_memory_eval(42)
    pro = report["prospective"]
    intentions = build_prospective_intentions(42)
    assert pro["intention_count"] == len(intentions) == 8
    assert len(pro["rows"]) == 8
    by_id = {i.id: i for i in intentions}
    now = datetime.fromisoformat(pro["now"])
    gold = set(pro["gold_due_ids"])
    observed = set(pro["due_ids"])
    for row in pro["rows"]:
        intention = by_id[row["id"]]
        assert row["trigger_kind"] == intention.trigger_kind
        assert row["status"] == intention.status
        assert row["due_at"] == intention.due_at
        expected = (
            intention.status == "pending"
            and intention.trigger_kind == "at"
            and datetime.fromisoformat(intention.due_at) <= now
        )
        assert row["expected_due"] == expected, row
        assert row["expected_due"] == (row["id"] in gold), row
        assert row["observed_due"] == (row["id"] in observed), row
        assert row["observed_due"] == row["expected_due"], row
    # The non-due statuses are excluded by the status filter, not by time.
    statuses = {row["id"]: row["status"] for row in pro["rows"]}
    assert statuses["prospective-done"] == "done"
    assert statuses["prospective-cancelled"] == "cancelled"
    for closed in ("prospective-done", "prospective-cancelled"):
        row = next(r for r in pro["rows"] if r["id"] == closed)
        assert row["expected_due"] is False and row["observed_due"] is False, row


def test_prospective_intentions_are_seeded_and_deterministic():
    """The builder is seeded like the scenario: same seed, same intentions.

    The structure (ids, kinds, statuses, instants) is fixed by the slice; only
    the content names come from the seed's stream, so a different seed draws
    different names while every metric stays the same.
    """
    from memory_eval import build_prospective_intentions

    first = build_prospective_intentions(42)
    assert first == build_prospective_intentions(42)
    other = build_prospective_intentions(7)
    assert [i.id for i in other] == [i.id for i in first], (
        "the slice's structure is seed-independent"
    )
    assert [i.content for i in other] != [i.content for i in first], (
        "a different seed must draw different content names"
    )


def test_prospective_slice_is_deterministic_and_leaves_pinned_metrics_untouched():
    """The slice is a function of the scenario and folds nothing into ``metrics``.

    Same seed, same prospective numbers; the new top-level key never appears
    inside the pinned ``metrics`` mapping (S3: the result contract is frozen).
    """
    from memory_eval import run_memory_eval

    first = run_memory_eval(42)
    second = run_memory_eval(42)
    assert first["prospective"] == second["prospective"]
    assert "prospective" not in first["metrics"]
    assert set(first["metrics"]) == {
        "current_fact_hit@1",
        "current_fact_hit@5",
        "current_fact_hit@10",
        "obsolete_recovered@1",
        "obsolete_recovered@5",
        "obsolete_recovered@10",
        "missed",
        "missed_mean",
        "tokens_consumed",
        "tokens_consumed_mean",
        "p50_latency_ms",
        "p95_latency_ms",
        "conflict_resolved",
    }


# --- the procedural memory slice (T34) ------------------------------------------


def test_procedural_slice_meets_its_documented_shape():
    """The T34 slice: seeded procedures measured through the pure functions.

    The slice is our own deterministic scenario measurement (S17/S18): the
    label must say it is a scenario metric and not LongMemEval, the disclaimer
    must carry the exact quality-claim boundary, and every documented key must
    be present.
    """
    from memory_eval import NOW_ISO, run_memory_eval

    report = run_memory_eval(42)
    assert "procedural" in report, "the procedural slice rides as a top-level key"
    proc = report["procedural"]
    for key in (
        "label",
        "disclaimer",
        "method",
        "now",
        "procedure_count",
        "metrics",
        "queries",
        "rows",
    ):
        assert key in proc, f"missing procedural key {key}"
    assert set(proc["metrics"]) == {
        "selection_accuracy",
        "success_rate_accuracy",
        "outcome_recorded",
        "determinism",
    }
    assert proc["now"] == NOW_ISO, "the slice reads the scenario's pinned instant"
    assert "not LongMemEval" in proc["label"]
    assert "S18" in proc["label"]
    assert "T34" in proc["label"]
    assert (
        "deterministic scenario metrics, not a quality claim"
        in proc["disclaimer"].lower()
    )


def test_procedural_metrics_are_exact_and_pinned():
    """Every procedural metric is exact over the seeded scenario (seed 42).

    Selection: the two seeded queries each name the tokens of exactly one
    procedure's name/tags/steps, and the documented total order (overlap desc,
    success_rate desc, id asc) puts that procedure on top. Success rates are
    the seeded counters' exact arithmetic. Outcome recording bumps one counter
    by one and stamps the injected now. Determinism holds across builds and
    insertion orders.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    proc = report["procedural"]
    metrics = proc["metrics"]
    assert metrics["selection_accuracy"] == 1.0
    assert metrics["success_rate_accuracy"] == 1.0
    assert metrics["outcome_recorded"] is True
    assert metrics["determinism"] is True
    by_query = {row["query"]: row for row in proc["queries"]}
    assert by_query["deploy rollback"]["gold_id"] == "procedural-deploy-rollback"
    assert by_query["deploy rollback"]["ranked_ids"][0] == "procedural-deploy-rollback"
    # The full order pins the tie-breaks: canary carries one query token;
    # the zero-overlap procedures follow by success_rate desc, then id asc.
    assert by_query["deploy rollback"]["ranked_ids"] == [
        "procedural-deploy-rollback",
        "procedural-deploy-canary",
        "procedural-db-migrate",
        "procedural-backup-verify",
        "procedural-cache-warm",
        "procedural-log-rotate",
    ]
    assert by_query["database migration"]["gold_id"] == "procedural-db-migrate"
    assert by_query["database migration"]["ranked_ids"][0] == "procedural-db-migrate"


def test_procedural_rows_derive_from_the_seeded_procedures():
    """No claim without data: the rows are plain facts about the seeded procedures.

    Each row's counters and rate are the procedure's own field values and the
    documented success_rate arithmetic, and ``expected_success_rate`` is the
    seeded counter pair's pinned ratio, so the slice cannot drift from the
    evidence it reports.
    """
    from memory_eval import build_procedural_procedures, run_memory_eval

    report = run_memory_eval(42)
    proc = report["procedural"]
    procedures = build_procedural_procedures(42)
    assert proc["procedure_count"] == len(procedures) == 6
    assert len(proc["rows"]) == 6
    by_id = {p.id: p for p in procedures}
    expected_rates = {
        "procedural-deploy-rollback": 8 / 9,
        "procedural-deploy-canary": 1 / 5,
        "procedural-db-migrate": 1.0,
        "procedural-cache-warm": 0.5,
        "procedural-log-rotate": 0.0,
        "procedural-backup-verify": 0.5,
    }
    for row in proc["rows"]:
        procedure = by_id[row["id"]]
        assert row["name"] == procedure.name
        assert row["tags"] == list(procedure.tags)
        assert row["successes"] == procedure.successes
        assert row["failures"] == procedure.failures
        trials = procedure.successes + procedure.failures
        rate = procedure.successes / trials if trials else 0.0
        assert row["success_rate"] == rate, row
        assert row["expected_success_rate"] == expected_rates[row["id"]], row
        assert row["success_rate"] == row["expected_success_rate"], row


def test_procedural_procedures_are_seeded_and_deterministic():
    """The builder is seeded like the scenario: same seed, same procedures.

    The structure (ids, steps, counters) is fixed by the slice; only the name
    tokens come from the seed's stream, so a different seed draws different
    names while every metric stays the same.
    """
    from memory_eval import build_procedural_procedures

    first = build_procedural_procedures(42)
    assert first == build_procedural_procedures(42)
    other = build_procedural_procedures(7)
    assert [p.id for p in other] == [p.id for p in first], (
        "the slice's structure is seed-independent"
    )
    assert [p.name for p in other] != [p.name for p in first], (
        "a different seed must draw different name tokens"
    )


def test_procedural_slice_is_deterministic_and_leaves_pinned_metrics_untouched():
    """The slice is a function of the scenario and folds nothing into ``metrics``.

    Same seed, same procedural numbers; the new top-level key never appears
    inside the pinned ``metrics`` mapping (S3: the result contract is frozen).
    """
    from memory_eval import run_memory_eval

    first = run_memory_eval(42)
    second = run_memory_eval(42)
    assert first["procedural"] == second["procedural"]
    assert "procedural" not in first["metrics"]
    assert set(first["metrics"]) == {
        "current_fact_hit@1",
        "current_fact_hit@5",
        "current_fact_hit@10",
        "obsolete_recovered@1",
        "obsolete_recovered@5",
        "obsolete_recovered@10",
        "missed",
        "missed_mean",
        "tokens_consumed",
        "tokens_consumed_mean",
        "p50_latency_ms",
        "p95_latency_ms",
        "conflict_resolved",
    }


# --- the retention memory slice (T35) ----------------------------------------------


def test_retention_slice_meets_its_documented_shape():
    """The T35 slice: seeded items measured through the pure functions.

    The slice is our own deterministic scenario measurement (S17/S18): the
    label must say it is a scenario metric and not LongMemEval, the disclaimer
    must carry the exact quality-claim boundary, and every documented key must
    be present.
    """
    from memory_eval import NOW_ISO, RETENTION_THRESHOLD, run_memory_eval

    report = run_memory_eval(42)
    assert "retention" in report, "the retention slice rides as a top-level key"
    ret = report["retention"]
    for key in (
        "label",
        "disclaimer",
        "method",
        "now",
        "threshold",
        "half_life_days",
        "item_count",
        "metrics",
        "gold_retain_ids",
        "gold_archive_ids",
        "retained_ids",
        "archive_candidate_ids",
        "rows",
    ):
        assert key in ret, f"missing retention key {key}"
    assert set(ret["metrics"]) == {
        "retention_decision_accuracy",
        "archived_recall",
        "archived_precision",
        "archive_preserves_fields",
        "no_item_deleted",
        "determinism",
    }
    assert ret["now"] == NOW_ISO, "the slice reads the scenario's pinned instant"
    assert ret["threshold"] == RETENTION_THRESHOLD
    assert "not LongMemEval" in ret["label"]
    assert "S18" in ret["label"]
    assert "T35" in ret["label"]
    assert (
        "deterministic scenario metrics, not a quality claim"
        in ret["disclaimer"].lower()
    )


def test_retention_metrics_are_exact_and_pinned():
    """Every retention metric is exact over the seeded scenario (seed 42).

    The gold decisions are the slice's documented rule: the fresh high-salience
    item and the recently-accessed one (despite its age) are retained; the old
    unused item and the invalidated one are archive candidates; the
    already-archived item is a passthrough. Archiving the gold archive ids is
    append-only: every id survives, every other field is verbatim, the
    already-archived id keeps its original stamp, and re-archiving is
    idempotent. Determinism holds across builds and insertion orders.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    ret = report["retention"]
    metrics = ret["metrics"]
    assert metrics["retention_decision_accuracy"] == 1.0
    assert metrics["archived_recall"] == 1.0
    assert metrics["archived_precision"] == 1.0
    assert metrics["archive_preserves_fields"] is True
    assert metrics["no_item_deleted"] is True
    assert metrics["determinism"] is True
    assert ret["gold_retain_ids"] == [
        "retention-fresh-salient",
        "retention-recently-accessed",
    ]
    assert ret["gold_archive_ids"] == [
        "retention-invalidated",
        "retention-old-unused",
    ]
    # Score desc, id asc: both retained items saturate at 1.0, so the tie
    # breaks by id; the archive candidates follow the same order.
    assert ret["retained_ids"] == [
        "retention-fresh-salient",
        "retention-recently-accessed",
    ]
    assert ret["archive_candidate_ids"] == [
        "retention-old-unused",
        "retention-invalidated",
    ]


def test_retention_rows_derive_from_the_seeded_items():
    """No claim without data: the rows are plain facts about the seeded items.

    Each row carries the item's own field values and the score the shipped
    formula gives it; ``expected_decision`` is the documented rule recomputed
    from the row itself (invalidated -> archive, archived -> passthrough,
    otherwise score >= threshold retains) and ``observed_decision`` is the
    slice's measured decision, so the slice cannot drift from the evidence.
    """
    from memory_eval import (
        RETENTION_THRESHOLD,
        build_retention_items,
        run_memory_eval,
    )
    from memory_retention import retention_score

    report = run_memory_eval(42)
    ret = report["retention"]
    items = build_retention_items(42)
    assert ret["item_count"] == len(items) == 5
    assert len(ret["rows"]) == 5
    by_id = {item.id: item for item in items}
    now = ret["now"]
    for row in ret["rows"]:
        item = by_id[row["id"]]
        assert row["created_at"] == item.created_at
        assert row["last_accessed_at"] == item.last_accessed_at
        assert row["access_count"] == item.access_count
        assert row["salience"] == item.salience
        assert row["invalidated"] is item.invalidated
        assert row["archived_at"] == item.archived_at
        assert row["retention_score"] == retention_score(item, now=now)
        if item.archived_at is not None:
            expected = "passthrough"
        elif item.invalidated:
            expected = "archive"
        elif row["retention_score"] >= RETENTION_THRESHOLD:
            expected = "retain"
        else:
            expected = "archive"
        assert row["expected_decision"] == expected, row
        assert row["observed_decision"] == expected, row


def test_retention_items_are_seeded_and_deterministic():
    """The builder is seeded like the scenario: same seed, same items.

    The structure (ids, instants, counters, salience, flags) is fixed by the
    slice; only the content names come from the seed's stream, so a different
    seed draws different names while every metric stays the same.
    """
    from memory_eval import build_retention_items

    first = build_retention_items(42)
    assert first == build_retention_items(42)
    other = build_retention_items(7)
    assert [item.id for item in other] == [item.id for item in first], (
        "the slice's structure is seed-independent"
    )
    assert [item.content for item in other] != [item.content for item in first], (
        "a different seed must draw different content names"
    )


def test_retention_slice_is_deterministic_and_leaves_pinned_metrics_untouched():
    """The slice is a function of the scenario and folds nothing into ``metrics``.

    Same seed, same retention numbers; the new top-level key never appears
    inside the pinned ``metrics`` mapping (S3: the result contract is frozen).
    """
    from memory_eval import run_memory_eval

    first = run_memory_eval(42)
    second = run_memory_eval(42)
    assert first["retention"] == second["retention"]
    assert "retention" not in first["metrics"]
    assert set(first["metrics"]) == {
        "current_fact_hit@1",
        "current_fact_hit@5",
        "current_fact_hit@10",
        "obsolete_recovered@1",
        "obsolete_recovered@5",
        "obsolete_recovered@10",
        "missed",
        "missed_mean",
        "tokens_consumed",
        "tokens_consumed_mean",
        "p50_latency_ms",
        "p95_latency_ms",
        "conflict_resolved",
    }


# --- the activation memory slice (T36) ----------------------------------------------


def test_activation_slice_meets_its_documented_shape():
    """The T36 slice: seeded relations measured through the pure functions.

    The slice is our own deterministic scenario measurement (S17/S18): the
    label must say it is a scenario metric and not LongMemEval, the disclaimer
    must carry the exact quality-claim boundary, and every documented key must
    be present.
    """
    from memory_eval import NOW_ISO, run_memory_eval

    report = run_memory_eval(42)
    assert "activation" in report, "the activation slice rides as a top-level key"
    act = report["activation"]
    for key in (
        "label",
        "disclaimer",
        "method",
        "now",
        "seed_count",
        "relation_count",
        "metrics",
        "rows",
    ):
        assert key in act, f"missing activation key {key}"
    assert set(act["metrics"]) == {
        "top1_accuracy",
        "invalidated_excluded",
        "budget_respected",
        "determinism",
    }
    assert act["now"] == NOW_ISO, "the slice reads the scenario's pinned instant"
    assert "not LongMemEval" in act["label"]
    assert "S18" in act["label"]
    assert "T36" in act["label"]
    assert (
        "deterministic scenario metrics, not a quality claim"
        in act["disclaimer"].lower()
    )


def test_activation_metrics_are_exact_and_pinned():
    """Every activation metric is exact over the seeded scenario (seed 42).

    Nearest-neighbour amplification: each chain query's seed is its current
    fact and the gold top-1 is the superseded fact -- the heaviest valid edge
    of the seeded graph. The contradicts edge invalidated before the pinned
    instant is never traversed, the §5.5 budget is respected, and two
    insertion orders of the same relation set give the same maps.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    metrics = report["activation"]["metrics"]
    assert metrics["top1_accuracy"] == 1.0
    assert metrics["invalidated_excluded"] is True
    assert metrics["budget_respected"] is True
    assert metrics["determinism"] is True


def test_activation_rows_derive_from_the_seeded_graph():
    """No claim without data: the rows are plain facts about the seeded relations.

    Each row's activation map is recomputed through the shipped module over the
    slice's own relation graph, its top-1 comes from ``top_activated``'s
    documented total order, the invalidated target never appears in any map,
    and the additions stay inside the per-hop budget ``total_factor * len(seeds)`
    times the hop count -- exact data, not a bound.
    """
    from memory_activation import spread_activation, top_activated
    from memory_eval import build_activation_graph, build_scenario, run_memory_eval

    report = run_memory_eval(42)
    act = report["activation"]
    relations = build_activation_graph(42)
    scenario = build_scenario(42)
    pairs_by_family = {pair["family"]: pair for pair in scenario["pairs"]}
    invalidated_target = pairs_by_family["unknown"]["earlier_id"]

    assert act["seed_count"] == len(scenario["queries"]) == 4
    assert act["relation_count"] == len(relations) == 16
    assert len(act["rows"]) == 4
    for row in act["rows"]:
        scores = spread_activation(relations, [row["seed_id"]], now=act["now"])
        assert row["activation"] == scores, row
        neighbours = {
            key: value for key, value in scores.items() if key != row["seed_id"]
        }
        top = top_activated(neighbours, limit=1)
        assert row["top1_id"] == top[0][0], row
        assert row["top1_correct"] == (row["top1_id"] == row["gold_id"]), row
        assert invalidated_target not in scores, (
            "an edge invalidated at the pinned instant is never activated"
        )
        # The seeded graph's exact shape: seed + obsolete + branch + filler.
        assert row["additions"] == 3, row
        assert row["additions"] <= 2 * 2 * 1, row  # hops(2) * total_factor(2) * seeds(1)
    assert all(row["top1_correct"] for row in act["rows"])


def test_activation_builder_is_seeded_and_deterministic():
    """The builder is seeded like the scenario: same seed, same graph.

    The relation structure (ids, kinds, weights, instants) is fixed by the
    slice, so every metric is seed-independent; the document titles the rows
    carry come from the scenario's seed, so a different seed draws different
    titles while the structure stays identical.
    """
    from memory_eval import build_activation_graph, run_memory_eval

    first = build_activation_graph(42)
    assert first == build_activation_graph(42)
    other = build_activation_graph(7)
    shape = lambda relations: [
        (r.src_id, r.dst_id, r.kind, r.weight, r.valid_from, r.invalid_at)
        for r in relations
    ]
    assert shape(other) == shape(first), "the slice's structure is seed-independent"
    titles_42 = [row["seed_title"] for row in run_memory_eval(42)["activation"]["rows"]]
    titles_7 = [row["seed_title"] for row in run_memory_eval(7)["activation"]["rows"]]
    assert titles_42 != titles_7, "a different seed must draw different titles"


def test_activation_slice_is_deterministic_and_leaves_pinned_metrics_untouched():
    """The slice is a function of the scenario and folds nothing into ``metrics``.

    Same seed, same activation numbers; the new top-level key never appears
    inside the pinned ``metrics`` mapping (S3: the result contract is frozen).
    """
    from memory_eval import run_memory_eval

    first = run_memory_eval(42)
    second = run_memory_eval(42)
    assert first["activation"] == second["activation"]
    assert "activation" not in first["metrics"]
    assert set(first["metrics"]) == {
        "current_fact_hit@1",
        "current_fact_hit@5",
        "current_fact_hit@10",
        "obsolete_recovered@1",
        "obsolete_recovered@5",
        "obsolete_recovered@10",
        "missed",
        "missed_mean",
        "tokens_consumed",
        "tokens_consumed_mean",
        "p50_latency_ms",
        "p95_latency_ms",
        "conflict_resolved",
    }


# --- the schema memory slice (T37) ----------------------------------------------


def test_schema_slice_meets_its_documented_shape():
    """The T37 slice: seeded episodes measured through the pure functions.

    The slice is our own deterministic scenario measurement (S17/S18): the
    label must say it is a scenario metric and not LongMemEval, the disclaimer
    must carry the exact quality-claim boundary, and every documented key must
    be present.
    """
    from memory_eval import DEFAULT_MAX_GIST_TOKENS, DEFAULT_MIN_SUPPORT, run_memory_eval

    report = run_memory_eval(42)
    assert "schema" in report, "the schema slice rides as a top-level key"
    sch = report["schema"]
    for key in (
        "label",
        "disclaimer",
        "method",
        "min_support",
        "max_gist_tokens",
        "episode_count",
        "topics",
        "metrics",
        "rows",
    ):
        assert key in sch, f"missing schema key {key}"
    assert set(sch["metrics"]) == {
        "schema_count",
        "gist_coverage",
        "compression_ratio",
        "determinism",
    }
    assert sch["min_support"] == DEFAULT_MIN_SUPPORT
    assert sch["max_gist_tokens"] == DEFAULT_MAX_GIST_TOKENS
    assert "not LongMemEval" in sch["label"]
    assert "S18" in sch["label"]
    assert "T37" in sch["label"]
    assert (
        "deterministic scenario metrics, not a quality claim"
        in sch["disclaimer"].lower()
    )


def test_schema_metrics_are_exact_and_pinned():
    """Every schema metric is exact over the seeded scenario (seed 42).

    The slice's own construction pins the numbers: three "deployment" episodes
    share every token but their own seeded project name, one "monitoring"
    episode is below the support boundary and one episode is untagged -- both
    skipped. The derived gist carries six of the group's tokens: coverage is
    16 covered occurrences of 18 source occurrences and compression is 6 schema
    tokens over 18 episode tokens -- honestly below 1.0, stated as measured,
    not tuned.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    sch = report["schema"]
    metrics = sch["metrics"]
    assert metrics["schema_count"] == 1
    assert sch["topics"] == ["deployment"]
    assert metrics["gist_coverage"] == 16 / 18
    assert metrics["compression_ratio"] == 6 / 18
    assert metrics["compression_ratio"] < 1.0
    assert metrics["determinism"] is True


def test_schema_rows_derive_from_the_seeded_episodes():
    """No claim without data: the rows are plain facts about the seeded episodes.

    Each row's gist, coverage and compression ratio are recomputed through the
    shipped module over the slice's own episodes, and the skipped groups leave
    no trace: no "monitoring" schema and no untagged source.
    """
    from memory_eval import build_schema_episodes, run_memory_eval
    from memory_schema import compression_ratio, derive_schemas, gist_coverage

    report = run_memory_eval(42)
    sch = report["schema"]
    episodes = build_schema_episodes(42)
    schemas = derive_schemas(episodes)
    assert sch["episode_count"] == len(episodes) == 5
    assert len(sch["rows"]) == len(schemas) == 1
    assert sch["topics"] == [record.topic for record in schemas] == ["deployment"]
    for row, record in zip(sch["rows"], schemas):
        assert row["id"] == record.id
        assert row["topic"] == record.topic
        assert row["gist"] == record.gist
        assert row["source_ids"] == list(record.source_ids)
        assert row["tags"] == list(record.tags)
        assert row["token_count"] == record.token_count
        assert row["coverage"] == gist_coverage(episodes, record)
        assert row["compression_ratio"] == compression_ratio(episodes, record)
    row = sch["rows"][0]
    assert row["source_ids"] == [
        "schema-ep-deploy-1",
        "schema-ep-deploy-2",
        "schema-ep-deploy-3",
    ]
    assert row["gist"].startswith("deployment ")
    assert "monitoring" not in sch["topics"], (
        "the below-min_support group must not derive a schema"
    )


def test_schema_builder_is_seeded_and_deterministic():
    """The builder is seeded like the scenario: same seed, same episodes.

    The structure (ids, tags, the support boundary) is fixed by the slice, so
    every metric is seed-independent; the content names come from the seed's
    stream, so a different seed draws different names while the structure stays
    identical.
    """
    from memory_eval import build_schema_episodes

    first = build_schema_episodes(42)
    assert first == build_schema_episodes(42)
    other = build_schema_episodes(7)
    assert [(ep.id, tuple(ep.tags)) for ep in other] == [
        (ep.id, tuple(ep.tags)) for ep in first
    ], "the slice's structure is seed-independent"
    assert [ep.content for ep in other] != [ep.content for ep in first], (
        "a different seed must draw different content names"
    )


def test_schema_slice_is_deterministic_and_leaves_pinned_metrics_untouched():
    """The slice is a function of the scenario and folds nothing into ``metrics``.

    Same seed, same schema numbers; the new top-level key never appears
    inside the pinned ``metrics`` mapping (S3: the result contract is frozen).
    """
    from memory_eval import run_memory_eval

    first = run_memory_eval(42)
    second = run_memory_eval(42)
    assert first["schema"] == second["schema"]
    assert "schema" not in first["metrics"]
    assert set(first["metrics"]) == {
        "current_fact_hit@1",
        "current_fact_hit@5",
        "current_fact_hit@10",
        "obsolete_recovered@1",
        "obsolete_recovered@5",
        "obsolete_recovered@10",
        "missed",
        "missed_mean",
        "tokens_consumed",
        "tokens_consumed_mean",
        "p50_latency_ms",
        "p95_latency_ms",
        "conflict_resolved",
    }


# --- the transactive memory slice (T38) ----------------------------------------------


def test_transactive_slice_meets_its_documented_shape():
    """The T38 slice: seeded multi-agent records measured through the pure functions.

    The slice is our own deterministic scenario measurement (S17/S18): the
    label must say it is a scenario metric and not LongMemEval, the disclaimer
    must carry the exact quality-claim boundary, and every documented key must
    be present.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    assert "transactive" in report, "the transactive slice rides as a top-level key"
    tx = report["transactive"]
    for key in (
        "label",
        "disclaimer",
        "method",
        "record_count",
        "query_count",
        "metrics",
        "rows",
    ):
        assert key in tx, f"missing transactive key {key}"
    assert set(tx["metrics"]) == {
        "who_knows_top1_accuracy",
        "scope_filter_respected",
        "determinism",
    }
    assert "not LongMemEval" in tx["label"]
    assert "S18" in tx["label"]
    assert "T38" in tx["label"]
    assert "S11" in tx["label"]
    assert (
        "deterministic scenario metrics, not a quality claim"
        in tx["disclaimer"].lower()
    )


def test_transactive_metrics_are_exact_and_pinned():
    """Every transactive metric is exact over the seeded scenario (seed 42).

    The slice's own construction pins the numbers: three records -- two agents
    and one project -- with overlapping and distinct topics, five queries whose
    gold top-1 is fixed by the documented scoring (topic exact +2, tag exact
    +1, one point per distinct overlapping token, score = points/4 capped at
    1.0, ties by owner asc). The top-1 accuracy is 5/5, the scope filter never
    leaks across kinds and the whole slice is invariant over insertion orders.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    tx = report["transactive"]
    assert tx["record_count"] == 3
    assert tx["query_count"] == 5
    metrics = tx["metrics"]
    assert metrics["who_knows_top1_accuracy"] == 1.0
    assert metrics["scope_filter_respected"] is True
    assert metrics["determinism"] is True


def test_transactive_rows_derive_from_the_seeded_records():
    """No claim without data: the rows are plain facts about the seeded records.

    Each row's measured ranking is recomputed through the shipped module over
    the slice's own records, the scores are the documented exact fractions,
    the tie query carries both tied owners in owner-asc order, the scoped query
    returns only the project owner and the no-match query is the empty result.
    """
    from memory_eval import build_transactive_records, run_memory_eval
    from memory_transactive import build_index, who_knows

    report = run_memory_eval(42)
    tx = report["transactive"]
    records = build_transactive_records(42)
    index = build_index(records)
    assert tx["record_count"] == len(records) == 3
    owners = [record.owner for record in records]
    tie = sorted((owners[0], owners[2]))
    queries = (
        # "deployment runbook": the first owner overlaps both tokens (0.5),
        # the project owner only "deployment" (0.25); the top-1 is unique.
        ("deployment runbook", None, ((owners[0], 0.5), (owners[2], 0.25))),
        # "monitoring dashboard": the second owner overlaps both tokens
        # (0.5), the project owner only "dashboard" (0.25).
        ("monitoring dashboard", None, ((owners[1], 0.5), (owners[2], 0.25))),
        # "deployment" scoped to projects: only the project record survives
        # the filter -- topic exact (2) + overlap (1) -> 0.75.
        ("deployment", "project", ((owners[2], 0.75),)),
        # "deployment" unfiltered: the first and third records tie at
        # 0.75 (topic exact + overlap) and the owner-asc tie-break decides.
        ("deployment", None, ((tie[0], 0.75), (tie[1], 0.75))),
        # "quarterly budget totals": no evidence at all -> the empty result.
        ("quarterly budget totals", None, ()),
    )
    golds = (owners[0], owners[1], owners[2], tie[0], None)
    assert len(tx["rows"]) == len(queries)
    for row, (text, scope_kind, expected), gold in zip(tx["rows"], queries, golds):
        assert row["query"] == text
        assert row["scope_kind"] == scope_kind
        measured = who_knows(index, text, scope_kind=scope_kind)
        assert measured == expected, f"ranking of {text!r} moved"
        assert tuple(tuple(pair) for pair in row["measured"]) == measured
        assert row["gold"] == gold
        top1 = measured[0][0] if measured else None
        assert row["top1_id"] == top1
        assert row["top1_correct"] is True
        assert row["scope_respected"] is True
    # The tie query is a real tie: both owners at the same score, owner asc.
    tie_row = tx["rows"][3]
    assert tie_row["measured"][0][1] == tie_row["measured"][1][1] == 0.75
    assert tie_row["measured"][0][0] < tie_row["measured"][1][0]


def test_transactive_builder_is_seeded_and_deterministic():
    """The builder is seeded like the scenario: same seed, same records.

    The structure (ids, scope kinds, topics, tags, titles) is fixed by the
    slice, so every metric is seed-independent; the owner names come from the
    seed's stream, so a different seed draws different names while the
    structure stays identical.
    """
    from memory_eval import build_transactive_records

    first = build_transactive_records(42)
    assert first == build_transactive_records(42)
    other = build_transactive_records(7)
    assert [
        (r.id, r.scope_kind, r.topics, r.tags, r.title) for r in other
    ] == [
        (r.id, r.scope_kind, r.topics, r.tags, r.title) for r in first
    ], "the slice's structure is seed-independent"
    assert [r.owner for r in other] != [r.owner for r in first], (
        "a different seed must draw different owner names"
    )
    assert [r.content for r in other] != [r.content for r in first]


def test_transactive_slice_is_deterministic_and_leaves_pinned_metrics_untouched():
    """The slice is a function of the scenario and folds nothing into ``metrics``.

    Same seed, same transactive numbers; the new top-level key never appears
    inside the pinned ``metrics`` mapping (S3: the result contract is frozen).
    """
    from memory_eval import run_memory_eval

    first = run_memory_eval(42)
    second = run_memory_eval(42)
    assert first["transactive"] == second["transactive"]
    assert "transactive" not in first["metrics"]
    assert set(first["metrics"]) == {
        "current_fact_hit@1",
        "current_fact_hit@5",
        "current_fact_hit@10",
        "obsolete_recovered@1",
        "obsolete_recovered@5",
        "obsolete_recovered@10",
        "missed",
        "missed_mean",
        "tokens_consumed",
        "tokens_consumed_mean",
        "p50_latency_ms",
        "p95_latency_ms",
        "conflict_resolved",
    }


# --- the executive memory slice (T39) -----------------------------------------


def test_executive_slice_meets_its_documented_shape():
    """The T39 slice: executive working-memory ops + source monitoring, labelled.

    The slice is our own deterministic scenario measurement (S17/S18): the
    label must say it is a scenario metric and not LongMemEval, the disclaimer
    must carry the exact quality-claim boundary, and every documented key must
    be present.
    """
    from memory_eval import (
        EXECUTIVE_WORKING_CAPACITY,
        NOW_ISO,
        run_memory_eval,
    )

    report = run_memory_eval(42)
    assert "executive" in report, "the executive slice rides as a top-level key"
    exe = report["executive"]
    for key in (
        "label",
        "disclaimer",
        "method",
        "now",
        "capacity",
        "metrics",
        "working",
        "provenance",
    ):
        assert key in exe, f"missing executive key {key}"
    assert set(exe["metrics"]) == {
        "capacity_respected",
        "lru_evicted_correctly",
        "update_in_place",
        "inhibit_reversible",
        "evicted_not_inhibited",
        "source_monitoring_accuracy",
        "determinism",
    }
    assert exe["capacity"] == EXECUTIVE_WORKING_CAPACITY
    assert exe["now"] == NOW_ISO, "the slice reads the scenario's pinned instant"
    assert "not LongMemEval" in exe["label"]
    assert "S18" in exe["label"]
    assert "T39" in exe["label"]
    assert "S12" in exe["label"]
    assert (
        "deterministic scenario metrics, not a quality claim"
        in exe["disclaimer"].lower()
    )


def test_executive_metrics_are_exact_and_pinned():
    """Every executive metric is exact over the seeded scenario (seed 42)."""
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    metrics = report["executive"]["metrics"]
    assert metrics["capacity_respected"] is True
    assert metrics["lru_evicted_correctly"] is True
    assert metrics["update_in_place"] is True
    assert metrics["inhibit_reversible"] is True
    assert metrics["evicted_not_inhibited"] is True
    assert metrics["source_monitoring_accuracy"] == 1.0
    assert metrics["determinism"] is True


def test_executive_working_rows_derive_from_the_seeded_sequence():
    """No claim without data: the rows are plain facts about the seeded sequence.

    The sequence's structure is fixed by the slice (a capacity-3 working
    memory, two in-place updates whose position the first overflow's victim
    proves, a read refresh whose effect the second overflow's victim proves,
    an inhibit/release pair and a loud refusal on an evicted id), so every
    row's gold expectation is a literal of the construction and the observed
    value is the measured adapter state.
    """
    from memory_eval import (
        EXECUTIVE_WORKING_CAPACITY,
        build_executive_working_items,
        run_memory_eval,
    )

    report = run_memory_eval(42)
    working = report["executive"]["working"]
    items = build_executive_working_items(42)
    assert working["capacity"] == EXECUTIVE_WORKING_CAPACITY
    assert working["item_count"] == len(items) == 5
    assert [row["step"] for row in working["rows"]] == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    for row in working["rows"]:
        assert row["expected"] is True, row
        assert row["observed"] is True, row
    assert working["evicted_ids"] == ["executive-w1", "executive-w3"]
    assert working["final_active_ids"] == [
        "executive-w4",
        "executive-w2",
        "executive-w5",
    ]
    by_id = {item.id: item for item in items}
    for row in working["rows"]:
        assert row["id"] in by_id, row


def test_executive_provenance_records_match_sources_for():
    """The provenance scenario: save -> update -> history, measured honestly.

    The manager lifecycle (save an episode, consolidate, update the record,
    supersede it through a reflection report so the history retains the closed
    record) feeds ``sources_for``, and every measured ``SourceRecord`` must
    equal the seeded expectation: the superseded line first, then the
    consolidated contribution, then the current record.
    """
    from memory_eval import run_memory_eval

    report = run_memory_eval(42)
    prov = report["executive"]["provenance"]
    assert prov["source_monitoring_accuracy"] == 1.0
    assert len(prov["records"]) == len(prov["expected_records"]) == 3
    actions = [record["action"] for record in prov["records"]]
    assert actions == ["superseded", "consolidated", "current"]
    assert prov["records"] == prov["expected_records"]
    assert prov["origin_chain"] == ["run-executive-obsolete", "run-executive"]
    assert prov["applied"]["superseded"] == 1


def test_executive_builders_are_seeded_and_deterministic():
    """The builders are seeded like the scenario: same seed, same items.

    The structure (ids, capacity, sequence steps) is fixed by the slice, so a
    different seed draws different content names while every metric stays the
    same.
    """
    from memory_eval import build_executive_working_items

    first = build_executive_working_items(42)
    assert first == build_executive_working_items(42)
    other = build_executive_working_items(7)
    assert [item.id for item in other] == [
        item.id for item in first
    ], "the slice's structure is seed-independent"
    assert [item.content for item in other] != [
        item.content for item in first
    ], "a different seed must draw different content names"


def test_executive_slice_is_deterministic_and_leaves_pinned_metrics_untouched():
    """The slice is a function of the scenario and folds nothing into ``metrics``.

    Same seed, same executive numbers; the new top-level key never appears
    inside the pinned ``metrics`` mapping (S3: the result contract is frozen).
    """
    from memory_eval import run_memory_eval

    first = run_memory_eval(42)
    second = run_memory_eval(42)
    assert first["executive"] == second["executive"]
    assert "executive" not in first["metrics"]
    assert set(first["metrics"]) == {
        "current_fact_hit@1",
        "current_fact_hit@5",
        "current_fact_hit@10",
        "obsolete_recovered@1",
        "obsolete_recovered@5",
        "obsolete_recovered@10",
        "missed",
        "missed_mean",
        "tokens_consumed",
        "tokens_consumed_mean",
        "p50_latency_ms",
        "p95_latency_ms",
        "conflict_resolved",
    }


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All memory eval tests passed.")