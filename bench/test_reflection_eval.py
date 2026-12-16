"""Tests for bench/reflection_eval.py: the measured evidence for the
observational reflection/dreaming pass (audit T17, specs S13/S17).

Small, fast, deterministic: the scenario is built from a seed, the resolution
families are checked against hand-computed expected outcomes, and the CLI
tests run the tool with every endpoint variable stripped -- the pass is
offline by construction (``memory_reflection.reflect`` over a seeded episode
timeline, stdlib only), and these tests prove it stays that way. No test
touches the network, and the long-term store the run uses lives in a system
temp directory that the tool removes itself.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.append(str(BENCH_DIR))

# Every endpoint knob the providers or the bench read: the reflection eval
# must not depend on any of them, and a leftover variable must not decide a
# test. The reflection pass never touches a provider at all.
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

# The seven resolution families and the outcome each one must produce when
# driven through ``memory_reflection.reflect`` (hand-computed from the
# scenario's construction -- see the module docstring of reflection_eval).
FAMILY_OUTCOMES = {
    "new": "promoted",
    "duplicate": "skipped",
    "complementary": "merged",
    "temporal_change": "superseded",
    "contradiction": "superseded",
    "unknown": "flagged",
    "stale": "skipped",
}

# The hand-computed category counts of the first pass over the seed-42
# scenario: 12 candidates -- 6 promoted (the first fact of each chain), 1
# merged (the complementary pair), 2 superseded (temporal_change and
# contradiction), 2 skipped (duplicate and stale), 1 flagged (unknown).
PASS_ONE_COUNTS = {
    "promoted": 6,
    "merged": 1,
    "superseded": 2,
    "skipped": 2,
    "flagged": 1,
}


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
    from reflection_eval import build_scenario

    first = build_scenario(42)
    again = build_scenario(42)
    assert first == again, "the same seed produced two different scenarios"

    other = build_scenario(7)
    assert json.dumps(other["episodes"]) != json.dumps(first["episodes"]), (
        "a different seed must pick different names"
    )
    assert len(other["episodes"]) == len(first["episodes"])
    assert {c["family"] for c in other["family_checks"]} == set(FAMILY_OUTCOMES)
    assert other["sessions"] == first["sessions"]


def test_scenario_structure_and_families():
    """The scenario carries the documented shape: episodes, checks, instants."""
    from reflection_eval import build_scenario

    scenario = build_scenario(42)
    episode_ids = [episode["id"] for episode in scenario["episodes"]]
    assert len(episode_ids) == len(set(episode_ids)), "episode ids must be unique"
    assert len(scenario["family_checks"]) == 7
    assert {check["family"] for check in scenario["family_checks"]} == set(FAMILY_OUTCOMES)
    for check in scenario["family_checks"]:
        assert check["episode_id"] in episode_ids, check
        assert check["expected_category"] == FAMILY_OUTCOMES[check["family"]]
    # Every episode is one structured observation with a real instant, and
    # the pinned instant is after every session of the timeline.
    latest = 0.0
    for episode in scenario["episodes"]:
        assert len(episode["observations"]) == 1, episode
        observation = episode["observations"][0]
        assert observation["key"] and observation["value"], episode
        assert isinstance(observation["timestamp"], float)
        assert observation["timestamp"] > 0
        latest = max(latest, observation["timestamp"])
    assert scenario["pinned_now_epoch"] > latest
    # The seed record (the store the cycle starts from) is real and current.
    assert len(scenario["seed_records"]) == 1
    seed = scenario["seed_records"][0]
    assert seed["key"] == "deploy_target" and seed["value"] and seed["episode_ids"]


def test_resolution_per_family_is_measured():
    """Every family resolves to its expected outcome through ``reflect``."""
    from reflection_eval import run_reflection_eval

    report = run_reflection_eval(42)
    rows = report["families"]
    assert len(rows) == 7
    for row in rows:
        assert row["correct"], row
        assert row["observed_category"] == FAMILY_OUTCOMES[row["family"]], row
        if row["family"] == "duplicate":
            assert row["observed_reason"] == "duplicate", row
        if row["family"] == "stale":
            assert row["observed_reason"] == "stale", row
        if row["family"] == "unknown":
            assert row["observed_reason"] == "unknown", row
    assert report["metrics"]["resolution_accuracy"] == 1.0
    assert report["passes"][0]["counts"] == PASS_ONE_COUNTS


def test_idempotency_second_pass_adds_nothing():
    """The same episodes reflected again add no promotions or supersessions."""
    from reflection_eval import run_reflection_eval

    report = run_reflection_eval(42)
    second = report["passes"][1]["counts"]
    assert second["promoted"] == 0
    assert second["merged"] == 0
    assert second["superseded"] == 0
    idempotency = report["metrics"]["idempotency"]
    assert idempotency["idempotent"] is True
    assert idempotency["already_reflected"] == 9
    # The pass is deterministic: repeating pass 2 reproduces it exactly.
    assert report["metrics"]["deterministic_repeat"] is True


def test_provenance_retention():
    """Derived records carry their originating episode ids, also in the store."""
    from reflection_eval import run_reflection_eval

    report = run_reflection_eval(42)
    provenance = report["metrics"]["provenance"]
    assert provenance["derived_records"] == 9  # 6 promoted + 1 merged + 2 superseded
    assert provenance["with_originating_episode"] == 9
    assert provenance["retention_rate"] == 1.0
    assert provenance["manager_rate"] == 1.0
    for entry in report["provenance"]:
        assert entry["originating_episode"] in entry["episode_ids"], entry


def test_history_retention_nothing_deleted():
    """A superseded record is closed and kept, never deleted."""
    from reflection_eval import run_reflection_eval

    report = run_reflection_eval(42)
    history = report["metrics"]["history_retention"]
    assert history["supersessions"] == 2
    assert history["closed_and_retained"] == 2
    assert history["retention_rate"] == 1.0
    assert history["records_deleted"] == 0
    assert history["store_records"] == 9  # 1 seed + 6 promoted + 2 superseded new
    for row in report["history"]:
        assert row["window_closed"], row
        assert row["value_retained"], row
        assert row["provenance_retained"], row
        assert row["still_in_store"], row
        assert row["retained"], row
        assert row["invalid_at"] is not None and row["superseded_by"], row


def test_unknown_flag_rate():
    """Only the unknown family is flagged, and the rate is measured arithmetic."""
    from reflection_eval import run_reflection_eval

    report = run_reflection_eval(42)
    metrics = report["metrics"]
    assert metrics["flagged"] == 1
    assert abs(metrics["unknown_flag_rate"] - 1.0 / 12.0) < 1e-12
    flagged_keys = {entry["key"] for entry in report["flagged_entries"]}
    assert flagged_keys == {"cache_policy"}


def test_manager_persistence_and_quiet_second_pass():
    """The manager owns the derived records; the idempotent pass writes none."""
    from reflection_eval import run_reflection_eval

    report = run_reflection_eval(42)
    persistence = report["persistence"]
    assert persistence["manager_keys"] == 6
    assert persistence["manager_writes_after_first_pass"] == 9
    assert (
        persistence["manager_decisions_after_first_pass"]
        == persistence["manager_decisions_after_repeat"]
    )
    assert persistence["manager_writes_after_second_pass"] == 0
    assert persistence["durable_readback"] == 6
    assert persistence["provenance_tags_ok"] == 6


def test_tokens_and_latency_shapes():
    """The token estimate is a positive integer; latency percentiles are ordered."""
    from reflection_eval import run_reflection_eval

    report = run_reflection_eval(42)
    metrics = report["metrics"]
    assert isinstance(metrics["tokens_consumed"], int)
    assert metrics["tokens_consumed"] > 0
    assert metrics["p95_latency_ms"] >= metrics["p50_latency_ms"] >= 0.0
    assert len(report["passes"]) == 3
    for passed in report["passes"]:
        counts = passed["counts"]
        assert sum(counts.values()) == 12, passed


def test_cli_runs_offline_and_is_deterministic():
    """The documented offline path: no key, no network, JSON on stdout."""
    first = subprocess.run(
        [sys.executable, "bench/reflection_eval.py", "--seed", "42"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 0, f"the offline reflection eval failed:\n{first.stderr}"
    report = json.loads(first.stdout)

    metrics = report["metrics"]
    for key in ("resolution_accuracy", "idempotent", "deterministic_repeat",
                "provenance_retention_rate", "manager_provenance_rate",
                "history_retention_rate", "records_deleted",
                "unknown_flag_rate", "flagged", "tokens_consumed",
                "p50_latency_ms", "p95_latency_ms"):
        assert key in metrics, f"missing metric {key}"
    assert metrics["resolution_accuracy"] == 1.0
    assert report["scenario"]["sessions"] == 6
    assert len(report["scenario"]["families"]) == 7
    assert "dreaming" in report["scenario"]["label"]

    # Same seed, same stable numbers: only the clock differs between runs.
    second = subprocess.run(
        [sys.executable, "bench/reflection_eval.py", "--seed", "42"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    assert _stable(json.loads(second.stdout)) == _stable(report)


def test_cli_writes_the_out_file_and_needs_no_key():
    """--out writes the same JSON to a file instead of stdout only."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "reflection_eval.json"
        proc = subprocess.run(
            [sys.executable, "bench/reflection_eval.py", "--seed", "42", "--out", str(out)],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["seed"] == 42
        assert len(report["passes"]) == 3
        assert len(report["families"]) == 7


def test_affective_scenario_is_seeded_and_exact():
    """The affective slice is a deterministic scenario with seeded nonzero values."""
    from reflection_eval import build_affective_scenario

    scenario = build_affective_scenario(42)
    episodes = scenario["consolidation_episodes"]
    assert len(episodes) == 3
    saliences = [episode["salience"] for episode in episodes]
    valences = [episode["valence"] for episode in episodes]
    # Seeded nonzero values, drawn from the exact-binary pools: every value is
    # a finite float and at least the saliences are strictly nonzero.
    assert all(isinstance(s, float) and s > 0.0 for s in saliences)
    assert any(v != 0.0 for v in valences)
    consolidation = scenario["consolidation"]
    assert consolidation["expected_salience"] == max(saliences)
    assert consolidation["expected_valence"] == sum(valences) / len(valences)
    merge = scenario["merge_episode"]
    assert consolidation["merged_salience"] == max(saliences + [merge["salience"]])
    assert consolidation["merged_valence"] == (
        sum(valences + [merge["valence"]]) / (len(valences) + 1)
    )
    # The reflection slice carries concrete seeded values too.
    reflection = scenario["reflection"]
    assert reflection["promote"]["salience"] > 0.0
    # A different seed picks different values: the slice is seeded, not fixed.
    other = build_affective_scenario(7)
    assert json.dumps(other) != json.dumps(scenario)
    assert build_affective_scenario(42) == scenario


def test_affective_slice_is_measured_and_deterministic():
    """Every affective check passes and the slice is repeatable."""
    from reflection_eval import run_reflection_eval

    report = run_reflection_eval(42)
    affective = report["affective"]
    assert affective["checks_total"] == 13
    assert affective["checks_ok"] == 13
    assert affective["accuracy"] == 1.0
    assert all(row["ok"] for row in affective["checks"])
    assert affective["deterministic"] is True
    assert affective["idempotence_preserved"] is True
    from reflection_eval import build_affective_scenario

    scenario = build_affective_scenario(42)
    consolidation = affective["consolidation"]
    assert consolidation["salience_observed"] == scenario["consolidation"]["expected_salience"]
    assert consolidation["valence_observed"] == scenario["consolidation"]["expected_valence"]
    assert consolidation["merged_salience_observed"] == scenario["consolidation"]["merged_salience"]
    assert consolidation["merged_valence_observed"] == scenario["consolidation"]["merged_valence"]
    # The existing metrics stay intact next to the new slice.
    metrics = report["metrics"]
    assert metrics["affective_metadata_accuracy"] == 1.0
    assert metrics["resolution_accuracy"] == 1.0
    assert metrics["flagged"] == 1
    assert metrics["provenance_retention_rate"] == 1.0
    assert metrics["manager_provenance_rate"] == 1.0
    assert metrics["history_retention_rate"] == 1.0
    assert metrics["records_deleted"] == 0
    assert metrics["idempotent"] is True
    assert metrics["deterministic_repeat"] is True
    assert report["passes"][0]["counts"] == PASS_ONE_COUNTS


def test_cli_report_carries_the_affective_section():
    """The offline CLI prints the affective slice with its disclaimer."""
    first = subprocess.run(
        [sys.executable, "bench/reflection_eval.py", "--seed", "42"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 0, f"the offline reflection eval failed:\n{first.stderr}"
    report = json.loads(first.stdout)
    affective = report["affective"]
    assert affective["accuracy"] == 1.0
    assert affective["checks_total"] == 13
    disclaimer = affective["disclaimer"].lower()
    assert "deterministic scenario metrics" in disclaimer
    assert "quality claim" in disclaimer
    assert report["metrics"]["affective_metadata_accuracy"] == 1.0
    second = subprocess.run(
        [sys.executable, "bench/reflection_eval.py", "--seed", "42"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    assert _stable(json.loads(second.stdout)) == _stable(report)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All reflection eval tests passed.")