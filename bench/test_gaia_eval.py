"""Tests for bench/gaia_eval.py: the Gaia validation instrument (S2).

Spec: ``odd/tasks/audit-v020.md`` S2 (T2) -- a reproducible validation
instrument over an own seeded scenario simulating a 30-day memory horizon
through the shipped Gaia operations, measuring the six audit metrics
(duplicates removed, contradictions detected, obsolete retired, false
positives, restores needed, important information lost) plus consolidation
time and footprint budget.

The tests are small and fast: they drive the ``--quick`` small-horizon mode
through the library surface and the CLI, check the JSON summary contract,
the scenario's own ground truth (the critical anchors must never be lost,
the restore must be exercised, the footprint must stay inside the budget)
and the deterministic repeatable output. No test touches the network, a
real Gaia state dir or the real store: every run lives under a system temp
directory the instrument cleans up itself.
"""

import json
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from gaia_eval import build_scenario, run_instrument  # noqa: E402

TOOL = str(REPO_ROOT / "bench" / "gaia_eval.py")

# The metric keys the audit S2 requires, plus the consolidation/footprint
# surfaces the instrument reports beside them.
REQUIRED_METRIC_KEYS = (
    "duplicates_removed",
    "contradictions_detected",
    "obsolete_retired",
    "false_positives",
    "restores_needed",
    "important_info_lost",
)


def _stable(report):
    """The report with its volatile clock measurements removed.

    ``generated_at`` and the consolidation seconds are host measurements;
    every other number is a function of the seeded scenario and the pinned
    clock, so two runs must be byte-identical after stripping them.
    """

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in sorted(value.items()) if k != "generated_at"}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    stable = strip(report)
    # The per-cycle timings stay out of the determinism comparison: they are
    # wall-clock measurements, not scenario outputs.
    stable["consolidation"] = {
        k: v for k, v in stable["consolidation"].items() if "seconds" not in k
    }
    stable["cycles"] = [
        {k: v for k, v in cycle.items() if k != "seconds"}
        for cycle in stable["cycles"]
    ]
    return stable


# --- the scenario's own construction ------------------------------------------------


def test_scenario_layout_quick_and_full():
    """Both modes carry the seeded categories and a self-consistent layout.

    The builder pins the window alignment itself (every duplicate and
    contradiction pair must share one bounded window); this test re-reads
    the declared ground truth so a layout drift fails here, loudly.
    """
    quick = build_scenario("quick")
    assert quick.horizon_days == 8
    assert quick.batch_size == 10
    assert len(quick.duplicate_pairs) == 1
    assert len(quick.contradiction_pairs) == 1
    assert len(quick.anchor_ids) == 1
    assert len(quick.stale_ids) == 1
    assert quick.revive_id is not None
    assert sum(1 for i in quick.items if i.arrival_day is not None) == 1

    full = build_scenario("full")
    assert full.horizon_days == 30
    assert full.batch_size == 12
    assert len(full.duplicate_pairs) == 4
    assert len(full.contradiction_pairs) == 3
    assert len(full.anchor_ids) == 5
    assert len(full.stale_ids) == 3
    assert full.revive_id is not None
    assert sum(1 for i in full.items if i.arrival_day is not None) == 8
    # The anchors are disjoint from everything the caretaker is allowed to
    # retire: no anchor may also be a stale, duplicate or revive item.
    others = set(full.stale_ids) | {full.revive_id}
    for _earlier, later in full.contradiction_pairs:
        others.add(later)
    for _winner, loser in full.duplicate_pairs:
        others.add(loser)
    assert not (set(full.anchor_ids) & others)


# --- the JSON summary contract -------------------------------------------------------


def test_quick_summary_contract():
    """The quick run reports every S2 metric plus time, footprint and limits."""
    report = run_instrument("quick")
    assert report["mode"] == "quick"
    for key in REQUIRED_METRIC_KEYS:
        assert key in report["metrics"], f"missing metric {key!r}"
    assert isinstance(report["metrics"]["duplicates_removed"], int)
    assert isinstance(report["metrics"]["contradictions_detected"], int)
    assert isinstance(report["metrics"]["obsolete_retired"], int)
    assert isinstance(report["metrics"]["restores_needed"], int)
    for key in ("false_positives", "important_info_lost"):
        entry = report["metrics"][key]
        assert isinstance(entry["count"], int)
        assert isinstance(entry["items"], list)
        assert entry["definition"]
    consolidation = report["consolidation"]
    assert consolidation["cycles"] == 8
    assert len(consolidation["seconds_per_cycle"]) == 8
    assert consolidation["total_seconds"] >= 0.0
    footprint = report["footprint"]
    assert footprint["bytes_used"] >= 0
    assert footprint["budget_bytes"] > 0
    assert isinstance(footprint["within_budget"], bool)
    assert report["scenario"]["horizon_days"] == 8
    assert report["limits"], "the instrument must report its honest limits"
    joined = " ".join(report["limits"]).lower()
    assert "production" in joined
    assert "open item" in joined or "open" in joined


# --- the audit's own ground truth ----------------------------------------------------


def test_quick_important_info_lost_is_zero():
    """The seeded critical anchors survive the whole quick horizon."""
    report = run_instrument("quick")
    lost = report["metrics"]["important_info_lost"]
    assert lost["count"] == 0
    assert lost["items"] == []
    anchors = report["scenario"]["anchor_ids"]
    assert anchors, "the scenario must declare its critical anchors"
    assert all(anchor in report["final"]["store_ids"] for anchor in anchors)


def test_quick_expected_metric_values():
    """The quick scenario's known ground truth, measured through Gaia."""
    report = run_instrument("quick")
    metrics = report["metrics"]
    # One seeded duplicate pair -> exactly one superseded member removed.
    assert metrics["duplicates_removed"] == 1
    # One seeded contradiction pair -> one binding verdict detected.
    assert metrics["contradictions_detected"] == 1
    # The stale item, the invalidated earlier fact of the contradiction, and
    # the revive item: it is stale too, retired as obsolete before its
    # scheduled restore brings it back.
    assert metrics["obsolete_retired"] == 3
    # The one scheduled revive, restored through the shipped restore.
    assert metrics["restores_needed"] == 1
    # Nothing valid was wrongly flagged or purged.
    assert metrics["false_positives"]["count"] == 0
    assert metrics["false_positives"]["items"] == []


def test_quick_restore_exercised():
    """The revived item was quarantined, restored, and is back in the store."""
    report = run_instrument("quick")
    assert report["metrics"]["restores_needed"] == 1
    assert report["final"]["revive_back_in_store"] is True
    assert report["final"]["revive_valid_from_fresh"] is True


def test_quick_footprint_within_budget():
    """The Gaia state stays inside the configured byte budget."""
    report = run_instrument("quick")
    footprint = report["footprint"]
    assert footprint["within_budget"] is True
    assert footprint["bytes_used"] <= footprint["budget_bytes"]


# --- deterministic, repeatable output ------------------------------------------------


def test_quick_output_is_deterministic():
    """Two quick runs over fresh temp state produce identical summaries."""
    first = run_instrument("quick")
    second = run_instrument("quick")
    assert _stable(first) == _stable(second)


# --- the console entry ----------------------------------------------------------------


def test_cli_quick_prints_json_on_stdout():
    """``python3 bench/gaia_eval.py --quick`` prints the JSON summary, exit 0."""
    proc = subprocess.run(
        [sys.executable, TOOL, "--quick"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["mode"] == "quick"
    assert report["metrics"]["important_info_lost"]["count"] == 0
    assert report["metrics"]["restores_needed"] == 1


def test_cli_json_out_writes_the_file():
    """``--json-out PATH`` writes the same summary to the file, exit 0."""
    with tempfile.TemporaryDirectory(prefix="gaia-eval-test-") as tmp:
        out = Path(tmp) / "summary.json"
        proc = subprocess.run(
            [sys.executable, TOOL, "--quick", "--json-out", str(out)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert proc.returncode == 0, proc.stderr
        assert out.is_file()
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["mode"] == "quick"
        assert report["metrics"]["duplicates_removed"] == 1


# --- the honest loss path (advisory A2) ------------------------------------------------


def test_exit_1_when_an_anchor_is_lost(monkeypatch):
    """A ghost anchor fires the loss path: exit 1, count 1, the item id.

    The ghost is added to the scenario's declared ``anchor_ids`` *after* the
    builder's own layout self-check, so the instrument's real loss detection
    runs end to end over a store that genuinely lacks the anchor -- an
    "always exit 0" regression fails here on the return code, on the count
    and on the item id, while every other quick-mode metric must stay intact.
    """
    import gaia_eval

    real_build = gaia_eval.build_scenario

    def ghosted(mode):
        scenario = real_build(mode)
        return replace(
            scenario, anchor_ids=(*scenario.anchor_ids, "m999-ghost-anchor")
        )

    monkeypatch.setattr(gaia_eval, "build_scenario", ghosted)
    with tempfile.TemporaryDirectory(prefix="gaia-eval-test-") as tmp:
        out = Path(tmp) / "summary.json"
        code = gaia_eval.main(["--quick", "--json-out", str(out)])
        assert code == 1, "a lost critical anchor must exit 1"
        report = json.loads(out.read_text(encoding="utf-8"))
    lost = report["metrics"]["important_info_lost"]
    assert lost["count"] == 1
    assert lost["items"] == ["m999-ghost-anchor"]
    # The rest of the quick ground truth is untouched by the ghost.
    metrics = report["metrics"]
    assert metrics["duplicates_removed"] == 1
    assert metrics["contradictions_detected"] == 1
    assert metrics["obsolete_retired"] == 3
    assert metrics["false_positives"]["count"] == 0
    assert metrics["restores_needed"] == 1
    assert report["final"]["revive_back_in_store"] is True


# --- the full-horizon recorded ground truth (advisory A3) --------------------------------


def test_full_horizon_ground_truth():
    """The full 30-day run reproduces the recorded ground truth exactly.

    The volatile surfaces (footprint bytes, timing seconds) are deliberately
    not pinned: they are host measurements. Everything scenario-derived is.
    """
    report = run_instrument("full")
    metrics = report["metrics"]
    assert report["mode"] == "full"
    assert metrics["duplicates_removed"] == 4
    assert metrics["contradictions_detected"] == 3
    assert metrics["obsolete_retired"] == 7
    assert metrics["false_positives"]["count"] == 0
    assert metrics["false_positives"]["items"] == []
    assert metrics["restores_needed"] == 1
    assert metrics["important_info_lost"]["count"] == 0
    assert metrics["important_info_lost"]["items"] == []
    assert report["consolidation"]["cycles"] == 30
    assert report["consolidation"]["days_simulated"] == 30
    assert report["footprint"]["within_budget"] is True
    anchors = report["scenario"]["anchor_ids"]
    assert len(anchors) == 5
    for anchor in anchors:
        assert anchor in report["final"]["store_ids"], (
            f"critical anchor {anchor!r} missing from the final store"
        )