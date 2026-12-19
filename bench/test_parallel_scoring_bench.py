"""Tests for ``bench/parallel_scoring_bench.py`` — the E15/S25 measurement instrument.

Offline and deterministic: synthetic seeded vectors, no network, no quality
claim. The tests pin the report's shape (stable keys), the correctness contract
(every arm returns the same scores as the sequential arm), the chunk-claim
reporting, and the usage validation — never a timing figure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# The test file lives in bench/, so its own directory is importable whatever
# the cwd is; the bench module puts src/ on the path at import time.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import parallel_scoring_bench as psb  # noqa: E402

# The report schema the module docstring documents; the tests pin it literally.
ARM_KEYS = ["avg_ms", "calls", "chunk_claims", "chunk_claims_measured", "p50_ms", "p95_ms", "speedup_vs_sequential"]
ARM_NAMES = ["sequential", "thread", "process"]
TOP_KEYS = [
    "arms",
    "chunk_size",
    "correctness",
    "crossover",
    "dims",
    "kind",
    "repeats",
    "seed",
    "sizes",
    "verdict",
    "workers",
]
SMALL_ARGS = [
    "--sizes", "64,128",
    "--dims", "8",
    "--workers", "2",
    "--repeats", "1",
    "--chunk-size", "32",
    "--seed", "7",
]


def run_report(args=SMALL_ARGS):
    """Run the bench main over tiny synthetic pools and return the parsed report."""
    import io
    from contextlib import redirect_stdout

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        exit_code = psb.main(args)
    assert exit_code == 0
    raw = buffer.getvalue()
    parsed = json.loads(raw)
    # Stable-key JSON: the emitted text is exactly the sorted-key serialization.
    assert raw == json.dumps(parsed, indent=2, sort_keys=True) + "\n"
    return parsed


def test_build_vector_pool_is_deterministic_and_seed_sensitive():
    q1, v1 = psb.build_vector_pool(8, 4, 7)
    q2, v2 = psb.build_vector_pool(8, 4, 7)
    q3, v3 = psb.build_vector_pool(8, 4, 8)
    assert q1 == q2 and v1 == v2  # same seed -> same vectors
    assert q1 != q3 or v1 != v3  # a different seed moves the pool


def test_report_shape_and_stable_keys():
    report = run_report()
    assert sorted(report.keys()) == TOP_KEYS
    assert report["kind"] == "rhizoma.parallel_scoring_bench"
    assert sorted(report["arms"].keys()) == sorted(ARM_NAMES)
    for arm in ARM_NAMES:
        assert sorted(report["arms"][arm]["per_size"].keys()) == ["128", "64"]
        for size in ("64", "128"):
            entry = report["arms"][arm]["per_size"][size]
            assert sorted(entry.keys()) == ARM_KEYS
            assert entry["p50_ms"] > 0
            assert entry["p95_ms"] >= entry["p50_ms"]
    assert report["correctness"] is True
    # The sequential arm is its own baseline: speedup exactly 1.
    for size in ("64", "128"):
        assert report["arms"]["sequential"]["per_size"][size]["speedup_vs_sequential"] == 1.0


def test_chunk_claims_equal_the_chunk_count_on_completed_runs():
    """Every completed run claims every chunk exactly once: claims == ceil(n/chunk_size)."""
    report = run_report()
    for size, n in (("64", 64), ("128", 128)):
        expected_chunks = -(-n // 32)  # ceil
        for arm in ("sequential", "thread"):
            entry = report["arms"][arm]["per_size"][size]
            assert entry["chunk_claims_measured"] is True
            assert entry["chunk_claims"] == expected_chunks
        process = report["arms"]["process"]["per_size"][size]
        assert process["chunk_claims_measured"] is False  # recorded in the child, not observable
        assert process["chunk_claims"] == expected_chunks


def test_correctness_holds_for_every_arm_including_process():
    """All arms return the identical score lists; the process arm included."""
    report = run_report()
    assert report["correctness"] is True
    assert "process" in report["arms"]


def test_crossover_is_reported_honestly_as_null_or_a_size():
    report = run_report()
    crossover = report["crossover"]
    assert sorted(crossover.keys()) == sorted(ARM_NAMES)
    for arm, size in crossover.items():
        assert size is None or size in [64, 128]


def test_bad_arguments_exit_with_a_message():
    with pytest.raises(SystemExit):
        run_report(["--sizes", "64", "--workers", "0", "--repeats", "1"])
    with pytest.raises(SystemExit):
        run_report(["--sizes", "64", "--workers", "2", "--repeats", "0"])
    with pytest.raises(SystemExit):
        run_report(["--sizes", "0", "--workers", "2", "--repeats", "1"])
    with pytest.raises(SystemExit):
        run_report(["--sizes", "64", "--workers", "2", "--repeats", "1", "--chunk-size", "0"])


def test_two_runs_agree_on_structure_and_correctness():
    """Deterministic output: same input -> same config echo and correctness verdict.

    Timings vary run to run (documented), so the timing-derived fields (arms,
    crossover, verdict text) are excluded; everything else must be identical.
    """
    first = run_report()
    second = run_report()
    for report in (first, second):
        report.pop("arms")
        report.pop("crossover")
        report.pop("verdict")
    assert first == second
    assert first["correctness"] is True