"""Tests for ``bench/ann_onoff_bench.py`` — the T7/S8 on/off measurement instrument.

Offline and deterministic: synthetic seeded vectors, no network, no quality
claim. The tests pin the report's shape (stable keys), the determinism contract
(same seed -> same recall numbers, same n_cells, same top-k structure), the
exactness contract (nprobe >= n_cells reproduces the exact scan's top-k index
lists and scores), the recall bounds, and the usage validation — never a timing
figure (latency is a machine measurement; the tests only pin that it is reported
and sane).
"""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

# The test file lives in bench/, so its own directory is importable whatever
# the cwd is; the bench module puts src/ on the path at import time.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ann_onoff_bench as aob  # noqa: E402

# A tiny workload so the determinism tests run in milliseconds.
SMALL_ARGS = ["--sizes", "64,128", "--top-k", "5"]

# The report schema the module docstring documents; the tests pin it literally.
TOP_KEYS = [
    "correctness",
    "dim",
    "generated_at",
    "kind",
    "method",
    "per_size",
    "queries",
    "seed",
    "sizes",
    "top_k",
]
SIZE_KEYS = ["ann_off_exact", "ann_on", "build_ms", "n", "n_cells"]
ARM_KEYS = ["mean_ms", "p50_ms", "p95_ms"]
ON_ENTRY_KEYS = ["mean_ms", "nprobe", "p50_ms", "p95_ms", "recall_at_1", "recall_at_5"]
TIMING_KEYS = {"build_ms", "mean_ms", "p50_ms", "p95_ms", "generated_at"}


def run_report(args=SMALL_ARGS):
    """Run the bench main over tiny synthetic pools and return the parsed report."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        exit_code = aob.main(args)
    assert exit_code == 0
    raw = buffer.getvalue()
    parsed = json.loads(raw)
    # Stable-key JSON: the emitted text is exactly the sorted-key serialization.
    assert raw == json.dumps(parsed, indent=2, sort_keys=True) + "\n"
    return parsed


def strip_timings(obj):
    """Recursively drop every timing field and the timestamp: the repeatable core."""
    if isinstance(obj, dict):
        return {
            key: strip_timings(value)
            for key, value in obj.items()
            if key not in TIMING_KEYS
        }
    if isinstance(obj, list):
        return [strip_timings(item) for item in obj]
    return obj


def test_report_shape_and_stable_keys():
    report = run_report()
    assert sorted(report.keys()) == TOP_KEYS
    assert report["kind"] == "rhizoma.ann_onoff_bench"
    assert report["sizes"] == [64, 128]
    assert report["top_k"] == 5
    assert sorted(report["per_size"].keys()) == ["128", "64"]
    for size in ("64", "128"):
        entry = report["per_size"][size]
        assert sorted(entry.keys()) == SIZE_KEYS
        assert sorted(entry["ann_off_exact"].keys()) == ARM_KEYS
        assert entry["n_cells"] >= 1
        # The ladder always includes the cell count (the exactness point).
        probes = [item["nprobe"] for item in entry["ann_on"]]
        assert entry["n_cells"] in probes
        assert probes == sorted(probes)
        for item in entry["ann_on"]:
            expected = ON_ENTRY_KEYS + (
                ["exact_topk_match"] if item["nprobe"] >= entry["n_cells"] else []
            )
            assert sorted(item.keys()) == sorted(expected)


def test_same_seed_same_numbers():
    """Determinism: the same seed produces the same repeatable numbers.

    The corpus, the exact scan's top-k, the index build and therefore every
    recall value are seeded and repeatable; only the timing fields and the
    timestamp vary run to run. Everything else must be identical.
    """
    first = run_report()
    second = run_report()
    assert strip_timings(first) == strip_timings(second)
    # The repeatable core is not empty: recall values are actually present.
    recalls = [
        item["recall_at_5"]
        for entry in first["per_size"].values()
        for item in entry["ann_on"]
    ]
    assert recalls and all(0.0 <= value <= 1.0 for value in recalls)


def test_different_seed_moves_the_corpus():
    vectors_a, queries_a = aob.make_workload(64, seed=1)
    vectors_b, queries_b = aob.make_workload(64, seed=1)
    vectors_c, queries_c = aob.make_workload(64, seed=2)
    assert vectors_a == vectors_b and queries_a == queries_b
    assert vectors_a != vectors_c or queries_a != queries_c


def test_nprobe_ge_cells_reproduces_the_exact_scan():
    """The exactness contract, checked at the report level and at the index level.

    Report level: at nprobe >= n_cells every size reports recall 1.0 and
    ``exact_topk_match`` true, and the bench's correctness verdict is true.
    Index level: the ANN arm's top-k index lists and scores are identical to
    the exact scan's, bit for bit, at nprobe == n_cells and above.
    """
    report = run_report()
    assert report["correctness"]["nprobe_ge_cells_exact"] is True
    for size, entry in report["per_size"].items():
        cells = entry["n_cells"]
        for item in entry["ann_on"]:
            if item["nprobe"] >= cells:
                assert item["recall_at_1"] == 1.0
                assert item["recall_at_5"] == 1.0
                assert item["exact_topk_match"] is True

    # Index level, directly against the shipped index.
    vectors, queries = aob.make_workload(128)
    index = aob.IvfAnnIndex(vectors)
    for query in queries:
        exact = aob.exact_scores(query, vectors)
        exact_top = aob.top_k_indices(exact, 5)
        for nprobe in (index.n_cells, index.n_cells + 10):
            result = index.query(query, nprobe=nprobe)
            scored = sorted(
                zip(result.indices, result.scores),
                key=lambda pair: (-pair[1], pair[0]),
            )[:5]
            assert [idx for idx, _ in scored] == exact_top
            assert [score for _, score in scored] == [exact[i] for i in exact_top]


def test_recall_within_bounds_and_latency_sane():
    """Recall is a fraction; latency is reported and ordered p50 <= p95."""
    report = run_report()
    for entry in report["per_size"].values():
        off = entry["ann_off_exact"]
        assert off["p50_ms"] > 0
        assert off["p95_ms"] >= off["p50_ms"]
        assert entry["build_ms"] > 0
        for item in entry["ann_on"]:
            assert 0.0 <= item["recall_at_1"] <= 1.0
            assert 0.0 <= item["recall_at_5"] <= 1.0
            assert item["p50_ms"] > 0
            assert item["p95_ms"] >= item["p50_ms"]


def test_bad_arguments_exit_with_a_message():
    assert aob.main(["--sizes", "0", "--top-k", "5"]) == 2
    assert aob.main(["--sizes", "-3", "--top-k", "5"]) == 2
    assert aob.main(["--sizes", "", "--top-k", "5"]) == 2
    assert aob.main(["--sizes", "64", "--top-k", "0"]) == 2
    with pytest.raises(SystemExit):
        aob.main(["--sizes", "64", "--top-k", "not-a-number"])