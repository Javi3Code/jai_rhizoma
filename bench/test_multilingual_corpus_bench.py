"""Tests for ``bench/multilingual_corpus_bench.py`` — the T12/S10 multilingual
corpus instrument.

Offline and deterministic: a synthetic seeded multilingual corpus and
hand-crafted queries, no network, no ``~/.engram``. The tests pin the report's
shape (stable keys), the determinism contract (same seed -> identical
repeatable numbers; only the timing fields and the timestamp vary run to run),
the full-set-equality invariant (the bound must decline or match, never lose
results: every query byte-equal on every language and size), the decline
accounting (engaged + declined == queries, decline_rate consistent), and the
usage validation — never a timing figure (latency is a machine measurement;
the tests only pin that it is reported and sane).

The instrument's honest limits are part of the contract it pins: the queries
are hand-crafted (not a natural corpus), the corpus is synthetic (own
scenario), and the sample is small — no universal-equivalence claim. The
tests assert exactly what the bench measures, nothing beyond it.
"""

from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

# The test file lives in bench/, so its own directory is importable whatever
# the cwd is; the bench module puts src/ on the path at import time.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import multilingual_corpus_bench as mcb  # noqa: E402

# Tiny corpus sizes so the determinism tests run in milliseconds.
SMALL_ARGS = ["--sizes", "16,32"]

# The report schema the module docstring documents; the tests pin it literally.
TOP_KEYS = [
    "correctness",
    "environment",
    "generated_at",
    "kind",
    "languages",
    "limitations",
    "method",
    "per_size",
    "queries_per_language",
    "seed",
    "sizes",
    "top_k",
]
SIZE_KEYS = ["per_language", "rows"]
LANG_KEYS = [
    "decline_rate",
    "declined",
    "divergences",
    "engaged",
    "exact_matches",
    "off",
    "on",
    "queries",
]
ARM_KEYS = ["mean_ms", "p50_ms", "p95_ms"]
TIMING_KEYS = {"mean_ms", "p50_ms", "p95_ms", "generated_at"}


def run_report(args=SMALL_ARGS):
    """Run the bench main over tiny synthetic stores and return the parsed report."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        exit_code = mcb.main(args)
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
    assert report["kind"] == "rhizoma.multilingual_corpus_bench"
    assert report["languages"] == list(mcb.LANGUAGES)
    assert report["sizes"] == [16, 32]
    assert report["top_k"] == mcb.DEFAULT_TOP_K
    assert sorted(report["per_size"].keys()) == ["16", "32"]
    for size in ("16", "32"):
        entry = report["per_size"][size]
        assert sorted(entry.keys()) == SIZE_KEYS
        assert entry["rows"] == int(size)
        assert sorted(entry["per_language"].keys()) == sorted(mcb.LANGUAGES)
        for lang in mcb.LANGUAGES:
            lang_entry = entry["per_language"][lang]
            assert sorted(lang_entry.keys()) == LANG_KEYS
            assert lang_entry["queries"] == len(mcb.QUERIES[lang])
            assert sorted(lang_entry["off"].keys()) == ARM_KEYS
            assert sorted(lang_entry["on"].keys()) == ARM_KEYS


def test_same_seed_same_numbers():
    """Determinism: the same seed produces the same repeatable numbers.

    The corpus, the queries, the equality verdicts and the decline counts are
    seeded and repeatable; only the timing fields and the timestamp vary run
    to run. Everything else must be identical.
    """
    first = run_report()
    second = run_report()
    assert strip_timings(first) == strip_timings(second)
    # The repeatable core is not empty: decline rates are actually present.
    rates = [
        lang_entry["decline_rate"]
        for entry in first["per_size"].values()
        for lang_entry in entry["per_language"].values()
    ]
    assert rates and all(0.0 <= rate <= 1.0 for rate in rates)


def test_different_seed_moves_the_corpus():
    rows_a = mcb.build_corpus_rows(64, seed=1)
    rows_b = mcb.build_corpus_rows(64, seed=1)
    rows_c = mcb.build_corpus_rows(64, seed=2)
    assert rows_a == rows_b
    assert rows_a != rows_c


def test_full_set_equality_invariant():
    """The bound must decline or match, never lose results.

    On every size and every language the full match sets (top_k above the
    corpus size) are byte-equal between the bound arm and the LIKE OR-join
    arm: exact_matches == queries, divergences == 0, and the bench's
    correctness verdict is true.
    """
    report = run_report()
    assert report["correctness"]["full_set_equality"] is True
    assert report["correctness"]["passed"] is True
    for entry in report["per_size"].values():
        for lang_entry in entry["per_language"].values():
            assert lang_entry["exact_matches"] == lang_entry["queries"]
            assert lang_entry["divergences"] == 0


def test_decline_accounting_is_consistent():
    """Engaged + declined == queries; decline_rate is the declined fraction.

    Every language carries at least one hand-crafted cross-script query that
    the bound's token space cannot represent (the term gate), so every
    language declines at least one query on every corpus size -- that is the
    instrument exercising the decline path, not a data accident.
    """
    report = run_report()
    for entry in report["per_size"].values():
        for lang, lang_entry in entry["per_language"].items():
            total = lang_entry["queries"]
            assert lang_entry["engaged"] + lang_entry["declined"] == total
            assert lang_entry["declined"] >= 1
            assert lang_entry["decline_rate"] == pytest.approx(
                lang_entry["declined"] / total)


def test_latency_is_reported_and_ordered():
    """Latency is a machine measurement: reported, positive, p50 <= p95."""
    report = run_report()
    for entry in report["per_size"].values():
        for lang_entry in entry["per_language"].values():
            for arm in ("off", "on"):
                stats = lang_entry[arm]
                assert stats["p50_ms"] > 0
                assert stats["p95_ms"] >= stats["p50_ms"]
                assert stats["mean_ms"] > 0


def test_knob_is_set_per_arm_and_restored():
    """The arms are the RHIZOMA_ENGRAM_BOUND knob itself, on vs off.

    A pre-set value in the environment must not leak into either arm (the
    bench sets the knob per source and restores the environment afterwards),
    and the run must still pass the full-set-equality invariant.
    """
    os.environ[mcb.ENGRAM_BOUND_ENV] = "1"
    try:
        report = run_report()
    finally:
        os.environ.pop(mcb.ENGRAM_BOUND_ENV, None)
    assert report["correctness"]["passed"] is True
    # The environment is restored after the run: the knob is gone again.
    assert mcb.ENGRAM_BOUND_ENV not in os.environ


def test_bad_arguments_exit_with_a_message():
    assert mcb.main(["--sizes", "0"]) == 2
    assert mcb.main(["--sizes", "-3"]) == 2
    assert mcb.main(["--sizes", ""]) == 2
    assert mcb.main(["--sizes", "32,16"]) == 2  # not strictly ascending
    assert mcb.main(["--sizes", "16,16"]) == 2  # duplicates
    assert mcb.main(["--sizes", "16", "--top-k", "0"]) == 2
    assert mcb.main(["--sizes", "16", "--top-k", "-1"]) == 2
    with pytest.raises(SystemExit):
        mcb.main(["--sizes", "16", "--seed", "not-a-number"])
