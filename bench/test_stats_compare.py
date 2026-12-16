"""Paired statistical comparison (T26 / audit S19): the statistics contract.

The question this module answers is the one the benchmark runner leaves open:
*given two paired vectors of per-query metric values (version A vs version B on
the same queries), is the difference real, or query-sampling noise?* Every test
here pins a property of that answer, not of retrieval quality:

* identical vectors report no difference: mean diff 0, p exactly 1, a CI that
  contains 0, and an ``inconclusive`` verdict -- never a fabricated signal;
* a clearly better (or worse) second vector produces a positive (negative) mean
  diff, a CI that excludes 0, and a small p, with a fixed seed the numbers are
  the same on every run;
* malformed input is refused loudly: unequal lengths, empty vectors, and
  non-numeric or NaN elements raise ``ValueError`` instead of being scored;
* small n and zero-variance inputs are safe: no division by zero, and the
  exact permutation floor (p = 1 at n = 1, because only two label assignments
  exist) is pinned, not hidden;
* the CLI prints the same deterministic JSON as the library and exits nonzero
  on invalid input.

Stdlib only: ``random`` and ``math``, no third-party dependency, no network.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))

import stats_compare  # noqa: E402  (path setup must run first)

SCRIPT = BENCH_DIR / "stats_compare.py"

# Ten paired per-query values with varying positive deltas: the permutation
# test must see real sign-flip variety, so constant deltas would be the wrong
# fixture (a zero-variance diff vector legitimately has p = 1).
BASE = [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9, 0.0]
BETTER_DIFFS = [0.30, 0.25, 0.35, 0.20, 0.40, 0.15, 0.45, 0.10, 0.50, 0.05]
BETTER = [x + d for x, d in zip(BASE, BETTER_DIFFS)]


def _run_cli(*args, stdin_text=None):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        input=stdin_text,
        cwd=str(REPO_ROOT),
    )


# --- identical vectors: no difference, honestly reported ---------------------


def test_identical_vectors_report_no_difference():
    result = stats_compare.compare_vectors(BASE, BASE, seed=42)

    assert result["n"] == len(BASE)
    assert result["mean_a"] == pytest.approx(result["mean_b"])
    assert result["mean_diff"] == pytest.approx(0.0)
    assert result["p_value"] == 1.0
    assert result["ci_low"] <= 0.0 <= result["ci_high"]
    assert result["verdict"] == "inconclusive"


# --- a clearly better / worse second vector ----------------------------------


def test_clearly_better_b_gives_positive_diff_and_small_p():
    result = stats_compare.compare_vectors(BASE, BETTER, seed=42)

    assert result["mean_diff"] > 0
    assert result["mean_diff"] == pytest.approx(result["mean_b"] - result["mean_a"])
    assert result["ci_low"] > 0.0  # the CI excludes 0 on the positive side
    assert result["p_value"] < 0.05
    assert result["verdict"] == "b_better"


def test_clearly_worse_b_gives_negative_diff_and_small_p():
    result = stats_compare.compare_vectors(BETTER, BASE, seed=42)

    assert result["mean_diff"] < 0
    assert result["ci_high"] < 0.0  # the CI excludes 0 on the negative side
    assert result["p_value"] < 0.05
    assert result["verdict"] == "a_better"


# --- determinism ---------------------------------------------------------------


def test_same_seed_gives_identical_output():
    first = stats_compare.compare_vectors(BASE, BETTER, seed=7)
    second = stats_compare.compare_vectors(BASE, BETTER, seed=7)
    assert first == second

    ci_first = stats_compare.paired_bootstrap_ci(BASE, BETTER, seed=7)
    ci_second = stats_compare.paired_bootstrap_ci(BASE, BETTER, seed=7)
    assert ci_first == ci_second

    p_first = stats_compare.permutation_test(BASE, BETTER, seed=7)
    p_second = stats_compare.permutation_test(BASE, BETTER, seed=7)
    assert p_first == p_second


# --- refusal of malformed input -------------------------------------------------


@pytest.mark.parametrize(
    "a, b",
    [
        ([1.0, 2.0], [1.0]),  # unequal lengths
        ([1.0], [1.0, 2.0]),  # unequal lengths, other direction
        ([], []),  # empty
        ([], [1.0]),  # empty with a non-empty partner
        (["a", "b"], [1.0, 2.0]),  # non-numeric element
        ([1.0, None], [1.0, 2.0]),  # None element
        ([True, 2.0], [1.0, 2.0]),  # bool is not a metric value
        ([float("nan"), 2.0], [1.0, 2.0]),  # NaN element
        ([float("inf"), 2.0], [1.0, 2.0]),  # infinite element
    ],
)
def test_invalid_pairs_raise_value_error(a, b):
    with pytest.raises(ValueError):
        stats_compare.compare_vectors(a, b, seed=42)


def test_invalid_parameters_raise_value_error():
    with pytest.raises(ValueError):
        stats_compare.paired_bootstrap_ci(BASE, BETTER, n_resamples=0, seed=42)
    with pytest.raises(ValueError):
        stats_compare.paired_bootstrap_ci(BASE, BETTER, alpha=0.0, seed=42)
    with pytest.raises(ValueError):
        stats_compare.paired_bootstrap_ci(BASE, BETTER, alpha=1.0, seed=42)
    with pytest.raises(ValueError):
        stats_compare.permutation_test(BASE, BETTER, n_resamples=-1, seed=42)


# --- small n and zero variance: safe, with the exact floor pinned --------------


def test_single_pair_is_safe_and_reports_the_exact_permutation_floor():
    result = stats_compare.compare_vectors([0.5], [0.9], seed=42)

    assert result["n"] == 1
    assert result["mean_diff"] == pytest.approx(0.4)
    # With one pair only two label assignments exist, (a, b) and (b, a), and
    # both give |mean diff| = 0.4: the exact two-sided permutation floor is 1.
    assert result["p_value"] == 1.0
    assert result["ci_low"] == pytest.approx(0.4)
    assert result["ci_high"] == pytest.approx(0.4)


def test_two_pairs_are_safe():
    result = stats_compare.compare_vectors([0.1, 0.2], [0.9, 0.8], seed=42)
    assert 0.0 <= result["p_value"] <= 1.0
    assert result["mean_diff"] == pytest.approx(0.7)


def test_constant_but_different_vectors_have_zero_diff_variance_without_crashing():
    # Every paired delta is exactly 1.0: no variance to divide by. The
    # permutation p is the exact sign-flip probability, not 1: |mean| stays at
    # 1.0 only when every label flips (probability 2 / 2**5 = 1/16 at n=5),
    # so p lands near 0.0625 within resampling noise.
    result = stats_compare.compare_vectors([1.0] * 5, [2.0] * 5, seed=42)

    assert result["mean_diff"] == pytest.approx(1.0)
    assert result["ci_low"] == pytest.approx(1.0)
    assert result["ci_high"] == pytest.approx(1.0)
    assert result["p_value"] == pytest.approx(1.0 / 16.0, abs=0.01)
    assert result["verdict"] == "b_better"


# --- the command line -----------------------------------------------------------


def test_cli_prints_the_same_json_as_the_library(tmp_path):
    file_a = tmp_path / "a.json"
    file_b = tmp_path / "b.json"
    file_a.write_text(json.dumps(BASE), encoding="utf-8")
    file_b.write_text(json.dumps(BETTER), encoding="utf-8")

    proc = _run_cli("--a", str(file_a), "--b", str(file_b), "--seed", "42")

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    for key in ("mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "p_value", "n", "verdict"):
        assert key in payload
    assert payload["n"] == len(BASE)
    assert payload["verdict"] == "b_better"
    assert payload["config"]["seed"] == 42

    library = stats_compare.compare_vectors(BASE, BETTER, seed=42)
    assert payload["mean_diff"] == pytest.approx(library["mean_diff"])
    assert payload["p_value"] == pytest.approx(library["p_value"])


def test_cli_accepts_literal_json_arrays():
    proc = _run_cli("--a", json.dumps(BASE), "--b", json.dumps(BETTER), "--seed", "42")

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["verdict"] == "b_better"


def test_cli_reads_stdin_for_the_dash_vector():
    proc = _run_cli("--a", "-", "--b", json.dumps(BETTER), stdin_text=json.dumps(BASE))

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["n"] == len(BASE)


@pytest.mark.parametrize(
    "args",
    [
        ("--a", "does_not_exist.json", "--b", json.dumps(BASE)),  # missing file
        ("--a", "{not json", "--b", json.dumps(BASE)),  # malformed JSON
        ("--a", json.dumps(BASE), "--b", json.dumps([1.0])),  # unequal lengths
        ("--a", json.dumps(["x", "y"]), "--b", json.dumps([1.0, 2.0])),  # non-numeric
        ("--a", "[]", "--b", "[]"),  # empty vectors
    ],
)
def test_cli_exits_nonzero_on_invalid_input(args):
    proc = _run_cli(*args)

    assert proc.returncode != 0
    assert proc.stderr.strip()