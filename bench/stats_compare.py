"""Paired statistical comparison for evaluation metrics (T26 / audit S19).

Why this exists. A benchmark delta ("version B scores 0.03 higher than version
A") is only meaningful against the noise of the query sample it was measured
on: the same queries were scored by both versions, so the comparison is paired,
and the question is whether the paired difference survives resampling. This
module answers that with two resampling statistics and one verdict label, over
plain vectors of per-query metric values -- no dependency, no network, no clock.

What it computes. Given two paired vectors ``a`` and ``b`` (one value per query,
same order, e.g. recall@5 of version A vs version B):

* the signed mean difference ``mean(b) - mean(a)``;
* a **paired bootstrap confidence interval**: the per-query deltas ``d_i =
  b_i - a_i`` are resampled with replacement (query indices drawn uniformly),
  the mean delta of each resample is collected, and the interval is the
  nearest-rank percentile pair of those means -- index ``floor(q * m)`` into the
  sorted resample means for ``q = alpha/2`` and ``q = 1 - alpha/2``, clipped to
  the last element (the same indexing the benchmark's own bootstrap uses);
* a **two-sided permutation test p-value**: each resample flips the label of
  every pair independently (equivalently, negates each delta with probability
  1/2), the statistic is ``|mean delta|``, and
  ``p = (count + 1) / (m + 1)`` counts resamples at least as extreme as the
  observed one. The +1 smoothing keeps an all-equal resample distribution from
  reporting p = 0 and makes identical vectors report exactly p = 1.

The verdict is read off the interval: ``b_better`` when the whole CI sits above
0, ``a_better`` when it sits entirely below 0, ``inconclusive`` otherwise. The
p-value is reported beside it; a small p with a CI that straddles 0 is
reported as ``inconclusive`` because the interval is the claim the report makes.

Edge behaviour, pinned by the tests:

* identical vectors: mean diff 0, CI ``(0, 0)``, p exactly 1, ``inconclusive``;
* small n is safe: at n = 1 only two label assignments exist, so the exact
  two-sided permutation floor is p = 1 -- reported, not hidden;
* zero-variance deltas (every paired delta equal) never divide by anything:
  both statistics work on means of deltas only, so a constant difference
  reports CI ``(d, d)``; the permutation p is then the exact sign-flip
  probability (for n deltas all equal, ``2 / 2**n``, because only the two
  all-flipped assignments are as extreme), not automatically 1. Only zero
  deltas -- the identical-vector case -- force p = 1;
* malformed input (unequal lengths, empty vectors, non-numeric, NaN or infinite
  elements, invalid parameters) raises ``ValueError`` before any resampling.

Determinism: every resample draws from a local ``random.Random(seed)``; the
global random state is untouched, and the same input with the same seed gives
byte-identical output. Stdlib only: ``random`` and ``math``.

Usage:

    python3 bench/stats_compare.py --a results/a.json --b results/b.json
    python3 bench/stats_compare.py --a '[0.5, 0.4]' --b '[0.7, 0.6]' --seed 42
    cat a.json | python3 bench/stats_compare.py --a - --b b.json

``--a`` and ``--b`` each accept a path to a JSON array file, a literal JSON
array (anything starting with ``[``), or ``-`` for stdin. The comparison is
printed to stdout as JSON; invalid input exits nonzero with the reason on
stderr.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Same defaults the benchmark's own bootstrap uses, so a delta reported here
# and one reported by ``paired_eval`` are sampled at the same size and seed.
DEFAULT_N_RESAMPLES = 10000
DEFAULT_ALPHA = 0.05
DEFAULT_SEED = 42


class StatsCompareError(ValueError):
    """A malformed pair of vectors or an unusable statistic parameter."""


# --- validation ----------------------------------------------------------------


def _validate_pair(
    a: Sequence[Any], b: Sequence[Any]
) -> Tuple[List[float], List[float], List[float]]:
    """Validate the paired vectors and return ``(a, b, deltas)`` as floats.

    Everything a statistic could silently get wrong is refused here, before any
    resampling: the two vectors must be non-empty sequences of equal length,
    every element a finite number (``bool`` is an ``int`` in Python, and a
    metric value of ``True`` is a bug, so it is refused too).
    """
    for name, vector in (("a", a), ("b", b)):
        if isinstance(vector, (str, bytes)) or not isinstance(vector, (list, tuple)):
            raise StatsCompareError(
                f"{name}: expected a list of numbers, got {type(vector).__name__}"
            )
        if not vector:
            raise StatsCompareError(f"{name}: the paired vectors must be non-empty")
    if len(a) != len(b):
        raise StatsCompareError(
            f"the paired vectors must have equal length, got {len(a)} and {len(b)}"
        )

    floats: List[List[float]] = []
    for name, vector in (("a", a), ("b", b)):
        values: List[float] = []
        for index, item in enumerate(vector):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise StatsCompareError(
                    f"{name}[{index}]: expected a number, got {item!r}"
                )
            value = float(item)
            if math.isnan(value) or math.isinf(value):
                raise StatsCompareError(
                    f"{name}[{index}]: expected a finite number, got {item!r}"
                )
            values.append(value)
        floats.append(values)

    va, vb = floats
    deltas = [db - da for da, db in zip(va, vb)]
    return va, vb, deltas


def _validate_params(n_resamples: int, alpha: float) -> None:
    if not isinstance(n_resamples, int) or isinstance(n_resamples, bool) or n_resamples <= 0:
        raise StatsCompareError(f"n_resamples must be a positive integer, got {n_resamples!r}")
    if not 0.0 < alpha < 1.0:
        raise StatsCompareError(f"alpha must be in (0, 1), got {alpha!r}")


# --- the statistics --------------------------------------------------------------


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> Tuple[float, float]:
    """Percentile paired bootstrap CI of ``mean(b) - mean(a)``.

    Resample the query indices with replacement, take the mean delta of each
    resample, and read the ``alpha/2`` and ``1 - alpha/2`` nearest-rank
    percentiles off the sorted resample means: index ``floor(q * n_resamples)``,
    clipped to the last element. Deterministic given ``seed``.
    """
    _validate_params(n_resamples, alpha)
    _, _, deltas = _validate_pair(a, b)
    n = len(deltas)

    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += deltas[rng.randrange(n)]
        means.append(total / n)
    means.sort()

    low_index = min(int((alpha / 2.0) * n_resamples), n_resamples - 1)
    high_index = min(int((1.0 - alpha / 2.0) * n_resamples), n_resamples - 1)
    return means[low_index], means[high_index]


def permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> float:
    """Two-sided permutation test p-value for ``mean(b) - mean(a)``.

    Each resample negates every paired delta independently (equivalently,
    swaps the two labels of the pair), the statistic is ``|mean delta|``, and
    ``p = (count + 1) / (n_resamples + 1)`` counts resamples at least as
    extreme as the observed one. The +1 smoothing makes identical vectors
    report exactly 1.0 and never reports 0. At n = 1 the exact floor is 1.0:
    only two label assignments exist and both are as extreme as the observed.
    """
    _validate_params(n_resamples, DEFAULT_ALPHA)
    _, _, deltas = _validate_pair(a, b)
    n = len(deltas)

    observed = abs(statistics.fmean(deltas))
    # Float noise must not turn an exactly-equal resample statistic into a
    # miss; the tolerance scales with the statistic itself.
    epsilon = 1e-12 * max(1.0, abs(observed))

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        total = 0.0
        for delta in deltas:
            total += delta if rng.random() < 0.5 else -delta
        if abs(total / n) >= observed - epsilon:
            extreme += 1
    return (extreme + 1) / (n_resamples + 1)


def compare_vectors(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """The full paired comparison of two per-query metric vectors.

    Returns ``mean_a``, ``mean_b``, ``mean_diff`` (``b - a``), the bootstrap
    ``ci_low``/``ci_high``, the permutation ``p_value``, ``n``, and a short
    ``verdict``: ``b_better`` when the whole CI is above 0, ``a_better`` when
    it is entirely below 0, ``inconclusive`` otherwise (including identical
    vectors, whose CI is ``(0, 0)`` and whose p is exactly 1).
    """
    _validate_params(n_resamples, alpha)
    va, vb, deltas = _validate_pair(a, b)

    mean_a = statistics.fmean(va)
    mean_b = statistics.fmean(vb)
    mean_diff = statistics.fmean(deltas)
    ci_low, ci_high = paired_bootstrap_ci(
        va, vb, n_resamples=n_resamples, alpha=alpha, seed=seed
    )
    p_value = permutation_test(va, vb, n_resamples=n_resamples, seed=seed)

    if mean_diff > 0.0 and ci_low > 0.0:
        verdict = "b_better"
    elif mean_diff < 0.0 and ci_high < 0.0:
        verdict = "a_better"
    else:
        verdict = "inconclusive"

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "n": len(deltas),
        "verdict": verdict,
    }


# --- command line ---------------------------------------------------------------


def _load_vector(spec: str, label: str) -> List[float]:
    """One CLI vector: a JSON array file, a literal JSON array, or ``-``.

    ``-`` reads stdin; anything whose first non-blank character is ``[`` is
    parsed as a literal array; everything else is a file path. A file that
    cannot be read or parsed, and a parsed value that is not a JSON array, all
    raise so ``main`` can refuse the comparison loudly.
    """
    if spec == "-":
        text = sys.stdin.read()
        origin = "stdin"
    elif spec.lstrip().startswith("["):
        text = spec
        origin = "argument"
    else:
        try:
            text = Path(spec).read_text(encoding="utf-8")
        except OSError as exc:
            raise StatsCompareError(f"cannot read {label} vector {spec!r}: {exc}") from None
        origin = str(spec)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StatsCompareError(f"{label} vector {origin} is not valid JSON: {exc}") from None
    if not isinstance(parsed, list):
        raise StatsCompareError(
            f"{label} vector {origin}: expected a JSON array, got {type(parsed).__name__}"
        )
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stats_compare.py",
        description=(
            "Paired bootstrap CI and permutation test for two per-query metric "
            "vectors (version A vs version B on the same queries). Stdlib only, "
            "deterministic given --seed."
        ),
        epilog=(
            "Each of --a and --b accepts a JSON array file, a literal JSON array "
            "(starting with '['), or '-' for stdin. The comparison is printed to "
            "stdout as JSON; invalid input exits nonzero with the reason on stderr."
        ),
    )
    parser.add_argument(
        "--a",
        required=True,
        help="baseline vector: JSON array file, literal JSON array, or '-' for stdin",
    )
    parser.add_argument(
        "--b",
        required=True,
        help="comparison vector (the same accepts as --a); deltas are b - a",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_N_RESAMPLES,
        help=f"bootstrap/permutation resamples; default: {DEFAULT_N_RESAMPLES}",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"CI significance level; default: {DEFAULT_ALPHA}",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"resampling seed; default: {DEFAULT_SEED}",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        a = _load_vector(args.a, "a")
        b = _load_vector(args.b, "b")
        result = compare_vectors(
            a, b, n_resamples=args.resamples, alpha=args.alpha, seed=args.seed
        )
    except StatsCompareError as exc:
        print(f"stats_compare: {exc}", file=sys.stderr)
        return 2

    report: Dict[str, Any] = dict(result)
    report["config"] = {
        "resamples": int(args.resamples),
        "alpha": float(args.alpha),
        "seed": int(args.seed),
    }
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())