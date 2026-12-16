"""Metamemory: calibrated confidence in a ranking, stdlib only (T32 / S5).

Spec: ``odd/tasks/brain-memory.md`` T32 (S5 calibrated confidence measured with
ECE, S4 measured evidence, S3 the result contract frozen, S2 stdlib-only).

What this module is. A metamemory signal: an estimate of how much the ranking
itself believes in its own top result, computed from the score keys the
retrieval results ALREADY carry. It adds no result-contract key, renames
nothing and mutates no row (S3): ``confidence_from_results`` only reads, and
the value it returns lives outside the result dicts, on whatever surface the
caller chooses (the benchmark slice, a log line, a record).

The three surfaces, all pure -- no clock, no environment, no randomness, no
network, no driver import (S2):

* ``confidence_from_results(results) -> float`` in ``[0.0, 1.0]``;
* ``expected_calibration_error(pairs, *, n_bins=10) -> float``;
* ``reliability_bins(pairs, *, n_bins=10) -> tuple[dict, ...]`` -- the data the
  calibration claim is made of, so no claim ships without its evidence.

The confidence formula, exactly. Each row of ``results`` contributes one score,
read as ``row["hybrid_score"]`` when that key is present, else
``row["keyword_score"]`` -- the documented ordering key of the shipped retrieval
(``smart_retrieval`` sorts on ``hybrid_score``, and on the offline keyword path
``hybrid_score == keyword_score``). A row contributes its score only when the
row is a mapping and that score is a finite ``int``/``float`` (``bool`` refused,
as everywhere else in this repository): a ``str``, ``None``, ``True``, NaN or
inf score means the row is skipped, and a row that is not a mapping at all is
skipped too. This is the documented malformed-row behaviour: ``confidence_from_results``
NEVER raises; malformed input costs confidence, never the caller.

Given the usable scores:

    top       = max(scores)
    runner_up = second-highest score, or 0.0 when there is only one score
    margin    = top - runner_up

and, when ``top <= 0.0`` (an empty ranking, or every score zero or missing --
the abstention floor, consistent with ``gating.should_use_semantics``'s
``top_score <= 0.0`` rule), the result is ``0.0``. Otherwise:

    confidence = clamp01(top) * clamp01(margin)

where ``clamp01(x) = min(max(x, 0.0), 1.0)``. Both factors are non-decreasing
in their input, so confidence is monotonic in the top score at a fixed runner-up
and monotonic in the margin at a fixed top; it is clamped into ``[0.0, 1.0]``
even when a boosted path produces a score above 1.0, and it is deterministic:
same rows, same value, every time. The gate relationship is documented, not
reimplemented: ``gating.should_use_semantics`` decides the boolean cut
(``top_score >= 0.1 and margin >= 0.1`` over the same two signals); this is the
continuous measure of the same evidence.

The calibration surfaces. ``pairs`` is an iterable of ``(confidence, correct)``
with ``confidence`` a finite number in ``[0.0, 1.0]`` (``bool`` refused) and
``correct`` an ``int`` or ``bool`` in ``{0, 1}``. Bins are equal-width
``[i/n_bins, (i+1)/n_bins)``, the last bin closed at ``1.0``; the bin index is
``min(int(confidence * n_bins), n_bins - 1)``, so confidence 1.0 lands in the
last bin. ``expected_calibration_error`` returns
``sum_b (count_b / N) * |accuracy_b - mean_confidence_b|`` over the non-empty
bins, and ``0.0`` for empty input. ``reliability_bins`` returns one dict per
bin -- ``index``, ``low``, ``high``, ``count``, ``mean_confidence``,
``accuracy`` -- with ``None`` diagnostics for empty bins. Malformed input raises
``ValueError`` loudly (documented messages below); empty input is ``0.0``, never
an error.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional, Tuple

# The default bin count for the calibration surfaces.
DEFAULT_N_BINS: int = 10

# The score keys the retrieval results already carry, in read order. The chosen
# signal is ``hybrid_score`` (the documented ordering key), with ``keyword_score``
# as the fallback for rows that carry only the lexical score.
SCORE_KEYS: Tuple[str, ...] = ("hybrid_score", "keyword_score")


def _row_score(row: Any) -> Optional[float]:
    """One row's score, or ``None`` when the row carries no usable one.

    Reads ``SCORE_KEYS`` in order and takes the first key present whose value is
    a finite ``int``/``float`` (``bool`` refused). A non-mapping row, a missing
    key and every malformed value read as ``None`` -- the documented
    malformed-row behaviour of ``confidence_from_results``.
    """
    if not isinstance(row, Mapping):
        return None
    for key in SCORE_KEYS:
        if key not in row:
            continue
        value = row[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def confidence_from_results(results: Any) -> float:
    """Confidence in the ranking's top result, in ``[0.0, 1.0]``.

    The formula and its input keys are documented in the module docstring; in
    short: the top score and its margin over the runner-up, both clamped to
    ``[0.0, 1.0]`` and multiplied, ``0.0`` whenever there is no usable score or
    the top is ``<= 0.0`` (the abstention floor, consistent with
    ``gating.should_use_semantics``). An empty ranking reads ``0.0``. The rows
    are read, never mutated; malformed rows are skipped; the function never
    raises on malformed input -- including a non-iterable ``results``, which
    reads ``0.0`` like an empty ranking.
    """
    scores: List[float] = []
    try:
        iterator = iter(results)
    except TypeError:
        return 0.0
    for row in iterator:
        score = _row_score(row)
        if score is not None:
            scores.append(score)
    if not scores:
        return 0.0
    top = max(scores)
    if top <= 0.0:
        return 0.0
    ordered = sorted(scores, reverse=True)
    runner_up = ordered[1] if len(ordered) > 1 else 0.0
    margin = top - runner_up
    top_factor = min(max(top, 0.0), 1.0)
    margin_factor = min(max(margin, 0.0), 1.0)
    return top_factor * margin_factor


def _validate_n_bins(n_bins: Any) -> int:
    """The one bin-count validation: a positive ``int``, ``bool`` refused."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")
    return n_bins


def _validated_pairs(pairs: Any) -> List[Tuple[float, int]]:
    """Materialise and validate every ``(confidence, correct)`` pair.

    Loud ``ValueError`` on anything the statistic could silently get wrong:
    a non-iterable ``pairs``, an item that is not a two-element pair, a
    confidence that is not a finite number in ``[0.0, 1.0]`` (``bool`` refused),
    a ``correct`` that is not ``0`` or ``1`` (``bool`` accepted, as it is the
    natural label spelling).
    """
    if isinstance(pairs, (str, bytes)):
        raise ValueError(
            f"pairs must be an iterable of (confidence, correct) pairs, "
            f"got {type(pairs).__name__}"
        )
    try:
        iterator = iter(pairs)
    except TypeError:
        raise ValueError(
            f"pairs must be an iterable of (confidence, correct) pairs, "
            f"got {pairs!r}"
        ) from None
    validated: List[Tuple[float, int]] = []
    for index, item in enumerate(iterator):
        if isinstance(item, (str, bytes)) or not isinstance(item, Iterable):
            raise ValueError(
                f"pairs[{index}]: expected a (confidence, correct) pair, "
                f"got {item!r}"
            )
        pair = tuple(item)
        if len(pair) != 2:
            raise ValueError(
                f"pairs[{index}]: expected a (confidence, correct) pair of "
                f"length 2, got length {len(pair)}: {item!r}"
            )
        confidence, correct = pair
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError(
                f"pairs[{index}]: confidence must be a finite number within "
                f"[0, 1], got {confidence!r}"
            )
        confidence = float(confidence)
        if not math.isfinite(confidence) or confidence < 0.0 or confidence > 1.0:
            raise ValueError(
                f"pairs[{index}]: confidence must be a finite number within "
                f"[0, 1], got {pair[0]!r}"
            )
        if isinstance(correct, bool):
            correct = int(correct)
        elif not isinstance(correct, int):
            raise ValueError(
                f"pairs[{index}]: correct must be 0 or 1, got {correct!r}"
            )
        if correct not in (0, 1):
            raise ValueError(
                f"pairs[{index}]: correct must be 0 or 1, got {pair[1]!r}"
            )
        validated.append((confidence, correct))
    return validated


def _bin_index(confidence: float, n_bins: int) -> int:
    """The equal-width bin a confidence falls in; ``1.0`` lands in the last."""
    return min(int(confidence * n_bins), n_bins - 1)


def reliability_bins(
    pairs: Any, *, n_bins: int = DEFAULT_N_BINS
) -> Tuple[Dict[str, Any], ...]:
    """One diagnostic dict per equal-width bin: the data behind the claim.

    Every bin is returned, in index order, with ``index``, ``low``, ``high``,
    ``count``, ``mean_confidence`` and ``accuracy``; an empty bin reports
    ``count == 0`` and ``None`` diagnostics rather than invented numbers.
    Validation is the same as ``expected_calibration_error``'s.
    """
    n = _validate_n_bins(n_bins)
    validated = _validated_pairs(pairs)
    bins: List[Dict[str, Any]] = [
        {
            "index": i,
            "low": i / n,
            "high": (i + 1) / n,
            "count": 0,
            "mean_confidence": None,
            "accuracy": None,
        }
        for i in range(n)
    ]
    sums: List[List[float]] = [[0.0, 0.0] for _ in range(n)]
    for confidence, correct in validated:
        idx = _bin_index(confidence, n)
        bins[idx]["count"] += 1
        sums[idx][0] += confidence
        sums[idx][1] += correct
    for idx, (conf_sum, correct_sum) in enumerate(sums):
        count = bins[idx]["count"]
        if count:
            bins[idx]["mean_confidence"] = conf_sum / count
            bins[idx]["accuracy"] = correct_sum / count
    return tuple(bins)


def expected_calibration_error(
    pairs: Any, *, n_bins: int = DEFAULT_N_BINS
) -> float:
    """The expected calibration error of ``(confidence, correct)`` pairs.

    Equal-width bins, weighted by bin count over the non-empty bins:
    ``sum_b (count_b / N) * |accuracy_b - mean_confidence_b|``. Empty input is
    ``0.0``; malformed input raises ``ValueError`` with the messages documented
    in the module docstring. Deterministic: no clock, no randomness.
    """
    n = _validate_n_bins(n_bins)
    validated = _validated_pairs(pairs)
    if not validated:
        return 0.0
    total = len(validated)
    bins = reliability_bins(validated, n_bins=n)
    ece = 0.0
    for bin in bins:
        count = bin["count"]
        if not count:
            continue
        ece += (count / total) * abs(
            bin["accuracy"] - bin["mean_confidence"]  # type: ignore[operator]
        )
    return ece