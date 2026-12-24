"""Metamemory: calibrated confidence in a ranking (T32 / S5).

Spec: ``odd/tasks/brain-memory.md`` T32 (S5 calibrated confidence measured with
ECE, S4 measured evidence, S3 the result contract frozen, S2 stdlib-only).

``src/metamemory.py`` estimates confidence from a ranking WITHOUT touching any
result-contract key: it only reads the score keys the retrieval results already
carry (``hybrid_score``, falling back to ``keyword_score``), and it never
mutates the rows it reads. This file pins:

* the formula boundaries of ``confidence_from_results`` (empty/zero/malformed
  rankings read as abstention -> 0.0, monotonicity in the top score and in its
  margin over the runner-up, clamping into [0, 1], no mutation, never raises);
* the known cases of ``expected_calibration_error`` (perfect calibration 0.0,
  worst case > 0, hand-computed mixed bins, empty input 0.0) and its loud
  validation of malformed input;
* the shape and numbers of ``reliability_bins`` (count, mean confidence and
  accuracy per equal-width bin, boundary assignment);
* determinism: no clock, no environment, no randomness anywhere.
"""

import math
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.core.metamemory as metamemory
from metamemory import (
    confidence_from_results,
    expected_calibration_error,
    reliability_bins,
)


# --- confidence_from_results: the abstention-consistent floor ------------------


def test_confidence_of_an_empty_ranking_is_zero():
    """Empty ranking -> 0.0, consistent with the abstention rule."""
    assert confidence_from_results([]) == 0.0
    assert confidence_from_results(()) == 0.0


def test_confidence_of_zero_scores_is_zero():
    """Missing or zero scores behave like abstention -> 0.0."""
    assert confidence_from_results([{"keyword_score": 0.0}]) == 0.0
    assert confidence_from_results(
        [{"hybrid_score": 0.0}, {"hybrid_score": 0.0}]
    ) == 0.0
    assert confidence_from_results([{"id": 1}, {"id": 2}]) == 0.0


def test_confidence_is_monotonic_in_the_top_score():
    """Raising the top score at a fixed runner-up never lowers confidence."""
    low = confidence_from_results(
        [{"hybrid_score": 0.5}, {"hybrid_score": 0.2}]
    )
    high = confidence_from_results(
        [{"hybrid_score": 0.6}, {"hybrid_score": 0.2}]
    )
    assert high > low
    assert confidence_from_results(
        [{"hybrid_score": 1.0}, {"hybrid_score": 0.2}]
    ) > high


def test_confidence_is_monotonic_in_the_margin():
    """Raising the margin over the runner-up never lowers confidence."""
    tight = confidence_from_results(
        [{"hybrid_score": 0.8}, {"hybrid_score": 0.7}]
    )
    wide = confidence_from_results(
        [{"hybrid_score": 0.8}, {"hybrid_score": 0.2}]
    )
    assert wide > tight
    # A single result has no runner-up: the margin is the whole top score.
    assert confidence_from_results([{"hybrid_score": 0.8}]) == pytest.approx(0.64)


def test_confidence_reads_hybrid_score_and_falls_back_to_keyword_score():
    """The chosen signal: ``hybrid_score`` first, ``keyword_score`` as fallback."""
    assert confidence_from_results(
        [{"hybrid_score": 0.9, "keyword_score": 0.1}, {"hybrid_score": 0.1}]
    ) == pytest.approx(0.9 * 0.8)
    assert confidence_from_results(
        [{"keyword_score": 0.5}, {"keyword_score": 0.2}]
    ) == pytest.approx(0.5 * 0.3)


def test_confidence_clamps_into_the_unit_interval():
    """Scores above 1 (a boosted path can produce them) clamp, never exceed 1."""
    value = confidence_from_results([{"hybrid_score": 2.0}, {"hybrid_score": -3.0}])
    assert 0.0 <= value <= 1.0
    assert value == 1.0  # top factor and margin factor both saturate at 1.0


def test_confidence_never_raises_on_malformed_rows():
    """Non-mapping rows, non-numeric/bool/NaN/inf scores are skipped, not fatal."""
    rows = [
        None,
        "junk",
        42,
        {"keyword_score": "high"},
        {"keyword_score": None},
        {"keyword_score": True},
        {"keyword_score": math.nan},
        {"keyword_score": math.inf},
        {},
    ]
    assert confidence_from_results(rows) == 0.0
    # A malformed row beside a valid one costs the malformed row only.
    mixed = rows + [{"hybrid_score": 0.5}]
    assert confidence_from_results(mixed) == pytest.approx(0.25)
    # The whole input is not a sequence either: still 0.0, never an exception.
    assert confidence_from_results(None) == 0.0


def test_confidence_does_not_mutate_the_results():
    """The rows are read, never rewritten: the contract stays frozen (S3)."""
    rows = [
        {"id": 1, "keyword_score": 0.8, "hybrid_score": 0.8},
        {"id": 2, "keyword_score": 0.2, "hybrid_score": 0.2},
    ]
    snapshot = [dict(row) for row in rows]
    confidence_from_results(rows)
    assert rows == snapshot


def test_confidence_is_deterministic_and_bounded():
    """Same rows, same value, in [0, 1], every time."""
    rows = [{"hybrid_score": 0.7}, {"hybrid_score": 0.3}, {"hybrid_score": 0.1}]
    first = confidence_from_results(rows)
    for _ in range(5):
        assert confidence_from_results(rows) == first
    assert 0.0 <= first <= 1.0


# --- the recency evidence term (T32 continuation) --------------------------------
#
# The measured failure of the raw-margin-only signal: on the bench scenario the
# current and the obsolete fact TIE on keyword_score and the ranking's recency
# tie-break decides the order, so the margin is 0 and the confidence read the
# abstention floor while every gold top-1 was correct (ECE 1.0). The tie-break
# evidence is real evidence the candidate rows carry (the projected ``_temporal``
# view the ranking itself read), so the formula gains one documented term:
# when the winner of the top is strictly newer than the runner-up, the recency
# edge scales the confidence instead of the (zero) margin. The formula is
#   clamp01(top) * max(clamp01(margin), recency_term)
# with recency_term = clamp01(gap_seconds / RECENCY_EVIDENCE_SATURATION_SECONDS),
# 0.0 when the winner carries no strictly stronger recency instant.

SATURATION = getattr(metamemory, "RECENCY_EVIDENCE_SATURATION_SECONDS", 30 * 24 * 3600)
assert SATURATION == 30 * 24 * 3600  # the documented 30-day prior

NEWER = "2026-03-17T09:00:00+00:00"   # 70 days after OLDER
OLDER = "2026-01-06T09:00:00+00:00"


def test_tied_top_scores_with_recency_evidence_exceed_the_floor():
    """The measured failure's repair: a tie decided by recency is evidence.

    Both rows tie on score, so the margin term is 0; the winner carries an
    instant 70 days newer than the runner-up, past the 30-day saturation, so
    the recency term is 1.0 and the confidence is the top strength itself --
    strictly above the zero-margin floor.
    """
    rows = [
        {"hybrid_score": 0.5, "created_at": NEWER},
        {"hybrid_score": 0.5, "created_at": OLDER},
    ]
    value = confidence_from_results(rows)
    assert value > 0.0, "recency evidence must lift the tie above the floor"
    assert value == pytest.approx(0.5)  # clamp01(0.5) * max(0, 1.0)


def test_tied_top_scores_without_evidence_keep_the_conservative_floor():
    """A tie with no distinguishing recency evidence stays 0.0, documented."""
    rows = [{"hybrid_score": 0.5}, {"hybrid_score": 0.5}]
    assert confidence_from_results(rows) == 0.0


def test_winner_older_than_runner_up_gets_no_recency_credit():
    """The recency prior reads newer-as-current; an older winner earns nothing."""
    rows = [
        {"hybrid_score": 0.5, "created_at": OLDER},
        {"hybrid_score": 0.5, "created_at": NEWER},
    ]
    assert confidence_from_results(rows) == 0.0


def test_the_winner_is_the_first_top_scoring_row_in_input_order():
    """Deterministic rule: among tied top scores the winner is the first row.

    The presented ranking is the input order here (the bench enriches the
    ranked rows in order), so the first tied row is the presented top-1.
    Reversing the input swaps which row is the winner -- same input, same
    output, every time.
    """
    older_first = [
        {"hybrid_score": 0.5, "created_at": OLDER},
        {"hybrid_score": 0.5, "created_at": NEWER},
    ]
    newer_first = [
        {"hybrid_score": 0.5, "created_at": NEWER},
        {"hybrid_score": 0.5, "created_at": OLDER},
    ]
    assert confidence_from_results(older_first) == 0.0
    assert confidence_from_results(newer_first) == pytest.approx(0.5)


def test_recency_term_is_proportional_below_saturation():
    """A gap below the saturation period counts proportionally, not fully.

    15 days is half of the 30-day saturation: the term is 0.5 and the tied
    confidence is 0.6 * 0.5 = 0.3, above the zero-margin floor.
    """
    rows = [
        {"hybrid_score": 0.6, "created_at": "2026-01-16T00:00:00+00:00"},
        {"hybrid_score": 0.6, "created_at": "2026-01-01T00:00:00+00:00"},
    ]
    assert confidence_from_results(rows) == pytest.approx(0.3)


def test_recency_term_saturates_at_the_documented_period():
    """Exactly the saturation period gives full evidence; one second less does not."""
    at_saturation = [
        {"hybrid_score": 0.5, "created_at": "2026-02-01T00:00:00+00:00"},
        {"hybrid_score": 0.5, "created_at": "2026-01-02T00:00:00+00:00"},
    ]  # exactly 30 days
    assert confidence_from_results(at_saturation) == pytest.approx(0.5)
    under = [
        {"hybrid_score": 0.5, "created_at": "2026-01-31T23:59:59+00:00"},
        {"hybrid_score": 0.5, "created_at": "2026-01-02T00:00:00+00:00"},
    ]  # 29 days + 23:59:59
    assert confidence_from_results(under) == pytest.approx(
        0.5 * ((29 * 86400 + 86399) / SATURATION)
    )


def test_recency_reads_the_temporal_projection_view():
    """The ``_temporal`` view the ranking itself reads (mapping or object form)."""
    mapping_rows = [
        {"hybrid_score": 0.4, "_temporal": {"updated_at": NEWER, "created_at": OLDER}},
        {"hybrid_score": 0.4, "_temporal": {"created_at": OLDER}},
    ]
    assert confidence_from_results(mapping_rows) == pytest.approx(0.4)

    class View:
        def __init__(self, updated_at, created_at):
            self.updated_at = updated_at
            self.created_at = created_at

    object_rows = [
        {"hybrid_score": 0.4, "_temporal": View(NEWER, NEWER)},
        {"hybrid_score": 0.4, "_temporal": View(OLDER, OLDER)},
    ]
    assert confidence_from_results(object_rows) == pytest.approx(0.4)


def test_updated_at_wins_over_created_at():
    """The read order mirrors the repo's one interpretation: updated_at first."""
    rows = [
        # created_at looks newer, but updated_at (the value that counts) is older.
        {"hybrid_score": 0.5, "updated_at": OLDER, "created_at": NEWER},
        {"hybrid_score": 0.5, "created_at": OLDER},
    ]
    assert confidence_from_results(rows) == 0.0


def test_recency_reads_numeric_epochs_and_naive_instants():
    """Numeric epochs count; naive ISO instants read as UTC, deterministically."""
    epoch_rows = [
        {"hybrid_score": 0.5, "timestamp": 1771000000},
        {"hybrid_score": 0.5, "timestamp": 1767000000},
    ]  # ~46 days apart: past saturation
    assert confidence_from_results(epoch_rows) == pytest.approx(0.5)
    naive_rows = [
        {"hybrid_score": 0.5, "created_at": "2026-03-17T09:00:00"},
        {"hybrid_score": 0.5, "created_at": "2026-01-06T09:00:00+00:00"},
    ]
    assert confidence_from_results(naive_rows) == pytest.approx(0.5)


def test_malformed_instants_never_raise_and_read_as_no_evidence():
    """Unparseable instants cost the recency term, never the caller."""
    rows = [
        {"hybrid_score": 0.5, "created_at": "not-a-date"},
        {"hybrid_score": 0.5, "created_at": OLDER},
    ]
    assert confidence_from_results(rows) == 0.0
    broken = [
        {"hybrid_score": 0.5, "created_at": None},
        {"hybrid_score": 0.5, "created_at": True},
        {"hybrid_score": 0.5, "created_at": []},
        {"hybrid_score": 0.5, "created_at": {}},
        {"hybrid_score": 0.5, "_temporal": "junk"},
        {"hybrid_score": 0.5, "_temporal": {"updated_at": "nope"}},
    ]
    assert confidence_from_results(broken) == 0.0


def test_abstention_floor_precedes_recency_evidence():
    """Zero scores abstain even when the rows carry recency instants."""
    rows = [
        {"hybrid_score": 0.0, "created_at": NEWER},
        {"hybrid_score": 0.0, "created_at": OLDER},
    ]
    assert confidence_from_results(rows) == 0.0
    assert confidence_from_results([]) == 0.0


def test_recency_evidence_does_not_mutate_and_stays_monotonic():
    """The evidence term is read-only and keeps monotonicity in top strength."""
    rows = [
        {"hybrid_score": 0.5, "created_at": NEWER},
        {"hybrid_score": 0.5, "created_at": OLDER},
    ]
    snapshot = [dict(row) for row in rows]
    low = confidence_from_results(rows)
    assert rows == snapshot
    stronger = [
        {"hybrid_score": 0.7, "created_at": NEWER},
        {"hybrid_score": 0.7, "created_at": OLDER},
    ]
    assert confidence_from_results(stronger) > low
    # A strong margin beats the recency term when the two compete (max of the
    # two channels): 0.9 * max(0.1, 1.0) -- here the recency wins, but the
    # margin-only case keeps its exact previous value.
    margin_only = [
        {"hybrid_score": 0.8},
        {"hybrid_score": 0.2},
    ]
    assert confidence_from_results(margin_only) == pytest.approx(0.48)


def test_single_row_is_unchanged_by_recency():
    """No runner-up means no challenger: the recency term stays 0.0."""
    rows = [{"hybrid_score": 0.8, "created_at": NEWER}]
    assert confidence_from_results(rows) == pytest.approx(0.64)


def test_recency_confidence_is_deterministic():
    rows = [
        {"hybrid_score": 0.5, "created_at": NEWER},
        {"hybrid_score": 0.5, "created_at": OLDER},
    ]
    first = confidence_from_results(rows)
    for _ in range(5):
        assert confidence_from_results(rows) == first


# --- expected_calibration_error: the known cases --------------------------------


def test_ece_of_empty_input_is_zero():
    assert expected_calibration_error([]) == 0.0
    assert expected_calibration_error(iter([])) == 0.0


def test_ece_of_perfect_calibration_is_zero():
    """Confidence equal to accuracy in every bin: ECE exactly 0.0."""
    assert expected_calibration_error([(0.5, 1), (0.5, 0)]) == 0.0
    assert expected_calibration_error([(1.0, 1)]) == 0.0
    assert expected_calibration_error([(0.0, 0)]) == 0.0
    # Two bins, each perfectly calibrated: accuracy equals mean confidence.
    pairs = [(0.0, 0), (1.0, 1)]
    assert expected_calibration_error(pairs, n_bins=2) == 0.0


def test_ece_of_the_worst_case_is_one():
    """Confident and always wrong: the maximum error."""
    assert expected_calibration_error([(1.0, 0)]) == 1.0
    # 0.9 and 1.0 share the last bin; a 0.5 bin drags the mixed error down.
    assert expected_calibration_error([(1.0, 0), (0.5, 0)]) == pytest.approx(0.75)


def test_ece_is_positive_for_miscalibration():
    """Half-right at confidence 0.5 is miscalibrated by exactly 0.5."""
    assert expected_calibration_error([(0.5, 1)]) == pytest.approx(0.5)
    assert expected_calibration_error([(0.5, 0)]) == pytest.approx(0.5)


def test_ece_matches_the_hand_computed_two_bin_case():
    """n_bins=2 over [(0.1, 1), (0.9, 0)]: two bins, each |acc - conf| = 0.9."""
    pairs = [(0.1, 1), (0.9, 0)]
    # bin 0: count 1, mean conf 0.1, acc 1.0 -> 0.9; bin 1: same -> 0.9;
    # weighted by 1/2 each -> 0.9.
    assert expected_calibration_error(pairs, n_bins=2) == pytest.approx(0.9)


def test_ece_weights_bins_by_count():
    """A big miscalibrated bin dominates a small calibrated one."""
    pairs = (
        [(0.9, 0)] * 9 + [(0.1, 0)]
    )  # bin 9: conf 0.9 acc 0.0; bin 1: conf 0.1 acc 0.0
    # (9/10)*0.9 + (1/10)*0.1 = 0.82
    assert expected_calibration_error(pairs) == pytest.approx(0.82)


def test_ece_accepts_a_generator_and_is_deterministic():
    """Any iterable of pairs works; the same input gives the same number."""
    pairs = [(0.5, 1), (0.5, 0), (0.5, 1)]
    first = expected_calibration_error(pairs)
    assert expected_calibration_error((p for p in pairs)) == first
    assert expected_calibration_error(pairs) == first
    assert 0.0 <= first <= 1.0


@pytest.mark.parametrize(
    "bad_pairs",
    [
        5,  # not iterable
        "0.5",  # a string is not a sequence of pairs
        [(0.5,)],  # too short
        [(0.5, 1, 2)],  # too long
        [(0.5, "1")],  # correct not a number
        [(1.5, 1)],  # confidence above 1
        [(-0.1, 1)],  # confidence below 0
        [(math.nan, 1)],  # non-finite confidence
        [(math.inf, 1)],
        [("0.5", 1)],  # confidence not a number
        [(True, 1)],  # bool refused as a confidence
        [(0.5, 2)],  # correct outside {0, 1}
        [(0.5, "yes")],  # correct not a number
    ],
)
def test_ece_raises_loudly_on_invalid_input(bad_pairs):
    """Invalid input raises ValueError with the documented message shape."""
    with pytest.raises(ValueError, match="pair|confidence|correct|iterable"):
        expected_calibration_error(bad_pairs)


def test_ece_raises_on_an_invalid_bin_count():
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([(0.5, 1)], n_bins=0)
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([(0.5, 1)], n_bins=-3)
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([(0.5, 1)], n_bins=2.5)
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([(0.5, 1)], n_bins=True)


# --- reliability_bins: the observable data behind the claim ----------------------


def test_reliability_bins_report_count_confidence_and_accuracy():
    bins = reliability_bins([(0.1, 0), (0.2, 1), (0.9, 1)], n_bins=2)
    assert len(bins) == 2
    low, high = bins
    assert low["index"] == 0
    assert low["low"] == 0.0 and low["high"] == 0.5
    assert low["count"] == 2
    assert low["mean_confidence"] == pytest.approx(0.15)
    assert low["accuracy"] == pytest.approx(0.5)
    assert high["index"] == 1
    assert high["low"] == 0.5 and high["high"] == 1.0
    assert high["count"] == 1
    assert high["mean_confidence"] == pytest.approx(0.9)
    assert high["accuracy"] == 1.0


def test_reliability_bins_place_the_boundary_and_empty_bins_honestly():
    """Confidence 1.0 lands in the last bin; empty bins report no data."""
    bins = reliability_bins([(1.0, 1)], n_bins=10)
    assert len(bins) == 10
    assert bins[9]["count"] == 1
    assert bins[9]["low"] == 0.9 and bins[9]["high"] == 1.0
    assert bins[9]["mean_confidence"] == 1.0
    assert bins[9]["accuracy"] == 1.0
    assert all(b["count"] == 0 for b in bins[:9])
    assert all(b["mean_confidence"] is None for b in bins[:9])
    assert all(b["accuracy"] is None for b in bins[:9])


def test_reliability_bins_of_empty_input_are_all_empty():
    bins = reliability_bins([], n_bins=10)
    assert len(bins) == 10
    assert all(b["count"] == 0 for b in bins)


def test_reliability_bins_agree_with_the_ece():
    """The bins carry the data the ECE claim is made of: no claim without data."""
    pairs = [(0.9, 0)] * 9 + [(0.1, 0)]
    bins = reliability_bins(pairs, n_bins=10)
    n = len(pairs)
    ece = sum(
        (b["count"] / n) * abs(b["accuracy"] - b["mean_confidence"])
        for b in bins
        if b["count"]
    )
    assert ece == pytest.approx(expected_calibration_error(pairs))


def test_reliability_bins_validate_like_the_ece():
    with pytest.raises(ValueError, match="n_bins"):
        reliability_bins([(0.5, 1)], n_bins=0)
    with pytest.raises(ValueError, match="pair|confidence|correct"):
        reliability_bins([(1.5, 1)])


# --- the module contract itself ---------------------------------------------------


def test_metamemory_is_stdlib_only_and_inert():
    """S2: the only imports are stdlib; no driver, no environment, no clock."""
    source = open(metamemory.__file__, encoding="utf-8").read()
    imported = set()
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("import "):
            imported.update(part.strip() for part in stripped[7:].split(","))
        elif stripped.startswith("from "):
            imported.add(stripped.split()[1])
    allowed = {"__future__", "math", "typing", "collections.abc", "collections", "dataclasses", "datetime"}
    assert imported <= allowed, f"metamemory must stay stdlib-only: {sorted(imported)}"
    # No environment read, no clock, no randomness: the value is a pure function.
    for forbidden in ("os.environ", "time.time", "random."):
        assert forbidden not in source, f"metamemory must stay inert: {forbidden}"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All metamemory tests passed.")