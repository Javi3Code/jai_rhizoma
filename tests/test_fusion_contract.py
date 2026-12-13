"""Fusion contract tests: the advertised weights, and the normalising twins.

T4 / P0-3. The weights ``WeightedFusion`` uses, prints and documents used to be
three separate claims: the code said ``0.2/0.5/0.3``, the docstring said
"0.6 cosine + 0.4 rerank", and the justification quoted a retracted RRF number.
These tests bound the claim to one source of truth: the module constants, the
string ``name()`` returns, and the numbers the current comparison measured.
Asserting on free prose is brittle, so only strings that carry a figure are
asserted on.
"""

import math
import os
import sys

sys.path.append(os.path.abspath("src"))

import fusion
import smart_retrieval


# The weights the card (IMPROVEMENT_PROPOSALS.md, P0-3) fixes for this change.
CARD_WEIGHTS = (0.2, 0.5, 0.3)
# Retracted: "0.6 cosine + 0.4 rerank" never matched the code, and the 0.073 was
# produced by a rerank-window bug (bench/results/fusion_comparison.md).
STALE_STRINGS = ("0.073", "0.6 cosine")
# The comparison that stands: weighted 0.600/0.787/0.860 vs RRF 0.473/0.647/0.887.
CURRENT_COMPARISON = ("0.600", "0.787", "0.860", "0.473", "0.647", "0.887")


def _init_docstring() -> str:
    return smart_retrieval.SmartRetrieval.__init__.__doc__ or ""


def test_default_weight_constants_exist_and_sum_to_one():
    constants = (
        fusion.DEFAULT_W_KEYWORD,
        fusion.DEFAULT_W_SEMANTIC,
        fusion.DEFAULT_W_RERANK,
    )
    assert constants == CARD_WEIGHTS
    assert math.isclose(sum(constants), 1.0), (
        f"the default weights must be a convex combination, got {constants}"
    )


def test_weighted_fusion_defaults_come_from_the_constants():
    weighted = fusion.WeightedFusion()
    assert (
        weighted.w_keyword,
        weighted.w_semantic,
        weighted.w_rerank,
    ) == (
        fusion.DEFAULT_W_KEYWORD,
        fusion.DEFAULT_W_SEMANTIC,
        fusion.DEFAULT_W_RERANK,
    )


def test_weighted_fusion_name_reports_the_effective_weights():
    expected = (
        f"Weighted(k={fusion.DEFAULT_W_KEYWORD}, "
        f"s={fusion.DEFAULT_W_SEMANTIC}, r={fusion.DEFAULT_W_RERANK})"
    )
    assert fusion.WeightedFusion().name() == expected
    # Explicit weights still print their own values: name() describes the
    # instance, never the defaults.
    assert fusion.WeightedFusion(w_keyword=0.1, w_semantic=0.0, w_rerank=0.9).name() == (
        "Weighted(k=0.1, s=0.0, r=0.9)"
    )


def test_smart_retrieval_docstring_documents_the_constants_by_reference():
    doc = _init_docstring()
    for source in ("DEFAULT_W_KEYWORD", "DEFAULT_W_SEMANTIC", "DEFAULT_W_RERANK"):
        assert source in doc, (
            "the fusion docstring must name the constants it derives from, "
            f"{source} missing"
        )


def test_smart_retrieval_docstring_carries_no_retracted_number():
    doc = _init_docstring()
    for stale in STALE_STRINGS:
        assert stale not in doc, f"retracted string {stale!r} still in the docstring"


def test_smart_retrieval_docstring_quotes_the_current_comparison():
    doc = _init_docstring()
    for figure in CURRENT_COMPARISON:
        assert figure in doc, (
            f"current fusion comparison figure {figure} missing from the docstring"
        )


# ---------------------------------------------------------------------------
# T5 / P0-5: normalisation before fusion.
#
# The rules the card names are the tests: an empty list, a single element and an
# all-equal list must not produce a NaN and must stay neutral; every value lives
# in [0, 1]; equal input scores stay equal (a monotone transform cannot invent an
# order); and each strategy answers the `fuse`/`name()` interface of its raw
# sibling so they are interchangeable by construction.
# ---------------------------------------------------------------------------


def _neutral(value, length):
    return [value] * length


def test_normalize_convex_empty_list_returns_empty_list():
    assert fusion.normalize_convex([]) == []


def test_normalize_convex_single_element_is_neutral_not_nan():
    out = fusion.normalize_convex([7.0])
    assert len(out) == 1
    assert not math.isnan(out[0])
    assert out[0] == 0.5, "one candidate collapses the range: it must stay neutral"


def test_normalize_convex_all_equal_stays_neutral_and_finite():
    out = fusion.normalize_convex([3.0, 3.0, 3.0])
    assert out == _neutral(0.5, 3)
    assert all(math.isfinite(value) for value in out)


def test_normalize_convex_bounds_and_extremes():
    out = fusion.normalize_convex([-4.0, 0.0, 2.0, 9.5])
    assert out[0] == 0.0
    assert out[-1] == 1.0
    assert all(0.0 <= value <= 1.0 for value in out)


def test_normalize_convex_preserves_order_without_inversions():
    scores = [5.0, -1.0, 2.0, 2.0, 8.0, 0.0]
    out = fusion.normalize_convex(scores)
    order_in = sorted(range(len(scores)), key=lambda i: scores[i])
    order_out = sorted(range(len(out)), key=lambda i: out[i])
    assert order_in == order_out
    # Ties survive the transform as ties, so no rank is invented.
    assert out[2] == out[3]


def test_normalize_logodds_empty_list_returns_empty_list():
    assert fusion.normalize_logodds([]) == []


def test_normalize_logodds_single_element_is_neutral_not_nan():
    out = fusion.normalize_logodds([7.0])
    assert len(out) == 1
    assert not math.isnan(out[0])
    assert out[0] == 0.5


def test_normalize_logodds_all_equal_stays_neutral_and_finite():
    out = fusion.normalize_logodds([2.5, 2.5, 2.5, 2.5])
    assert out == _neutral(0.5, 4)


def test_normalize_logodds_bounds_hold_for_extreme_spreads():
    # A spread wide enough to saturate a logistic still has to stay inside the
    # closed interval: a fused score above 1 would silently outrank the weights.
    for scores in ([0.0, 1e-9], [-1e6, 1e6], [0.0, 1.0, 100.0]):
        out = fusion.normalize_logodds(scores)
        assert all(0.0 <= value <= 1.0 for value in out), scores
        assert all(math.isfinite(value) for value in out), scores


def test_normalize_logodds_preserves_monotone_order():
    scores = [10.0, -3.0, 0.0, 4.5, 4.5]
    out = fusion.normalize_logodds(scores)
    order_in = sorted(range(len(scores)), key=lambda i: scores[i])
    order_out = sorted(range(len(out)), key=lambda i: out[i])
    assert order_in == order_out
    assert out[3] == out[4]


def test_normalize_logodds_k_sharpens_without_breaking_monotonicity():
    scores = [0.0, 1.0, 2.0]
    gentle = fusion.normalize_logodds(scores, k=0.5)
    sharp = fusion.normalize_logodds(scores, k=4.0)
    # Sharpening spreads the middle score further from neutral, same direction.
    assert sharp[2] - sharp[0] > gentle[2] - gentle[0]
    assert all(0.0 <= value <= 1.0 for value in gentle + sharp)


def test_convex_fusion_is_weighted_fusion_over_normalized_signals():
    convex = fusion.ConvexFusion()
    keyword = [0.0, 1.0, 3.0]
    expected = fusion.WeightedFusion().fuse(
        fusion.normalize_convex(keyword),
        fusion.normalize_convex([0.0, 0.5, 1.0]),
        fusion.normalize_convex([1.0, 1.0, 0.0]),
    )
    assert convex.fuse(keyword, [0.0, 0.5, 1.0], [1.0, 1.0, 0.0]) == expected


def test_logodds_fusion_is_weighted_fusion_over_normalized_signals():
    logodds = fusion.LogOddsFusion()
    keyword = [0.0, 1.0, 3.0]
    expected = fusion.WeightedFusion().fuse(
        fusion.normalize_logodds(keyword),
        fusion.normalize_logodds([0.0, 0.5, 1.0]),
        fusion.normalize_logodds([1.0, 1.0, 0.0]),
    )
    assert logodds.fuse(keyword, [0.0, 0.5, 1.0], [1.0, 1.0, 0.0]) == expected


def test_new_fusions_keep_the_keyword_list_length_and_never_emit_nan():
    for strategy in (fusion.ConvexFusion(), fusion.LogOddsFusion()):
        out = strategy.fuse([1.0, 2.0, 3.0, 4.0], [0.2, 0.1, 0.9, 0.4], [0.0, 1.0, 0.5, 0.5])
        assert len(out) == 4, f"{strategy.name()} changed the output length"
        assert all(math.isfinite(value) for value in out), strategy.name()


def test_new_fusions_survive_empty_and_equal_inputs():
    for strategy in (fusion.ConvexFusion(), fusion.LogOddsFusion()):
        assert strategy.fuse([], [], []) == []
        flat = strategy.fuse([2.0, 2.0], [2.0, 2.0], [2.0, 2.0])
        assert flat[0] == flat[1], "equal scores must not be ordered by the normaliser"
        assert all(math.isfinite(value) for value in flat)


def test_fusion_names_are_distinct_and_stable():
    names = {
        fusion.WeightedFusion().name(),
        fusion.RRFFusion().name(),
        fusion.KeywordOnlyFusion().name(),
        fusion.ConvexFusion().name(),
        fusion.LogOddsFusion().name(),
    }
    assert len(names) == 5, f"fusion names must identify the strategy, got {sorted(names)}"
    assert fusion.ConvexFusion().name() == fusion.ConvexFusion().name()
    assert fusion.LogOddsFusion().name() == fusion.LogOddsFusion().name()
    # Each name carries its own weights, so a re-weighted instance is visible.
    assert "0.1" in fusion.ConvexFusion(w_keyword=0.1).name()


def test_new_fusions_default_to_the_weight_constants():
    for strategy in (fusion.ConvexFusion(), fusion.LogOddsFusion()):
        assert strategy.w_keyword == fusion.DEFAULT_W_KEYWORD
        assert strategy.w_semantic == fusion.DEFAULT_W_SEMANTIC
        assert strategy.w_rerank == fusion.DEFAULT_W_RERANK


def test_default_fusion_stays_the_raw_weighted_one():
    retriever = smart_retrieval.SmartRetrieval()
    assert type(retriever.fusion) is fusion.WeightedFusion
    assert retriever.fusion.name() == fusion.WeightedFusion().name()


def test_normalize_logodds_rejects_a_non_positive_k():
    # k <= 0 could only reverse or flatten the order; a union it is not.
    for bad in (0.0, -1.0):
        try:
            fusion.normalize_logodds([1.0, 2.0], k=bad)
        except ValueError:
            continue
        raise AssertionError(f"k={bad} must be rejected")


def test_new_fusions_keep_the_length_of_a_short_signal():
    for strategy in (fusion.ConvexFusion(), fusion.LogOddsFusion()):
        out = strategy.fuse([1.0, 2.0, 3.0], [], [])
        assert len(out) == 3, f"{strategy.name()} truncated on a missing signal"
        assert all(math.isfinite(value) for value in out), strategy.name()
