"""
Tests for the token-budgeted, priority-ordered context builder (T3 / S6).

Covers: strict budget boundary, priority ordering (score, trust, recency,
input-index tie-break), boolean signals are not numeric, dedup by id and by
normalized content, skipped-larger fits, zero/negative budget, empty input,
injectable token counter, title/id rendering, public ``ContextBundle``
defaults, and input immutability.
"""

import copy
import os
import sys

import pytest

sys.path.append(os.path.abspath("src"))

from rhizoma.context.context_builder import ContextBundle, build_context, estimate_tokens


def item(id=None, content="c", title=None, score=0.0, trust=None, timestamp=None):
    r = {"content": content}
    if id is not None:
        r["id"] = id
    if title is not None:
        r["title"] = title
    if score is not None:
        r["score"] = score
    if trust is not None:
        r["trust"] = trust
    if timestamp is not None:
        r["timestamp"] = timestamp
    return r


# --- estimate_tokens -------------------------------------------------------


def test_estimate_tokens_is_deterministic_heuristic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("abcd") == estimate_tokens("abcd")
    # deterministic across calls and input order
    assert estimate_tokens("x" * 40) == 10


# --- empty / degenerate budgets --------------------------------------------


def test_empty_input_yields_empty_bundle():
    b = build_context([], max_tokens=100)
    assert isinstance(b, ContextBundle)
    assert b.text == ""
    assert b.items == []
    assert b.dropped == []
    assert b.tokens_used == 0
    assert b.max_tokens == 100


def test_zero_budget_drops_everything():
    results = [item(id="a", content="aaa"), item(id="b", content="bbb")]
    b = build_context(results, max_tokens=0)
    assert b.text == ""
    assert b.items == []
    assert len(b.dropped) == 2
    assert b.tokens_used == 0
    assert b.max_tokens == 0


def test_negative_budget_drops_everything():
    results = [item(id="a", content="aaa")]
    b = build_context(results, max_tokens=-5)
    assert b.items == []
    assert b.dropped == results
    assert b.tokens_used == 0


# --- priority ordering ------------------------------------------------------


def test_priority_order_score_desc():
    results = [
        item(id="low", content="low", score=0.1),
        item(id="high", content="high", score=0.9),
        item(id="mid", content="mid", score=0.5),
    ]
    b = build_context(results, max_tokens=10_000)
    assert [r["id"] for r in b.items] == ["high", "mid", "low"]


def test_priority_order_trust_tiebreak():
    results = [
        item(id="t05", content="a", score=0.5, trust=0.5),
        item(id="t09", content="b", score=0.5, trust=0.9),
        item(id="t01", content="c", score=0.5, trust=0.1),
    ]
    b = build_context(results, max_tokens=10_000)
    assert [r["id"] for r in b.items] == ["t09", "t05", "t01"]


def test_priority_order_recency_tiebreak():
    results = [
        item(id="old", content="a", score=0.5, trust=0.5, timestamp=100),
        item(id="new", content="b", score=0.5, trust=0.5, timestamp=900),
        item(id="mid", content="c", score=0.5, trust=0.5, timestamp=500),
    ]
    b = build_context(results, max_tokens=10_000)
    assert [r["id"] for r in b.items] == ["new", "mid", "old"]


def test_priority_order_input_index_tiebreak_is_deterministic():
    results = [
        item(id="z", content="z", score=0.5, trust=0.5, timestamp=100),
        item(id="a", content="a", score=0.5, trust=0.5, timestamp=100),
        item(id="m", content="m", score=0.5, trust=0.5, timestamp=100),
    ]
    b = build_context(results, max_tokens=10_000)
    assert [r["id"] for r in b.items] == ["z", "a", "m"]
    # same order again over the same input
    b2 = build_context(results, max_tokens=10_000)
    assert [r["id"] for r in b2.items] == [r["id"] for r in b.items]


def test_missing_optional_fields_do_not_crash_and_sort_last():
    results = [
        {"content": "no score, no trust, no timestamp"},
        item(id="full", content="full", score=0.1, trust=0.1, timestamp=1),
    ]
    b = build_context(results, max_tokens=10_000)
    assert [r.get("id") for r in b.items] == ["full", None]
    assert len(b.items) == 2


def test_boolean_values_are_not_numeric_signals():
    """``_as_float`` rejects bools: ``score=True`` is not a score of 1.0.

    A boolean score falls through to the next score key instead, and a
    boolean trust scores 0.0 -- exactly like a missing field does.
    """
    results = [
        {"id": "bool", "content": "b", "score": True},
        {"id": "num", "content": "n", "score": 0.9},
        {"id": "fallback", "content": "f", "score": True, "hybrid_score": 0.8},
        {"id": "hybrid", "content": "h", "hybrid_score": 0.85},
    ]
    b = build_context(results, max_tokens=10_000)
    # num 0.9, then hybrid 0.85, then fallback via its hybrid key (0.8, not
    # 1.0 from the bool score), then bool at 0.0.
    assert [r["id"] for r in b.items] == ["num", "hybrid", "fallback", "bool"]

    trust_results = [
        {"id": "bool_trust", "content": "b", "score": 0.5, "trust": True},
        {"id": "num_trust", "content": "n", "score": 0.5, "trust": 0.9},
    ]
    b_trust = build_context(trust_results, max_tokens=10_000)
    assert [r["id"] for r in b_trust.items] == ["num_trust", "bool_trust"]


# --- strict budget ----------------------------------------------------------


def test_strict_budget_exact_fit_and_one_less():
    counter = lambda s: 5
    results = [item(id="a", content="aaa", score=0.9), item(id="b", content="bbb", score=0.5)]
    b_exact = build_context(results, max_tokens=10, token_counter=counter)
    assert [r["id"] for r in b_exact.items] == ["a", "b"]
    assert b_exact.tokens_used == 10

    b_short = build_context(results, max_tokens=9, token_counter=counter)
    assert [r["id"] for r in b_short.items] == ["a"]
    assert [r["id"] for r in b_short.dropped] == ["b"]
    assert b_short.tokens_used == 5


def test_skipped_larger_then_smaller_fits():
    counter = lambda s: 10 if "big" in s else 3
    results = [
        item(id="big", content="big content", score=0.9),
        item(id="small", content="small content", score=0.5),
    ]
    b = build_context(results, max_tokens=6, token_counter=counter)
    assert [r["id"] for r in b.items] == ["small"]
    assert [r["id"] for r in b.dropped] == ["big"]
    assert b.tokens_used == 3


def test_tokens_used_never_exceeds_max():
    results = [item(id=f"i{n}", content="x" * (n + 1), score=1.0 - n * 0.1) for n in range(10)]
    b = build_context(results, max_tokens=7)
    assert b.tokens_used <= b.max_tokens


# --- dedup -------------------------------------------------------------------


def test_dedup_by_id_keeps_first_by_priority():
    results = [
        item(id="dup", content="first", score=0.9),
        item(id="dup", content="second", score=0.5),
    ]
    b = build_context(results, max_tokens=10_000)
    assert [r["content"] for r in b.items] == ["first"]
    assert [r["content"] for r in b.dropped] == ["second"]


def test_dedup_by_normalized_content():
    results = [
        item(id="a", content="Hello   World", score=0.9),
        item(id="b", content="hello world", score=0.5),
        item(id="c", content="other", score=0.4),
    ]
    b = build_context(results, max_tokens=10_000)
    assert [r["id"] for r in b.items] == ["a", "c"]
    assert [r["id"] for r in b.dropped] == ["b"]


# --- token counter injection -------------------------------------------------


def test_injectable_token_counter_receives_section_text():
    seen = []

    def counter(text):
        seen.append(text)
        return 2

    results = [item(id="a", content="aaa", score=0.9)]
    b = build_context(results, max_tokens=10, token_counter=counter)
    assert len(seen) == 1
    assert "aaa" in seen[0]
    assert b.tokens_used == 2
    assert b.max_tokens == 10


# --- rendering ----------------------------------------------------------------


def test_rendering_title_and_id():
    results = [item(id="id1", content="body", title="My Title", score=0.9)]
    b = build_context(results, max_tokens=100, include_ids=True)
    assert "My Title" in b.text
    assert "id1" in b.text
    assert "body" in b.text

    b_no_ids = build_context(results, max_tokens=100, include_ids=False)
    assert "My Title" in b_no_ids.text
    assert "id1" not in b_no_ids.text
    assert "body" in b_no_ids.text


def test_rendering_omits_missing_title():
    results = [item(id="id1", content="body", score=0.9)]
    b = build_context(results, max_tokens=100)
    assert "Title:" not in b.text
    assert "body" in b.text


def test_sections_joined_by_blank_line():
    counter = lambda s: 1
    results = [
        item(id="a", content="aaa", score=0.9),
        item(id="b", content="bbb", score=0.5),
    ]
    b = build_context(results, max_tokens=10, token_counter=counter)
    assert "\n\n" in b.text
    # exactly one blank-line join for two sections
    assert b.text.count("\n\n") == 1


# --- immutability --------------------------------------------------------------


def test_inputs_are_never_mutated():
    results = [
        item(id="a", content="aaa", title="T", score=0.9, trust=0.5, timestamp=1),
        item(id="a", content="aaa", title="T", score=0.9, trust=0.5, timestamp=1),
        {"content": "bare"},
    ]
    snapshot = copy.deepcopy(results)
    build_context(results, max_tokens=5)
    assert results == snapshot


def test_bundle_fields_types():
    results = [item(id="a", content="aaa", score=0.9)]
    b = build_context(results, max_tokens=50)
    assert isinstance(b.text, str)
    assert isinstance(b.items, list) and all(isinstance(r, dict) for r in b.items)
    assert isinstance(b.dropped, list)
    assert isinstance(b.tokens_used, int)
    assert b.max_tokens == 50


def test_context_bundle_defaults_are_zero_and_empty():
    """``ContextBundle`` is public: constructing it directly yields the
    documented defaults -- zero tokens, empty lists."""
    b = ContextBundle(text="t")
    assert b.items == []
    assert b.dropped == []
    assert b.tokens_used == 0
    assert b.max_tokens == 0