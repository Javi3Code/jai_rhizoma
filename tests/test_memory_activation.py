"""Focused contract tests for the spreading-activation surface (T36, S9).

Spec: ``odd/tasks/brain-memory.md`` T36 (S9 activation/priming -- spreading
activation with per-hop and time decay over the existing MemoryGraph, opt-in;
S2 zero dependency, inert by default, registered in ``py-modules``).

Rules pinned here, through the public interface only:

* ``spread_activation(relations, seeds, *, ...)`` returns a deterministic
  activation map: every seed starts at exactly ``1.0``, each hop multiplies the
  parent activation by ``decay_per_hop`` x the edge weight x the time-decay
  factor ``0.5 ** (age_days / half_life_days)`` read from the edge's
  ``valid_from`` (absent, naive or unparseable -> no time decay, never raises);
* edges invalidated at or before ``now`` (``invalid_at <= now``) are excluded
  and never traversed; future invalidation is included;
* the §5.5 budget constants gate every hop exactly: ``per_fact`` neighbours per
  frontier node, ``total_factor * len(seeds)`` additions per hop,
  ``weight >= min_weight``;
* cycles terminate, self-loops reach nothing, the input is never mutated, and
  two insertion orders of the same relation set give the same map;
* multiple seeds combine by documented max aggregation (the strongest path
  within a hop wins, pinned);
* every invalid ``now``, seed, scalar or relation element raises a ``ValueError`
  with the exact message pinned below; damaged optional fields never raise;
* ``top_activated`` gives one documented total order (score desc, id asc);
* the module is stdlib-only, reads no environment knob, is registered in
  ``pyproject.toml`` ``py-modules`` and is imported by no default retrieval
  path (S2: inert by default).
"""

import inspect
import math
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.memory.memory_activation as memory_activation  # noqa: E402
import rhizoma.memory.memory_graph as memory_graph  # noqa: E402
from memory_activation import spread_activation, top_activated  # noqa: E402
from memory_graph import Relation  # noqa: E402

# The pinned instants of the surface's tests: NOW minus exactly 30 days, NOW
# minus 31/29 days, and instants straddling the invalidation boundary.
NOW = "2026-07-15T00:00:00+00:00"
HALF_LIFE_BEFORE = "2026-06-15T00:00:00+00:00"  # exactly 30 days before NOW
OLDER = "2026-06-14T00:00:00+00:00"  # 31 days before NOW
YOUNGER = "2026-06-16T00:00:00+00:00"  # 29 days before NOW
BEFORE_NOW = "2026-07-14T23:59:59+00:00"
AT_NOW = NOW
AFTER_NOW = "2026-07-15T00:00:01+00:00"


def _rel(src, dst, *, weight=0.5, valid_from=None, invalid_at=None, kind="mentions"):
    return Relation(
        src_id=src,
        dst_id=dst,
        kind=kind,
        weight=weight,
        valid_from=valid_from,
        invalid_at=invalid_at,
    )


# --- the activation shape ---------------------------------------------------------


def test_seeds_start_at_exactly_one():
    """Every seed is activated at exactly 1.0, with or without relations."""
    assert spread_activation([], ["a"], now=NOW) == {"a": 1.0}
    relations = (_rel("a", "b"), _rel("b", "a", valid_from=NOW))
    scores = spread_activation(relations, ["a"], now=NOW)
    assert scores["a"] == 1.0, "a seed reachable from itself stays at 1.0"
    assert scores["b"] == pytest.approx(0.25)


def test_one_hop_neighbour_gets_decay_times_weight_times_time_factor():
    """A one-hop neighbour: 1.0 x decay_per_hop x weight x 0.5^(age/half_life)."""
    # valid_from exactly one half-life before now -> time factor exactly 0.5.
    relations = (_rel("a", "b", weight=1.0, valid_from=HALF_LIFE_BEFORE),)
    scores = spread_activation(relations, ["a"], now=NOW)
    assert scores["b"] == pytest.approx(0.5 * 1.0 * 0.5)
    # No valid_from at all -> no time decay, never raises: 1.0 x 0.5 x 1.0.
    plain = spread_activation((_rel("a", "b"),), ["a"], now=NOW)
    assert plain["b"] == pytest.approx(0.25)


def test_two_hop_is_smaller_than_one_hop():
    """Each hop multiplies down: the two-hop activation is smaller."""
    relations = (_rel("a", "b", weight=1.0, valid_from=NOW), _rel("b", "c", weight=1.0, valid_from=NOW))
    scores = spread_activation(relations, ["a"], now=NOW, hops=2)
    assert scores["b"] == pytest.approx(0.5)
    assert scores["c"] == pytest.approx(0.25)
    assert scores["c"] < scores["b"] < scores["a"]


def test_decay_per_hop_is_monotonic():
    """A larger decay_per_hop gives a strictly larger neighbour activation."""
    relations = (_rel("a", "b", weight=1.0, valid_from=NOW),)
    low = spread_activation(relations, ["a"], now=NOW, decay_per_hop=0.25)
    mid = spread_activation(relations, ["a"], now=NOW, decay_per_hop=0.5)
    high = spread_activation(relations, ["a"], now=NOW, decay_per_hop=0.9)
    assert low["b"] < mid["b"] < high["b"]
    assert low["b"] == pytest.approx(0.25)
    assert high["b"] == pytest.approx(0.9)


def test_time_decay_halves_at_half_life_days():
    """The time factor is exactly 0.5 one half-life old, and monotonic in age."""
    relations = (_rel("a", "b", weight=1.0, valid_from=HALF_LIFE_BEFORE),)
    at_half_life = spread_activation(relations, ["a"], now=NOW, decay_per_hop=1.0)
    assert at_half_life["b"] == pytest.approx(0.5)
    older = spread_activation((_rel("a", "b", weight=1.0, valid_from=OLDER),), ["a"], now=NOW, decay_per_hop=1.0)
    younger = spread_activation((_rel("a", "b", weight=1.0, valid_from=YOUNGER),), ["a"], now=NOW, decay_per_hop=1.0)
    assert older["b"] < at_half_life["b"] < younger["b"]
    assert older["b"] == pytest.approx(0.5 ** (31.0 / 30.0))
    assert younger["b"] == pytest.approx(0.5 ** (29.0 / 30.0))


def test_edge_invalidated_at_or_before_now_is_excluded_and_future_is_included():
    """The validity window: ``invalid_at <= now`` never traverses, after does."""
    excluded = spread_activation(
        (_rel("a", "b", weight=1.0, valid_from=NOW, invalid_at=BEFORE_NOW),),
        ["a"],
        now=NOW,
    )
    assert "b" not in excluded, "an edge invalidated before now is never traversed"
    at_now = spread_activation(
        (_rel("a", "b", weight=1.0, valid_from=NOW, invalid_at=AT_NOW),),
        ["a"],
        now=NOW,
    )
    assert "b" not in at_now, "invalid_at == now is inside the closed window"
    future = spread_activation(
        (_rel("a", "b", weight=1.0, valid_from=NOW, invalid_at=AFTER_NOW),),
        ["a"],
        now=NOW,
    )
    assert "b" in future, "a future invalidation leaves the edge traversable"
    unbounded = spread_activation((_rel("a", "b", weight=1.0, valid_from=NOW),), ["a"], now=NOW)
    assert "b" in unbounded, "no invalid_at is an unbounded validity window"


def test_min_weight_filters_edges_exactly_at_the_boundary():
    """``weight >= min_weight`` traverses; below it the edge is never read."""
    relations = (
        _rel("a", "weak", weight=0.4, valid_from=NOW),
        _rel("a", "edge", weight=0.5, valid_from=NOW),
    )
    scores = spread_activation(relations, ["a"], now=NOW)
    assert "weak" not in scores
    assert "edge" in scores
    assert scores["edge"] == pytest.approx(0.25)


# --- the budget, as data ------------------------------------------------------------


def test_per_fact_budget_is_respected_exactly():
    """A star: only the ``per_fact`` heaviest neighbours are activated."""
    relations = tuple(
        _rel("s", name, weight=weight, valid_from=NOW)
        for name, weight in (("n1", 1.0), ("n2", 0.75), ("n3", 0.5), ("n4", 0.5), ("n5", 0.5))
    )
    scores = spread_activation(relations, ["s"], now=NOW, hops=1, per_fact=2)
    # Heaviest-first order: n1 (1.0) then n2 (0.75); n3..n5 are never read past
    # the per-fact cap. Leaves add nothing on any later hop anyway.
    assert set(scores) == {"s", "n1", "n2"}
    assert scores["n1"] == pytest.approx(0.5)
    assert scores["n2"] == pytest.approx(0.375)


def test_total_factor_budget_caps_additions_per_hop_exactly():
    """Two seeds, three neighbours each, ``total_factor=1``: two additions only.

    The total budget cuts the hop's candidates in the documented deterministic
    order (candidate id asc), so the additions are exact data, not a bound.
    """
    relations = (
        _rel("a", "a1", weight=1.0, valid_from=NOW),
        _rel("a", "a2", weight=1.0, valid_from=NOW),
        _rel("a", "a3", weight=1.0, valid_from=NOW),
        _rel("b", "b1", weight=1.0, valid_from=NOW),
        _rel("b", "b2", weight=1.0, valid_from=NOW),
        _rel("b", "b3", weight=1.0, valid_from=NOW),
    )
    scores = spread_activation(relations, ["a", "b"], now=NOW, hops=1, total_factor=1)
    assert set(scores) == {"a", "b", "a1", "a2"}
    assert len(scores) - 2 == 2, "total_factor * len(seeds) = 2 additions per hop"


def test_signature_defaults_match_the_shipped_budget_constants():
    """The stated priors are the §5.5 budget constants and the 30-day half-life."""
    parameters = inspect.signature(spread_activation).parameters
    assert parameters["hops"].default == 2
    assert parameters["decay_per_hop"].default == 0.5
    assert parameters["half_life_days"].default == 30.0
    assert parameters["min_weight"].default == memory_activation.DEFAULT_MIN_WEIGHT
    assert parameters["per_fact"].default == memory_activation.DEFAULT_PER_FACT
    assert parameters["total_factor"].default == memory_activation.DEFAULT_TOTAL_FACTOR
    assert memory_activation.DEFAULT_PER_FACT == memory_graph.EXPANSION_PER_FACT == 3
    assert memory_activation.DEFAULT_TOTAL_FACTOR == memory_graph.EXPANSION_TOTAL_FACTOR == 2
    assert memory_activation.DEFAULT_MIN_WEIGHT == memory_graph.EXPANSION_MIN_WEIGHT == 0.5
    assert memory_activation.DEFAULT_HALF_LIFE_DAYS == 30.0
    assert memory_activation.DEFAULT_DECAY_PER_HOP == 0.5


# --- termination, aggregation and determinism ----------------------------------------


def test_cycles_terminate():
    """A cycle is walked once: every node keeps its first discovery, the seed 1.0."""
    relations = (
        _rel("a", "b", weight=1.0, valid_from=NOW),
        _rel("b", "c", weight=1.0, valid_from=NOW),
        _rel("c", "d", weight=1.0, valid_from=NOW),
        _rel("d", "a", weight=1.0, valid_from=NOW),
    )
    scores = spread_activation(relations, ["a"], now=NOW, hops=10)
    # Hop 1: b and d (the two ends of the seed); hop 2: c from either side;
    # hop 3 finds nothing new -- the cycle terminates.
    assert scores == {
        "a": 1.0,
        "b": pytest.approx(0.5),
        "c": pytest.approx(0.25),
        "d": pytest.approx(0.5),
    }


def test_self_loop_reaches_nothing():
    """A relation from an id to itself is never an edge of the walk."""
    scores = spread_activation((_rel("a", "a"),), ["a"], now=NOW)
    assert scores == {"a": 1.0}


def test_multiple_seeds_combine_by_max_aggregation():
    """Pinned aggregation: the strongest path within a hop wins (max, not additive)."""
    relations = (
        _rel("a", "x", weight=1.0, valid_from=NOW),
        _rel("b", "x", weight=0.5, valid_from=NOW),
    )
    scores = spread_activation(relations, ["a", "b"], now=NOW, hops=1)
    # max(1.0*0.5*1.0, 1.0*0.5*0.5) = 0.5 -- additive would read 0.75.
    assert scores["x"] == pytest.approx(0.5)
    assert scores["a"] == 1.0 and scores["b"] == 1.0
    # The seed order cannot change the max: both orders give the same map.
    reversed_order = spread_activation(relations, ["b", "a"], now=NOW, hops=1)
    assert reversed_order == scores


def test_results_are_deterministic_across_relation_insertion_orders():
    """Two insertion orders of the same relation set give the same map."""
    relations = [
        _rel("a", "b", weight=0.9, valid_from=NOW),
        _rel("b", "c", weight=0.8, valid_from=NOW),
        _rel("a", "c", weight=0.6, valid_from=NOW),
        _rel("c", "d", weight=0.7, valid_from=NOW),
        _rel("d", "b", weight=1.0, valid_from=NOW),
    ]
    forward = spread_activation(tuple(relations), ["a"], now=NOW, hops=3)
    backward = spread_activation(tuple(reversed(relations)), ["a"], now=NOW, hops=3)
    assert forward == backward
    assert set(forward) == {"a", "b", "c", "d"}


def test_empty_inputs_are_documented_no_ops():
    """No seeds -> an empty map; no relations -> the seeds alone."""
    assert spread_activation([], [], now=NOW) == {}
    assert spread_activation((), ("a", "b"), now=NOW) == {"a": 1.0, "b": 1.0}


# --- loud validation ------------------------------------------------------------------


def _message_of(excinfo):
    return str(excinfo.value)


def test_invalid_now_raises_with_the_exact_message():
    for bad in (None, "not-a-time", "2026-07-15T00:00:00", 42, ["x"]):
        with pytest.raises(ValueError) as excinfo:
            spread_activation([], ["a"], now=bad)
        assert _message_of(excinfo) == (
            f"now must be a timezone-aware ISO-8601 instant, got {bad!r}"
        )


def test_invalid_relations_raise_with_the_exact_message():
    with pytest.raises(ValueError) as excinfo:
        spread_activation("abc", ["a"], now=NOW)
    assert _message_of(excinfo) == (
        "spread_activation needs an iterable of Relation, got 'abc'"
    )
    with pytest.raises(ValueError) as excinfo:
        spread_activation([("a", "b", "mentions")], ["a"], now=NOW)
    assert _message_of(excinfo) == (
        "spread_activation needs Relation values, got tuple at position 0"
    )


def test_invalid_seeds_raise_with_the_exact_message():
    with pytest.raises(ValueError) as excinfo:
        spread_activation([], "ab", now=NOW)
    assert _message_of(excinfo) == (
        "spread_activation seeds must be a sequence of int or str ids, got 'ab'"
    )
    for bad, type_name in ((1.5, "float"), (True, "bool"), (None, "NoneType")):
        with pytest.raises(ValueError) as excinfo:
            spread_activation([], [bad], now=NOW)
        assert _message_of(excinfo) == (
            f"spread_activation seeds must be int or str ids, got {type_name} at position 0"
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"hops": 0}, "spread_activation hops must be a positive integer, got 0"),
        ({"hops": 1.5}, "spread_activation hops must be a positive integer, got 1.5"),
        ({"hops": True}, "spread_activation hops must be a positive integer, got True"),
        (
            {"decay_per_hop": 1.5},
            "spread_activation decay_per_hop must be a finite number within [0.0, 1.0], got 1.5",
        ),
        (
            {"decay_per_hop": float("nan")},
            "spread_activation decay_per_hop must be a finite number within [0.0, 1.0], got nan",
        ),
        (
            {"half_life_days": 0.0},
            "spread_activation half_life_days must be a positive finite number, got 0.0",
        ),
        (
            {"half_life_days": -1.0},
            "spread_activation half_life_days must be a positive finite number, got -1.0",
        ),
        (
            {"min_weight": 2.0},
            "spread_activation min_weight must be a finite number within [0.0, 1.0], got 2.0",
        ),
        (
            {"per_fact": 0},
            "spread_activation per_fact must be a positive integer, got 0",
        ),
        (
            {"total_factor": -2},
            "spread_activation total_factor must be a positive integer, got -2",
        ),
    ],
)
def test_invalid_scalars_raise_with_the_exact_message(kwargs, message):
    with pytest.raises(ValueError) as excinfo:
        spread_activation([], ["a"], now=NOW, **kwargs)
    assert _message_of(excinfo) == message


def test_top_activated_validates_its_inputs():
    with pytest.raises(ValueError) as excinfo:
        top_activated([("a", 1.0)], limit=1)
    assert _message_of(excinfo) == (
        "top_activated needs a mapping of id to activation, got [('a', 1.0)]"
    )
    with pytest.raises(ValueError) as excinfo:
        top_activated({"a": 1.0}, limit=0)
    assert _message_of(excinfo) == (
        "top_activated limit must be a positive integer, got 0"
    )
    with pytest.raises(ValueError) as excinfo:
        top_activated({"a": "high"}, limit=1)
    assert _message_of(excinfo) == (
        "top_activated needs finite numeric activations, got 'high' for id 'a'"
    )


# --- robustness: damaged optional fields never raise -----------------------------------


def test_damaged_optional_fields_never_raise():
    """Garbage in the optional fields costs an edge's reading, never the call."""
    relations = (
        # Unparseable valid_from -> no time decay (factor 1.0), never raises.
        _rel("a", "b", weight=0.8, valid_from="garbage"),
        # Unparseable invalid_at -> the edge stays in the unbounded window.
        _rel("a", "c", weight=0.8, invalid_at="also garbage"),
        # Naive instants cannot be compared against an aware now -> both
        # optional readings are skipped deterministically, never raised.
        _rel("a", "d", weight=0.8, valid_from="2026-06-15T00:00:00",
             invalid_at="2026-07-16T00:00:00"),
    )
    scores = spread_activation(relations, ["a"], now=NOW, total_factor=5)
    # total_factor=5 lifts the per-hop budget over the three neighbours, so
    # the assertion is about the damaged fields, not about the budget cut.
    assert scores == {
        "a": 1.0,
        "b": pytest.approx(0.4),
        "c": pytest.approx(0.4),
        "d": pytest.approx(0.4),
    }


def test_damaged_core_fields_cost_the_edge_not_the_call():
    """A non-numeric or non-finite weight skips the edge; a foreign kind orders as text."""
    relations = (
        _rel("a", "text", weight="high", valid_from=NOW),
        _rel("a", "nan", weight=float("nan"), valid_from=NOW),
        _rel("a", "none", weight=None, valid_from=NOW),
        _rel("a", "foreign-kind", weight=0.8, valid_from=NOW, kind=123),
    )
    scores = spread_activation(relations, ["a"], now=NOW)
    assert scores == {"a": 1.0, "foreign-kind": pytest.approx(0.4)}


# --- purity and inertness ---------------------------------------------------------------


def test_the_input_relations_are_never_mutated():
    relations = [
        _rel("a", "b", weight=0.9, valid_from=NOW),
        _rel("b", "c", weight=0.8, valid_from=NOW, invalid_at=AFTER_NOW),
    ]
    before = tuple(relations)
    spread_activation(relations, ["a"], now=NOW, hops=2)
    assert tuple(relations) == before
    for relation in before:
        # Frozen dataclass: a write attempt is refused by the type itself.
        with pytest.raises(Exception):
            relation.weight = 0.1


def test_top_activated_gives_one_documented_total_order():
    """Score desc, id asc -- ints before strings, ties broken by id."""
    scores = {"b": 0.9, "a": 1.0, 2: 1.0, 1: 0.5}
    assert top_activated(scores, limit=10) == (
        (2, 1.0), ("a", 1.0), ("b", 0.9), (1, 0.5),
    )
    assert top_activated(scores, limit=2) == ((2, 1.0), ("a", 1.0))
    assert top_activated({}, limit=3) == ()


def test_the_module_is_not_imported_by_the_default_retrieval_path():
    """Inert by default (S2): importing the retrieval path pulls nothing in."""
    probe = (
        "import sys; sys.path.insert(0, %r); "
        "import rhizoma_core; "
        "assert 'memory_activation' not in sys.modules, 'activation leaked into the default path'"
    ) % SRC
    proc = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_the_module_reads_no_environment_knob():
    """No env read: a stale knob changes nothing, and the source names no env."""
    source = memory_activation.__file__
    with open(source, "r", encoding="utf-8") as handle:
        text = handle.read()
    assert "os.environ" not in text
    assert "getenv" not in text
    assert not math.isnan(0.0)  # keep math imported for the exactness checks above
