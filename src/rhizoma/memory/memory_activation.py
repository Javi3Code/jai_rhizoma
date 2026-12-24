"""Spreading activation / priming over the MemoryGraph relations (T36, S9).

Spec: ``odd/tasks/brain-memory.md`` T36 (S9 activation/priming -- spreading
activation with per-hop and time decay over the existing MemoryGraph, opt-in;
S2 zero dependency, inert by default, registered in ``py-modules``).

What this is: the "priming" surface -- a deterministic, pure function that
spreads activation from a caller's seed ids across the relations the curation
step already recorded, so a fact one or two edges away can be *queried* by how
close it is, not just by keyword overlap. It is a sibling of the retention and
procedural surfaces: one stdlib-only module of frozen dataclasses and pure
functions, ``dependencies`` stays ``[]``, and nothing here is imported by any
default retrieval path.

It is explicitly opt-in and primed-only. No retrieval stage calls it: there is
no environment knob to flip, no result-contract key it writes, and the default
path of ``SmartRetrieval`` never imports this module. It is a curation and
query-time helper a caller opts into by calling it with the relations it wants
spread over -- typically ``MemoryGraph.neighbours(...)`` or the ``Relation``
rows a sidecar holds. An unset environment changes nothing because this module
reads no environment at all.

The interface. ``spread_activation(relations, seeds, *, ...)`` takes:

* ``relations`` -- an iterable of ``memory_graph.Relation`` (the shipped
  frozen dataclass: ``src/memory_graph.py`` is a stdlib-only sibling, and its
  ``Relation`` is the simplest documented edge shape -- six columns, no graph
  database). A non-``Relation`` element is refused loudly with its position;
  the input is never mutated and the function is read-only over it;
* ``seeds`` -- the primed ids, an iterable of ``int``/``str`` ids (a ``bool``
  is not one). Seeds keep the caller's rank order: like ``select_expansion``'s
  direct facts, the caller's order is the priority;
* ``hops`` (2), ``decay_per_hop`` (0.5), ``half_life_days`` (30.0),
  ``min_weight`` (0.5), ``per_fact`` (3), ``total_factor`` (2) -- the stated
  priors below, all validated loudly;
* ``now`` -- the injected clock: a timezone-aware ISO-8601 instant string,
  validated loudly. No function here reads the system time.

The activation rule. Every seed starts at exactly ``1.0``. Each hop multiplies
a frontier node's activation into each of its neighbours by

    decay_per_hop x edge weight x 0.5 ** (age_days / half_life_days)

where the time factor reads the edge's validity: ``age_days`` comes from the
relation's ``valid_from`` -- the only instant field ``Relation`` carries for
when a relation started to hold (there is no ``updated_at`` on a ``Relation``;
field precedence is documented as: ``valid_from`` when it parses to a
timezone-aware instant, otherwise no time decay). An age before ``now`` is
clamped to zero days (no decay past 1.0), and an unparseable, naive or absent
``valid_from`` never raises -- it simply costs the edge its time decay. The
edge weight is the relation's own strength (``memory_graph``'s rule: the weight
is the only number the hop reads), so a heavier edge primes harder.

Validity. An edge whose ``invalid_at`` parses to a timezone-aware instant at or
before ``now`` (``invalid_at <= now``) is excluded and never traversed -- the
bitemporal rule the contradiction layer already enforces. A future
``invalid_at``, or an unparseable/naive one, leaves the edge traversable: a
damaged optional field costs an edge's reading, never the call, and never a
raise.

Budget. The §5.5 constants gate every hop exactly: ``weight >= min_weight`` to
be read at all, ``per_fact`` neighbours per frontier node (heaviest-first,
then kind, then id -- the same deterministic order a ``MemoryGraph`` read
uses), and ``total_factor * len(seeds)`` additions per hop. The total-budget
cut assigns the hop's candidates in the deterministic order of the candidate
ids (ints before strings, then numeric/lexicographic), so the result is a
function of the data, never of the relation insertion order. Cycles terminate
(a node is activated once, by its first discovery), self-loops reach nothing,
and a non-numeric or non-finite weight costs its edge instead of raising.

Aggregation, pinned. Multiple seeds combine by **max**: within a hop, a node
reached from several frontier nodes keeps the strongest candidate activation
(max, not additive), and a seed is always exactly ``1.0`` whatever else
reaches it. The returned map covers every seed and every node the walk
activated, each value in ``[0.0, 1.0]`` (clamped).

The helpers. ``top_activated(scores, *, limit)`` gives the one documented
total order over an activation map -- score desc, then id asc -- cut at
``limit``, so a caller can read "the top primed facts" without re-deriving a
ranking rule.

The constants are stated priors, not fitted parameters: a 30-day half-life, a
half-point per-hop decay and the §5.5 budget (3 per fact, 2x total, 0.5
minimum weight) give the surface its shape and are documented as such.
"""

from datetime import datetime
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from rhizoma.memory.memory_graph import (
    EXPANSION_MIN_WEIGHT,
    EXPANSION_PER_FACT,
    EXPANSION_TOTAL_FACTOR,
    Relation,
)

__all__ = [
    "DEFAULT_DECAY_PER_HOP",
    "DEFAULT_HALF_LIFE_DAYS",
    "DEFAULT_HOPS",
    "DEFAULT_MIN_WEIGHT",
    "DEFAULT_PER_FACT",
    "DEFAULT_TOTAL_FACTOR",
    "spread_activation",
    "top_activated",
]

# The stated priors of the activation curve. A 30-day half-life, a half-point
# per-hop decay and the §5.5 one-hop budget constants -- documented defaults
# that give the surface its shape, not parameters fitted to any dataset.
DEFAULT_HOPS: int = 2
DEFAULT_DECAY_PER_HOP: float = 0.5
DEFAULT_HALF_LIFE_DAYS: float = 30.0
DEFAULT_MIN_WEIGHT: float = EXPANSION_MIN_WEIGHT
DEFAULT_PER_FACT: int = EXPANSION_PER_FACT
DEFAULT_TOTAL_FACTOR: int = EXPANSION_TOTAL_FACTOR

_SECONDS_PER_DAY = 86400.0


def _sort_id(value: Any) -> Tuple[int, Any]:
    """A total order over the two id types, so sorting never compares them."""
    if isinstance(value, int) and not isinstance(value, bool):
        return (0, value)
    return (1, str(value))


def _require_instant(value: object, *, message: str) -> datetime:
    """One validation for the injected clock: a timezone-aware ISO-8601 string.

    A non-string, an unparseable string, a naive instant and a date alone are
    all a loud ``ValueError`` with the caller's exact message -- a naive
    instant would silently reorder against an aware one, so it is refused
    instead of coerced.
    """
    if not isinstance(value, str):
        raise ValueError(message)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(message) from None
    if parsed.tzinfo is None:
        raise ValueError(message)
    return parsed


def _parse_optional_instant(value: object) -> Optional[datetime]:
    """An optional edge instant: ``None`` when absent, naive or unparseable.

    A damaged optional field never raises (the documented rule): it simply
    costs the edge the reading this instant would have given it.
    """
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed


def _time_factor(valid_from: object, *, now: datetime, half_life_days: float) -> float:
    """``0.5 ** (age_days / half_life_days)`` from the edge's ``valid_from``.

    ``valid_from`` is the only validity instant a ``Relation`` carries for when
    the relation started to hold. Absent, naive or unparseable -> no time
    decay (factor 1.0); an age after ``now`` -> clamped to zero days.
    """
    parsed = _parse_optional_instant(valid_from)
    if parsed is None:
        return 1.0
    age_days = (now - parsed).total_seconds() / _SECONDS_PER_DAY
    if age_days < 0.0:
        age_days = 0.0
    return 0.5 ** (age_days / half_life_days)


def _edge_weight(weight: object) -> Optional[float]:
    """The edge weight as a finite float, or ``None`` when it is not one.

    A damaged weight costs the edge, never the call: a non-numeric, ``bool``
    or non-finite weight is skipped rather than raised over.
    """
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        return None
    number = float(weight)
    if not math.isfinite(number):
        return None
    return number


def _build_adjacency(
    relations: Tuple[Relation, ...],
    *,
    now: datetime,
    min_weight: float,
    half_life_days: float,
) -> Dict[Any, List[Tuple[Any, float, str, float]]]:
    """The undirected adjacency of the valid, budget-eligible edges.

    Each entry of a node's list is ``(other_id, weight, kind, time_factor)``,
    sorted by the deterministic order a ``MemoryGraph`` read uses (heaviest
    first, then kind, then id). Edges excluded here -- below ``min_weight``,
    invalidated at or before ``now``, self-loops, damaged weights -- are never
    traversed by the walk.
    """
    adjacency: Dict[Any, List[Tuple[Any, float, str, float]]] = {}
    for relation in relations:
        weight = _edge_weight(relation.weight)
        if weight is None or weight < min_weight:
            continue
        if relation.src_id == relation.dst_id:
            continue
        invalid_at = _parse_optional_instant(relation.invalid_at)
        if invalid_at is not None and invalid_at <= now:
            continue
        factor = _time_factor(relation.valid_from, now=now, half_life_days=half_life_days)
        kind = relation.kind
        for src, dst in (
            (relation.src_id, relation.dst_id),
            (relation.dst_id, relation.src_id),
        ):
            adjacency.setdefault(src, []).append((dst, weight, kind, factor))
    for edges in adjacency.values():
        edges.sort(key=lambda edge: (-edge[1], str(edge[2]), _sort_id(edge[0])))
    return adjacency


def spread_activation(
    relations: Iterable[Relation],
    seeds: Iterable[Any],
    *,
    hops: int = DEFAULT_HOPS,
    decay_per_hop: float = DEFAULT_DECAY_PER_HOP,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    now: str,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    per_fact: int = DEFAULT_PER_FACT,
    total_factor: int = DEFAULT_TOTAL_FACTOR,
) -> Dict[Any, float]:
    """The deterministic activation map of a spreading-activation pass.

    Seeds start at exactly ``1.0``; each hop multiplies a frontier node's
    activation into each neighbour by ``decay_per_hop`` x the edge weight x the
    time-decay factor from the edge's ``valid_from`` (see the module docstring
    for the exact precedence). Edges invalidated at or before ``now`` are
    excluded and never traversed; the §5.5 budget constants gate every hop
    exactly (``per_fact`` per frontier node, ``total_factor * len(seeds)``
    additions per hop, ``weight >= min_weight``). Cycles terminate, the input
    is never mutated, damaged optional fields never raise, and multiple seeds
    combine by the pinned max aggregation (the strongest path within a hop
    wins). Every value is in ``[0.0, 1.0]``. Invalid ``now``, seeds, scalars
    or relation elements raise ``ValueError`` with the exact messages pinned
    by ``tests/test_memory_activation.py``. This is opt-in priming: nothing in
    the default retrieval path calls it.
    """
    # -- relations: an iterable of Relation, refused loudly element by element
    if isinstance(relations, (str, bytes)) or not hasattr(relations, "__iter__"):
        raise ValueError(
            f"spread_activation needs an iterable of Relation, got {relations!r}"
        )
    try:
        relation_values = tuple(relations)
    except TypeError as exc:
        raise ValueError(
            f"spread_activation needs an iterable of Relation, got {relations!r}"
        ) from exc
    for position, relation in enumerate(relation_values):
        if not isinstance(relation, Relation):
            raise ValueError(
                f"spread_activation needs Relation values, "
                f"got {type(relation).__name__} at position {position}"
            )

    # -- seeds: int/str ids in the caller's rank order (a bool is not one)
    if isinstance(seeds, (str, bytes)) or not hasattr(seeds, "__iter__"):
        raise ValueError(
            f"spread_activation seeds must be a sequence of int or str ids, "
            f"got {seeds!r}"
        )
    try:
        seed_values = list(seeds)
    except TypeError as exc:
        raise ValueError(
            f"spread_activation seeds must be a sequence of int or str ids, "
            f"got {seeds!r}"
        ) from exc
    for position, seed in enumerate(seed_values):
        if isinstance(seed, bool) or not isinstance(seed, (int, str)):
            raise ValueError(
                f"spread_activation seeds must be int or str ids, "
                f"got {type(seed).__name__} at position {position}"
            )

    # -- the scalars, validated loudly before anything is walked
    if isinstance(hops, bool) or not isinstance(hops, int) or hops < 1:
        raise ValueError(
            f"spread_activation hops must be a positive integer, got {hops!r}"
        )
    if (
        isinstance(decay_per_hop, bool)
        or not isinstance(decay_per_hop, (int, float))
        or not math.isfinite(decay_per_hop)
        or decay_per_hop < 0.0
        or decay_per_hop > 1.0
    ):
        raise ValueError(
            "spread_activation decay_per_hop must be a finite number within "
            f"[0.0, 1.0], got {decay_per_hop!r}"
        )
    if (
        isinstance(half_life_days, bool)
        or not isinstance(half_life_days, (int, float))
        or not math.isfinite(half_life_days)
        or half_life_days <= 0.0
    ):
        raise ValueError(
            "spread_activation half_life_days must be a positive finite "
            f"number, got {half_life_days!r}"
        )
    if (
        isinstance(min_weight, bool)
        or not isinstance(min_weight, (int, float))
        or not math.isfinite(min_weight)
        or min_weight < 0.0
        or min_weight > 1.0
    ):
        raise ValueError(
            "spread_activation min_weight must be a finite number within "
            f"[0.0, 1.0], got {min_weight!r}"
        )
    if isinstance(per_fact, bool) or not isinstance(per_fact, int) or per_fact < 1:
        raise ValueError(
            f"spread_activation per_fact must be a positive integer, got {per_fact!r}"
        )
    if (
        isinstance(total_factor, bool)
        or not isinstance(total_factor, int)
        or total_factor < 1
    ):
        raise ValueError(
            f"spread_activation total_factor must be a positive integer, "
            f"got {total_factor!r}"
        )
    instant = _require_instant(
        now, message=f"now must be a timezone-aware ISO-8601 instant, got {now!r}"
    )

    # -- the walk: BFS over the deterministic adjacency, budgeted per hop
    direct = list(dict.fromkeys(seed_values))
    if not direct:
        return {}
    adjacency = _build_adjacency(
        relation_values,
        now=instant,
        min_weight=float(min_weight),
        half_life_days=float(half_life_days),
    )
    activation: Dict[Any, float] = {seed: 1.0 for seed in direct}
    seen = set(direct)
    budget_per_hop = total_factor * len(direct)
    frontier = list(direct)
    for _hop in range(hops):
        if not frontier:
            break
        candidates: Dict[Any, float] = {}
        for node in frontier:
            taken = 0
            for other, weight, _kind, factor in adjacency.get(node, ()):
                if taken >= per_fact:
                    break
                if other in seen:
                    continue
                value = activation[node] * decay_per_hop * weight * factor
                candidates[other] = max(candidates.get(other, 0.0), value)
                taken += 1
        added: List[Any] = []
        # The total-budget cut assigns in the deterministic order of the
        # candidate ids, so the budget is a fact of the data, not of the
        # insertion order.
        for other in sorted(candidates, key=_sort_id):
            if len(added) >= budget_per_hop:
                break
            activation[other] = min(1.0, max(0.0, candidates[other]))
            seen.add(other)
            added.append(other)
        if not added:
            break
        frontier = added
    return activation


def top_activated(scores: Mapping[Any, float], *, limit: int) -> Tuple[Tuple[Any, float], ...]:
    """An activation map as one documented total order: score desc, id asc.

    Ints sort before strings and each type keeps its own order, so the result
    is total even over mixed ids. ``limit`` cuts the order at the top; a limit
    past the end returns everything. Invalid inputs raise ``ValueError`` with
    the exact messages pinned by the contract tests.
    """
    if not isinstance(scores, Mapping):
        raise ValueError(
            f"top_activated needs a mapping of id to activation, got {scores!r}"
        )
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(
            f"top_activated limit must be a positive integer, got {limit!r}"
        )
    ordered: List[Tuple[Any, float]] = []
    for key, value in scores.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"top_activated needs finite numeric activations, "
                f"got {value!r} for id {key!r}"
            )
        ordered.append((key, float(value)))
    ordered.sort(key=lambda row: (-row[1], _sort_id(row[0])))
    return tuple(ordered[:limit])
