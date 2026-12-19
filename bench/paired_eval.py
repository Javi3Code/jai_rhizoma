"""Offline paired evaluation harness for fusion strategies (T14 / P1-13).

Why this exists. The benchmark's run-to-run spread (``recall@1`` 0.627-0.660)
is wider than the deltas the fusion weights are supposed to produce (~0.020),
and the published bootstrap covers sampling *queries*, never re-running them.
Calibrating weights against one run is therefore fitting noise. This module
cannot remove that spread -- only a re-run can -- but it makes the second half of
the question cheap and repeatable: given the rankings a run already recorded,
does a different fusion order them better, and is the difference larger than
query-sampling noise?

What it does. It reads a benchmark artifact's ``per_query`` section, rebuilds
each query's candidate pool, replays that pool through one named fusion
strategy, and reports the standard metrics plus a paired bootstrap of the
difference against a baseline. Every number is computed from the artifact and
nothing else.

What it deliberately is not. It never builds a candidate, never scores a
document, never touches a provider and never opens a socket: a replayed pool is
the union of the rankings the run recorded, and the two signals are those
rankings. That is enough to compare *fusions over identical candidates* and it
is not enough to claim anything about candidate generation, latency or a fresh
run. The ``limits`` list in every report says so out loud.

Contract:

* input is one JSON artifact carrying ``per_query``; a ``summary.json`` without
  it is refused, loudly, because scoring it would mean inventing the rankings;
* output is a deterministic JSON and Markdown report, printed to stdout or
  written to a caller-supplied directory. No clock is read, so two runs of the
  same command are byte for byte identical;
* the artifact is opened read-only and ``latest.*`` is never written;
* zero third-party dependencies: the metric and bootstrap implementations are
  the benchmark's own, imported, so this report cannot drift from the published
  ones.

Fusion slots. ``SmartRetrieval`` fuses three per-candidate signals: keyword,
semantic and rerank. A recorded arm replays one of them, so an artifact may
carry the ``keyword`` and the ``semantic`` arm and nothing else. No bench record
carries a rerank signal, so that slot is ``0.0`` for every candidate: the weight
is multiplied by zero and cannot change the order.

Signal values. A record's ``retrieved`` list is a ranking, not a score, so each
document's signal is its rank score ``(n - rank + 1) / n`` in ``(0, 1]``, with
``0.0`` for a pool document the arm did not rank. A record may instead carry an
optional ``scores`` object covering exactly the ids it retrieved; those values
are then used verbatim, which is what an artifact produced by a future harness
that records scores will do.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The benchmark's own metric table and paired bootstrap, imported rather than
# re-implemented: an offline report that disagreed with the published CIs would
# be a second, quieter benchmark.
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from fusion import (  # noqa: E402  (the path setup above must run first)
    ConvexFusion,
    GatedFusion,
    KeywordOnlyFusion,
    LogOddsFusion,
    RRFFusion,
    WeightedFusion,
)
from run_benchmark import METRICS, bootstrap_metrics  # noqa: E402

# The strategies a replay can name, in report order. Every name here is a fusion
# this repository can build and `run_benchmark.build_semantic_retriever` can
# select; `gated` is built exactly the way the bench builds it.
STRATEGIES: Tuple[str, ...] = (
    "weighted",
    "rrf",
    "gated",
    "convex",
    "logodds",
    "keyword",
)
DEFAULT_BASELINE = "weighted"
DEFAULT_TOP_K = 10
DEFAULT_ITERATIONS = 10000
DEFAULT_SEED = 42

KEYWORD_ARM = "keyword"
SEMANTIC_ARM = "semantic"
# The two signals a recorded arm can replay. An arm outside this set (``engram``,
# ``semantic-b``, ...) has no slot, and guessing one would invent a measurement.
SUPPORTED_ARMS: Tuple[str, ...] = (KEYWORD_ARM, SEMANTIC_ARM)

REPORT_JSON_NAME = "paired_eval.json"
REPORT_MD_NAME = "paired_eval.md"

METRIC_NAMES: Tuple[str, ...] = tuple(METRICS)

# Carried by every report. The first line answers "did this call a model?" for
# anyone reading the JSON without reading this file.
LIMITS: Tuple[str, ...] = (
    "No provider call and no network call: every ranking is replayed from the artifact.",
    "The candidate pool is the union of the recorded rankings; no candidate is generated or re-scored.",
    "Signal values are reconstructed from recorded ranks (or recorded `scores` when present), not re-measured.",
    "No rerank signal is recorded, so the rerank slot is 0.0 for every candidate.",
    "Latency is not measured and not claimed: a replay performs no request.",
    "A large or small delta here is evidence about fusions over these candidates, never about recall from a candidate-stage change.",
)


class PairedEvalError(ValueError):
    """A malformed artifact, an unknown strategy, or an unusable request."""


# --- strategies --------------------------------------------------------------


def fusion_for(strategy: str) -> Any:
    """The fusion object *strategy* means, built the way the bench builds it."""
    builders: Dict[str, Callable[[], Any]] = {
        "weighted": WeightedFusion,
        "rrf": RRFFusion,
        "gated": lambda: GatedFusion(RRFFusion()),
        "convex": ConvexFusion,
        "logodds": LogOddsFusion,
        "keyword": KeywordOnlyFusion,
    }
    if strategy not in builders:
        raise PairedEvalError(
            f"unknown strategy {strategy!r}; expected one of " + " | ".join(STRATEGIES)
        )
    return builders[strategy]()


# --- the artifact ------------------------------------------------------------


@dataclass(frozen=True)
class Record:
    """One (arm, query) row of ``per_query``, validated."""

    arm: str
    query: str
    klass: Optional[str]
    relevant: Tuple[int, ...]
    retrieved: Tuple[int, ...]
    scores: Optional[Dict[int, float]]
    error: Optional[str]


@dataclass(frozen=True)
class QueryPool:
    """One query: its ground truth, its pool, and one signal per replayable arm."""

    query: str
    klass: Optional[str]
    relevant: Tuple[int, ...]
    docs: Tuple[int, ...]
    signals: Dict[str, Dict[int, float]]


@dataclass(frozen=True)
class Artifact:
    """A validated artifact: the pools it replays and what it had to leave out."""

    path: str
    sha256: str
    metadata: Dict[str, Any]
    arms: Tuple[str, ...]
    queries: Tuple[QueryPool, ...]
    excluded: Tuple[Dict[str, Any], ...]
    total_records: int

    @property
    def default_top_k(self) -> int:
        raw = self.metadata.get("top_k")
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return DEFAULT_TOP_K
        return value if value > 0 else DEFAULT_TOP_K


def sha256_of(path: Path) -> str:
    """The artifact's digest: provenance a report can be checked against later."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _require_ids(value: Any, where: str) -> Tuple[int, ...]:
    if not isinstance(value, list):
        raise PairedEvalError(
            f"{where}: expected a list of document ids, got {type(value).__name__}"
        )
    ids: List[int] = []
    for index, item in enumerate(value):
        # ``bool`` is an ``int`` in Python; a document id of ``True`` is a bug.
        if isinstance(item, bool) or not isinstance(item, int):
            raise PairedEvalError(
                f"{where}[{index}]: expected an integer document id, got {item!r}"
            )
        ids.append(item)
    return tuple(ids)


def _parse_scores(value: Any, retrieved: Sequence[int], where: str) -> Dict[int, float]:
    if not isinstance(value, dict):
        raise PairedEvalError(
            f"{where}: expected an object mapping document id to score, got {type(value).__name__}"
        )
    scores: Dict[int, float] = {}
    for key, raw in value.items():
        try:
            doc = int(key)
        except (TypeError, ValueError):
            raise PairedEvalError(
                f"{where}: key {key!r} is not a document id"
            ) from None
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise PairedEvalError(f"{where}[{key}]: expected a number, got {raw!r}")
        score = float(raw)
        if math.isnan(score) or math.isinf(score):
            raise PairedEvalError(f"{where}[{key}]: score must be finite, got {raw!r}")
        scores[doc] = score
    missing = [doc for doc in retrieved if doc not in scores]
    extra = sorted(doc for doc in scores if doc not in set(retrieved))
    if missing or extra:
        raise PairedEvalError(
            f"{where}: scores must cover exactly the retrieved ids; "
            f"missing={missing} extra={extra}"
        )
    return scores


def _parse_record(raw: Any, index: int) -> Record:
    where = f"per_query[{index}]"
    if not isinstance(raw, dict):
        raise PairedEvalError(
            f"{where}: expected an object, got {type(raw).__name__}"
        )
    for field in ("arm", "query", "relevant", "retrieved"):
        if field not in raw:
            raise PairedEvalError(f"{where}: missing required field {field!r}")

    arm, query = raw["arm"], raw["query"]
    if not isinstance(arm, str) or not arm.strip():
        raise PairedEvalError(f"{where}: field 'arm' must be a non-empty string, got {arm!r}")
    if not isinstance(query, str) or not query.strip():
        raise PairedEvalError(
            f"{where}: field 'query' must be a non-empty string, got {query!r}"
        )
    if arm not in SUPPORTED_ARMS:
        raise PairedEvalError(
            f"{where}: unsupported arm {arm!r}; a replay fuses the retriever's "
            f"keyword and semantic signals, so an artifact may only carry "
            + " | ".join(SUPPORTED_ARMS)
        )

    klass = raw.get("class")
    if klass is not None and not isinstance(klass, str):
        raise PairedEvalError(f"{where}: field 'class' must be a string or null, got {klass!r}")
    error = raw.get("error")
    if error is not None and not isinstance(error, str):
        raise PairedEvalError(f"{where}: field 'error' must be a string or null, got {error!r}")

    relevant = _require_ids(raw["relevant"], f"{where}.relevant")
    retrieved = _require_ids(raw["retrieved"], f"{where}.retrieved")
    raw_scores = raw.get("scores")
    scores = (
        None
        if raw_scores is None
        else _parse_scores(raw_scores, retrieved, f"{where}.scores")
    )
    return Record(
        arm=arm,
        query=query,
        klass=klass,
        relevant=relevant,
        retrieved=retrieved,
        scores=scores,
        error=error,
    )


def _signal(record: Record) -> Dict[int, float]:
    """A record's signal over the documents it ranked, in ``(0, 1]``.

    The ranking is all a bench record carries, so a rank score stands in for the
    magnitude: the top document is ``1.0`` and the last is ``1 / n``, which keeps
    the ordering exact while giving the normalising fusions a scale to work on.
    A record that carries ``scores`` is used verbatim: the ranking it recorded
    was produced from those numbers, so they are the signal, not a proxy.
    """
    if record.scores is not None:
        return dict(record.scores)
    ranked = list(dict.fromkeys(record.retrieved))  # a repeated id is one rank
    n = len(ranked)
    return {doc: (n - rank + 1) / n for rank, doc in enumerate(ranked, start=1)}


def load_artifact(path: Path) -> Artifact:
    """Read, validate and pair up one artifact. Malformed input never scores."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise PairedEvalError(f"cannot read artifact {source}: {exc}") from None
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PairedEvalError(f"artifact {source} is not valid JSON: {exc}") from None
    if not isinstance(raw, dict):
        raise PairedEvalError(
            f"artifact {source}: expected a JSON object, got {type(raw).__name__}"
        )
    if "per_query" not in raw:
        raise PairedEvalError(
            f"artifact {source} has no 'per_query' section: a paired replay needs "
            "the recorded rankings, and scoring aggregates would mean inventing them"
        )
    records_raw = raw["per_query"]
    if not isinstance(records_raw, list):
        raise PairedEvalError(
            f"artifact {source}: 'per_query' must be a list, got {type(records_raw).__name__}"
        )
    if not records_raw:
        raise PairedEvalError(f"artifact {source}: 'per_query' is empty, nothing to replay")

    records = [_parse_record(item, index) for index, item in enumerate(records_raw)]

    by_query: Dict[str, Dict[str, Record]] = {}
    for record in records:
        arms = by_query.setdefault(record.query, {})
        if record.arm in arms:
            raise PairedEvalError(
                f"duplicate per_query record for arm {record.arm!r} and query "
                f"{record.query!r}; one ranking per (arm, query) is required"
            )
        arms[record.arm] = record

    queries: List[QueryPool] = []
    excluded: List[Dict[str, Any]] = []
    for query in sorted(by_query):
        arms = by_query[query]
        absent = [arm for arm in SUPPORTED_ARMS if arm not in arms]
        failed = [
            arm
            for arm in SUPPORTED_ARMS
            if arm in arms and (arms[arm].error is not None or not arms[arm].retrieved)
        ]
        if absent or failed:
            reasons = [f"missing {arm} vector" for arm in absent]
            for arm in failed:
                detail = "failed" if arms[arm].error is not None else "empty ranking"
                reasons.append(f"{detail} {arm} vector")
            excluded.append(
                {
                    "query": query,
                    "reason": "; ".join(reasons),
                    "arms": sorted(arms),
                }
            )
            continue

        ground_truth = {arm: arms[arm].relevant for arm in SUPPORTED_ARMS}
        if len(set(ground_truth.values())) != 1:
            raise PairedEvalError(
                f"ground truth differs between arms for query {query!r}: "
                + ", ".join(f"{arm}={list(ids)}" for arm, ids in ground_truth.items())
            )

        docs: List[int] = []
        for arm in SUPPORTED_ARMS:
            for doc in arms[arm].retrieved:
                if doc not in docs:
                    docs.append(doc)
        queries.append(
            QueryPool(
                query=query,
                klass=arms[KEYWORD_ARM].klass or arms[SEMANTIC_ARM].klass,
                relevant=ground_truth[KEYWORD_ARM],
                docs=tuple(docs),
                signals={arm: _signal(arms[arm]) for arm in SUPPORTED_ARMS},
            )
        )

    if not queries:
        raise PairedEvalError(
            "no query carries both a keyword and a semantic vector; every query "
            f"was excluded ({len(excluded)} of {len(by_query)})"
        )

    return Artifact(
        path=str(source),
        sha256=sha256_of(source),
        metadata=dict(raw.get("metadata") or {}),
        arms=tuple(sorted({record.arm for record in records})),
        queries=tuple(queries),
        excluded=tuple(excluded),
        total_records=len(records),
    )


# --- the replay --------------------------------------------------------------


@dataclass(frozen=True)
class Replay:
    """One strategy replayed over every eligible pool."""

    strategy: str
    fusion_name: str
    top_k: int
    rankings: Dict[str, List[int]]
    rows: List[Dict[str, Any]]


def replay_arm(
    artifact: Artifact,
    strategy: str,
    top_k: Optional[int] = None,
) -> Replay:
    """Order every recorded pool through *strategy* and score the result.

    The pool, the two signal vectors and the top_k truncation are the same for
    every strategy, so the only variable between two replays is the fusion. That
    is the property the paired comparison rests on.
    """
    fusion = fusion_for(strategy)
    limit = artifact.default_top_k if top_k is None else int(top_k)
    if limit <= 0:
        raise PairedEvalError(f"top_k must be positive, got {limit}")

    rankings: Dict[str, List[int]] = {}
    rows: List[Dict[str, Any]] = []
    for pool in artifact.queries:
        keyword = [pool.signals[KEYWORD_ARM].get(doc, 0.0) for doc in pool.docs]
        semantic = [pool.signals[SEMANTIC_ARM].get(doc, 0.0) for doc in pool.docs]
        # No bench record carries a rerank score, so this signal is a column of
        # zeros: the weight is present but its contribution is exactly zero.
        rerank = [0.0] * len(pool.docs)

        fused = fusion.fuse(keyword, semantic, rerank)
        if len(fused) != len(pool.docs):
            raise PairedEvalError(
                f"fusion {fusion.name()} returned {len(fused)} scores for "
                f"{len(pool.docs)} candidates of query {pool.query!r}"
            )

        order = list(range(len(pool.docs)))
        if strategy == "keyword":
            # A keyword-only fusion scores a document it never ranked at 0.0;
            # padding the window with those would not be the keyword arm's
            # ranking, so the candidates stay the ones it recorded.
            order = [
                index
                for index, doc in enumerate(pool.docs)
                if doc in pool.signals[KEYWORD_ARM]
            ]
        # Score descending, pool order on a tie: deterministic without a clock.
        order.sort(key=lambda index: (-fused[index], index))

        ranked = [pool.docs[index] for index in order[:limit]]
        rankings[pool.query] = ranked
        row: Dict[str, Any] = {
            "arm": strategy,
            "query": pool.query,
            "class": pool.klass,
        }
        for metric, scorer in METRICS.items():
            row[metric] = scorer(pool.relevant, ranked)
        rows.append(row)

    return Replay(
        strategy=strategy,
        fusion_name=fusion.name(),
        top_k=limit,
        rankings=rankings,
        rows=rows,
    )


def paired_bootstrap(
    baseline_rows: Sequence[Mapping[str, Any]],
    strategy_rows: Sequence[Mapping[str, Any]],
    baseline: str,
    strategy: str,
    class_names: Sequence[str],
    iterations: int = DEFAULT_ITERATIONS,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, float]]:
    """Paired bootstrap of ``strategy - baseline`` over the replayed queries.

    Delegated to the benchmark's own implementation so an offline delta and a
    published one are the same statistic, sampled the same way, at the same seed.
    """
    if iterations <= 0:
        raise PairedEvalError(f"iterations must be positive, got {iterations}")
    result = bootstrap_metrics(
        list(baseline_rows) + list(strategy_rows),
        [baseline, strategy],
        list(METRIC_NAMES),
        list(class_names),
        iterations=iterations,
        seed=seed,
    )
    difference = (result or {}).get("bootstrap", {}).get("difference", {})
    deltas: Dict[str, Dict[str, float]] = {}
    for metric in METRIC_NAMES:
        if metric not in difference:
            raise PairedEvalError(
                f"the paired bootstrap produced no delta for {metric!r}; "
                "the two replays do not cover the same queries"
            )
        mean, half_width = difference[metric]
        deltas[metric] = {
            "mean": _round(mean),
            "half_width": _round(half_width),
            "low": _round(mean - half_width),
            "high": _round(mean + half_width),
        }
    return deltas


def _round(value: Any) -> float:
    return round(float(value), 6)


def _mean(rows: Sequence[Mapping[str, Any]], metric: str) -> float:
    if not rows:
        return 0.0
    return _round(sum(row[metric] for row in rows) / len(rows))


def evaluate(
    artifact: Artifact,
    strategies: Optional[Sequence[str]] = None,
    baseline: str = DEFAULT_BASELINE,
    top_k: Optional[int] = None,
    iterations: int = DEFAULT_ITERATIONS,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Replay every strategy and build the deterministic report."""
    names = list(STRATEGIES if strategies is None else strategies)
    if not names:
        raise PairedEvalError("at least one strategy is required")
    if baseline not in names:
        raise PairedEvalError(
            f"baseline {baseline!r} is not among the strategies being replayed "
            f"({', '.join(names)})"
        )
    if iterations <= 0:
        raise PairedEvalError(f"iterations must be positive, got {iterations}")

    replays = {name: replay_arm(artifact, name, top_k) for name in names}
    class_names = sorted(
        {row["class"] for replay in replays.values() for row in replay.rows if row["class"]}
    )

    strategies_report: Dict[str, Dict[str, Any]] = {}
    for name, replay in replays.items():
        entry: Dict[str, Any] = {
            "fusion_name": replay.fusion_name,
            "queries": len(replay.rows),
        }
        for metric in METRIC_NAMES:
            entry[metric] = _mean(replay.rows, metric)
        entry["by_class"] = {
            klass: {
                metric: _mean([row for row in replay.rows if row["class"] == klass], metric)
                for metric in METRIC_NAMES
            }
            for klass in class_names
        }
        strategies_report[name] = entry

    paired: Dict[str, Dict[str, Any]] = {}
    for name in names:
        if name == baseline:
            continue
        paired[name] = {
            "vs": baseline,
            "fusion": strategies_report[name]["fusion_name"],
            "baseline_fusion": strategies_report[baseline]["fusion_name"],
            "deltas": paired_bootstrap(
                replays[baseline].rows,
                replays[name].rows,
                baseline,
                name,
                class_names,
                iterations=iterations,
                seed=seed,
            ),
        }

    return {
        "artifact": {
            "path": artifact.path,
            "sha256": artifact.sha256,
            "records": artifact.total_records,
            "arms": list(artifact.arms),
            "generated_at": artifact.metadata.get("generated_at"),
            "command": artifact.metadata.get("command"),
        },
        "config": {
            "baseline": baseline,
            "iterations": int(iterations),
            "seed": int(seed),
            "strategies": names,
            "top_k": replays[names[0]].top_k,
        },
        "queries": {
            "count": len(artifact.queries),
            "excluded_count": len(artifact.excluded),
            "excluded": [dict(item) for item in artifact.excluded],
        },
        "strategies": strategies_report,
        "paired": paired,
        "limits": list(LIMITS),
    }


# --- rendering ---------------------------------------------------------------


def render_json(report: Mapping[str, Any]) -> str:
    """The report as bytes-stable JSON: sorted keys, fixed indentation."""
    return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _format_metric(value: Any) -> str:
    return f"{float(value):.3f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    artifact = report["artifact"]
    config = report["config"]
    queries = report["queries"]

    lines: List[str] = [
        "# Offline paired evaluation of fusion strategies",
        "",
        f"- artifact: `{artifact['path']}`",
        f"- artifact sha256: `{artifact['sha256']}`",
        f"- recorded records: {artifact['records']} (arms: {', '.join(artifact['arms'])})",
        f"- top_k: {config['top_k']}; baseline: `{config['baseline']}`; "
        f"bootstrap: {config['iterations']} iterations, seed {config['seed']}",
        f"- queries replayed: {queries['count']}; excluded: {queries['excluded_count']}",
        "",
    ]

    lines += ["## Per-strategy metrics", ""]
    header = ["strategy", "fusion", "queries"] + list(METRIC_NAMES)
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for name in config["strategies"]:
        entry = report["strategies"][name]
        row = [f"`{name}`", entry["fusion_name"], str(entry["queries"])]
        row += [_format_metric(entry[metric]) for metric in METRIC_NAMES]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    lines += [
        f"## Paired deltas vs `{config['baseline']}`",
        "",
        f"Mean of the paired bootstrap of (strategy - {config['baseline']}) with a 95% "
        f"interval, {config['iterations']} iterations, seed {config['seed']}.",
        "",
    ]
    header = ["strategy", "metric", "delta", "low", "high"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for name in config["strategies"]:
        if name not in report["paired"]:
            continue
        for metric in METRIC_NAMES:
            delta = report["paired"][name]["deltas"][metric]
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{name}`",
                        metric,
                        _format_metric(delta["mean"]),
                        _format_metric(delta["low"]),
                        _format_metric(delta["high"]),
                    ]
                )
                + " |"
            )
    lines.append("")

    if queries["excluded"]:
        lines += ["## Excluded queries", ""]
        for item in queries["excluded"]:
            lines.append(f"- `{item['query']}`: {item['reason']}")
        lines.append("")

    lines += ["## What this does and does not prove", ""]
    lines += [f"- {limit}" for limit in report["limits"]]
    lines.append("")
    return "\n".join(lines)


# --- command line ------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paired_eval.py",
        description=(
            "Replay recorded benchmark rankings through a named fusion strategy and "
            "report paired bootstrap deltas. Offline: no provider, no network."
        ),
        epilog=(
            "The report is deterministic (no clock is read). It is printed to stdout, "
            "and written to --out when given; no latest.* artifact is ever touched."
        ),
    )
    parser.add_argument(
        "--artifact",
        required=True,
        help="benchmark artifact carrying per_query (results/scratch.json, ab.json, ...)",
    )
    parser.add_argument(
        "--strategies",
        default=",".join(STRATEGIES),
        help=f"comma-separated strategies to replay; default: {','.join(STRATEGIES)}",
    )
    parser.add_argument(
        "--baseline",
        default=DEFAULT_BASELINE,
        help=f"strategy the paired deltas are measured against; default: {DEFAULT_BASELINE}",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="truncate every replay at this depth; default: the artifact's metadata top_k",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help=f"bootstrap iterations; default: {DEFAULT_ITERATIONS}",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"bootstrap seed; default: {DEFAULT_SEED}",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="what to print on stdout; default: markdown",
    )
    parser.add_argument(
        "--out",
        default=None,
        help=f"directory to write {REPORT_JSON_NAME} and {REPORT_MD_NAME} into",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the artifact, print the replay plan and exit without scoring",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="write the output files without printing the report",
    )
    return parser


def _parse_strategies(value: str) -> List[str]:
    names: List[str] = []
    for part in str(value or "").split(","):
        name = part.strip()
        if not name:
            continue
        if name not in STRATEGIES:
            raise PairedEvalError(
                f"unknown strategy {name!r}; expected one of " + " | ".join(STRATEGIES)
            )
        if name not in names:
            names.append(name)
    if not names:
        raise PairedEvalError(
            "no strategy selected; expected one of " + " | ".join(STRATEGIES)
        )
    return names


def _plan_lines(
    artifact: Artifact, strategies: Sequence[str], top_k: int, args: argparse.Namespace
) -> List[str]:
    return [
        f"paired_eval: artifact={artifact.path} records={artifact.total_records} "
        f"arms={','.join(artifact.arms)}",
        f"paired_eval: queries={len(artifact.queries)} excluded={len(artifact.excluded)} "
        f"top_k={top_k} strategies={','.join(strategies)} baseline={args.baseline}",
        f"paired_eval: iterations={args.iterations} seed={args.seed} "
        f"bootstrap=paired, formula=query resampling",
        "paired_eval: dry run; nothing scored, no request sent, no file written",
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        strategies = _parse_strategies(args.strategies)
        if args.baseline not in strategies:
            raise PairedEvalError(
                f"baseline {args.baseline!r} is not among the replayed strategies "
                f"({', '.join(strategies)})"
            )
        artifact = load_artifact(Path(args.artifact))
        top_k = artifact.default_top_k if args.top_k is None else int(args.top_k)
        if top_k <= 0:
            raise PairedEvalError(f"--top-k must be positive, got {top_k}")

        if args.dry_run:
            print("\n".join(_plan_lines(artifact, strategies, top_k, args)))
            return 0

        report = evaluate(
            artifact,
            strategies=strategies,
            baseline=args.baseline,
            top_k=top_k,
            iterations=args.iterations,
            seed=args.seed,
        )
        payload_json = render_json(report)
        payload_markdown = render_markdown(report)
    except PairedEvalError as exc:
        print(f"paired_eval: {exc}", file=sys.stderr)
        return 2

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / REPORT_JSON_NAME).write_text(payload_json, encoding="utf-8")
        (out / REPORT_MD_NAME).write_text(payload_markdown, encoding="utf-8")
        print(
            f"paired_eval: wrote {out / REPORT_JSON_NAME} and {out / REPORT_MD_NAME}",
            file=sys.stderr,
        )

    if not args.quiet:
        # ``render_*`` already ends with a newline; write, never print, so the
        # file and stdout stay byte for byte identical.
        sys.stdout.write(payload_json if args.format == "json" else payload_markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
