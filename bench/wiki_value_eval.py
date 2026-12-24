"""Wiki/graph-layer value instrument: does a wiki-style linked-memory layer
improve retrieval on our own scenario? (perf-040 S5)

Why this exists (S5: «Comprender si generar un sistema 'parecido' a obsidian
podría darnos valor»): ``src/rhizoma/context/wiki_form.py`` ships the Markdown wiki surface
(``[[wikilinks]]``, backlinks) and ``src/rhizoma/memory/memory_graph.py`` ships the one
budgeted expansion hop over recorded relations, but nothing has ever measured
whether the link layer actually improves retrieval. This instrument measures
it on our own scenario and reports an honest table with the deltas. Adoption
is a later decision that depends on these numbers; a null result is a valid
verdict and is reported as one.

The scenario is **our own**: a deterministic, seeded corpus of wiki notes
built from ``--seed`` (default 42). It is not LongMemEval, LoCoMo or any
published corpus, it downloads nothing, adds no dependency, and makes no
comparative quality claim against any external benchmark.

What the corpus contains, per the task's scenario requirements:

* **linked facts** -- a decision note references the runtime note it decides
  about through a ``[[wikilink]]`` (a ``mentions`` relation);
* **stale info superseded via links** -- a runtime note supersedes the older
  runtime note through a ``Supersedes: [[wikilink]]`` line (a ``supersedes``
  relation);
* **identity changes** -- an agent's role chain, the new role note linking the
  old one;
* **queries that require following a link** -- the old-information queries are
  link-required by construction: the superseded note they ask about shares no
  token with the query (the build asserts it with the shipped scorer), so the
  lexical path cannot reach it and only a wikilink hop can.

The two arms run over the same corpus through the shipped components:

* **baseline** -- ``SmartRetrieval`` + ``KeywordProvider`` (the offline
  keyword path) with ``smart_search``, no graph;
* **graph** -- the same search, then the **shipped** one budgeted hop:
  ``memory_graph.MemoryGraph.expand`` over the relations derived from the
  wiki notes' wikilinks (``wiki_form.extract_wikilinks`` per line, kind
  ``supersedes`` on a ``Supersedes:`` line, ``mentions`` otherwise), the
  budgeted additions appended after the direct top-k exactly the way
  ``SmartRetrieval._expand_related`` appends them. ``smart_search`` itself
  does not consume the ``relationships`` slot (only ``find_related`` does, and
  ``find_related`` needs embeddings the offline keyword provider does not
  produce), so the bench applies the shipped ``expand`` to the search's
  top-k; the hop's budget, ordering and cycle rules are the module's, not
  re-implemented here.

What is measured: retrieval accuracy (strict top-k window), old-information
recovery (the arm's full output window -- the hop's additions are part of the
graph arm's answer), current-information accuracy (the graph arm must not
break current retrieval), the latency of the search and of the hop, and the
token cost of the hop's additions (``context_builder.estimate_tokens``, the
chars/4 heuristic -- not a model tokenizer). The table reports the deltas and
a plain-language verdict; if the graph arm does not beat the baseline, it says
so plainly.

Determinism. The scenario is built from ``random.Random(seed)`` in a fixed
order, so the same seed builds the same notes, queries and expected verdicts
byte for byte. The latency numbers are machine measurements and vary; every
other number in the report is a function of the scenario, so a second run of
the same seed reproduces them exactly. The verdict string is computed from
those deterministic numbers only -- the hop latency stays in the table and
the metrics, where the determinism check strips it, and never enters the
verdict text -- so the verdict reproduces byte for byte too.

Output: a human-readable table on stdout (plus ``--out`` for the JSON report).

Usage:
    env -u NAN_API_KEY python3 bench/wiki_value_eval.py
    env -u NAN_API_KEY python3 bench/wiki_value_eval.py --seed 7 --top-k 5 \
        --filler 80 --out /tmp/wiki_value.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/; the bench helpers live in bench/.
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from rhizoma.context.context_builder import estimate_tokens  # noqa: E402
from memory_graph import MemoryGraph  # noqa: E402
from providers import KeywordProvider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from run_benchmark import keyword_score, tokenize  # noqa: E402
from sources import TEMPORAL_METADATA_PREFIX, TemporalFields  # noqa: E402
from rhizoma.context.wiki_form import (  # noqa: E402
    WikiNote,
    derive_backlinks,
    emit_wikilink,
    extract_wikilinks,
)

DEFAULT_SEED = 42
DEFAULT_TOP_K = 5
DEFAULT_FILLER = 80

N_PROJECTS = 12
N_AGENTS = 5

# The seeded vocabularies. The structural families and the probe queries read
# from these pools; the filler reads from the disjoint filler pools below.
# Every choice comes from one ``random.Random(seed)`` stream in a fixed order,
# so a seed picks different names and values while the structure -- and
# therefore every expected verdict -- stays identical.
PROJECT_POOL = (
    "atlas", "beacon", "cobalt", "delta", "ember", "flux", "grove", "harbor",
    "iris", "juniper", "kestrel", "lagoon", "marlin", "north", "orca",
    "pinnacle",
)
LANG_PAIRS = (
    ("python", "typescript"),
    ("go", "rust"),
    ("java", "kotlin"),
    ("ruby", "scala"),
    ("python", "go"),
    ("rust", "zig"),
    ("java", "scala"),
    ("go", "zig"),
)
ROLE_POOL = (
    "backend engineer",
    "data engineer",
    "platform engineer",
    "security engineer",
    "release engineer",
    "network engineer",
)

# Filler vocabulary: disjoint from every word the structural documents and the
# probe queries use (project names, language names, roles, and the query words
# themselves). No filler word is a structural word, and the build asserts the
# finished filler shares no token with any probe query -- disjointness is
# verified, not assumed.
FILLER_NOUNS = (
    "warehouse", "ledger", "compass", "lantern", "orchard", "meadow",
    "thistle", "marble", "copper", "willow", "saffron", "tundra", "pebble",
    "ivory", "walnut", "citadel", "fjord", "basalt", "topaz", "gravel",
    "hickory",
)
FILLER_VERBS = (
    "observed", "noted", "logged", "tracked", "measured", "catalogued",
    "summarized", "witnessed",
)
FILLER_TEMPLATES = (
    "The {n1} {verb} the {n2} beside the {n3}.",
    "A {n1} {verb} appeared near the {n2} during the {n3}.",
    "The {n1} and the {n2} {verb} toward the {n3}.",
)

# The relation weights the hop reads: a supersession link is the stronger
# statement, a reference link the weaker one; both clear the hop's 0.5 floor.
SUPERSEDES_WEIGHT = 0.9
MENTIONS_WEIGHT = 0.7

_SCENARIO_LABEL = (
    "our own deterministic offline wiki-scenario (perf-040 S5): wiki notes "
    "with [[wikilinks]] and backlinks over a seeded corpus; own-scenario "
    "numbers only"
)
_SCENARIO_DISCLAIMER = (
    "No published corpus, no external dataset and no comparative quality "
    "claim: every figure below is an own-scenario measurement of this seeded "
    "simulation. Adoption of a wiki/graph layer is a later decision that "
    "depends on these numbers."
)
_METHOD = (
    "baseline: SmartRetrieval + KeywordProvider smart_search over the "
    "scenario corpus (the offline keyword path); graph: the same search plus "
    "the shipped memory_graph.MemoryGraph.expand one budgeted hop over "
    "relations derived from the notes' wikilinks (wiki_form.extract_wikilinks "
    "per line; kind supersedes on a 'Supersedes:' line, mentions otherwise), "
    "additions appended after the direct top-k as _expand_related appends "
    "them; accuracy over the strict top-k window, old-information recovery "
    "over the arm's full output window; tokens: context_builder."
    "estimate_tokens (the chars/4 heuristic, not a model tokenizer); "
    "latency: machine-measured wall time. Offline, no API key, stdlib only."
)


def _created_at(day: int) -> str:
    return f"2026-01-{day:02d}T09:00:00+00:00"


# --- the scenario generator (pure and deterministic) ----------------------------


def build_scenario(seed: int = DEFAULT_SEED, filler: int = DEFAULT_FILLER) -> Dict[str, Any]:
    """The deterministic scenario: wiki notes, probe queries, ground truth.

    Same seed and same filler count, same scenario, byte for byte. The
    structural families come first (three notes per project -- the superseded
    runtime, the superseding runtime, the decision note that references it --
    and two per agent -- the old role and the new role that links it), and
    seeded filler makes up the rest. The build verifies the design invariants
    with the shipped scorer: every old-information query is link-required (its
    gold note scores exactly 0.0 against the query), every wikilink target
    resolves to a real slug, and the filler shares no token with any query.
    """
    if filler < 0:
        raise ValueError(f"filler {filler} cannot be negative")
    rng = random.Random(seed)
    projects = rng.sample(PROJECT_POOL, N_PROJECTS)
    lang_pairs = [rng.choice(LANG_PAIRS) for _ in range(N_PROJECTS)]
    role_pairs = [tuple(rng.sample(ROLE_POOL, 2)) for _ in range(N_AGENTS)]

    notes: List[Dict[str, Any]] = []
    queries: List[Dict[str, Any]] = []
    counter = 0

    def add(slug: str, day: int, family: str, content: str, *,
            project: Optional[str] = None, agent: Optional[str] = None) -> None:
        nonlocal counter
        counter += 1
        notes.append(
            {
                "id": slug,
                "title": f"memory {counter}",
                "content": content,
                "family": family,
                "project": project,
                "agent": agent,
                "day": day,
                "created_at": _created_at(day),
            }
        )

    # The runtime chains: the old note is lexically unreachable by design (it
    # names no project and no language the query uses), the new note supersedes
    # it through a wikilink, and the decision note references it through one.
    for index, project in enumerate(projects):
        lang_old, lang_new = lang_pairs[index]
        old_slug = f"{project}-runtime-old"
        new_slug = f"{project}-runtime-new"
        add(
            old_slug, 3, "runtime_old",
            f"The service ran on {lang_old} originally.",
            project=project,
        )
        add(
            new_slug, 10, "runtime_new",
            f"The project {project} migrated to {lang_new}.\n"
            f"Supersedes: {emit_wikilink(old_slug)}",
            project=project,
        )
        add(
            f"{project}-decision", 14, "decision",
            f"Decision: keep the {project} runtime.\n"
            f"See also: {emit_wikilink(old_slug)}",
            project=project,
        )
        queries.extend(
            [
                {
                    "kind": "current",
                    "text": f"Which language does the project {project} use now?",
                    "relevant_ids": [new_slug],
                    "old_id": old_slug,
                    "link_required": False,
                },
                {
                    "kind": "past",
                    "text": f"Which language did the project {project} use before the migration?",
                    "relevant_ids": [old_slug],
                    "old_id": old_slug,
                    "link_required": True,
                },
            ]
        )

    # The identity chains: same shape, the old role note names no agent.
    for index in range(N_AGENTS):
        agent = f"agent-{index}"
        role_old, role_new = role_pairs[index]
        old_slug = f"{agent}-role-old"
        new_slug = f"{agent}-role-new"
        add(
            old_slug, 23, "role_old",
            f"Worked as {role_old} originally.",
            agent=agent,
        )
        add(
            new_slug, 27, "role_new",
            f"Agent {agent} now works as {role_new}.\n"
            f"First role: {emit_wikilink(old_slug)}",
            agent=agent,
        )
        queries.extend(
            [
                {
                    "kind": "identity_current",
                    "text": f"What role does {agent} work as now?",
                    "relevant_ids": [new_slug],
                    "old_id": None,
                    "link_required": False,
                },
                {
                    "kind": "identity_past",
                    "text": f"What was {agent}'s first role?",
                    "relevant_ids": [old_slug],
                    "old_id": old_slug,
                    "link_required": True,
                },
            ]
        )

    # The filler: disjoint from every probe query, asserted at build time.
    query_tokens = set()
    for query in queries:
        query_tokens.update(tokenize(query["text"]))
    for i in range(filler):
        day = (i % 30) + 1
        template = rng.choice(FILLER_TEMPLATES)
        n1, n2, n3 = rng.sample(FILLER_NOUNS, 3)
        verb = rng.choice(FILLER_VERBS)
        content = template.format(n1=n1, n2=n2, n3=n3, verb=verb)
        overlap = set(tokenize(content)) & query_tokens
        if overlap:
            raise ValueError(
                f"filler leaks probe-query tokens {sorted(overlap)}: {content!r}"
            )
        add(f"filler-{i}", day, "filler", content)

    # The design invariants, verified with the shipped scorer and the shipped
    # wiki surface -- the scenario is only honest if they hold.
    by_id = {note["id"]: note for note in notes}
    for query in queries:
        if not query["link_required"]:
            continue
        old = by_id[query["old_id"]]
        score = keyword_score(
            query["text"], {"title": old["title"], "content": old["content"]}
        )
        if score != 0.0:
            raise ValueError(
                f"link-required query is not link-required: {query['text']!r} "
                f"scores {score} against {old['id']!r}"
            )
    for note in notes:
        for target in extract_wikilinks(note["content"]):
            if target not in by_id:
                raise ValueError(
                    f"note {note['id']!r} links to unknown slug {target!r}"
                )

    families: Dict[str, int] = {}
    for note in notes:
        families[note["family"]] = families.get(note["family"], 0) + 1

    return {
        "seed": seed,
        "filler": filler,
        "notes": notes,
        "queries": queries,
        "projects": projects,
        "agents": [f"agent-{i}" for i in range(N_AGENTS)],
        "families": families,
        "link_required_queries": sum(1 for q in queries if q["link_required"]),
    }


# --- the graph arm's relation sidecar -------------------------------------------


def build_graph(notes: Sequence[Dict[str, Any]]) -> MemoryGraph:
    """The relations the wiki notes' wikilinks record, as a ``MemoryGraph``.

    One in-memory sidecar (``env={}``: it never reads the process environment,
    so a stale ``NAN_MEMORY_GRAPH_PATH`` cannot decide a measurement). Each
    wikilink becomes one relation from the linking note to the target: kind
    ``supersedes`` on a ``Supersedes:`` line, ``mentions`` otherwise. The
    backlink surface (``wiki_form.derive_backlinks``) is checked against the
    recorded relations: every link the wiki resolves is a relation the graph
    holds, so the two surfaces cannot disagree.
    """
    graph = MemoryGraph(env={})
    wiki = [
        WikiNote(slug=note["id"], title=note["title"], content=note["content"])
        for note in notes
    ]
    backlinks = derive_backlinks(wiki)
    for note in notes:
        for line in note["content"].splitlines():
            stripped = line.strip()
            kind = "supersedes" if stripped.lower().startswith("supersedes") else "mentions"
            weight = SUPERSEDES_WEIGHT if kind == "supersedes" else MENTIONS_WEIGHT
            for target in extract_wikilinks(line):
                graph.add(note["id"], target, kind, weight)
                if note["id"] not in backlinks.get(target, ()):
                    raise ValueError(
                        f"the wiki backlinks do not resolve {note['id']!r} -> {target!r}"
                    )
    return graph


# --- the two arms ----------------------------------------------------------------


def _pool(notes: Sequence[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    """The candidate pool for one query, scored by the shipped keyword scorer.

    The same class of scorer ``agent_sim_eval`` and the shipped keyword
    fallback use, reused instead of re-implemented; each row carries the same
    ``_temporal`` projection real candidates carry, so the evaluated path
    ranks rows exactly the way the production keyword path does.
    """
    rows: List[Dict[str, Any]] = []
    for note in notes:
        rows.append(
            {
                "id": note["id"],
                "title": note["title"],
                "content": note["content"],
                "keyword_score": keyword_score(query, note),
                TEMPORAL_METADATA_PREFIX: TemporalFields(
                    created_at=note["created_at"],
                    updated_at=note["created_at"],
                ),
            }
        )
    return rows


def _percentile(values: Sequence[float], fraction: float) -> float:
    """The same percentile formulas the main harness and ``scaling_bench`` use."""
    ordered = sorted(values)
    if fraction >= 1.0:
        return ordered[-1]
    return ordered[int(len(ordered) * fraction)]


def _apply_hop(
    graph: MemoryGraph,
    ranked: List[Dict[str, Any]],
    pool_by_id: Dict[str, Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], float, Any]:
    """The shipped one budgeted hop over the search's top-k, appended after it.

    ``MemoryGraph.expand`` reads the adjacency of the direct facts and nothing
    else, with the module's own budget (3 per fact, 2·top_k in total, weight
    floor 0.5, cycles terminated). The additions are mapped back to pool rows
    and appended after the direct results, exactly the way
    ``SmartRetrieval._expand_related`` appends them; a neighbour missing from
    the pool is skipped.
    """
    facts = [row["id"] for row in ranked if row.get("id") is not None]
    started = time.perf_counter()
    expansion = graph.expand(facts)
    hop_ms = (time.perf_counter() - started) * 1000.0
    ranked_ids = {row["id"] for row in ranked}
    added_rows: List[Dict[str, Any]] = []
    for relation in expansion.added:
        if relation.dst_id in ranked_ids:
            continue
        row = pool_by_id.get(relation.dst_id)
        if row is None:
            continue
        added_rows.append(row)
    return ranked + added_rows, added_rows, hop_ms, expansion


def run_instrument(
    seed: int = DEFAULT_SEED,
    top_k: int = DEFAULT_TOP_K,
    filler: int = DEFAULT_FILLER,
) -> Dict[str, Any]:
    """The full measurement: scenario, both arms, the metrics, the verdict."""
    if top_k <= 0:
        raise ValueError(f"top_k {top_k} must be positive")
    scenario = build_scenario(seed, filler)
    notes = scenario["notes"]
    graph = build_graph(notes)
    retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)

    rows: List[Dict[str, Any]] = []
    for query in scenario["queries"]:
        pool = _pool(notes, query["text"])
        pool_by_id = {row["id"]: row for row in pool}

        started = time.perf_counter()
        baseline_ranked = retriever.smart_search(
            query["text"], keyword_results=pool, top_k=top_k
        )
        baseline_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        graph_ranked = retriever.smart_search(
            query["text"], keyword_results=pool, top_k=top_k
        )
        graph_ms = (time.perf_counter() - started) * 1000.0
        graph_window, added_rows, hop_ms, expansion = _apply_hop(
            graph, graph_ranked, pool_by_id
        )

        added_tokens = sum(
            estimate_tokens(f"{row['title']} {row['content']}")
            for row in added_rows
        )
        rows.append(
            {
                "query": query["text"],
                "kind": query["kind"],
                "link_required": query["link_required"],
                "relevant_ids": list(query["relevant_ids"]),
                "old_id": query["old_id"],
                "windows": {
                    "baseline": [row["id"] for row in baseline_ranked],
                    "graph": [row["id"] for row in graph_window],
                },
                "baseline_latency_ms": baseline_ms,
                "graph_latency_ms": graph_ms,
                "hop_latency_ms": hop_ms,
                "hop_candidates": len(expansion.candidates),
                "hop_added": len(added_rows),
                "added_tokens": added_tokens,
                "stale_added": (
                    query["old_id"] is not None
                    and query["old_id"] in {row["id"] for row in added_rows}
                ),
            }
        )

    report = _aggregate(scenario, rows, top_k, graph.count())
    return report


def _aggregate(
    scenario: Dict[str, Any], rows: List[Dict[str, Any]], top_k: int, relations: int
) -> Dict[str, Any]:
    """The metrics per arm, the deltas, and the plain-language verdict."""
    arms: Dict[str, Dict[str, Any]] = {}
    for arm in ("baseline", "graph"):
        hits = sum(
            1 for row in rows
            if set(row["relevant_ids"]) & set(row["windows"][arm][:top_k])
        )
        old_rows = [row for row in rows if row["old_id"] is not None]
        old_hits = sum(1 for row in old_rows if row["old_id"] in row["windows"][arm])
        current_rows = [
            row for row in rows if row["kind"] in ("current", "identity_current")
        ]
        current_hits = sum(
            1 for row in current_rows
            if set(row["relevant_ids"]) & set(row["windows"][arm][:top_k])
        )
        latencies = [row[f"{arm}_latency_ms"] for row in rows]
        metrics: Dict[str, Any] = {
            "retrieval_accuracy": hits / len(rows),
            "old_info_recovery": old_hits / len(old_rows),
            "current_accuracy": current_hits / len(current_rows),
            "latency_ms": {
                "p50": _percentile(latencies, 0.50),
                "p95": _percentile(latencies, 0.95),
            },
        }
        arms[arm] = {"metrics": metrics}

    hop_rows = [row for row in rows if row["hop_added"] > 0]
    hop_latencies = [row["hop_latency_ms"] for row in rows]
    arms["graph"]["metrics"]["hop"] = {
        "queries_with_additions": len(hop_rows),
        "additions_total": sum(row["hop_added"] for row in rows),
        "candidates_total": sum(row["hop_candidates"] for row in rows),
        "latency_ms": {
            "p50": _percentile(hop_latencies, 0.50),
            "p95": _percentile(hop_latencies, 0.95),
            "total": sum(hop_latencies),
        },
        "added_tokens_total": sum(row["added_tokens"] for row in rows),
        "added_tokens_mean_per_addition": (
            sum(row["added_tokens"] for row in rows)
            / sum(row["hop_added"] for row in rows)
        ) if sum(row["hop_added"] for row in rows) else 0.0,
        "stale_added_on_current_queries": sum(
            1 for row in rows
            if row["kind"] in ("current", "identity_current") and row["stale_added"]
        ),
        "current_queries_with_old": sum(
            1 for row in rows
            if row["kind"] in ("current", "identity_current") and row["old_id"] is not None
        ),
    }

    base = arms["baseline"]["metrics"]
    grap = arms["graph"]["metrics"]
    deltas = {
        key: grap[key] - base[key]
        for key in ("retrieval_accuracy", "old_info_recovery", "current_accuracy")
    }

    verdict = _verdict(base, grap, deltas)
    return {
        "seed": scenario["seed"],
        "top_k": top_k,
        "filler": scenario["filler"],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scenario": {
            "name": "wiki-graph-value-own-scenario",
            "label": _SCENARIO_LABEL,
            "disclaimer": _SCENARIO_DISCLAIMER,
            "notes": len(scenario["notes"]),
            "queries": len(scenario["queries"]),
            "link_required_queries": scenario["link_required_queries"],
            "families": scenario["families"],
            "relations": relations,
        },
        "arms": arms,
        "deltas": deltas,
        "per_query": rows,
        "verdict": verdict,
        "method": _METHOD,
    }


def _verdict(base: Dict[str, Any], grap: Dict[str, Any], deltas: Dict[str, float]) -> str:
    """The plain-language verdict, computed from the measured numbers."""
    hop = grap["hop"]
    # The verdict is computed from the deterministic numbers only: the hop's
    # latency is a machine measurement, so it stays in the table and the
    # metrics (where the determinism check strips it) and never enters the
    # verdict string -- a second run of the same seed must reproduce every
    # non-stripped field byte for byte, the verdict included.
    cost = (
        f" at a cost of {hop['additions_total']} hop additions "
        f"({hop['added_tokens_total']} tokens)"
    )
    if (
        deltas["old_info_recovery"] > 0
        and grap["current_accuracy"] >= base["current_accuracy"]
        and grap["retrieval_accuracy"] >= base["retrieval_accuracy"]
    ):
        return (
            "The wiki/graph layer adds value on this scenario: it recovers "
            f"{grap['old_info_recovery']:.3f} of the old-information queries "
            f"the baseline recovers {base['old_info_recovery']:.3f} of, without "
            f"regressing current retrieval{cost}."
        )
    if (
        deltas["old_info_recovery"] == 0
        and deltas["retrieval_accuracy"] == 0
        and deltas["current_accuracy"] == 0
    ):
        return (
            "Null result: the wiki/graph layer does not beat the baseline on "
            "this scenario -- same retrieval accuracy, same old-information "
            "recovery, same current accuracy. The link layer adds no measured "
            "value here."
        )
    return (
        "Mixed result: the deltas are "
        f"accuracy {deltas['retrieval_accuracy']:+.3f}, old-info recovery "
        f"{deltas['old_info_recovery']:+.3f}, current accuracy "
        f"{deltas['current_accuracy']:+.3f}{cost}. Read the table before "
        "deciding: the hop helps some queries and costs latency and tokens "
        "on all of them."
    )


# --- the report ------------------------------------------------------------------


def render_table(report: Dict[str, Any]) -> str:
    """The honest table: both arms, the deltas, the hop cost, the verdict."""
    scenario = report["scenario"]
    base = report["arms"]["baseline"]["metrics"]
    grap = report["arms"]["graph"]["metrics"]
    hop = grap["hop"]
    deltas = report["deltas"]
    lines: List[str] = []
    lines.append("wiki_value_eval -- does a wiki-style linked-memory layer improve retrieval?")
    lines.append(
        f"own-scenario, seed {report['seed']}, top_k {report['top_k']}, "
        f"{scenario['notes']} notes, {scenario['queries']} queries "
        f"({scenario['link_required_queries']} link-required)"
    )
    lines.append(
        "arms: baseline = SmartRetrieval+KeywordProvider smart_search; "
        "graph = same + MemoryGraph one-hop expansion over wikilink relations"
    )
    lines.append("")
    header = f"{'metric':<34}{'baseline':>10}{'graph':>10}{'delta':>10}"
    lines.append(header)
    lines.append("-" * len(header))

    def row(label: str, b: float, g: float) -> None:
        lines.append(f"{label:<34}{b:>10.3f}{g:>10.3f}{g - b:>+10.3f}")

    row("retrieval_accuracy@k", base["retrieval_accuracy"], grap["retrieval_accuracy"])
    row("old_info_recovery (full window)", base["old_info_recovery"], grap["old_info_recovery"])
    row("current_accuracy@k", base["current_accuracy"], grap["current_accuracy"])
    lines.append("")
    lines.append(
        f"latency p50 ms/query   baseline {base['latency_ms']['p50']:.3f}   "
        f"graph {grap['latency_ms']['p50']:.3f}"
    )
    lines.append(
        f"latency p95 ms/query   baseline {base['latency_ms']['p95']:.3f}   "
        f"graph {grap['latency_ms']['p95']:.3f}"
    )
    lines.append(
        f"hop latency p50/p95/total ms   "
        f"{hop['latency_ms']['p50']:.3f} / {hop['latency_ms']['p95']:.3f} / "
        f"{hop['latency_ms']['total']:.3f}"
    )
    lines.append(
        f"hop additions total {hop['additions_total']} "
        f"(candidates read {hop['candidates_total']}, queries with additions "
        f"{hop['queries_with_additions']})"
    )
    lines.append(
        f"hop token cost (chars/4 heuristic) total {hop['added_tokens_total']}, "
        f"mean per addition {hop['added_tokens_mean_per_addition']:.1f}"
    )
    lines.append(
        f"stale (superseded) notes added on current queries: "
        f"{hop['stale_added_on_current_queries']}/{hop['current_queries_with_old']}"
    )
    lines.append("")
    lines.append(f"verdict: {report['verdict']}")
    lines.append("")
    lines.append("limits: " + scenario["disclaimer"])
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help=f"deterministic seed for the scenario (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"results per query (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--filler",
        type=int,
        default=DEFAULT_FILLER,
        metavar="N",
        help=f"filler note count (default: {DEFAULT_FILLER})",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="write the JSON report to this path (the table is printed to stdout)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k <= 0:
        print("error: --top-k must be a positive integer", file=sys.stderr)
        return 2
    if args.filler < 0:
        print("error: --filler must not be negative", file=sys.stderr)
        return 2
    report = run_instrument(seed=args.seed, top_k=args.top_k, filler=args.filler)
    print(render_table(report), end="")
    if args.out:
        Path(args.out).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())