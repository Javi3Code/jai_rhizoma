"""Tests for bench/wiki_value_eval.py: the wiki/graph-layer value instrument (perf-040 S5).

Small, fast, deterministic: the scenario is built from a seed, both arms run
over the same corpus through the shipped components (``SmartRetrieval`` +
``KeywordProvider`` for the baseline, ``MemoryGraph.expand``'s one budgeted
hop for the graph arm), and the metrics are checked by recomputing them from
the per-query rows -- a hardcoded number would not survive the recomputation.
The CLI test runs the tool with every endpoint variable stripped: the
instrument is offline by construction (keyword path only, no provider, no API
key, stdlib only). No test touches the network.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.append(str(BENCH_DIR))

from wiki_value_eval import (  # noqa: E402
    build_graph,
    build_scenario,
    run_instrument,
)

# Every endpoint knob the providers or the bench read: the instrument must not
# depend on any of them, and a leftover variable must not decide a test.
_ENDPOINT_ENV_VARS = (
    "NAN_API_KEY",
    "NAN_BASE_URL",
    "NAN_EMBED_BASE_URL",
    "NAN_RERANK_BASE_URL",
    "NAN_INVALIDATIONS_PATH",
    "NAN_MEMORY_GRAPH_PATH",
    "JAI_CTX_PROVIDER",
    "JAI_CTX_EMBED_API_KEY",
    "RHIZOMA_PROVIDER",
    "RHIZOMA_EMBED_API_KEY",
)

_RUN_CACHE = {}


def _clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if k not in _ENDPOINT_ENV_VARS}
    env.update(extra or {})
    return env


def _run(seed=42, top_k=5, filler=80):
    """One cached instrument run per (seed, top_k, filler): the suite stays bounded."""
    key = (seed, top_k, filler)
    if key not in _RUN_CACHE:
        _RUN_CACHE[key] = run_instrument(seed=seed, top_k=top_k, filler=filler)
    return _RUN_CACHE[key]


def _stable(report):
    """The report with its clock-read fields removed, for determinism checks.

    Latency and the generation stamp are machine measurements; every other
    number in the report is a function of the scenario and must be identical
    run over run for one seed.
    """
    volatile = {
        "generated_at",
        "latency_ms",
        "hop_latency_ms",
        "baseline_latency_ms",
        "graph_latency_ms",
    }

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in volatile}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return strip(report)


def test_scenario_is_deterministic_per_seed():
    """Same seed and filler, same scenario byte for byte; a new seed differs."""
    first = build_scenario(42, 80)
    second = build_scenario(42, 80)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    other = build_scenario(7, 80)
    assert json.dumps(first, sort_keys=True) != json.dumps(other, sort_keys=True)


def test_scenario_structure_and_link_required_design():
    """The families, the exact counts, and the link-required design invariant.

    Every old-information query must be genuinely link-required: the superseded
    note it asks about shares no token with the query, so the lexical path
    cannot reach it and only a wikilink hop can. The build asserts this; the
    test re-checks it against the shipped scorer, plus the wikilink resolution
    and the filler disjointness.
    """
    from run_benchmark import keyword_score, tokenize

    scenario = build_scenario(42, 80)
    notes = {note["id"]: note for note in scenario["notes"]}
    assert len(scenario["notes"]) == 12 * 3 + 5 * 2 + 80
    families = {}
    for note in scenario["notes"]:
        families[note["family"]] = families.get(note["family"], 0) + 1
    assert families == {
        "runtime_old": 12,
        "runtime_new": 12,
        "decision": 12,
        "role_old": 5,
        "role_new": 5,
        "filler": 80,
    }

    kinds = {}
    for query in scenario["queries"]:
        kinds[query["kind"]] = kinds.get(query["kind"], 0) + 1
        for rid in query["relevant_ids"]:
            assert rid in notes, rid
    assert kinds == {"current": 12, "past": 12, "identity_current": 5, "identity_past": 5}

    # The link-required invariant: an old-information query's gold note scores
    # exactly 0.0 against the query -- the lexical path cannot reach it.
    link_required = [q for q in scenario["queries"] if q["link_required"]]
    assert len(link_required) == 17  # 12 past + 5 identity_past
    for query in link_required:
        old = notes[query["old_id"]]
        score = keyword_score(
            query["text"], {"title": old["title"], "content": old["content"]}
        )
        assert score == 0.0, (query["text"], old["content"], score)

    # Every wikilink target resolves to a real slug, and the backlink surface
    # agrees with the relations the graph builder records.
    from rhizoma.context.wiki_form import WikiNote, derive_backlinks, extract_wikilinks

    wiki = [
        WikiNote(slug=n["id"], title=n["title"], content=n["content"])
        for n in scenario["notes"]
    ]
    backlinks = derive_backlinks(wiki)
    for note in scenario["notes"]:
        for target in extract_wikilinks(note["content"]):
            assert target in notes, (note["id"], target)
            assert note["id"] in backlinks[target]

    # The filler shares no token with any probe query.
    query_tokens = set()
    for query in scenario["queries"]:
        query_tokens.update(tokenize(query["text"]))
    for note in scenario["notes"]:
        if note["family"] != "filler":
            continue
        overlap = set(tokenize(note["content"])) & query_tokens
        assert not overlap, (note["content"], sorted(overlap))


def test_graph_builds_from_the_wiki_surface():
    """The graph arm's relations come from the wiki notes, one hop at a time."""
    scenario = build_scenario(42, 80)
    graph = build_graph(scenario["notes"])
    assert graph.is_available()
    # 12 supersedes (runtime chains) + 12 mentions (decisions) + 5 mentions
    # (role chains) = 29.
    assert graph.count() == 29
    # The hop is the shipped one: it reads the adjacency of the facts only,
    # and a runtime note's supersession link reaches its old note.
    new_note = next(n for n in scenario["notes"] if n["family"] == "runtime_new")
    old_note = next(
        n for n in scenario["notes"]
        if n["family"] == "runtime_old" and n["project"] == new_note["project"]
    )
    expansion = graph.expand([new_note["id"]])
    assert expansion.facts == (new_note["id"],)
    assert any(rel.dst_id == old_note["id"] for rel in expansion.added)


def test_both_arms_run_and_metrics_are_computed():
    """Both arms produce per-query rows; the metrics recompute from them.

    A hardcoded metric would not survive recomputation from the per-query
    windows: accuracy and old-information recovery are recomputed here with
    plain set arithmetic over the rows the instrument reports, and the graph
    arm must have actually added hop rows.
    """
    report = _run(42, 5, 80)
    assert set(report["arms"]) == {"baseline", "graph"}
    rows = report["per_query"]
    assert len(rows) == 34

    top_k = report["top_k"]
    for arm in ("baseline", "graph"):
        hits = 0
        old_hits = 0
        old_total = 0
        current_hits = 0
        current_total = 0
        for row in rows:
            window = row["windows"][arm]
            # Strict window: the first top_k of the arm's output.
            if set(row["relevant_ids"]) & set(window[:top_k]):
                hits += 1
            # Old-information recovery reads the arm's FULL output window: the
            # shipped hop appends its additions after the direct top-k, so the
            # hop's answer is part of the arm's result set.
            if row["old_id"] is not None:
                old_total += 1
                if row["old_id"] in window:
                    old_hits += 1
            if row["kind"] in ("current", "identity_current"):
                current_total += 1
                if set(row["relevant_ids"]) & set(window[:top_k]):
                    current_hits += 1
        metrics = report["arms"][arm]["metrics"]
        assert metrics["retrieval_accuracy"] == hits / len(rows)
        assert metrics["old_info_recovery"] == old_hits / old_total
        assert metrics["current_accuracy"] == current_hits / current_total

    # The graph arm's hop really ran: additions were recorded and mapped.
    graph_rows = [row for row in rows if row["hop_added"] > 0]
    assert graph_rows, "the graph hop added nothing on any query"
    hop = report["arms"]["graph"]["metrics"]["hop"]
    assert hop["additions_total"] > 0
    assert hop["added_tokens_total"] > 0


def test_same_seed_same_stable_numbers():
    """Two runs of one seed: only the clock differs between them."""
    first = _run(42, 5, 80)
    second = run_instrument(seed=42, top_k=5, filler=80)
    assert _stable(second) == _stable(first)


def test_cli_runs_offline_and_prints_the_table():
    """The documented offline path: no key, no network, the table on stdout."""
    first = subprocess.run(
        [sys.executable, "bench/wiki_value_eval.py", "--seed", "42"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 0, f"the offline wiki-value eval failed:\n{first.stderr}"
    assert "baseline" in first.stdout
    assert "graph" in first.stdout
    assert "verdict" in first.stdout.lower()

    second = subprocess.run(
        [sys.executable, "bench/wiki_value_eval.py", "--seed", "42"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    # A different seed still runs and prints a verdict.
    third = subprocess.run(
        [sys.executable, "bench/wiki_value_eval.py", "--seed", "7"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert third.returncode == 0, third.stderr
    assert "verdict" in third.stdout.lower()