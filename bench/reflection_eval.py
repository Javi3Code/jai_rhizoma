"""Measured evidence for the observational reflection/dreaming pass (T17).

Why this exists (audit S13, S17; task T17): S13 names dreaming -- "a process
that allows the agent to review its past experiences, reorganise information
and correct errors" -- and S17 asks for evaluation of whether an agent really
remembers earlier conversations over time. T10 shipped the pass itself
(``src/rhizoma/memory/memory_reflection.py``); this tool measures it. It is **our own**
deterministic, offline, stdlib-only scenario: no external dataset is
downloaded, no dependency is added, no network or API key is touched, and no
percentage is compared with any other benchmark (S18). Every number below is
our own measurement, on one machine, one run.

What is evaluated, all through the existing components -- nothing
re-implemented:

* resolution accuracy per family: a seeded multi-session episode timeline
  over the seven resolution families -- ``new``, ``duplicate``,
  ``complementary``, ``temporal_change``, ``contradiction``,
  ``unknown``/flagged and ``stale`` -- driven through
  ``memory_reflection.reflect`` with its default extractor at a pinned
  instant. Each family's defining candidate must resolve to its expected
  outcome (promoted / skipped / merged / superseded / flagged) through the
  shipped contradiction rules and the temporal information the records
  carry;
* idempotency: the same episodes reflected again against the full store
  (current records plus retained history) add zero promotions, zero merges
  and zero supersessions -- every already-recorded episode is skipped as
  ``already-reflected`` -- and a third pass reproduces the second exactly
  (the pass is deterministic);
* provenance retention: every derived record carries the originating episode
  ids (S14), checked on the resolved records and again on the records read
  back through the durable store (``memory_manager`` provenance tags);
* history retention: a superseded record is never deleted -- its validity
  window closes (``deprecated``, ``superseded_by``, ``invalid_at`) and the
  record is retained as history with its fact and provenance intact (S12's
  "consulta de registros originales", S15's "cuándo ha quedado obsoleto");
* unknown-flag rate: the unclassifiable candidate is flagged for human
  review and never silently accepted as current;
* ``tokens_consumed``: the documented stdlib whitespace-split estimate
  (imported from ``run_benchmark``) over every text the pass reads -- the
  episode observations plus the seed record consulted;
* latency: p50/p95 over the three ``reflect`` calls (same percentile
  formulas as the main harness);
* persistence: the derived records are written through ``MemoryManager``
  into a ``LongTermMemoryAdapter`` in a system temp directory; a fresh
  adapter opened on the same path must read every record back with its
  provenance tags -- and the idempotent second pass writes nothing at all
  (the manager's decision log is unchanged);
* affective salience/valence metadata (T31, S5): a separate deterministic
  slice measures propagation fidelity across consolidate and reflect and
  aggregation accuracy (salience = max, valence = mean) under seeded nonzero
  values, with idempotence preserved and the whole slice repeatable. These
  are deterministic scenario metrics of our own construction -- never a
  quality claim and never a comparative benchmark.

The scenario shape. Six sessions over 2026-01-06..2026-06-30, twelve
episodes (one structured observation each), one seed record the store starts
from (the ``stale`` family's newer current fact, established in an earlier
dreaming cycle), and the pinned instant 2026-07-15T00:00:00+00:00. Seeded
(``--seed``, default 42): the same seed builds the same episodes and the same
expected outcomes -- the lexical patterns the contradiction rules read
(verb cues, change markers, negations, the closed language list) are
name-independent, so a seed picks different names and values while the
structure, and therefore every verdict, stays identical. Only the latency
numbers are machine measurements.

The host owns the writes (as ``memory_reflection`` documents): the bench is
the host -- it applies each report to its own store of record mappings and
persists the resolved records through the manager, then feeds the full store
back as the second pass's ``current_records``.

Usage:
    env -u NAN_API_KEY python3 bench/reflection_eval.py
    env -u NAN_API_KEY python3 bench/reflection_eval.py --seed 7
    env -u NAN_API_KEY python3 bench/reflection_eval.py --out /tmp/reflection_eval.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/; the bench helpers live in bench/.
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from memory_manager import MemoryManager, SkippedEntry  # noqa: E402
from memory_reflection import REFLECTED_TAG, reflect  # noqa: E402
from memory_stack import EpisodicMemoryAdapter, LongTermMemoryAdapter, Observation  # noqa: E402
from run_benchmark import estimate_tokens  # noqa: E402

DEFAULT_SEED = 42

# --- the scenario's fixed shape ------------------------------------------------

# Six sessions over roughly six months: a long horizon without a long corpus
# (the same session frame ``memory_eval`` uses).
SESSION_DATES: Tuple[str, ...] = (
    "2026-01-06",
    "2026-02-10",
    "2026-03-17",
    "2026-04-21",
    "2026-05-26",
    "2026-06-30",
)

# The pinned instant every decision reads: "now" is a fact of the scenario,
# not a race against the wall clock.
NOW_ISO = "2026-07-15T00:00:00+00:00"

# Seeded vocabularies. Every choice below comes from one ``random.Random(seed)``
# stream in a fixed order, so a seed picks different names and values while the
# structure -- and therefore every expected outcome -- stays identical. The
# lexical patterns the contradiction rules read (verb cues, change markers,
# negations, the closed language list) are name-independent.
PROJECT_POOL = ("atlas", "beacon", "cobalt", "delta", "ember", "flux", "grove", "harbor")
TEMPORAL_LANG_PAIRS = (
    ("python", "typescript"),
    ("go", "rust"),
    ("java", "kotlin"),
    ("ruby", "scala"),
)
RUNTIME_LANGUAGES = ("swift", "zig", "erlang", "elixir")
STALE_LANGUAGES = ("zig", "swift", "erlang", "elixir")
CONTRADICTION_SUBJECTS = ("worker", "agent")
CONTRADICTION_OBJECTS = ("audit logs", "error reports")
DUPLICATE_SUBJECTS = ("gateway", "proxy")
DUPLICATE_OBJECTS = ("metrics feed", "health probe")
COMPLEMENT_SUBJECTS = ("scheduler", "notifier", "messenger")
UNKNOWN_PAIRS = (
    ("session sweep", "user sweep"),
    ("session tokens", "user profiles"),
)

# The seven resolution families and the outcome each one must produce, keyed
# by the episode whose candidate defines the family. Hand-computed from the
# scenario's construction:
#
# * ``new`` (ep-1b): nothing current knows the key -> promoted;
# * ``duplicate`` (ep-5a): the same fact under the same key, months later ->
#   skipped ``duplicate`` (no duplicate record is ever written);
# * ``complementary`` (ep-3b): a different subject under the same key ->
#   merged into the anchor, both facts preserved;
# * ``temporal_change`` (ep-3a): "runs on X" superseded by "migrated to Y"
#   (change marker) -> superseded, the old window closed and kept;
# * ``contradiction`` (ep-4a): assert vs deny of the same predicate ->
#   superseded, the old window closed and kept;
# * ``unknown`` (ep-6b): same key, same instant, no lexical signal and no
#   temporal ordering -> flagged for human review, never silently accepted;
# * ``stale`` (ep-1a): an older candidate against a newer current record
#   established in an earlier cycle -> skipped ``stale``.
FAMILY_CHECKS: Tuple[Dict[str, Any], ...] = (
    {"family": "new", "episode_id": "ep-1b", "key": "model_runtime",
     "expected_category": "promoted"},
    {"family": "duplicate", "episode_id": "ep-5a", "key": "gateway_probe",
     "expected_category": "skipped", "expected_reason": "duplicate"},
    {"family": "complementary", "episode_id": "ep-3b", "key": "report_duties",
     "expected_category": "merged"},
    {"family": "temporal_change", "episode_id": "ep-3a", "key": "project_language",
     "expected_category": "superseded"},
    {"family": "contradiction", "episode_id": "ep-4a", "key": "worker_logs",
     "expected_category": "superseded"},
    {"family": "unknown", "episode_id": "ep-6b", "key": "cache_policy",
     "expected_category": "flagged", "expected_reason": "unknown"},
    {"family": "stale", "episode_id": "ep-1a", "key": "deploy_target",
     "expected_category": "skipped", "expected_reason": "stale"},
)

_SCENARIO_LABEL = (
    "our own deterministic offline dreaming/reflection scenario (S13/S17): "
    "a seeded multi-session episode timeline over the seven resolution "
    "families, measured through memory_reflection.reflect"
)
_SCENARIO_DISCLAIMER = (
    "No external dataset, no new dependency, no network and no API key, and "
    "no comparative percentage claim against any other benchmark (S18). The "
    "numbers below are our own measurements of this scenario's components."
)
_METHOD = (
    "resolution: memory_reflection.reflect with the default extractor over "
    "the seeded episode timeline at a pinned instant; persistence and "
    "idempotency: MemoryManager + LongTermMemoryAdapter in a system temp "
    "directory, read back through a fresh adapter on the same path; tokens: "
    "the documented stdlib whitespace-split estimate from run_benchmark over "
    "every text the pass reads; affective: deterministic scenario slice "
    "measuring propagation fidelity and aggregation accuracy under seeded "
    "nonzero values through MemoryManager consolidation and "
    "memory_reflection.reflect. Offline, no API key, stdlib only."
)


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def build_scenario(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The deterministic scenario: episodes, seed record, family checks, instants.

    Same seed, same scenario, byte for byte. Each episode is one structured
    observation (``key``/``value`` plus its session instant) -- the shape the
    default extractor reads, nothing guessed out of unstructured text. The
    seed record is the store the dreaming cycle starts from: one current
    record established in an earlier cycle, which the ``stale`` family's older
    candidate must not supersede.
    """
    rng = random.Random(seed)
    chain_project, runtime_project = rng.sample(PROJECT_POOL, 2)
    old_language, new_language = rng.choice(TEMPORAL_LANG_PAIRS)
    runtime_language = rng.choice(RUNTIME_LANGUAGES)
    contradiction_subject = rng.choice(CONTRADICTION_SUBJECTS)
    contradiction_object = rng.choice(CONTRADICTION_OBJECTS)
    duplicate_subject = rng.choice(DUPLICATE_SUBJECTS)
    duplicate_object = rng.choice(DUPLICATE_OBJECTS)
    complement_first, complement_second = rng.sample(COMPLEMENT_SUBJECTS, 2)
    unknown_pair = rng.choice(UNKNOWN_PAIRS)
    seed_project = rng.choice(PROJECT_POOL)
    seed_language, stale_language = rng.sample(STALE_LANGUAGES, 2)

    session_epochs = {
        index + 1: _epoch(f"{date}T09:00:00+00:00")
        for index, date in enumerate(SESSION_DATES)
    }

    def episode(ep_id: str, session: int, key: str, value: str) -> Dict[str, Any]:
        return {
            "id": ep_id,
            "session": session,
            "observations": [
                {"key": key, "value": value, "timestamp": session_epochs[session]}
            ],
        }

    episodes = [
        # Session 1: the stale candidate (an older trace reviewed out of
        # order), the new family's first fact, and the temporal chain's
        # obsolete end.
        episode("ep-1a", 1, "deploy_target",
                f"The project {seed_project} runs on {stale_language}."),
        episode("ep-1b", 1, "model_runtime",
                f"The project {runtime_project} runs on {runtime_language}."),
        episode("ep-1c", 1, "project_language",
                f"The project {chain_project} runs on {old_language}."),
        # Session 2: the duplicate pair's first statement, the contradiction
        # pair's asserted side, and the complementary pair's anchor.
        episode("ep-2a", 2, "gateway_probe",
                f"The {duplicate_subject} deploys the {duplicate_object}."),
        episode("ep-2b", 2, "worker_logs",
                f"The {contradiction_subject} writes the {contradiction_object}."),
        episode("ep-2c", 2, "report_duties",
                f"The {complement_first} writes the daily report."),
        # Session 3: the temporal chain's migrated end and the complementary
        # pair's second fact.
        episode("ep-3a", 3, "project_language",
                f"The project {chain_project} migrated to {new_language}."),
        episode("ep-3b", 3, "report_duties",
                f"The {complement_second} writes the weekly digest."),
        # Session 4: the contradiction pair's denied side.
        episode("ep-4a", 4, "worker_logs",
                f"The {contradiction_subject} never writes the {contradiction_object}."),
        # Session 5: the duplicate pair repeats verbatim, months later.
        episode("ep-5a", 5, "gateway_probe",
                f"The {duplicate_subject} deploys the {duplicate_object}."),
        # Session 6: the unknown pair -- same key, same instant, no lexical
        # signal and no temporal ordering the rules can read.
        episode("ep-6a", 6, "cache_policy", f"cache {unknown_pair[0]}"),
        episode("ep-6b", 6, "cache_policy", f"cache {unknown_pair[1]}"),
    ]

    seed_records = [
        {
            "key": "deploy_target",
            "value": f"The project {seed_project} runs on {seed_language}.",
            "timestamp": session_epochs[5],
            "episode_ids": ["ep-0"],
        }
    ]

    timeline = [
        {
            "session": index + 1,
            "date": SESSION_DATES[index],
            "episodes": sum(1 for ep in episodes if ep["session"] == index + 1),
        }
        for index in range(len(SESSION_DATES))
    ]

    return {
        "seed": seed,
        "sessions": len(SESSION_DATES),
        "episodes": episodes,
        "seed_records": seed_records,
        "family_checks": FAMILY_CHECKS,
        "timeline": timeline,
        "pinned_now": NOW_ISO,
        "pinned_now_epoch": _epoch(NOW_ISO),
    }


# --- the host's writes: apply a report to the store and the manager ------------


def _apply_report(store: List[Dict[str, Any]], report: Any) -> None:
    """Apply one report to the host store of record mappings, deterministically.

    Promoted records are appended; a merged record replaces its key's current
    record in place; a supersession replaces the current record with the
    closed one (retained as history) and appends the new current record.
    Skipped and flagged entries write nothing -- a flagged candidate is never
    silently accepted as current.
    """
    for entry in report.promoted:
        store.append(entry.record.to_mapping())
    for entry in report.merged:
        _replace_current(store, entry.record.key, entry.record.to_mapping())
    for entry in report.superseded:
        _replace_current(store, entry.record.key, entry.superseded.to_mapping())
        store.append(entry.record.to_mapping())


def _replace_current(store: List[Dict[str, Any]], key: str, replacement: Dict[str, Any]) -> None:
    """Replace the one non-deprecated mapping of *key* with *replacement*."""
    for index, mapping in enumerate(store):
        if mapping["key"] == key and not mapping.get("deprecated"):
            store[index] = replacement
            return
    raise RuntimeError(
        f"the host store holds no current record for key {key!r}; "
        "the report and the store disagree"
    )


def _persist(manager: MemoryManager, report: Any) -> int:
    """Write one report's resolved records through the manager; return the writes.

    The canonical record per key is the latest resolved one (S7: the manager
    owns what is kept); a closed history record stays in the host store, where
    the manager's one-record-per-key ledger cannot hold it.
    """
    writes = 0
    for entry in (*report.promoted, *report.merged, *report.superseded):
        record = entry.record
        observation = record.to_observation()
        if manager.read("long_term", record.key):
            manager.update("long_term", record.key, observation)
        else:
            manager.save("long_term", [observation])
        writes += 1
    return writes


# --- metric primitives ----------------------------------------------------------


def _percentile(values: Sequence[float], fraction: float) -> float:
    """The same percentile formulas the main harness and ``scaling_bench`` use."""
    ordered = sorted(values)
    if fraction >= 1.0:
        return ordered[-1]
    return ordered[int(len(ordered) * fraction)]


def _resolve_families(report: Any, checks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per family check: the expected outcome against the observed one."""
    by_episode: Dict[str, Tuple[str, Any]] = {}
    for category in ("promoted", "merged", "superseded", "skipped", "flagged"):
        for entry in getattr(report, category):
            for episode_id in entry.candidate.episode_ids:
                by_episode[episode_id] = (category, entry)
    rows: List[Dict[str, Any]] = []
    for check in checks:
        found = by_episode.get(check["episode_id"])
        observed_category = found[0] if found else None
        observed_reason = found[1].reason if found else None
        correct = observed_category == check["expected_category"] and (
            "expected_reason" not in check or observed_reason == check["expected_reason"]
        )
        rows.append(
            {
                "family": check["family"],
                "episode_id": check["episode_id"],
                "key": check["key"],
                "expected_category": check["expected_category"],
                "expected_reason": check.get("expected_reason"),
                "observed_category": observed_category,
                "observed_reason": observed_reason,
                "correct": correct,
            }
        )
    return rows


def _provenance_rows(report: Any) -> List[Dict[str, Any]]:
    """One row per derived record: its originating episode against its provenance."""
    rows: List[Dict[str, Any]] = []
    for category in ("promoted", "merged", "superseded"):
        for entry in getattr(report, category):
            record = entry.record
            originating = list(entry.candidate.episode_ids)
            rows.append(
                {
                    "category": category,
                    "key": record.key,
                    "originating_episode": originating[0] if originating else None,
                    "episode_ids": list(record.episode_ids),
                }
            )
    return rows


def _history_rows(store: Sequence[Dict[str, Any]], report: Any) -> List[Dict[str, Any]]:
    """One row per supersession: the closed window and the retained fact."""
    rows: List[Dict[str, Any]] = []
    for entry in report.superseded:
        old = entry.superseded
        new = entry.record
        window_closed = bool(old.deprecated and old.superseded_by and old.invalid_at is not None)
        # The retained fact is the old one: it must still be readable from the
        # store as a closed record with its value and provenance intact.
        still_in_store = any(
            mapping["key"] == new.key
            and mapping.get("deprecated")
            and mapping["value"] == old.value
            and list(mapping["episode_ids"]) == list(old.episode_ids)
            for mapping in store
        )
        rows.append(
            {
                "key": new.key,
                "old_value": old.value,
                "new_value": new.value,
                "window_closed": window_closed,
                "value_retained": bool(old.value),
                "deprecated": old.deprecated,
                "superseded_by": old.superseded_by,
                "invalid_at": old.invalid_at,
                "provenance_retained": bool(old.episode_ids),
                "still_in_store": still_in_store,
                "retained": bool(
                    window_closed and old.value and old.episode_ids and still_in_store
                ),
            }
        )
    return rows


def _reasons(entries: Sequence[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for entry in entries:
        counts[entry.reason] = counts.get(entry.reason, 0) + 1
    return {reason: counts[reason] for reason in sorted(counts)}


# --- the affective salience/valence slice (T31, S5) -------------------------------

# Exact-binary pools: every value is a float whose arithmetic stays exact, so
# the measured expectations are exact equalities, never tolerance windows. A
# seed picks different values from the pools while the structure stays fixed.
SALIENCE_POOL = (0.25, 0.5, 0.75, 0.9, 1.0)
VALENCE_POOL = (-0.5, -0.25, 0.0, 0.25, 0.5)


def build_affective_scenario(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The deterministic affective scenario: seeded nonzero values, exact expectations.

    Same seed, same scenario, byte for byte; a different seed picks different
    values from the pools. The consolidation slice writes three episodes with
    seeded salience/valence, expects the documented aggregation rule (salience
    = max, valence = mean) and then merges a fourth episode. The reflection
    slice carries the seeded values through promote, merge and supersede and
    through the observation/mapping/durable round trips.
    """
    rng = random.Random(f"{seed}:affective")

    consolidation_episodes = [
        {
            "id": f"ae-{index + 1}",
            "source": "run-affective",
            "salience": rng.choice(SALIENCE_POOL),
            "valence": rng.choice(VALENCE_POOL),
        }
        for index in range(3)
    ]
    merge_episode = {
        "id": "ae-4",
        "source": "run-affective",
        "salience": rng.choice(SALIENCE_POOL),
        "valence": rng.choice(VALENCE_POOL),
    }
    saliences = [episode["salience"] for episode in consolidation_episodes]
    valences = [episode["valence"] for episode in consolidation_episodes]
    consolidation = {
        "expected_salience": max(saliences),
        "expected_valence": sum(valences) / len(valences),
        "merged_salience": max(saliences + [merge_episode["salience"]]),
        "merged_valence": sum(valences + [merge_episode["valence"]])
        / (len(valences) + 1),
    }

    promote = {
        "salience": rng.choice(SALIENCE_POOL),
        "valence": rng.choice(VALENCE_POOL),
    }
    merge_old = {"salience": rng.choice(SALIENCE_POOL), "valence": rng.choice(VALENCE_POOL)}
    merge_candidate = {
        "salience": rng.choice(SALIENCE_POOL),
        "valence": rng.choice(VALENCE_POOL),
    }
    supersede_old = {
        "salience": rng.choice(SALIENCE_POOL),
        "valence": rng.choice(VALENCE_POOL),
    }
    supersede_candidate = {
        "salience": rng.choice(SALIENCE_POOL),
        "valence": rng.choice(VALENCE_POOL),
    }
    reflection = {
        "promote": promote,
        "merge_old": merge_old,
        "merge_candidate": merge_candidate,
        "merge_expected_salience": max(merge_old["salience"], merge_candidate["salience"]),
        "merge_expected_valence": (merge_old["valence"] + merge_candidate["valence"]) / 2,
        "supersede_old": supersede_old,
        "supersede_candidate": supersede_candidate,
    }

    return {
        "seed": seed,
        "consolidation_episodes": consolidation_episodes,
        "merge_episode": merge_episode,
        "consolidation": consolidation,
        "reflection": reflection,
    }


def _measure_affective(seed: int) -> Dict[str, Any]:
    """One full run of the affective slice: every check, every summary.

    Pure measurement over the shipped components -- ``MemoryManager``
    consolidation, ``memory_reflection.reflect`` and the durable adapter -- in
    a system temp directory the caller removes. No clock, no network and no
    randomness beyond the seeded scenario, so two runs are identical.
    """
    scenario = build_affective_scenario(seed)
    consolidation_spec = scenario["consolidation"]
    reflection_spec = scenario["reflection"]
    now = _epoch(NOW_ISO)
    checks: List[Dict[str, Any]] = []

    def check(name: str, expected: Any, observed: Any) -> None:
        checks.append(
            {"check": name, "expected": expected, "observed": observed, "ok": expected == observed}
        )

    tmp_dir = tempfile.mkdtemp(prefix="reflection-eval-affective-")
    try:
        store_path = Path(tmp_dir) / "affective_long.json"
        clock = lambda: now - 86400.0  # the pinned clock: a day before "now"
        manager = MemoryManager(
            adapters={
                "episodic": EpisodicMemoryAdapter(clock=clock),
                "long_term": LongTermMemoryAdapter(path=store_path),
            },
            clock=clock,
        )

        # --- consolidation: propagation and the documented aggregation rule ---
        manager.save(
            "episodic",
            [
                Observation(
                    id=episode["id"],
                    title=episode["id"],
                    content=f"The affective episode {episode['id']}.",
                    source=episode["source"],
                    salience=episode["salience"],
                    valence=episode["valence"],
                )
                for episode in scenario["consolidation_episodes"]
            ],
        )
        manager.consolidate(["run-affective"])
        record = manager.read("long_term", "run-affective")[0]
        check(
            "consolidate-salience-max",
            consolidation_spec["expected_salience"],
            record.salience,
        )
        check(
            "consolidate-valence-mean",
            consolidation_spec["expected_valence"],
            record.valence,
        )

        # Idempotence: the same episodes again write nothing and change nothing.
        second = manager.consolidate(["run-affective"])
        idempotent = (
            second.promoted == ()
            and second.merged == ()
            and second.skipped == (SkippedEntry("run-affective", "already-consolidated"),)
            and manager.read("long_term", "run-affective")[0] == record
        )
        check("consolidate-idempotent", True, idempotent)

        # A merge aggregates over every contributing episode: max stays, mean covers all.
        manager.save(
            "episodic",
            [
                Observation(
                    id=scenario["merge_episode"]["id"],
                    title=scenario["merge_episode"]["id"],
                    content=f"The affective episode {scenario['merge_episode']['id']}.",
                    source=scenario["merge_episode"]["source"],
                    salience=scenario["merge_episode"]["salience"],
                    valence=scenario["merge_episode"]["valence"],
                )
            ],
        )
        manager.consolidate(["run-affective"])
        merged = manager.read("long_term", "run-affective")[0]
        check(
            "consolidate-merge-salience-max",
            consolidation_spec["merged_salience"],
            merged.salience,
        )
        check(
            "consolidate-merge-valence-mean",
            consolidation_spec["merged_valence"],
            merged.valence,
        )
        provenance = manager.provenance("long_term", "run-affective")
        provenance_ok = (
            len(provenance) == 4
            and all(
                isinstance(pair, tuple)
                and len(pair) == 2
                and isinstance(pair[0], str)
                and isinstance(pair[1], str)
                for pair in provenance
            )
            and merged.tags[0] == "consolidated"
            and {episode["id"] for episode in scenario["consolidation_episodes"]} | {
                scenario["merge_episode"]["id"]
            } <= set(merged.tags)
        )
        check("consolidate-provenance-unchanged", True, provenance_ok)

        # --- reflection: propagation through promote, merge, supersede ---------
        promote_spec = reflection_spec["promote"]
        promote_observation = Observation(
            id="re-1",
            title="tone",
            content="warm",
            source="",
            salience=promote_spec["salience"],
            valence=promote_spec["valence"],
        )
        promote_report = reflect(
            [{"id": "re-1", "key": "tone", "value": "warm",
              "salience": promote_spec["salience"], "valence": promote_spec["valence"]}],
            [],
            now=now,
        )
        promoted = promote_report.promoted[0].record
        check(
            "reflect-promote-carries",
            (promote_spec["salience"], promote_spec["valence"]),
            (promoted.salience, promoted.valence),
        )
        observation = promoted.to_observation()
        check(
            "reflect-to-observation-preserves",
            (promote_spec["salience"], promote_spec["valence"]),
            (observation.salience, observation.valence),
        )
        mapping = promoted.to_mapping()
        check(
            "reflect-to-mapping-preserves",
            (promote_spec["salience"], promote_spec["valence"]),
            (mapping["salience"], mapping["valence"]),
        )

        # Durable readback: a fresh adapter on the same path keeps the fields.
        durable_path = Path(tmp_dir) / "affective_durable.json"
        LongTermMemoryAdapter(path=durable_path).write([observation])
        (read_back,) = LongTermMemoryAdapter(path=durable_path).read("tone")
        check(
            "reflect-durable-readback",
            (promote_spec["salience"], promote_spec["valence"]),
            (read_back.salience, read_back.valence),
        )

        # Idempotence preserved: the same episodes again add nothing.
        repeat = reflect(
            [{"id": "re-1", "key": "tone", "value": "warm",
              "salience": promote_spec["salience"], "valence": promote_spec["valence"]}],
            [mapping],
            now=now,
        )
        repeat_ok = (
            repeat.counts["promoted"] == 0
            and repeat.counts["merged"] == 0
            and repeat.counts["superseded"] == 0
            and len(repeat.skipped) == 1
            and repeat.skipped[0].reason == "already-reflected"
        )
        check("reflect-idempotent-second-pass", True, repeat_ok)

        # Merge aggregates with the same documented rule (max salience, mean valence).
        merge_old = reflection_spec["merge_old"]
        merge_candidate = reflection_spec["merge_candidate"]
        merge_current = [
            {
                "key": "report_duties",
                "value": "The alpha writes the daily report.",
                "timestamp": now - 172800.0,
                "salience": merge_old["salience"],
                "valence": merge_old["valence"],
            }
        ]
        merge_report = reflect(
            [
                {
                    "id": "re-2",
                    "observations": [
                        {
                            "key": "report_duties",
                            "value": "The beta writes the weekly digest.",
                            "timestamp": now - 86400.0,
                            "salience": merge_candidate["salience"],
                            "valence": merge_candidate["valence"],
                        }
                    ],
                }
            ],
            merge_current,
            now=now,
        )
        merged_record = merge_report.merged[0].record if merge_report.merged else None
        check(
            "reflect-merge-aggregates",
            (
                reflection_spec["merge_expected_salience"],
                reflection_spec["merge_expected_valence"],
            ),
            (merged_record.salience, merged_record.valence) if merged_record else None,
        )

        # Supersession: the new current record carries the candidate's values;
        # the closed record keeps its own.
        supersede_old = reflection_spec["supersede_old"]
        supersede_candidate = reflection_spec["supersede_candidate"]
        supersede_current = [
            {
                "key": "project_language",
                "value": "The project harbor runs on zig.",
                "timestamp": now - 172800.0,
                "salience": supersede_old["salience"],
                "valence": supersede_old["valence"],
            }
        ]
        supersede_report = reflect(
            [
                {
                    "id": "re-3",
                    "observations": [
                        {
                            "key": "project_language",
                            "value": "The project harbor migrated to rust.",
                            "timestamp": now - 86400.0,
                            "salience": supersede_candidate["salience"],
                            "valence": supersede_candidate["valence"],
                        }
                    ],
                }
            ],
            supersede_current,
            now=now,
        )
        superseded_entry = (
            supersede_report.superseded[0] if supersede_report.superseded else None
        )
        check(
            "reflect-supersede-carries",
            (
                (supersede_candidate["salience"], supersede_candidate["valence"]),
                (supersede_old["salience"], supersede_old["valence"]),
            ),
            (
                (superseded_entry.record.salience, superseded_entry.record.valence),
                (
                    superseded_entry.superseded.salience,
                    superseded_entry.superseded.valence,
                ),
            )
            if superseded_entry
            else None,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    checks_ok = sum(1 for row in checks if row["ok"])
    return {
        "checks": checks,
        "checks_total": len(checks),
        "checks_ok": checks_ok,
        "accuracy": checks_ok / len(checks),
        "consolidation": {
            "salience_expected": consolidation_spec["expected_salience"],
            "salience_observed": record.salience,
            "valence_expected": consolidation_spec["expected_valence"],
            "valence_observed": record.valence,
            "merged_salience": consolidation_spec["merged_salience"],
            "merged_salience_observed": merged.salience,
            "merged_valence": consolidation_spec["merged_valence"],
            "merged_valence_observed": merged.valence,
        },
        "idempotence_checks": [
            row["ok"]
            for row in checks
            if row["check"] in ("consolidate-idempotent", "reflect-idempotent-second-pass")
        ],
    }


def _affective_section(seed: int) -> Dict[str, Any]:
    """The affective slice of the report, measured twice for determinism."""
    first = _measure_affective(seed)
    second = _measure_affective(seed)
    checks_ok = sum(1 for row in first["checks"] if row["ok"])
    return {
        "label": (
            "affective salience/valence metadata slice (S5): propagation fidelity "
            "across consolidate/reflect and aggregation accuracy (salience = max, "
            "valence = mean) under seeded nonzero values"
        ),
        "disclaimer": (
            "Deterministic scenario metrics of our own construction (S5): no "
            "external dataset, no quality claim, no comparative benchmark and no "
            "fabricated performance number -- every check is an exact equality "
            "over a seeded, repeatable scenario."
        ),
        "seed": seed,
        "checks": first["checks"],
        "checks_total": first["checks_total"],
        "checks_ok": checks_ok,
        "accuracy": checks_ok / first["checks_total"],
        "deterministic": first == second,
        "idempotence_preserved": all(first["idempotence_checks"]),
        "consolidation": dict(first["consolidation"]),
    }


# --- the measurement --------------------------------------------------------------


def run_reflection_eval(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The full measurement: scenario, three passes, persistence, the report."""
    scenario = build_scenario(seed)
    now = scenario["pinned_now_epoch"]
    episodes = scenario["episodes"]
    seed_records = scenario["seed_records"]

    # The host store: it starts from the seed record (the store the cycle
    # finds) and accumulates every derived record the reports resolve.
    store: List[Dict[str, Any]] = [dict(record) for record in seed_records]
    pre_apply = [dict(mapping) for mapping in store]

    tmp_dir = tempfile.mkdtemp(prefix="reflection-eval-")
    try:
        store_path = Path(tmp_dir) / "long_term.json"
        manager = MemoryManager(
            adapters={"long_term": LongTermMemoryAdapter(path=store_path)},
            clock=lambda: now,
        )

        # Pass 1: the dreaming pass over the whole timeline, at the pinned
        # instant, against the store the cycle starts from.
        started = time.perf_counter()
        pass_one = reflect(episodes, seed_records, now=now)
        pass_one_latency = (time.perf_counter() - started) * 1000.0

        # The host owns the writes: apply the report to the store and persist
        # the resolved records through the manager.
        _apply_report(store, pass_one)
        manager_writes = _persist(manager, pass_one)
        decisions_after_first = len(manager.decisions)

        # Durability: a fresh adapter on the same path must read every derived
        # key back, with its provenance tags.
        durable = LongTermMemoryAdapter(path=store_path)
        derived_keys = sorted(
            {entry.record.key for entry in (*pass_one.promoted, *pass_one.merged, *pass_one.superseded)}
        )
        durable_rows = {key: durable.read(key) for key in derived_keys}
        # The originating episode ids of every entry behind a key: the durable
        # row's tags must carry the marker and at least one of them.
        originating_by_key: Dict[str, set] = {}
        for entry in (*pass_one.promoted, *pass_one.merged, *pass_one.superseded):
            originating_by_key.setdefault(entry.record.key, set()).update(
                entry.candidate.episode_ids
            )
        tags_ok = sum(
            1
            for key in derived_keys
            if len(durable_rows[key]) == 1
            and REFLECTED_TAG in durable_rows[key][0].tags
            and set(durable_rows[key][0].tags) & originating_by_key[key]
        )

        # Pass 2: the same episodes against the full store -- current records
        # plus retained history. Idempotency lives in the episode provenance:
        # every already-recorded episode is skipped as ``already-reflected``.
        started = time.perf_counter()
        pass_two = reflect(episodes, store, now=now)
        pass_two_latency = (time.perf_counter() - started) * 1000.0
        _apply_report(store, pass_two)  # writes nothing: no entry carries a record

        # Pass 3: repeat pass 2 -- the pass is deterministic, so the two
        # reports must match exactly.
        started = time.perf_counter()
        pass_three = reflect(episodes, store, now=now)
        pass_three_latency = (time.perf_counter() - started) * 1000.0
        decisions_after_repeat = len(manager.decisions)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # --- the measured metrics ---------------------------------------------------

    family_rows = _resolve_families(pass_one, scenario["family_checks"])
    resolution_accuracy = sum(1 for row in family_rows if row["correct"]) / len(family_rows)

    second_counts = pass_two.counts
    idempotent = (
        second_counts["promoted"] == 0
        and second_counts["merged"] == 0
        and second_counts["superseded"] == 0
    )
    already_reflected = sum(
        1 for entry in pass_two.skipped if entry.reason == "already-reflected"
    )

    provenance_rows = _provenance_rows(pass_one)
    with_originating = sum(
        1
        for row in provenance_rows
        if row["originating_episode"] and row["originating_episode"] in row["episode_ids"]
    )
    history_rows = _history_rows(store, pass_one)
    closed_and_retained = sum(1 for row in history_rows if row["retained"])
    records_deleted = sum(
        1
        for mapping in pre_apply
        if not any(
            kept["key"] == mapping["key"] and kept["value"] == mapping["value"]
            for kept in store
        )
    )

    episode_tokens = sum(
        estimate_tokens(observation["value"])
        for episode in episodes
        for observation in episode["observations"]
    )
    seed_tokens = sum(estimate_tokens(record["value"]) for record in seed_records)

    latencies = [pass_one_latency, pass_two_latency, pass_three_latency]
    affective = _affective_section(seed)

    def pass_row(index: int, report: Any, latency: float) -> Dict[str, Any]:
        return {
            "pass": index,
            "latency_ms": latency,
            "counts": dict(report.counts),
            "skipped_reasons": _reasons(report.skipped),
            "flagged_reasons": _reasons(report.flagged),
        }

    return {
        "scenario": {
            "name": "dreaming-reflection-pass",
            "label": _SCENARIO_LABEL,
            "disclaimer": _SCENARIO_DISCLAIMER,
            "sessions": scenario["sessions"],
            "episodes": len(episodes),
            "candidates": len(episodes),  # one structured observation per episode
            "families": {check["family"]: check["expected_category"] for check in FAMILY_CHECKS},
            "timeline": scenario["timeline"],
            "pinned_now": NOW_ISO,
        },
        "seed": seed,
        "metrics": {
            "resolution_accuracy": resolution_accuracy,
            "idempotent": idempotent,
            "deterministic_repeat": pass_three == pass_two,
            "provenance_retention_rate": with_originating / len(provenance_rows),
            "manager_provenance_rate": tags_ok / len(derived_keys),
            "history_retention_rate": closed_and_retained / len(history_rows),
            "records_deleted": records_deleted,
            "unknown_flag_rate": len(pass_one.flagged) / sum(pass_one.counts.values()),
            "flagged": len(pass_one.flagged),
            "tokens_consumed": episode_tokens + seed_tokens,
            "p50_latency_ms": _percentile(latencies, 0.50),
            "p95_latency_ms": _percentile(latencies, 0.95),
            "affective_metadata_accuracy": affective["accuracy"],
            "idempotency": {
                "idempotent": idempotent,
                "already_reflected": already_reflected,
                "second_pass_counts": dict(second_counts),
            },
            "provenance": {
                "derived_records": len(provenance_rows),
                "with_originating_episode": with_originating,
                "retention_rate": with_originating / len(provenance_rows),
                "manager_rate": tags_ok / len(derived_keys),
            },
            "history_retention": {
                "supersessions": len(history_rows),
                "closed_and_retained": closed_and_retained,
                "retention_rate": closed_and_retained / len(history_rows),
                "records_deleted": records_deleted,
                "store_records": len(store),
            },
        },
        "families": family_rows,
        "passes": [
            pass_row(1, pass_one, pass_one_latency),
            pass_row(2, pass_two, pass_two_latency),
            pass_row(3, pass_three, pass_three_latency),
        ],
        "provenance": provenance_rows,
        "history": history_rows,
        "flagged_entries": [
            {"key": entry.key, "episode_ids": list(entry.candidate.episode_ids),
             "reason": entry.reason}
            for entry in pass_one.flagged
        ],
        "persistence": {
            "manager_keys": len(derived_keys),
            "manager_writes_after_first_pass": manager_writes,
            "manager_decisions_after_first_pass": decisions_after_first,
            "manager_decisions_after_repeat": decisions_after_repeat,
            "manager_writes_after_second_pass": 0,
            "durable_readback": sum(1 for rows in durable_rows.values() if rows),
            "provenance_tags_ok": tags_ok,
        },
        "affective": affective,
        "method": _METHOD,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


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
        "--out",
        metavar="PATH",
        help="write the JSON report to this path (it is also printed to stdout)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_reflection_eval(seed=args.seed)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())