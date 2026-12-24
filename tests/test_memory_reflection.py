"""Focused contract tests for the observational reflection / dreaming pass.

Spec: ``odd/tasks/audit-improvements.md`` T10 (S12 when to remember/modify and
avoiding degradation, S13 dreaming -- reviewing past experiences and correcting
errors, S14 episodic -> semantic consolidation, S15 memory evolution -- knowing
what is obsolete and how to resolve contradictions, S16 light, optimized and
tested).

Rules pinned here, through the public interface only:

* the default extractor derives candidate durable records from the explicit
  structured fields of an episode (``observations`` with key/value/subject/
  timestamps, a flat key/value episode, or an ``Observation`` trace) and never
  guesses from unstructured text;
* an injectable extractor (callable or Protocol) supplies the candidates --
  the library never depends on an LLM or any external driver;
* each candidate is classified against the current records that share its key
  through ``contradiction`` and temporal information, and resolved: a new fact
  is promoted, a duplicate is skipped, complementary facts are merged
  preserving both, a contradiction or a temporal change supersedes (the old
  record's window closes and it is never physically deleted), and an
  unclassifiable candidate is flagged for human review instead of being
  silently accepted as current;
* derived records carry the originating episode ids and timestamps as
  provenance, and the original episodic traces are never modified;
* reflecting the same episodes twice yields no duplicate derived records and
  no duplicate supersessions;
* the report is deterministic: entry order does not depend on the order the
  episodes arrive in, and the reflection instant is injectable;
* the module is stdlib-only, opens no socket, and is registered in
  ``pyproject.toml`` ``py-modules``.

Every test runs in-process with pinned instants: no network, no API key, no
file outside ``tmp_path`` when a path is unavoidable (none here).
"""

import copy
import os
import subprocess
import sys
from datetime import datetime, timezone

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from memory_stack import Observation  # noqa: E402

import rhizoma.memory.memory_reflection as memory_reflection  # noqa: E402
from memory_reflection import (  # noqa: E402
    REFLECTED_TAG,
    CandidateRecord,
    Record,
    ReflectionEntry,
    ReflectionError,
    ReflectionReport,
    default_extractor,
    reflect,
)

T0 = 1_700_000_000.0
T1 = T0 + 3600.0


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


class FixedClock:
    """A pinned clock: any zero-argument callable returning POSIX seconds."""

    def __init__(self, value: float):
        self.value = value

    def __call__(self) -> float:
        return self.value


def obs(key, value, *, subject=None, timestamp=None, content=None,
        salience=None, valence=None):
    """One structured observation as an episode carries it."""
    item = {"key": key, "value": value}
    if subject is not None:
        item["subject"] = subject
    if timestamp is not None:
        item["timestamp"] = timestamp
    if content is not None:
        item["content"] = content
    if salience is not None:
        item["salience"] = salience
    if valence is not None:
        item["valence"] = valence
    return item


def episode(id_, observations):
    return {"id": id_, "observations": observations}


def current(key, value, *, subject=None, timestamp=None, episode_ids=(),
            content=None, record_id=None, deprecated=False, superseded_by=None,
            invalid_at=None, salience=None, valence=None):
    """One current durable record, as a host hands reflection its state."""
    item = {"key": key, "value": value}
    if subject is not None:
        item["subject"] = subject
    if timestamp is not None:
        item["timestamp"] = timestamp
    if episode_ids:
        item["episode_ids"] = list(episode_ids)
    if content is not None:
        item["content"] = content
    if record_id is not None:
        item["id"] = record_id
    if deprecated:
        item["deprecated"] = True
    if superseded_by is not None:
        item["superseded_by"] = superseded_by
    if invalid_at is not None:
        item["invalid_at"] = invalid_at
    if salience is not None:
        item["salience"] = salience
    if valence is not None:
        item["valence"] = valence
    return item


def field(record, name, default=None):
    """One field of a record, whether it is a mapping or a ``Record``."""
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def apply_report(records, report):
    """What a host does with a report: close superseded, merge, promote.

    Test-local simulation of the persistence step; reflection itself is pure
    and the host owns the writes through the memory manager.
    """
    out = list(records)
    for entry in report.superseded:
        for index, record in enumerate(out):
            if field(record, "key") == entry.key and not field(record, "deprecated"):
                out[index] = entry.superseded
                break
        out.append(entry.record)
    for entry in report.merged:
        for index, record in enumerate(out):
            if field(record, "key") == entry.key and not field(record, "deprecated"):
                out[index] = entry.record
                break
    for entry in report.promoted:
        out.append(entry.record)
    return out


# --- default extraction ------------------------------------------------------


def test_default_extractor_derives_candidates_from_structured_observations():
    episodes = [
        episode(
            "e1",
            [
                obs("model", "qwen", subject="inference", timestamp=iso(T0)),
                obs("cache", "redis", subject="inference", timestamp=iso(T1)),
            ],
        )
    ]
    report = reflect(episodes, [], now=T0)
    assert isinstance(report, ReflectionReport)
    assert len(report.promoted) == 2
    # Deterministic order: candidates resolve by key, so "cache" precedes "model".
    first, second = report.promoted
    assert (first.key, first.record.value) == ("cache", "redis")
    assert first.record.subject == "inference"
    assert first.record.timestamp == T1
    assert first.record.episode_ids == ("e1",)
    assert (second.key, second.record.value) == ("model", "qwen")
    assert second.record.timestamp == T0
    assert report.counts["promoted"] == 2


def test_flat_episode_mapping_is_extracted_as_one_observation():
    report = reflect([{"id": "e1", "key": "model", "value": "qwen"}], [], now=T0)
    assert len(report.promoted) == 1
    assert report.promoted[0].record.key == "model"
    assert report.promoted[0].record.value == "qwen"
    assert report.promoted[0].record.episode_ids == ("e1",)


def test_observation_episode_uses_its_own_id_as_key_and_provenance():
    trace = Observation(
        id="o1",
        title="trace",
        content="El usuario trabaja con Python.",
        source="run-1",
        valid_from=iso(T0),
    )
    report = reflect([trace], [], now=T0)
    assert len(report.promoted) == 1
    record = report.promoted[0].record
    assert report.promoted[0].key == "o1"
    assert record.value == "El usuario trabaja con Python."
    assert record.timestamp == T0
    assert record.episode_ids == ("o1",)


def test_default_extractor_returns_nothing_for_an_episode_without_structure():
    # Never guesses: an episode with no key/value fields yields no candidates.
    assert default_extractor({"id": "e1", "notes": "free text"}) == ()


# --- injectable extractor -----------------------------------------------------


def test_injectable_extractor_supplies_candidates_and_gets_episode_provenance():
    def extractor(item):
        # The host may extract via its own local model; it returns candidates
        # without episode ids and the pass stamps the originating episode.
        return [CandidateRecord(key="lang", value="rust", subject="project")]

    report = reflect([{"id": "x1"}], [], extractor=extractor, now=T0)
    assert len(report.promoted) == 1
    assert report.promoted[0].record.episode_ids == ("x1",)
    assert report.promoted[0].record.value == "rust"


def test_injectable_extractor_may_return_plain_mappings():
    def extractor(item):
        return [{"key": "lang", "value": "rust", "timestamp": T1}]

    report = reflect([{"id": "x1"}], [], extractor=extractor, now=T0)
    assert report.promoted[0].record.value == "rust"
    assert report.promoted[0].record.timestamp == T1


def test_injectable_extractor_returning_no_candidates_promotes_nothing():
    report = reflect([{"id": "x1"}], [], extractor=lambda item: (), now=T0)
    assert report.promoted == ()
    assert report.counts == {
        "promoted": 0,
        "merged": 0,
        "superseded": 0,
        "skipped": 0,
        "flagged": 0,
    }


# --- resolution: promote -------------------------------------------------------


def test_new_fact_is_promoted_when_no_current_record_shares_the_key():
    current_records = [current("cache", "redis", timestamp=T0, episode_ids=("e0",))]
    episodes = [episode("e1", [obs("model", "qwen", timestamp=T1)])]
    report = reflect(episodes, current_records, now=T1)
    assert len(report.promoted) == 1
    assert report.promoted[0].record.value == "qwen"
    assert report.merged == ()
    assert report.superseded == ()
    assert report.flagged == ()


# --- resolution: duplicate -----------------------------------------------------


@pytest.mark.parametrize("existing,candidate", [("Python", "PYTHON"), ("python", "Python")])
def test_duplicate_value_is_skipped_without_a_duplicate_record(existing, candidate):
    current_records = [current("lenguaje", existing, timestamp=T0, episode_ids=("e0",))]
    episodes = [episode("e1", [obs("lenguaje", candidate, timestamp=T1)])]
    report = reflect(episodes, current_records, now=T1)
    assert report.promoted == ()
    assert report.superseded == ()
    assert len(report.skipped) == 1
    assert report.skipped[0].reason == "duplicate"
    assert report.skipped[0].record is None


# --- resolution: complementary merge ------------------------------------------


def test_complementary_is_merged_preserving_both_facts():
    current_records = [
        current(
            "ruta",
            "/srv/alpha/config.py",
            subject="proyecto alpha",
            content="El proyecto Alpha usa la ruta /srv/alpha/config.py.",
            timestamp=T0,
            episode_ids=("e0",),
            record_id="r0",
        )
    ]
    episodes = [
        episode(
            "e1",
            [
                obs(
                    "ruta",
                    "/srv/beta/config.py",
                    subject="proyecto beta",
                    content="El proyecto Beta usa la ruta /srv/beta/config.py.",
                    timestamp=T1,
                )
            ],
        )
    ]
    report = reflect(episodes, current_records, now=T1)
    assert len(report.merged) == 1
    merged = report.merged[0].record
    # Both facts survive, deterministically ordered: the anchor record first.
    assert "El proyecto Alpha usa la ruta /srv/alpha/config.py." in merged.content
    assert "El proyecto Beta usa la ruta /srv/beta/config.py." in merged.content
    assert merged.value == "/srv/alpha/config.py"  # the anchor value is kept
    assert merged.record_id == "r0"  # the anchor identity is kept
    assert merged.episode_ids == ("e0", "e1")
    assert merged.timestamp == T0  # earliest timestamp wins
    assert report.promoted == ()
    assert report.superseded == ()


# --- resolution: temporal change and contradiction -> supersede ----------------


def test_temporal_change_supersedes_without_deleting_history():
    # §5.2's reference pair: a completed transition, never a contradiction.
    current_records = [
        current(
            "lenguaje",
            "Python",
            content="El usuario trabaja con Python.",
            timestamp=T0,
            episode_ids=("e0",),
            record_id="r0",
        )
    ]
    episodes = [
        episode(
            "e1",
            [
                obs(
                    "lenguaje",
                    "TypeScript",
                    content="El usuario ha migrado su proyecto a TypeScript.",
                    timestamp=T1,
                )
            ],
        )
    ]
    before = copy.deepcopy(current_records)
    report = reflect(episodes, current_records, now=T1)
    assert len(report.superseded) == 1
    entry = report.superseded[0]
    assert entry.record.value == "TypeScript"
    old = entry.superseded
    assert old.deprecated is True
    assert old.superseded_by == "lenguaje"  # names the new current record
    assert old.invalid_at == T1  # the new fact's instant closes the old window
    assert old.content == "El usuario trabaja con Python."  # history retained
    assert report.promoted == ()
    # Nothing was physically deleted: the input record is untouched.
    assert current_records == before
    assert current_records[0].get("deprecated") is not True


def test_contradiction_supersedes_too():
    # C1's exclusive quantifier: same subject, same slot, conflicting values.
    current_records = [
        current(
            "lenguaje",
            "Python",
            content="El usuario solo trabaja con Python.",
            timestamp=T0,
            episode_ids=("e0",),
        )
    ]
    episodes = [
        episode(
            "e1",
            [
                obs(
                    "lenguaje",
                    "TypeScript",
                    content="El usuario trabaja con TypeScript.",
                    timestamp=T1,
                )
            ],
        )
    ]
    report = reflect(episodes, current_records, now=T1)
    assert len(report.superseded) == 1
    assert report.superseded[0].record.value == "TypeScript"
    assert report.superseded[0].superseded.deprecated is True


def test_a_temporal_change_without_lexical_evidence_supersedes_when_later():
    # No verb the closed list knows: the lexical verdict is unknown, but the
    # dates alone order the pair, so the later fact supersedes.
    current_records = [current("model", "llama", timestamp=T0, episode_ids=("e0",))]
    episodes = [episode("e1", [obs("model", "qwen", timestamp=T1)])]
    report = reflect(episodes, current_records, now=T1)
    assert len(report.superseded) == 1
    assert report.superseded[0].record.value == "qwen"


# --- resolution: unknown -> flagged -------------------------------------------


def test_unknown_is_flagged_for_human_review_and_not_promoted():
    # A bare value difference with no change marker, no exclusivity and no
    # dates: contradiction's default is unknown, and reflection flags it.
    current_records = [
        current(
            "lenguaje",
            "Python",
            content="El usuario trabaja con Python.",
            timestamp=T0,
            episode_ids=("e0",),
        )
    ]
    episodes = [
        episode(
            "e1",
            [
                obs(
                    "lenguaje",
                    "TypeScript",
                    content="El usuario programa en TypeScript.",
                )
            ],
        )
    ]
    report = reflect(episodes, current_records, now=T1)
    assert report.flagged and len(report.flagged) == 1
    assert report.flagged[0].reason == "unknown"
    assert report.flagged[0].record is None  # never silently accepted as current
    assert report.promoted == ()
    assert report.superseded == ()
    assert report.merged == ()


def test_an_older_candidate_is_skipped_as_stale():
    current_records = [current("model", "qwen", timestamp=T1, episode_ids=("e0",))]
    episodes = [episode("old", [obs("model", "llama", timestamp=T0)])]
    report = reflect(episodes, current_records, now=T1)
    assert len(report.skipped) == 1
    assert report.skipped[0].reason == "stale"
    assert report.promoted == ()
    assert report.superseded == ()


# --- provenance, retention and untouched traces --------------------------------


def test_derived_records_carry_episode_provenance_and_round_trip():
    episodes = [episode("e1", [obs("model", "qwen", timestamp=T0)])]
    report = reflect(episodes, [], now=T0)
    record = report.promoted[0].record
    assert record.episode_ids == ("e1",)
    observation = record.to_observation()
    assert observation.id == "model"
    assert observation.title == "model"
    assert REFLECTED_TAG in observation.tags
    assert "e1" in observation.tags
    assert observation.valid_from == iso(T0)
    mapping = record.to_mapping()
    assert mapping["episode_ids"] == ["e1"]
    # The mapping is accepted back as current state: the pass recognises its
    # own provenance instead of duplicating the record.
    again = reflect(episodes, [mapping], now=T0)
    assert again.promoted == ()
    assert again.skipped[0].reason == "already-reflected"


def test_original_episodes_and_current_records_are_never_modified():
    episodes = [episode("e1", [obs("model", "qwen", subject="inf", timestamp=iso(T0))])]
    current_records = [current("cache", "redis", timestamp=T0, episode_ids=("e0",))]
    episodes_before = copy.deepcopy(episodes)
    current_before = copy.deepcopy(current_records)
    reflect(episodes, current_records, now=T1)
    assert episodes == episodes_before
    assert current_records == current_before


# --- idempotency ----------------------------------------------------------------


def test_reflecting_the_same_episodes_twice_is_idempotent():
    current_records = [
        current(
            "lenguaje",
            "Python",
            content="El usuario trabaja con Python.",
            timestamp=T0,
            episode_ids=("e0",),
            record_id="r0",
        )
    ]
    episodes = [
        episode(
            "e1",
            [
                obs(
                    "lenguaje",
                    "TypeScript",
                    content="El usuario ha migrado su proyecto a TypeScript.",
                    timestamp=T1,
                )
            ],
        )
    ]
    first = reflect(episodes, current_records, now=T1)
    assert len(first.superseded) == 1

    after_first = apply_report(current_records, first)
    second = reflect(episodes, after_first, now=T1)
    assert second.promoted == ()
    assert second.merged == ()
    assert second.superseded == ()  # no duplicate supersession
    assert second.skipped
    assert all(entry.reason == "already-reflected" for entry in second.skipped)
    # No duplicate derived records: the key holds exactly one current record.
    live = [r for r in after_first if not r.deprecated and r.key == "lenguaje"]
    assert len(live) == 1
    assert live[0].value == "TypeScript"


def test_the_same_episode_twice_in_one_pass_does_not_duplicate_a_record():
    episodes = [
        episode("e1", [obs("model", "qwen", timestamp=T0)]),
        episode("e1", [obs("model", "qwen", timestamp=T0)]),
    ]
    report = reflect(episodes, [], now=T0)
    assert len(report.promoted) == 1
    assert len(report.skipped) == 1
    assert report.skipped[0].reason == "already-reflected"


def test_same_key_candidates_resolve_oldest_first_within_one_pass():
    episodes = [
        episode("e2", [obs("model", "qwen", timestamp=T1)]),
        episode("e1", [obs("model", "llama", timestamp=T0)]),
    ]
    report = reflect(episodes, [], now=T1)
    # The older fact is promoted first; the newer one supersedes it in the
    # same pass, so the temporal evolution is visible in the report.
    assert len(report.promoted) == 1
    assert report.promoted[0].record.value == "llama"
    assert len(report.superseded) == 1
    assert report.superseded[0].record.value == "qwen"
    assert report.superseded[0].superseded.value == "llama"


# --- determinism ----------------------------------------------------------------


def test_the_report_does_not_depend_on_the_episode_order():
    episodes_a = [
        episode("e1", [obs("alpha", "one", timestamp=T0)]),
        episode("e2", [obs("beta", "two", timestamp=T1)]),
    ]
    episodes_b = list(reversed(episodes_a))
    first = reflect(episodes_a, [], now=T1)
    second = reflect(episodes_b, [], now=T1)
    assert first == second


# --- injectable instant / clock --------------------------------------------------


def test_an_untimestamped_record_is_stamped_with_the_reflection_instant():
    episodes = [episode("e1", [obs("model", "qwen")])]
    report = reflect(episodes, [], now=T0)
    assert report.promoted[0].record.timestamp == T0

    report_clock = reflect(episodes, [], now=FixedClock(T1))
    assert report_clock.promoted[0].record.timestamp == T1


def test_a_superseding_record_without_a_timestamp_is_stamped_with_the_instant():
    current_records = [
        current(
            "lenguaje",
            "Python",
            content="El usuario trabaja con Python.",
            timestamp=T0,
            episode_ids=("e0",),
        )
    ]
    # No timestamp on the candidate: the change marker still decides the pair,
    # and the reflection instant closes the old window.
    episodes = [
        episode(
            "e1",
            [obs("lenguaje", "TypeScript", content="El usuario ha migrado a TypeScript.")],
        )
    ]
    report = reflect(episodes, current_records, now=T1)
    assert len(report.superseded) == 1
    assert report.superseded[0].record.timestamp == T1
    assert report.superseded[0].superseded.invalid_at == T1


# --- validation ------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_extractor",
    ["not callable", 5, object()],
)
def test_reflect_rejects_a_non_callable_extractor(bad_extractor):
    with pytest.raises(ReflectionError):
        reflect([], [], extractor=bad_extractor)


@pytest.mark.parametrize("bad", [42, None])
def test_reflect_rejects_non_iterable_episodes_and_current_records(bad):
    with pytest.raises(ReflectionError):
        reflect(bad, [])
    with pytest.raises(ReflectionError):
        reflect([], bad)


@pytest.mark.parametrize(
    "bad_episode",
    [
        42,                                            # not a trace at all
        {"id": "e1", "key": "model"},                 # a key with no value
        {"id": "e1", "observations": "not-a-list"},   # malformed observations
        {"id": "e1", "observations": [{"key": "k", "value": "v", "timestamp": "nope"}]},
        Observation(id="", title="t", content="x"),   # blank id
        Observation(id="o1", title="t", content="  "),  # blank content
    ],
)
def test_reflect_rejects_malformed_episodes_loudly(bad_episode):
    with pytest.raises(ReflectionError):
        reflect([bad_episode], [], now=T0)


@pytest.mark.parametrize(
    "bad_record",
    [
        {"key": "k"},                    # no value or content
        {"value": "v"},                  # no key
        {"key": "  ", "value": "v"},     # blank key
        {"key": "k", "value": 5},        # non-string value
        42,                              # not a record
    ],
)
def test_reflect_rejects_malformed_current_records(bad_record):
    with pytest.raises(ReflectionError):
        reflect([], [bad_record], now=T0)


def test_an_extractor_returning_garbage_is_rejected():
    with pytest.raises(ReflectionError):
        reflect([{"id": "e1"}], [], extractor=lambda item: 42, now=T0)
    with pytest.raises(ReflectionError):
        reflect([{"id": "e1"}], [], extractor=lambda item: [42], now=T0)


# --- affective salience/valence metadata (T31, S1/S3/S5) --------------------


def test_candidate_and_record_default_affective_fields_to_zero():
    candidate = CandidateRecord(key="k", value="v")
    assert (candidate.salience, candidate.valence) == (0.0, 0.0)
    record = Record(key="k", value="v")
    assert (record.salience, record.valence) == (0.0, 0.0)
    # Appended after the existing fields: positional construction is preserved.
    positional = CandidateRecord("k", "v", None, None, None, ())
    assert (positional.salience, positional.valence) == (0.0, 0.0)
    positional_record = Record("k", "v", None, None, None, (), None, False, None, None)
    assert (positional_record.salience, positional_record.valence) == (0.0, 0.0)


def test_default_extractor_keeps_the_zero_defaults_when_episodes_carry_no_fields():
    candidates = default_extractor(episode("e1", [obs("k", "v")]))
    assert (candidates[0].salience, candidates[0].valence) == (0.0, 0.0)
    flat = default_extractor({"id": "e2", "key": "k", "value": "v"})
    assert (flat[0].salience, flat[0].valence) == (0.0, 0.0)


def test_default_extractor_carries_affective_fields_from_explicit_episode_fields():
    # The fields travel only through the episode's explicit structured fields,
    # validated like every other one -- never guessed out of unstructured text.
    candidates = default_extractor(
        episode("e1", [obs("k", "v", salience=0.75, valence=-0.25)])
    )
    assert (candidates[0].salience, candidates[0].valence) == (0.75, -0.25)
    flat = default_extractor(
        {"id": "e2", "key": "k", "value": "v", "salience": 0.5, "valence": 0.25}
    )
    assert (flat[0].salience, flat[0].valence) == (0.5, 0.25)


def test_observation_episode_carries_its_affective_metadata():
    trace = Observation(
        id="o1",
        title="trace",
        content="El usuario trabaja con Python.",
        source="run-1",
        valid_from=iso(T0),
        salience=0.8,
        valence=0.6,
    )
    report = reflect([trace], [], now=T0)
    record = report.promoted[0].record
    assert (record.salience, record.valence) == (0.8, 0.6)


def test_promoted_record_carries_candidate_affective_metadata_and_round_trips():
    def extractor(item):
        return [CandidateRecord(key="tone", value="warm", salience=0.75, valence=-0.25)]

    report = reflect([{"id": "e1"}], [], extractor=extractor, now=T0)
    record = report.promoted[0].record
    assert (record.salience, record.valence) == (0.75, -0.25)
    observation = record.to_observation()
    assert (observation.salience, observation.valence) == (0.75, -0.25)
    mapping = record.to_mapping()
    assert mapping["salience"] == 0.75
    assert mapping["valence"] == -0.25
    # The mapping is accepted back as current state with its metadata intact.
    again = reflect([{"id": "e2"}], [mapping], extractor=extractor, now=T1)
    # Same key and the candidate's episode ids differ, so the second pass
    # resolves against the carried record instead of duplicating provenance.
    assert again.promoted == () or again.promoted[0].record.salience == 0.75


def test_merge_aggregates_salience_as_max_and_valence_as_mean():
    current_records = [
        current(
            "ruta",
            "/srv/alpha/config.py",
            subject="proyecto alpha",
            content="El proyecto Alpha usa la ruta /srv/alpha/config.py.",
            timestamp=T0,
            episode_ids=("e0",),
            record_id="r0",
            salience=0.25,
            valence=-0.25,
        )
    ]
    episodes = [
        episode(
            "e1",
            [
                obs(
                    "ruta",
                    "/srv/beta/config.py",
                    subject="proyecto beta",
                    content="El proyecto Beta usa la ruta /srv/beta/config.py.",
                    timestamp=T1,
                    salience=0.75,
                    valence=0.5,
                )
            ],
        )
    ]
    report = reflect(episodes, current_records, now=T1)
    assert len(report.merged) == 1
    merged = report.merged[0].record
    assert merged.salience == 0.75  # max of the two contributing records
    assert merged.valence == (-0.25 + 0.5) / 2  # mean of the two valences
    assert merged.record_id == "r0"  # the anchor identity is still kept


def test_supersession_carries_candidate_values_and_the_old_record_keeps_its_own():
    current_records = [
        current(
            "lenguaje",
            "Python",
            content="El usuario trabaja con Python.",
            timestamp=T0,
            episode_ids=("e0",),
            salience=0.9,
            valence=0.5,
        )
    ]
    episodes = [
        episode(
            "e1",
            [
                obs(
                    "lenguaje",
                    "TypeScript",
                    content="El usuario ha migrado su proyecto a TypeScript.",
                    timestamp=T1,
                    salience=0.2,
                    valence=-0.5,
                )
            ],
        )
    ]
    report = reflect(episodes, current_records, now=T1)
    assert len(report.superseded) == 1
    entry = report.superseded[0]
    assert (entry.record.salience, entry.record.valence) == (0.2, -0.5)
    assert (entry.superseded.salience, entry.superseded.valence) == (0.9, 0.5)
    assert entry.superseded.deprecated is True


def test_a_current_record_mapping_without_affective_fields_defaults_to_zero():
    # PRESERVE: hosts that hand mappings without the fields keep the zero
    # defaults, and a merge over two such records aggregates zeros to zeros.
    current_records = [
        current(
            "ruta",
            "/srv/alpha/config.py",
            subject="proyecto alpha",
            content="El proyecto Alpha usa la ruta /srv/alpha/config.py.",
            timestamp=T0,
            episode_ids=("e0",),
            record_id="r0",
        )
    ]
    episodes = [
        episode(
            "e1",
            [
                obs(
                    "ruta",
                    "/srv/beta/config.py",
                    subject="proyecto beta",
                    content="El proyecto Beta usa la ruta /srv/beta/config.py.",
                    timestamp=T1,
                )
            ],
        )
    ]
    report = reflect(episodes, current_records, now=T1)
    assert len(report.merged) == 1
    merged = report.merged[0].record
    assert (merged.salience, merged.valence) == (0.0, 0.0)


@pytest.mark.parametrize(
    "bad",
    [1.5, -0.5, float("nan"), "0.5", True],
)
def test_candidate_affective_metadata_is_validated_loudly(bad):
    def extractor(item):
        return [CandidateRecord(key="k", value="v", salience=bad)]

    with pytest.raises(ReflectionError, match=r"candidate salience must be"):
        reflect([{"id": "e1"}], [], extractor=extractor, now=T0)


@pytest.mark.parametrize("bad", [1.5, -1.5, float("inf"), None])
def test_candidate_valence_is_validated_loudly(bad):
    def extractor(item):
        return [CandidateRecord(key="k", value="v", valence=bad)]

    with pytest.raises(ReflectionError, match=r"candidate valence must be"):
        reflect([{"id": "e1"}], [], extractor=extractor, now=T0)


def test_current_record_affective_metadata_is_validated_loudly():
    bad_record = current("k", "v", salience=5)
    with pytest.raises(ReflectionError, match=r"salience must be within"):
        reflect([], [bad_record], now=T0)
    bad_valence = current("k", "v", valence=2)
    with pytest.raises(ReflectionError, match=r"valence must be within"):
        reflect([], [bad_valence], now=T0)


def test_extractor_output_mappings_with_affective_fields_are_carried_and_validated():
    def extractor(item):
        return [{"key": "k", "value": "v", "salience": 0.6, "valence": -0.4}]

    report = reflect([{"id": "e1"}], [], extractor=extractor, now=T0)
    assert (report.promoted[0].record.salience, report.promoted[0].record.valence) == (0.6, -0.4)

    def bad_extractor(item):
        return [{"key": "k", "value": "v", "salience": "high"}]

    with pytest.raises(ReflectionError, match=r"candidate salience must be a finite number"):
        reflect([{"id": "e1"}], [], extractor=bad_extractor, now=T0)


# --- module hygiene and packaging ------------------------------------------------

FORBIDDEN_ROOTS = frozenset(
    {
        "openai",
        "anthropic",
        "requests",
        "httpx",
        "neo4j",
        "letta",
        "mem0",
        "zep",
        "graphiti",
        "engram",
        "gentle_engram",
        "torch",
        "sentence_transformers",
        "tiktoken",
    }
)


def test_import_pulls_no_external_driver_and_opens_no_socket():
    script = (
        "import socket\n"
        "def _no_socket(*args, **kwargs):\n"
        "    raise AssertionError('memory_reflection opened a socket')\n"
        "socket.socket = _no_socket\n"
        "socket.create_connection = _no_socket\n"
        "import sys\n"
        "before = set(sys.modules)\n"
        "import memory_reflection as m\n"
        "assert callable(m.reflect)\n"
        "assert callable(m.default_extractor)\n"
        "assert issubclass(m.ReflectionError, Exception)\n"
        "after = set(sys.modules)\n"
        "print('ok')\n"
        "print(','.join(sorted(after - before)))\n"
    )
    env = {"PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    lines = completed.stdout.splitlines()
    assert lines[0] == "ok"
    new_roots = {name.split(".")[0] for name in lines[1].split(",") if name}
    assert "memory_reflection" in new_roots
    assert new_roots.isdisjoint(FORBIDDEN_ROOTS)


def test_pyproject_registers_the_memory_reflection_module():
    with open(os.path.join(REPO, "pyproject.toml"), encoding="utf-8") as fh:
        content = fh.read()
    modules = content.split("py-modules = [", 1)[1].split("]", 1)[0]
    assert '"memory_reflection"' in modules
    assert '"memory_manager"' in modules  # the lifecycle owner it builds on stays
    assert "dependencies = []" in content  # the stdlib-only contract is unchanged