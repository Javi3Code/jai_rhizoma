"""Judged evaluation oracle contract (eval-oracle T1).

Preparation only: these tests pin the schema of ``bench/judged_scenarios.jsonl``
and the public behaviour of ``bench/judged_oracle.py`` (``load_scenarios`` and
``score``). They never run a bench, never call a model, and never claim a
measured quality result. Malformed records are refused loudly; only ``judged``
scenarios may be scored; ``needs_judgement`` records stay visible but excluded.
"""

import json
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(BENCH_DIR))

import judged_oracle  # noqa: E402  (path setup must run first)

SCENARIOS = BENCH_DIR / "judged_scenarios.jsonl"
CORPUS = BENCH_DIR / "corpus.jsonl"
QUERIES = BENCH_DIR / "queries.jsonl"

CLASSES = {"duplicate", "temporal", "contradiction", "abstention"}
STATUSES = {"judged", "needs_judgement"}
CLASS_FROM_QUERIES = {
    "duplicadas": "duplicate",
    "temporal": "temporal",
    "contradictorias": "contradiction",
    "abstention": "abstention",
}
SCORE_KEYS = {
    "id",
    "precision",
    "recall",
    "abstention_correct",
    "abstain_expected",
    "abstain_predicted",
}


def _record(**overrides):
    record = {
        "id": "judged-example",
        "query": "A query?",
        "class": "duplicate",
        "expected": {"relevant_ids": ["1"], "abstain": False},
        "rationale": "Fixture rationale.",
        "status": "judged",
    }
    record.update(overrides)
    return record


def _write_records(path, records):
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


# --- schema, uniqueness and class coverage ------------------------------------


def test_default_scenarios_cover_every_class_and_required_schema():
    scenarios = judged_oracle.load_scenarios()

    assert scenarios
    assert {scenario["class"] for scenario in scenarios} == CLASSES
    assert {scenario["status"] for scenario in scenarios} <= STATUSES

    ids = [scenario["id"] for scenario in scenarios]
    assert len(ids) == len(set(ids))
    for scenario in scenarios:
        assert isinstance(scenario["id"], str) and scenario["id"].startswith("judged-")
        assert isinstance(scenario["query"], str) and scenario["query"].strip()
        assert scenario["class"] in CLASSES
        assert isinstance(scenario["rationale"], str) and scenario["rationale"].strip()
        assert scenario["status"] in STATUSES
        expected = scenario["expected"]
        assert set(expected) == {"relevant_ids", "abstain"}
        assert isinstance(expected["abstain"], bool)
        assert isinstance(expected["relevant_ids"], list)
        assert all(
            isinstance(item, str) and item.strip() for item in expected["relevant_ids"]
        )


def test_seeded_scenarios_preserve_published_judged_queries_verbatim():
    scenarios = judged_oracle.load_scenarios()
    published = [
        json.loads(line)
        for line in QUERIES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    judged = [query for query in published if query["class"] in CLASS_FROM_QUERIES]
    assert len(judged) == 4

    for query in judged:
        matches = [scenario for scenario in scenarios if scenario["query"] == query["query"]]
        assert len(matches) == 1, f"missing seeded scenario for {query['query']!r}"
        scenario = matches[0]
        assert scenario["class"] == CLASS_FROM_QUERIES[query["class"]]
        assert scenario["expected"]["relevant_ids"] == [
            str(item) for item in query["relevant_ids"]
        ]
        assert scenario["expected"]["abstain"] is (query["class"] == "abstention")
        assert scenario["rationale"] == query["rationale"]
        assert scenario["status"] == "judged"


def test_judged_scenario_ids_are_disjoint_from_published_corpus_ids():
    corpus_ids = {
        str(json.loads(line)["id"])
        for line in CORPUS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    scenario_ids = {scenario["id"] for scenario in judged_oracle.load_scenarios()}
    assert scenario_ids.isdisjoint(corpus_ids)


def test_explicit_path_loads_validated_records(tmp_path):
    record = _record(id="judged-explicit")
    path = _write_records(tmp_path / "scenarios.jsonl", [record])

    assert judged_oracle.load_scenarios(path) == [record]


@pytest.mark.parametrize(
    "label, mutate, expected_fragment",
    [
        ("id not prefixed", lambda r: r.update(id="duplicate-1"), "judged-"),
        ("id empty", lambda r: r.update(id=""), "id"),
        ("query empty", lambda r: r.update(query="   "), "query"),
        ("class unknown", lambda r: r.update({"class": "other"}), "class"),
        ("status unknown", lambda r: r.update(status="ready"), "status"),
        ("rationale empty", lambda r: r.update(rationale=" "), "rationale"),
        ("missing rationale", lambda r: r.pop("rationale"), "rationale"),
        ("unknown key", lambda r: r.update(extra=True), "extra"),
        (
            "expected missing abstain",
            lambda r: r["expected"].pop("abstain"),
            "abstain",
        ),
        (
            "relevant_ids not a list",
            lambda r: r["expected"].update(relevant_ids="1"),
            "relevant_ids",
        ),
        (
            "relevant_ids item not a string",
            lambda r: r["expected"].update(relevant_ids=[1]),
            "relevant_ids",
        ),
        (
            "abstain not a bool",
            lambda r: r["expected"].update(abstain=0),
            "abstain",
        ),
        (
            "abstention without empty ids",
            lambda r: r.update(
                {"class": "abstention", "expected": {"relevant_ids": ["1"], "abstain": True}}
            ),
            "abstention",
        ),
        (
            "non-abstention without relevant ids",
            lambda r: r.update(
                {"class": "duplicate", "expected": {"relevant_ids": [], "abstain": False}}
            ),
            "relevant_ids",
        ),
    ],
)
def test_malformed_records_raise_clear_errors(tmp_path, label, mutate, expected_fragment):
    record = _record()
    mutate(record)
    path = _write_records(tmp_path / "scenarios.jsonl", [record])

    with pytest.raises(ValueError) as exc:
        judged_oracle.load_scenarios(path)
    assert expected_fragment.lower() in str(exc.value).lower(), label


def test_duplicate_scenario_ids_raise_clear_error(tmp_path):
    path = _write_records(
        tmp_path / "scenarios.jsonl",
        [_record(id="judged-repeat"), _record(id="judged-repeat")],
    )

    with pytest.raises(ValueError) as exc:
        judged_oracle.load_scenarios(path)
    message = str(exc.value).lower()
    assert "duplicate" in message
    assert "judged-repeat" in message


def test_invalid_json_and_non_object_lines_raise_clear_errors(tmp_path):
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        judged_oracle.load_scenarios(invalid)
    message = str(exc.value).lower()
    assert "line 1" in message
    assert "json" in message

    non_object = tmp_path / "non-object.jsonl"
    non_object.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        judged_oracle.load_scenarios(non_object)
    assert "line 1" in str(exc.value).lower()


# --- needs_judgement exclusion ------------------------------------------------


def test_needs_judgement_records_exist_and_are_excluded_from_scoring():
    scenarios = judged_oracle.load_scenarios()
    pending = [s for s in scenarios if s["status"] == "needs_judgement"]

    assert pending, "expected at least one unverifiable scenario marked needs_judgement"
    for scenario in pending:
        with pytest.raises(ValueError, match="needs_judgement"):
            judged_oracle.score(scenario, [])


def test_judged_records_are_scorable():
    scenario = next(
        s for s in judged_oracle.load_scenarios() if s["status"] == "judged"
    )
    result = judged_oracle.score(scenario, [])

    assert result["id"] == scenario["id"]
    assert set(result) == SCORE_KEYS


# --- scoring: graded relevance and abstention accuracy ------------------------


def test_score_reports_graded_precision_and_recall():
    scenario = _record(id="judged-relevance", expected={"relevant_ids": ["26", "29"], "abstain": False})

    one_of_two = judged_oracle.score(scenario, ["26"])
    assert one_of_two == {
        "id": "judged-relevance",
        "precision": 1.0,
        "recall": 0.5,
        "abstention_correct": True,
        "abstain_expected": False,
        "abstain_predicted": False,
    }

    both_with_noise = judged_oracle.score(scenario, ["26", "29", "1", "2"])
    assert both_with_noise["precision"] == 0.5
    assert both_with_noise["recall"] == 1.0
    assert both_with_noise["abstention_correct"] is True

    none_relevant = judged_oracle.score(scenario, ["1", "2"])
    assert none_relevant["precision"] == 0.0
    assert none_relevant["recall"] == 0.0
    assert none_relevant["abstention_correct"] is True

    empty = judged_oracle.score(scenario, [])
    assert empty["precision"] == 0.0
    assert empty["recall"] == 0.0
    assert empty["abstention_correct"] is False
    assert empty["abstain_predicted"] is True


def test_score_reports_abstention_accuracy():
    scenario = _record(
        id="judged-abstention",
        expected={"relevant_ids": [], "abstain": True},
        **{"class": "abstention"},
    )

    abstained = judged_oracle.score(scenario, [])
    assert abstained == {
        "id": "judged-abstention",
        "precision": 0.0,
        "recall": 0.0,
        "abstention_correct": True,
        "abstain_expected": True,
        "abstain_predicted": True,
    }

    answered = judged_oracle.score(scenario, ["1"])
    assert answered["precision"] == 0.0
    assert answered["recall"] == 0.0
    assert answered["abstention_correct"] is False
    assert answered["abstain_predicted"] is False


def test_score_is_deterministic():
    scenario = _record(id="judged-determinism", expected={"relevant_ids": ["1", "2"], "abstain": False})

    first = judged_oracle.score(scenario, ["2", "9", "1"])
    second = judged_oracle.score(scenario, ["2", "9", "1"])

    assert first == second
    assert first["precision"] == 2 / 3
    assert first["recall"] == 1.0
