"""Judged evaluation oracle for retrieval scenarios (eval-oracle T1).

Why this exists. ``bench/judged_scenarios.jsonl`` records scenarios with an
explicit judged outcome (relevant ids and whether the retrieval should abstain),
kept apart from the published 79-query benchmark file. This module loads and
validates those records and scores one retrieved ranking deterministically.

Contract:

* ``load_scenarios(path=None)`` reads one JSON object per line from ``path`` (by
  default ``bench/judged_scenarios.jsonl`` next to this module), validates every
  field, refuses malformed records and duplicate ids with a clear ``ValueError``,
  and returns the validated records in file order.
* ``score(scenario, retrieved_ids)`` returns a small deterministic dict:
  ``precision`` and ``recall`` against ``expected.relevant_ids`` plus
  ``abstention_correct`` (whether ``retrieved_ids`` being empty matched
  ``expected.abstain``), with the expected and predicted abstention booleans.
* Only ``status == "judged"`` scenarios may be scored. A ``needs_judgement``
  record is still loaded and visible, but scoring it raises ``ValueError`` so it
  is excluded from any measurement.

Conventions pinned by the tests: an empty ``relevant_ids`` list (an abstention
scenario) reports ``precision = 0.0`` and ``recall = 0.0``; the abstention
signal is carried by ``abstention_correct``. Retrieved ids are de-duplicated in
order, and integer ids are compared as strings so corpus ids and scenario ids
share one representation.

Preparation only: this module is stdlib-only, performs no network call, runs no
benchmark and stores nothing. It makes no quality claim.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, List, Optional

DEFAULT_SCENARIOS_PATH = Path(__file__).with_name("judged_scenarios.jsonl")

REQUIRED_KEYS = ("id", "query", "class", "expected", "rationale", "status")
EXPECTED_KEYS = ("relevant_ids", "abstain")
ALLOWED_CLASSES = ("duplicate", "temporal", "contradiction", "abstention")
ALLOWED_STATUSES = ("judged", "needs_judgement")
SCORABLE_STATUS = "judged"


def _validate_scenario(record: Any, where: str = "scenario") -> None:
    """Validate one scenario record in place; raise ``ValueError`` with context."""
    if not isinstance(record, dict):
        raise ValueError(
            f"{where}: expected a JSON object, got {type(record).__name__}"
        )

    missing = [key for key in REQUIRED_KEYS if key not in record]
    if missing:
        raise ValueError(f"{where}: missing required field(s): {', '.join(missing)}")
    extra = sorted(set(record) - set(REQUIRED_KEYS))
    if extra:
        raise ValueError(f"{where}: unexpected key(s): {', '.join(extra)}")

    scenario_id = record["id"]
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError(
            f"{where}: id must be a non-empty string, got {scenario_id!r}"
        )
    if not scenario_id.startswith("judged-"):
        raise ValueError(
            f"{where}: id {scenario_id!r} must start with 'judged-'"
        )

    query = record["query"]
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"{where}: query must be a non-empty string, got {query!r}")

    scenario_class = record["class"]
    if not isinstance(scenario_class, str) or scenario_class not in ALLOWED_CLASSES:
        raise ValueError(
            f"{where}: class must be one of {', '.join(ALLOWED_CLASSES)}, "
            f"got {scenario_class!r}"
        )

    rationale = record["rationale"]
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError(
            f"{where}: rationale must be a non-empty string, got {rationale!r}"
        )

    status = record["status"]
    if not isinstance(status, str) or status not in ALLOWED_STATUSES:
        raise ValueError(
            f"{where}: status must be one of {', '.join(ALLOWED_STATUSES)}, "
            f"got {status!r}"
        )

    expected = record["expected"]
    if not isinstance(expected, dict):
        raise ValueError(
            f"{where}: expected must be an object, got {type(expected).__name__}"
        )
    missing_expected = [key for key in EXPECTED_KEYS if key not in expected]
    if missing_expected:
        raise ValueError(
            f"{where}: expected is missing field(s): {', '.join(missing_expected)}"
        )
    extra_expected = sorted(set(expected) - set(EXPECTED_KEYS))
    if extra_expected:
        raise ValueError(
            f"{where}: expected has unexpected key(s): {', '.join(extra_expected)}"
        )

    relevant_ids = expected["relevant_ids"]
    if not isinstance(relevant_ids, list):
        raise ValueError(
            f"{where}: expected.relevant_ids must be a list of strings, "
            f"got {type(relevant_ids).__name__}"
        )
    for index, item in enumerate(relevant_ids):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"{where}: expected.relevant_ids[{index}] must be a non-empty "
                f"string, got {item!r}"
            )

    abstain = expected["abstain"]
    if not isinstance(abstain, bool):
        raise ValueError(
            f"{where}: expected.abstain must be a boolean, got {abstain!r}"
        )

    if scenario_class == "abstention":
        if not abstain or relevant_ids:
            raise ValueError(
                f"{where}: abstention scenario requires expected.abstain true and "
                "empty expected.relevant_ids"
            )
    else:
        if abstain:
            raise ValueError(
                f"{where}: non-abstention scenario must have expected.abstain false"
            )
        if not relevant_ids:
            raise ValueError(
                f"{where}: non-abstention scenario requires non-empty "
                "expected.relevant_ids"
            )


def load_scenarios(path: Optional[Any] = None) -> List[dict]:
    """Load, validate and return scenarios from a JSONL file, in file order."""
    scenario_path = DEFAULT_SCENARIOS_PATH if path is None else Path(path)
    try:
        text = scenario_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read scenarios file {scenario_path}: {exc}") from None

    records: List[dict] = []
    seen_ids = set()
    for line_number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            raise ValueError(f"line {line_number}: empty line is not a JSON object")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from None
        if not isinstance(parsed, dict):
            raise ValueError(
                f"line {line_number}: expected a JSON object, got "
                f"{type(parsed).__name__}"
            )
        _validate_scenario(parsed, where=f"line {line_number}")
        scenario_id = parsed["id"]
        if scenario_id in seen_ids:
            raise ValueError(
                f"line {line_number}: duplicate scenario id {scenario_id!r}"
            )
        seen_ids.add(scenario_id)
        records.append(parsed)
    return records


def _normalise_retrieved(retrieved_ids: Any) -> List[str]:
    """Validate and normalise retrieved ids: strings/ints, unique, in order."""
    if isinstance(retrieved_ids, (str, bytes)) or not isinstance(
        retrieved_ids, (list, tuple)
    ):
        raise ValueError(
            "retrieved_ids must be a list of ids, got "
            f"{type(retrieved_ids).__name__}"
        )
    normalised: List[str] = []
    seen = set()
    for index, item in enumerate(retrieved_ids):
        if isinstance(item, bool) or not isinstance(item, (str, int)):
            raise ValueError(
                f"retrieved_ids[{index}] must be a string or integer, got {item!r}"
            )
        token = str(item)
        if not token.strip():
            raise ValueError(
                f"retrieved_ids[{index}] must be non-empty, got {item!r}"
            )
        if token not in seen:
            seen.add(token)
            normalised.append(token)
    return normalised


def score(scenario: Any, retrieved_ids: Iterable[Any]) -> dict:
    """Score one retrieved ranking against a ``judged`` scenario.

    Returns a small deterministic dict with ``precision`` and ``recall`` against
    ``expected.relevant_ids`` and ``abstention_correct`` (whether predicting
    abstention exactly when the ranking is empty matches ``expected.abstain``).
    Raises ``ValueError`` for malformed scenarios, for ``needs_judgement``
    records and for malformed ``retrieved_ids``.
    """
    _validate_scenario(scenario, where="scenario")
    if scenario["status"] != SCORABLE_STATUS:
        raise ValueError(
            f"cannot score scenario {scenario['id']!r}: status "
            f"{scenario['status']!r} is not scorable; only {SCORABLE_STATUS!r} "
            "scenarios may be scored (needs_judgement is excluded)"
        )

    retrieved = _normalise_retrieved(retrieved_ids)
    expected = scenario["expected"]
    relevant = set(expected["relevant_ids"])
    hits = sum(1 for item in retrieved if item in relevant)

    if relevant:
        recall = hits / len(relevant)
        precision = hits / len(retrieved) if retrieved else 0.0
    else:
        recall = 0.0
        precision = 0.0

    predicted_abstain = len(retrieved) == 0
    expected_abstain = expected["abstain"]
    return {
        "id": scenario["id"],
        "precision": precision,
        "recall": recall,
        "abstention_correct": predicted_abstain == expected_abstain,
        "abstain_expected": expected_abstain,
        "abstain_predicted": predicted_abstain,
    }
