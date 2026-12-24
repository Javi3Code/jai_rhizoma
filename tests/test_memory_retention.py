"""Focused contract tests for the retention/forgetting surface (T35, S8).

Spec: ``odd/tasks/brain-memory.md`` T35 (S8 adaptive forgetting/retention --
append-only archival/validity, never physical deletion; depends on recency,
access count, salience and invalidation; S2 zero dependency, inert by default).

Rules pinned here, through the public interface only:

* a ``RetentionItem`` is a frozen dataclass with a non-empty ``id``/``content``,
  optional ``created_at``/``last_accessed_at`` instants, an ``access_count``
  (non-negative integer), a ``salience`` in ``[0.0, 1.0]``, an ``invalidated``
  flag, an optional ``archived_at`` instant and an optional ``scope``; every
  field is validated loudly with an exact error message and nothing is silently
  coerced;
* ``retention_score`` is an Ebbinghaus-style exponential decay from the last
  evidence instant (``last_accessed_at`` if present else ``created_at``),
  boosted by access count and salience, clamped to ``[0.0, 1.0]`; an
  invalidated item scores exactly 0.0; the score halves exactly at
  ``half_life_days``; a missing instant is handled deterministically (never
  raises) and a malformed instant is refused at construction;
* ``active_items``/``archived_items`` split by ``archived_at`` in one documented
  total order (id asc), so two insertion orders cannot disagree;
* ``classify_retention`` splits active items into retain (score >= threshold)
  and archive candidates (score < threshold) by score desc then id asc;
* ``archive_items`` is the forgetting mechanism and is append-only: it stamps
  ``archived_at`` on the given ids, preserves every other field verbatim, never
  drops an id, is idempotent (an already-archived id keeps its original
  ``archived_at``) and refuses an unknown id loudly;
* ``record_access`` bumps ``access_count`` by one and stamps
  ``last_accessed_at`` with the caller's ``now`` verbatim -- the
  retrieval-practice effect the retention formula reads;
* the clock is always injected: every time-aware call takes ``now`` as a
  timezone-aware ISO-8601 instant and no function reads the system time or the
  process environment;
* physical deletion is never performed anywhere in the module -- archival and
  validity are the only forgetting mechanisms (the repo's append-only/bitemporal
  rule);
* the module is stdlib-only, reads no environment knob and is registered in
  ``pyproject.toml`` ``py-modules`` (S2).
"""

import ast
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.memory.memory_retention as memory_retention  # noqa: E402
from memory_retention import (  # noqa: E402
    RetentionItem,
    active_items,
    archive_items,
    archived_items,
    classify_retention,
    record_access,
    retention_score,
)

# The pinned instants the decay boundaries are measured against.
NOW = "2026-07-15T00:00:00+00:00"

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


def make(id="r1", content="the memory", **kwargs):
    """One retention item with the pinned defaults; validation runs on construction."""
    return RetentionItem(id=id, content=content, **kwargs)


def exact_error(fn, expected):
    """Assert *fn* raises ``ValueError`` with exactly *expected* as its text."""
    with pytest.raises(ValueError) as excinfo:
        fn()
    assert str(excinfo.value) == expected


# --- RetentionItem: construction and validation ------------------------------------


def test_retention_item_is_frozen():
    item = make()
    with pytest.raises(FrozenInstanceError):
        item.content = "rewritten"
    with pytest.raises(FrozenInstanceError):
        item.access_count = 5
    with pytest.raises(FrozenInstanceError):
        item.archived_at = NOW


def test_retention_item_defaults_are_zero_salience_and_unseen():
    item = make()
    assert item.access_count == 0
    assert item.salience == 0.0
    assert item.invalidated is False
    assert item.archived_at is None
    assert item.created_at is None
    assert item.last_accessed_at is None
    assert item.scope is None


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (
            {"id": ""},
            "RetentionItem id must be a non-empty string, got ''",
        ),
        (
            {"id": "   "},
            "RetentionItem id must be a non-empty string, got '   '",
        ),
        (
            {"id": 5},
            "RetentionItem id must be a non-empty string, got 5",
        ),
        (
            {"content": ""},
            "RetentionItem content must be a non-empty string, got ''",
        ),
        (
            {"content": 5},
            "RetentionItem content must be a non-empty string, got 5",
        ),
        (
            {"created_at": "not-an-instant"},
            "RetentionItem created_at must be a timezone-aware ISO-8601 "
            "instant or None, got 'not-an-instant'",
        ),
        (
            {"created_at": "2026-07-15"},
            "RetentionItem created_at must be a timezone-aware ISO-8601 "
            "instant or None, got '2026-07-15'",
        ),
        (
            {"created_at": 5},
            "RetentionItem created_at must be a timezone-aware ISO-8601 "
            "instant or None, got 5",
        ),
        (
            {"last_accessed_at": "2026-07-15T00:00:00"},
            "RetentionItem last_accessed_at must be a timezone-aware "
            "ISO-8601 instant or None, got '2026-07-15T00:00:00'",
        ),
        (
            {"last_accessed_at": "yesterday"},
            "RetentionItem last_accessed_at must be a timezone-aware "
            "ISO-8601 instant or None, got 'yesterday'",
        ),
        (
            {"access_count": -1},
            "RetentionItem access_count must be a non-negative integer, got -1",
        ),
        (
            {"access_count": True},
            "RetentionItem access_count must be a non-negative integer, got True",
        ),
        (
            {"access_count": 1.5},
            "RetentionItem access_count must be a non-negative integer, got 1.5",
        ),
        (
            {"salience": float("nan")},
            "RetentionItem salience must be a finite number, got nan",
        ),
        (
            {"salience": float("inf")},
            "RetentionItem salience must be a finite number, got inf",
        ),
        (
            {"salience": True},
            "RetentionItem salience must be a finite number, got True",
        ),
        (
            {"salience": "0.5"},
            "RetentionItem salience must be a finite number, got '0.5'",
        ),
        (
            {"salience": -0.1},
            "RetentionItem salience must be within [0.0, 1.0], got -0.1",
        ),
        (
            {"salience": 1.1},
            "RetentionItem salience must be within [0.0, 1.0], got 1.1",
        ),
        (
            {"invalidated": "yes"},
            "RetentionItem invalidated must be a bool, got 'yes'",
        ),
        (
            {"invalidated": 1},
            "RetentionItem invalidated must be a bool, got 1",
        ),
        (
            {"archived_at": "last tuesday"},
            "RetentionItem archived_at must be a timezone-aware ISO-8601 "
            "instant or None, got 'last tuesday'",
        ),
        (
            {"scope": ""},
            "RetentionItem scope must be a non-empty string or None, got ''",
        ),
        (
            {"scope": 5},
            "RetentionItem scope must be a non-empty string or None, got 5",
        ),
    ],
)
def test_retention_item_validation_raises_the_exact_message(kwargs, expected):
    exact_error(lambda: make(**kwargs), expected)


def test_retention_item_accepts_the_full_field_set():
    item = make(
        id="r-full",
        content="a fully stated memory",
        created_at="2026-07-01T09:00:00+00:00",
        last_accessed_at="2026-07-14T12:00:00+00:00",
        access_count=3,
        salience=0.75,
        invalidated=False,
        archived_at=None,
        scope="team",
    )
    assert item.access_count == 3
    assert item.salience == 0.75
    assert item.scope == "team"


# --- retention_score: the decay surface --------------------------------------------


def test_score_halves_exactly_at_the_half_life():
    # 30 days before NOW, no boosts: the Ebbinghaus boundary.
    item = make(created_at="2026-06-15T00:00:00+00:00")
    assert abs(retention_score(item, now=NOW) - 0.5) < 1e-12
    # A custom half-life moves the boundary with it.
    item_half = make(created_at="2026-06-30T00:00:00+00:00")  # 15 days old
    assert abs(retention_score(item_half, now=NOW, half_life_days=15.0) - 0.5) < 1e-12


def test_score_is_monotonically_decreasing_with_age():
    young = make(created_at="2026-07-05T00:00:00+00:00")  # 10 days old
    middle = make(created_at="2026-06-25T00:00:00+00:00")  # 20 days old
    old = make(created_at="2026-06-15T00:00:00+00:00")  # 30 days old
    scores = [retention_score(item, now=NOW) for item in (young, middle, old)]
    assert scores[0] > scores[1] > scores[2], scores
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_score_is_monotonically_increasing_with_access_count():
    # Same aged evidence instant for all four (30 days: decay exactly 0.5, so
    # no boost saturates the clamp): the only difference is the access count,
    # the retrieval-practice effect.
    scores = [
        retention_score(make(access_count=n, created_at="2026-06-15T00:00:00+00:00"), now=NOW)
        for n in (0, 1, 2, 5)
    ]
    assert scores[0] < scores[1] < scores[2] < scores[3], scores


def test_score_is_monotonically_increasing_with_salience():
    # Same aged evidence instant: decay 0.5, salience boosts stay under 1.0.
    scores = [
        retention_score(
            make(salience=s, created_at="2026-06-15T00:00:00+00:00"), now=NOW
        )
        for s in (0.0, 0.25, 0.5, 1.0)
    ]
    assert scores[0] < scores[1] < scores[2] < scores[3], scores


def test_invalidated_item_scores_exactly_zero():
    item = make(
        created_at=NOW,  # maximally fresh
        salience=1.0,
        access_count=100,
        invalidated=True,
    )
    assert retention_score(item, now=NOW) == 0.0


def test_missing_instants_are_handled_deterministically_and_never_raise():
    # No evidence instant at all: the documented decay is 0.0 -- an unobserved
    # existence is forgotten -- and the boosts still apply on top of it.
    item = make()
    assert retention_score(item, now=NOW) == 0.0
    accessed = make(access_count=3)
    assert abs(retention_score(accessed, now=NOW) - 0.15) < 1e-12


def test_last_accessed_at_is_the_evidence_instant_when_present():
    # created_at fresh but last_accessed_at long past: the formula reads the
    # last evidence instant, not the creation one.
    item = make(
        created_at="2026-07-14T00:00:00+00:00",
        last_accessed_at="2026-06-15T00:00:00+00:00",  # 30 days old
    )
    assert abs(retention_score(item, now=NOW) - 0.5) < 1e-12


def test_future_evidence_instant_is_clamped_to_no_decay():
    item = make(created_at="2026-07-16T00:00:00+00:00")  # after NOW
    assert retention_score(item, now=NOW) == 1.0


def test_score_is_clamped_into_the_unit_interval():
    # A huge access count saturates at 1.0 ...
    saturated = make(access_count=10_000, created_at=NOW)
    assert retention_score(saturated, now=NOW) == 1.0
    # ... and a negative boost can never push the score below 0.0.
    negative = make(access_count=4, created_at="2026-07-05T00:00:00+00:00")
    assert retention_score(negative, now=NOW, access_boost=-0.5) == 0.0


def test_score_refuses_foreign_items_and_bad_knobs():
    exact_error(lambda: retention_score(5, now=NOW),
                 "retention_score needs a RetentionItem, got int")
    exact_error(lambda: retention_score(make(), now="not-an-instant"),
                 "now must be a timezone-aware ISO-8601 instant, got 'not-an-instant'")
    exact_error(lambda: retention_score(make(), now=NOW, half_life_days=0),
                 "retention_score half_life_days must be a positive finite "
                 "number, got 0")
    exact_error(lambda: retention_score(make(), now=NOW, half_life_days=True),
                 "retention_score half_life_days must be a positive finite "
                 "number, got True")
    exact_error(lambda: retention_score(make(), now=NOW, access_boost="0.1"),
                 "retention_score access_boost must be a finite number, got '0.1'")
    exact_error(lambda: retention_score(make(), now=NOW, salience_boost=float("nan")),
                 "retention_score salience_boost must be a finite number, got nan")


# --- active_items / archived_items ---------------------------------------------------


def test_active_and_archived_split_by_the_archived_at_stamp():
    fresh = make(id="b-active", created_at=NOW)
    archived = make(id="a-archived", archived_at="2026-07-01T00:00:00+00:00")
    other = make(id="c-active", created_at=NOW)
    items = (fresh, archived, other)
    assert [item.id for item in active_items(items)] == ["b-active", "c-active"]
    assert [item.id for item in archived_items(items)] == ["a-archived"]
    # The documented total order is id asc, so two insertion orders agree.
    assert active_items(tuple(reversed(items))) == active_items(items)
    assert archived_items(tuple(reversed(items))) == archived_items(items)


def test_active_and_archived_on_empty_input():
    assert active_items(()) == ()
    assert archived_items(()) == ()


def test_active_and_archived_refuse_foreign_elements():
    exact_error(lambda: active_items("not-an-iterable"),
                 "active_items needs an iterable of RetentionItem, "
                 "got 'not-an-iterable'")
    exact_error(lambda: active_items((make(), 5)),
                 "active_items needs RetentionItem values, got int at position 1")
    exact_error(lambda: archived_items((make(), "x")),
                 "archived_items needs RetentionItem values, got str at position 1")


# --- classify_retention ---------------------------------------------------------------


def test_classify_splits_by_the_threshold_with_an_inclusive_boundary():
    # Score exactly 0.5 at the default 30-day half-life: >= threshold retains.
    boundary = make(id="boundary", created_at="2026-06-15T00:00:00+00:00")
    retained, archive_candidates = classify_retention(
        (boundary,), now=NOW, threshold=0.5
    )
    assert [item.id for item in retained] == ["boundary"]
    assert archive_candidates == ()
    # One epsilon above the threshold and the same item is an archive candidate.
    retained, archive_candidates = classify_retention(
        (boundary,), now=NOW, threshold=0.5000001
    )
    assert retained == ()
    assert [item.id for item in archive_candidates] == ["boundary"]


def test_classify_is_deterministic_and_tie_breaks_by_id():
    first = make(id="zz-item", created_at="2026-06-15T00:00:00+00:00")
    second = make(id="aa-item", created_at="2026-06-15T00:00:00+00:00")
    # Identical evidence, access and salience: the scores tie, so the total
    # order (score desc, id asc) puts "aa-item" first regardless of input order.
    forward = classify_retention((first, second), now=NOW, threshold=0.0)
    reversed_ = classify_retention((second, first), now=NOW, threshold=0.0)
    assert forward == reversed_
    assert [item.id for item in forward[0]] == ["aa-item", "zz-item"]


def test_classify_excludes_archived_items_even_when_they_score_high():
    archived_high = make(
        id="archived-high",
        created_at=NOW,
        salience=1.0,
        archived_at="2026-07-01T00:00:00+00:00",
    )
    active_low = make(id="active-low", created_at="2026-01-20T09:00:00+00:00")
    retained, archive_candidates = classify_retention(
        (archived_high, active_low), now=NOW, threshold=0.5
    )
    assert [item.id for item in retained] == []
    assert [item.id for item in archive_candidates] == ["active-low"]


def test_classify_on_empty_input_and_bad_threshold():
    assert classify_retention((), now=NOW, threshold=0.5) == ((), ())
    exact_error(lambda: classify_retention((make(),), now=NOW, threshold=1.5),
                 "classify_retention threshold must be a finite number within "
                 "[0.0, 1.0], got 1.5")
    exact_error(lambda: classify_retention((make(),), now=NOW, threshold=True),
                 "classify_retention threshold must be a finite number within "
                 "[0.0, 1.0], got True")


# --- archive_items: the append-only forgetting mechanism --------------------------------


def test_archive_items_stamps_the_ids_and_preserves_everything_else():
    a = make(id="a", content="memory a", created_at="2026-01-20T09:00:00+00:00",
             access_count=2, salience=0.4)
    b = make(id="b", content="memory b", created_at="2026-06-01T09:00:00+00:00",
             invalidated=True)
    archived = archive_items((a, b), ("b",), now=NOW)
    by_id = {item.id: item for item in archived}
    # Append-only: no id dropped, every other field verbatim, only the stamp new.
    assert [item.id for item in archived] == ["a", "b"]
    assert by_id["a"] == a
    assert by_id["b"].archived_at == NOW
    assert by_id["b"].content == "memory b"
    assert by_id["b"].created_at == "2026-06-01T09:00:00+00:00"
    assert by_id["b"].access_count == 0
    assert by_id["b"].salience == 0.0
    assert by_id["b"].invalidated is True
    # The input tuple is never mutated.
    assert b.archived_at is None


def test_archive_items_is_idempotent_and_keeps_the_original_stamp():
    a = make(id="a", archived_at="2026-07-01T00:00:00+00:00")
    first = archive_items((a,), ("a",), now=NOW)
    second = archive_items(first, ("a",), now="2026-07-16T00:00:00+00:00")
    assert second == first
    assert second[0].archived_at == "2026-07-01T00:00:00+00:00"


def test_archive_items_with_no_ids_is_a_no_op():
    items = (make(id="a"), make(id="b"))
    assert archive_items(items, (), now=NOW) == items


def test_archive_items_refuses_unknown_ids_and_bad_shapes():
    items = (make(id="a"),)
    exact_error(lambda: archive_items(items, ("zz",), now=NOW),
                 "archive_items: unknown item id 'zz'")
    exact_error(lambda: archive_items(items, "", now=NOW),
                 "archive_items ids must be a tuple of non-empty strings, got ''")
    exact_error(lambda: archive_items(items, ["a"], now=NOW),
                 "archive_items ids must be a tuple of non-empty strings, "
                 "got ['a']")
    exact_error(lambda: archive_items(items, ("",), now=NOW),
                 "archive_items ids must be a tuple of non-empty strings, "
                 "got ('',)")
    exact_error(lambda: archive_items(items, ("a",), now="not-an-instant"),
                 "now must be a timezone-aware ISO-8601 instant, got 'not-an-instant'")


def test_archive_items_refuses_an_ambiguous_input_id():
    duplicate = make(id="dup", created_at=NOW)
    twin = make(id="dup", created_at="2026-06-01T00:00:00+00:00")
    exact_error(lambda: archive_items((duplicate, twin), ("dup",), now=NOW),
                 "archive_items: duplicate item id 'dup'; item ids must be unique")


# --- record_access: the retrieval-practice effect ----------------------------------------


def test_record_access_bumps_the_counter_and_stamps_now():
    a = make(id="a", access_count=2, created_at="2026-01-20T09:00:00+00:00")
    b = make(id="b")
    after = record_access((a, b), "a", now=NOW)
    by_id = {item.id: item for item in after}
    assert by_id["a"].access_count == 3
    assert by_id["a"].last_accessed_at == NOW
    assert by_id["b"] == b
    # The input tuple is never mutated.
    assert a.access_count == 2
    assert a.last_accessed_at is None


def test_record_access_feeds_the_retention_formula():
    # Long unused and old: a low score ...
    item = make(id="a", created_at="2026-01-20T09:00:00+00:00")
    before = retention_score(item, now=NOW)
    # ... one access at NOW lifts the evidence instant and the score.
    after = record_access((item,), "a", now=NOW)[0]
    assert retention_score(after, now=NOW) > before


def test_record_access_refuses_unknown_and_ambiguous_ids():
    items = (make(id="a"),)
    exact_error(lambda: record_access(items, "zz", now=NOW),
                 "record_access: unknown item id 'zz'")
    exact_error(lambda: record_access(items, 5, now=NOW),
                 "record_access: item_id must be a non-empty string, got 5")
    duplicate = make(id="dup", created_at=NOW)
    twin = make(id="dup", created_at="2026-06-01T00:00:00+00:00")
    exact_error(lambda: record_access((duplicate, twin), "dup", now=NOW),
                 "record_access: duplicate item id 'dup'; item ids must be unique")
    exact_error(lambda: record_access(items, "a", now="not-an-instant"),
                 "now must be a timezone-aware ISO-8601 instant, got 'not-an-instant'")


def test_record_access_on_empty_input():
    exact_error(lambda: record_access((), "a", now=NOW),
                 "record_access: unknown item id 'a'")


# --- module hygiene and packaging (S2) ---------------------------------------------------


def test_module_is_stdlib_only_and_has_no_environment_knob():
    source = open(os.path.join(SRC, "rhizoma", "memory", "memory_retention.py"), encoding="utf-8").read()
    tree = ast.parse(source)
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= set(sys.stdlib_module_names), (
        f"non-stdlib import roots: {sorted(roots - set(sys.stdlib_module_names))}"
    )
    # Inert by default: no environment knob exists, unset or otherwise.
    assert "os.environ" not in source
    assert "getenv" not in source


def test_module_never_deletes_and_documents_the_archival_rule():
    # The forgetting mechanism is archival only: the module's own docstring
    # must state the rule, and no function may remove or drop an item.
    docstring = memory_retention.__doc__ or ""
    assert "never" in docstring.lower() and "delet" in docstring.lower()
    source = open(os.path.join(SRC, "rhizoma", "memory", "memory_retention.py"), encoding="utf-8").read()
    for forbidden in ("os.remove", "os.unlink", "shutil", ".pop(", "del "):
        assert forbidden not in source, f"the module must not delete: {forbidden}"


def test_import_pulls_no_external_driver_and_opens_no_socket():
    script = (
        "import socket\n"
        "def _no_socket(*args, **kwargs):\n"
        "    raise AssertionError('memory_retention opened a socket')\n"
        "socket.socket = _no_socket\n"
        "socket.create_connection = _no_socket\n"
        "import sys\n"
        "before = set(sys.modules)\n"
        "import memory_retention as m\n"
        "assert callable(m.retention_score)\n"
        "assert callable(m.classify_retention)\n"
        "assert callable(m.archive_items)\n"
        "assert callable(m.record_access)\n"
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
    assert "memory_retention" in new_roots
    assert new_roots.isdisjoint(FORBIDDEN_ROOTS)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All retention memory tests passed.")