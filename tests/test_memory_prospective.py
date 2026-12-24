"""Focused contract tests for the prospective memory surface (T33, S6).

Spec: ``odd/tasks/brain-memory.md`` T33 (S6 prospective memory -- intentions
with time or event triggers, a ``due()`` query, an injectable clock, explicit
curation only; S2 zero dependency, inert by default).

Rules pinned here, through the public interface only:

* an ``Intention`` is a frozen dataclass with a closed trigger vocabulary
  (``"at"`` time / ``"event"`` name) and a closed status vocabulary
  (``"pending"``, ``"done"``, ``"cancelled"``); every field is validated loudly
  with an exact error message -- non-empty id/content, the trigger shape must
  match the kind, instants parse as timezone-aware ISO-8601, ``done`` carries
  ``completed_at``, nothing else carries it, and there is no silent coercion;
* the pure functions are tuple-in/tuple-out, never mutate their input, and
  order every result by one documented total order (time-triggered first by
  due instant, then event-triggered by created_at, ties by id), so two runs --
  or two insertion orders -- cannot disagree;
* ``due_intentions`` is the time surface: pending ``"at"`` intentions whose
  ``due_at <= now``, the boundary inclusive (exactly at now is due);
  ``trigger_event`` is the event surface: pending ``"event"`` intentions whose
  event name matches exactly -- the two surfaces are separate and documented;
* ``complete_intention`` stamps ``completed_at`` with the caller's ``now``
  verbatim and is idempotent: completing an already-done intention returns an
  equivalent tuple and preserves the original ``completed_at``;
  ``cancel_intention`` moves pending to cancelled without stamping
  ``completed_at`` and is idempotent; completing a cancelled intention and
  cancelling a done intention both refuse loudly; an unknown or duplicate id
  raises loudly;
* the clock is always injected: every time-aware function takes ``now`` as a
  timezone-aware ISO-8601 instant and no function reads the system time or the
  process environment;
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

import rhizoma.memory.memory_prospective as memory_prospective  # noqa: E402
from memory_prospective import (  # noqa: E402
    STATUSES,
    TRIGGER_KINDS,
    Intention,
    ProspectiveMemory,
    cancel_intention,
    complete_intention,
    due_intentions,
    pending_intentions,
    trigger_event,
    upcoming_intentions,
)

# The pinned instants the boundaries are measured against.
NOW = "2026-07-15T00:00:00+00:00"
PAST = "2026-07-01T00:00:00+00:00"
FUTURE = "2026-08-01T00:00:00+00:00"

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


def make(id="i1", content="do the thing", trigger_kind="at", **kwargs):
    """One intention with the pinned defaults; validation runs on construction."""
    return Intention(id=id, content=content, trigger_kind=trigger_kind, **kwargs)


def exact_error(fn, expected):
    """Assert *fn* raises ``ValueError`` with exactly *expected* as its text."""
    with pytest.raises(ValueError) as excinfo:
        fn()
    assert str(excinfo.value) == expected


# --- closed vocabularies -------------------------------------------------------


def test_vocabularies_are_closed_and_documented():
    assert TRIGGER_KINDS == ("at", "event")
    assert STATUSES == ("pending", "done", "cancelled")
    # The minimal valid intention of each kind and status.
    assert make(trigger_kind="at", due_at=NOW).trigger_kind == "at"
    assert make(trigger_kind="event", event="e").trigger_kind == "event"
    for status in STATUSES:
        kwargs = {"due_at": NOW, "status": status}
        if status == "done":
            kwargs["completed_at"] = NOW
        assert make(**kwargs).status == status


def test_trigger_kind_outside_the_closed_set_raises():
    exact_error(
        lambda: make(trigger_kind="later", due_at=NOW),
        "Intention trigger_kind must be 'at' or 'event', got 'later'",
    )
    exact_error(
        lambda: make(trigger_kind=None),
        "Intention trigger_kind must be 'at' or 'event', got None",
    )


def test_status_outside_the_closed_set_raises():
    exact_error(
        lambda: make(due_at=NOW, status="later"),
        "Intention status must be 'pending', 'done' or 'cancelled', got 'later'",
    )


# --- field validation: one exact message per rule -------------------------------

VALIDATION_CASES = [
    # identity and content
    (dict(id="", content="x", trigger_kind="at", due_at=NOW),
     "Intention id must be a non-empty string, got ''"),
    (dict(id="   ", content="x", trigger_kind="at", due_at=NOW),
     "Intention id must be a non-empty string, got '   '"),
    (dict(id=None, content="x", trigger_kind="at", due_at=NOW),
     "Intention id must be a non-empty string, got None"),
    (dict(id="i", content="", trigger_kind="at", due_at=NOW),
     "Intention content must be a non-empty string, got ''"),
    (dict(id="i", content=None, trigger_kind="at", due_at=NOW),
     "Intention content must be a non-empty string, got None"),
    # the 'at' trigger shape
    (dict(id="i", content="x", trigger_kind="at"),
     "Intention 'at' trigger needs a due_at instant, got None"),
    (dict(id="i", content="x", trigger_kind="at", due_at=NOW, event="e"),
     "Intention 'at' trigger must not carry an event, got 'e'"),
    (dict(id="i", content="x", trigger_kind="at", due_at="garbage"),
     "Intention due_at must be a timezone-aware ISO-8601 instant, got 'garbage'"),
    (dict(id="i", content="x", trigger_kind="at", due_at=123),
     "Intention due_at must be a timezone-aware ISO-8601 instant, got 123"),
    (dict(id="i", content="x", trigger_kind="at", due_at="2026-07-15T00:00:00"),
     "Intention due_at must be a timezone-aware ISO-8601 instant, got '2026-07-15T00:00:00'"),
    (dict(id="i", content="x", trigger_kind="at", due_at="2026-07-15"),
     "Intention due_at must be a timezone-aware ISO-8601 instant, got '2026-07-15'"),
    # the 'event' trigger shape
    (dict(id="i", content="x", trigger_kind="event"),
     "Intention 'event' trigger needs a non-empty event name, got None"),
    (dict(id="i", content="x", trigger_kind="event", event="  "),
     "Intention 'event' trigger needs a non-empty event name, got '  '"),
    (dict(id="i", content="x", trigger_kind="event", event=5),
     "Intention 'event' trigger needs a non-empty event name, got 5"),
    (dict(id="i", content="x", trigger_kind="event", event="e", due_at=PAST),
     "Intention 'event' trigger must not carry a due_at, got '2026-07-01T00:00:00+00:00'"),
    # status and completed_at invariants
    (dict(id="i", content="x", trigger_kind="at", due_at=NOW,
          status="done"),
     "Intention completed_at must be a timezone-aware ISO-8601 instant when "
     "status is 'done', got None"),
    (dict(id="i", content="x", trigger_kind="at", due_at=NOW,
          status="done", completed_at="garbage"),
     "Intention completed_at must be a timezone-aware ISO-8601 instant when "
     "status is 'done', got 'garbage'"),
    (dict(id="i", content="x", trigger_kind="at", due_at=NOW,
          completed_at=PAST),
     "Intention completed_at must be None unless status is 'done', got '2026-07-01T00:00:00+00:00'"),
    (dict(id="i", content="x", trigger_kind="at", due_at=NOW,
          status="cancelled", completed_at=PAST),
     "Intention completed_at must be None unless status is 'done', got '2026-07-01T00:00:00+00:00'"),
    # scope and created_at
    (dict(id="i", content="x", trigger_kind="at", due_at=NOW, scope=""),
     "Intention scope must be a non-empty string or None, got ''"),
    (dict(id="i", content="x", trigger_kind="at", due_at=NOW, scope=5),
     "Intention scope must be a non-empty string or None, got 5"),
    (dict(id="i", content="x", trigger_kind="at", due_at=NOW, created_at="yesterday"),
     "Intention created_at must be a timezone-aware ISO-8601 instant, got 'yesterday'"),
    (dict(id="i", content="x", trigger_kind="at", due_at=NOW, created_at=5),
     "Intention created_at must be a timezone-aware ISO-8601 instant, got 5"),
]


@pytest.mark.parametrize("kwargs,expected", VALIDATION_CASES)
def test_intention_validation_raises_the_exact_message(kwargs, expected):
    exact_error(lambda: Intention(**kwargs), expected)


def test_intention_is_frozen():
    intention = make(due_at=NOW)
    with pytest.raises(FrozenInstanceError):
        intention.id = "other"
    with pytest.raises(FrozenInstanceError):
        intention.status = "done"
    with pytest.raises(FrozenInstanceError):
        intention.completed_at = NOW


# --- the injectable clock: now is always validated ------------------------------


@pytest.mark.parametrize(
    "bad_now", ["garbage", None, 123, "2026-07-15T00:00:00", True, ""]
)
def test_now_must_be_a_timezone_aware_iso8601_instant(bad_now):
    exact_error(
        lambda: due_intentions((), now=bad_now),
        f"now must be a timezone-aware ISO-8601 instant, got {bad_now!r}",
    )
    exact_error(
        lambda: trigger_event((), "e", now=bad_now),
        f"now must be a timezone-aware ISO-8601 instant, got {bad_now!r}",
    )
    exact_error(
        lambda: upcoming_intentions((), now=bad_now),
        f"now must be a timezone-aware ISO-8601 instant, got {bad_now!r}",
    )
    exact_error(
        lambda: complete_intention((), "i", now=bad_now),
        f"now must be a timezone-aware ISO-8601 instant, got {bad_now!r}",
    )


def test_z_suffix_instant_is_accepted_and_compares_as_utc():
    # Python 3.11+'s fromisoformat accepts the 'Z' suffix; it is the same
    # instant as the offset form, so the inclusive boundary holds across forms.
    exact = make(id="z", due_at="2026-07-15T00:00:00Z")
    assert [i.id for i in due_intentions((exact,), now=NOW)] == ["z"]
    late = make(id="l", due_at="2026-07-15T00:00:01Z")
    assert due_intentions((late,), now=NOW) == ()


# --- due_intentions: the time surface -------------------------------------------


def test_due_intentions_boundary_is_inclusive():
    before = make(id="before", due_at="2026-07-14T23:59:59+00:00")
    exact = make(id="exact", due_at=NOW)
    after = make(id="after", due_at="2026-07-15T00:00:01+00:00")
    due = due_intentions((before, exact, after), now=NOW)
    # Ordered by due instant: the earliest due comes first, the exact boundary
    # is due (due_at <= now), the future one is not.
    assert [i.id for i in due] == ["before", "exact"]


def test_due_intentions_excludes_event_triggers_and_non_pending():
    event = make(id="ev", trigger_kind="event", event="e")
    done = make(id="done", due_at=PAST, status="done", completed_at=PAST)
    cancelled = make(id="cancelled", due_at=PAST, status="cancelled")
    assert due_intentions((event, done, cancelled), now=NOW) == ()


def test_due_intentions_order_is_total_regardless_of_insertion_order():
    a = make(id="a-first", due_at=PAST, created_at="2026-06-20T09:00:00+00:00")
    b = make(id="b-second", due_at=PAST, created_at="2026-06-22T09:00:00+00:00")
    c = make(id="c-later", due_at=NOW, created_at="2026-06-25T09:00:00+00:00")
    forward = due_intentions((a, b, c), now=NOW)
    backward = due_intentions((c, b, a), now=NOW)
    assert forward == backward
    # Equal due instants break by created_at, then by id.
    assert [i.id for i in forward] == ["a-first", "b-second", "c-later"]
    # A pure tie on due and created breaks by id alone.
    twin_a = make(id="twin-b", due_at=PAST, created_at="2026-06-20T09:00:00+00:00")
    twin_b = make(id="twin-a", due_at=PAST, created_at="2026-06-20T09:00:00+00:00")
    assert [i.id for i in due_intentions((twin_a, twin_b), now=NOW)] == [
        "twin-a",
        "twin-b",
    ]


# --- trigger_event: the event surface -------------------------------------------


def test_trigger_event_matches_exactly_and_only_pending():
    match = make(id="m", trigger_kind="event", event="deploy-freeze")
    other = make(id="o", trigger_kind="event", event="release-cut")
    done_event = make(
        id="de",
        trigger_kind="event",
        event="deploy-freeze",
        status="done",
        completed_at=PAST,
    )
    at_kind = make(id="a", due_at=PAST)
    result = trigger_event(
        (match, other, done_event, at_kind), "deploy-freeze", now=NOW
    )
    assert [i.id for i in result] == ["m"]


def test_trigger_event_matching_is_exact_string_equality():
    ev = make(id="m", trigger_kind="event", event="Deploy-Freeze")
    assert trigger_event((ev,), "deploy-freeze", now=NOW) == ()
    assert [i.id for i in trigger_event((ev,), "Deploy-Freeze", now=NOW)] == ["m"]


def test_due_and_trigger_are_separate_surfaces():
    # An event-triggered intention never appears in the time surface, and a
    # time-triggered one never appears in the event surface.
    event = make(id="ev", trigger_kind="event", event="e")
    at_kind = make(id="a", due_at=PAST)
    assert due_intentions((event,), now=NOW) == ()
    assert trigger_event((at_kind,), "e", now=NOW) == ()


def test_trigger_event_validates_its_event_name():
    exact_error(
        lambda: trigger_event((), "", now=NOW),
        "trigger_event needs a non-empty event name, got ''",
    )
    exact_error(
        lambda: trigger_event((), None, now=NOW),
        "trigger_event needs a non-empty event name, got None",
    )


def test_trigger_event_orders_by_created_at_then_id():
    later = make(id="z", trigger_kind="event", event="e",
                 created_at="2026-06-22T09:00:00+00:00")
    earlier = make(id="a", trigger_kind="event", event="e",
                   created_at="2026-06-20T09:00:00+00:00")
    no_stamp = make(id="m", trigger_kind="event", event="e")
    result = trigger_event((later, earlier, no_stamp), "e", now=NOW)
    # Missing created_at sorts first (earliest possible), then by stamp, then id.
    assert [i.id for i in result] == ["m", "a", "z"]


# --- complete_intention / cancel_intention: explicit curation --------------------


def test_complete_intention_stamps_now_verbatim():
    pending = make(id="p", due_at=FUTURE)
    result = complete_intention((pending,), "p", now=NOW)
    assert len(result) == 1
    assert result[0].status == "done"
    assert result[0].completed_at == NOW  # the caller's string, verbatim
    # The input is never mutated and the result is a new tuple.
    assert pending.status == "pending"
    assert pending.completed_at is None
    assert result is not (pending,)
    assert result[0] is not pending


def test_complete_intention_is_idempotent_and_preserves_completed_at():
    already = make(id="d", due_at=PAST, status="done",
                   completed_at="2026-06-15T12:00:00+00:00")
    first = complete_intention((already,), "d", now=NOW)
    # An equivalent tuple: the original stamp is preserved, not overwritten.
    assert first == (already,)
    assert first[0].completed_at == "2026-06-15T12:00:00+00:00"
    second = complete_intention(first, "d", now=NOW)
    assert second == first
    # Completing a pending intention twice: the second call keeps the first stamp.
    pending = make(id="p", due_at=FUTURE)
    fresh = complete_intention((pending,), "p", now=NOW)
    again = complete_intention(fresh, "p", now=NOW)
    assert again == fresh
    assert again[0].completed_at == NOW


def test_complete_intention_refuses_a_cancelled_intention():
    cancelled = make(id="c", due_at=PAST, status="cancelled")
    exact_error(
        lambda: complete_intention((cancelled,), "c", now=NOW),
        "complete_intention: intention 'c' is cancelled and cannot be completed",
    )


def test_cancel_intention_moves_pending_to_cancelled_without_stamping():
    pending = make(id="p", due_at=FUTURE)
    result = cancel_intention((pending,), "p", now=NOW)
    assert result[0].status == "cancelled"
    assert result[0].completed_at is None  # cancelling is not completing
    assert pending.status == "pending"
    # Idempotent: cancelling an already-cancelled intention is a no-op.
    again = cancel_intention(result, "p", now=NOW)
    assert again == result


def test_cancel_intention_refuses_a_done_intention():
    done = make(id="d", due_at=PAST, status="done", completed_at=PAST)
    exact_error(
        lambda: cancel_intention((done,), "d", now=NOW),
        "cancel_intention: intention 'd' is done and cannot be cancelled",
    )


def test_unknown_id_raises_loudly():
    intentions = (make(id="p", due_at=FUTURE),)
    exact_error(
        lambda: complete_intention(intentions, "nope", now=NOW),
        "complete_intention: unknown intention id 'nope'",
    )
    exact_error(
        lambda: cancel_intention(intentions, "nope", now=NOW),
        "cancel_intention: unknown intention id 'nope'",
    )
    exact_error(
        lambda: complete_intention(intentions, "", now=NOW),
        "complete_intention: intention_id must be a non-empty string, got ''",
    )


def test_duplicate_id_raises_loudly():
    dupes = (make(id="x", due_at=PAST), make(id="x", due_at=FUTURE))
    exact_error(
        lambda: complete_intention(dupes, "x", now=NOW),
        "complete_intention: duplicate intention id 'x'; "
        "intention ids must be unique",
    )
    exact_error(
        lambda: cancel_intention(dupes, "x", now=NOW),
        "cancel_intention: duplicate intention id 'x'; "
        "intention ids must be unique",
    )


# --- pending_intentions / upcoming_intentions ------------------------------------


def test_pending_and_upcoming():
    p1 = make(id="p1", due_at=FUTURE)
    p2 = make(id="p2", due_at=PAST)
    done = make(id="d", due_at=PAST, status="done", completed_at=PAST)
    cancelled = make(id="c", due_at=PAST, status="cancelled")
    event = make(id="ev", trigger_kind="event", event="e")
    pending = pending_intentions((p1, p2, done, cancelled, event))
    # The documented total order: time-triggered first by due instant, then
    # event-triggered by created_at/id.
    assert [i.id for i in pending] == ["p2", "p1", "ev"]
    # Upcoming: pending time-triggered with due_at strictly after now.
    upcoming = upcoming_intentions((p1, p2, done, cancelled, event), now=NOW)
    assert [i.id for i in upcoming] == ["p1"]


# --- input handling: iterables, containers, rejection ----------------------------


def test_functions_accept_lists_and_a_prospective_memory_container():
    i1 = make(id="a", due_at=PAST)
    i2 = make(id="b", due_at=FUTURE)
    mem = ProspectiveMemory((i1, i2))
    assert due_intentions([i1, i2], now=NOW) == due_intentions(mem, now=NOW)
    assert [i.id for i in due_intentions(mem, now=NOW)] == ["a"]
    assert trigger_event(mem, "e", now=NOW) == ()


def test_non_intention_elements_are_refused_loudly():
    good = make(id="a", due_at=PAST)
    exact_error(
        lambda: due_intentions((good, "not-an-intention"), now=NOW),
        "due_intentions needs Intention values, got str at position 1",
    )
    exact_error(
        lambda: due_intentions(42, now=NOW),
        "due_intentions needs an iterable of Intention, got 42",
    )


def test_empty_inputs():
    assert due_intentions((), now=NOW) == ()
    assert trigger_event((), "e", now=NOW) == ()
    assert pending_intentions(()) == ()
    assert upcoming_intentions((), now=NOW) == ()


def test_functions_never_mutate_their_input():
    i1 = make(id="a", due_at=PAST)
    i2 = make(id="b", due_at=FUTURE)
    i3 = make(id="c", trigger_kind="event", event="e")
    intentions = (i1, i2, i3)
    as_list = [i1, i2, i3]
    due_intentions(intentions, now=NOW)
    trigger_event(intentions, "e", now=NOW)
    complete_intention(intentions, "a", now=NOW)
    cancel_intention(intentions, "b", now=NOW)
    pending_intentions(intentions)
    upcoming_intentions(intentions, now=NOW)
    due_intentions(as_list, now=NOW)
    assert intentions == (i1, i2, i3)
    assert as_list == [i1, i2, i3]
    assert (i1.status, i2.status, i3.status) == ("pending", "pending", "pending")


# --- the ProspectiveMemory container ---------------------------------------------


def test_prospective_memory_container_is_immutable_and_curates_explicitly():
    mem = ProspectiveMemory()
    assert len(mem) == 0
    added = mem.add(make(id="x", due_at=PAST))
    # add returns a new container; the original is untouched.
    assert len(mem) == 0
    assert len(added) == 1
    assert added.due(now=NOW) == (added.intentions[0],)
    exact_error(
        lambda: added.add(make(id="x", due_at=FUTURE)),
        "duplicate intention id 'x'; intention ids must be unique",
    )
    exact_error(
        lambda: added.add("not-an-intention"),
        "add needs an Intention, got str",
    )
    completed = added.complete("x", now=NOW)
    assert completed.intentions[0].status == "done"
    assert completed.intentions[0].completed_at == NOW
    assert added.intentions[0].status == "pending"  # untouched
    cancelled = added.cancel("x", now=NOW)
    assert cancelled.intentions[0].status == "cancelled"
    # The constructor refuses duplicate ids too.
    exact_error(
        lambda: ProspectiveMemory(
            (make(id="x", due_at=PAST), make(id="x", due_at=FUTURE))
        ),
        "duplicate intention id 'x'; intention ids must be unique",
    )
    # The container's query surfaces delegate to the pure functions.
    assert added.pending() == (added.intentions[0],)
    assert added.upcoming(now=NOW) == ()
    assert added.triggered("e", now=NOW) == ()


# --- module hygiene and packaging (S2) --------------------------------------------


def test_module_is_stdlib_only_and_has_no_environment_knob():
    source = open(os.path.join(SRC, "rhizoma", "memory", "memory_prospective.py"), encoding="utf-8").read()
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


def test_import_pulls_no_external_driver_and_opens_no_socket():
    script = (
        "import socket\n"
        "def _no_socket(*args, **kwargs):\n"
        "    raise AssertionError('memory_prospective opened a socket')\n"
        "socket.socket = _no_socket\n"
        "socket.create_connection = _no_socket\n"
        "import sys\n"
        "before = set(sys.modules)\n"
        "import memory_prospective as m\n"
        "assert callable(m.due_intentions)\n"
        "assert callable(m.trigger_event)\n"
        "assert callable(m.complete_intention)\n"
        "assert callable(m.cancel_intention)\n"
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
    assert "memory_prospective" in new_roots
    assert new_roots.isdisjoint(FORBIDDEN_ROOTS)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All prospective memory tests passed.")