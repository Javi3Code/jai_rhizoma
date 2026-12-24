"""Focused contract tests for the procedural memory surface (T34, S7).

Spec: ``odd/tasks/brain-memory.md`` T34 (S7 procedural memory -- procedure
records with ordered steps and success feedback, deterministic, explicit
curation only; S2 zero dependency, inert by default).

Rules pinned here, through the public interface only:

* a ``Step`` is a frozen dataclass with an explicit integer ``order`` (the
  step's position inside its procedure), a non-empty ``instruction`` and an
  optional non-empty ``tool`` name; a ``Procedure`` is a frozen dataclass with
  a non-empty ``id``/``name``, a non-empty tuple of ``Step`` with unique
  ``order`` values, optional tags, ``created_at``, and the success-feedback
  counters ``successes``/``failures`` (non-negative integers) plus the optional
  ``last_outcome_at`` instant; every field is validated loudly with an exact
  error message and nothing is silently coerced;
* the pure functions are tuple-in/tuple-out, never mutate their input, and
  order every result by one documented total order (keyword overlap count
  desc, then success_rate desc, then id asc), so two runs -- or two insertion
  orders -- cannot disagree;
* ``record_outcome`` bumps exactly one counter by one and stamps
  ``last_outcome_at`` with the caller's ``now`` verbatim; it is not
  idempotent -- every call is one trial -- and an unknown or duplicate id
  raises loudly naming the id;
* ``success_rate`` is 0.0 with no trials and successes/(successes+failures)
  otherwise;
* ``rank_procedures`` matches on keyword overlap over name/tags/step
  instructions with the bench keyword baseline's tokenisation convention
  (lowercase ``[a-z0-9_]+`` tokens minus a small stopword list), ``query=None``
  ranks purely by the tie-breaks, and ``limit`` truncates;
* the clock is always injected: every time-aware call takes ``now`` as a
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

import rhizoma.memory.memory_procedural as memory_procedural  # noqa: E402
from memory_procedural import (  # noqa: E402
    Procedure,
    ProcedureMemory,
    Step,
    rank_procedures,
    record_outcome,
    success_rate,
)

# The pinned instants the boundaries are measured against.
NOW = "2026-07-15T00:00:00+00:00"
PAST = "2026-07-01T00:00:00+00:00"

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


def make_step(order=1, instruction="do the thing", **kwargs):
    """One step with the pinned defaults; validation runs on construction."""
    return Step(order=order, instruction=instruction, **kwargs)


def make(id="p1", name="the procedure", steps=None, **kwargs):
    """One procedure with the pinned defaults; validation runs on construction."""
    if steps is None:
        steps = (make_step(),)
    return Procedure(id=id, name=name, steps=steps, **kwargs)


def exact_error(fn, expected):
    """Assert *fn* raises ``ValueError`` with exactly *expected* as its text."""
    with pytest.raises(ValueError) as excinfo:
        fn()
    assert str(excinfo.value) == expected


# --- Step: construction and validation -------------------------------------------


def test_step_is_frozen():
    step = make_step()
    with pytest.raises(FrozenInstanceError):
        step.order = 2
    with pytest.raises(FrozenInstanceError):
        step.instruction = "other"
    with pytest.raises(FrozenInstanceError):
        step.tool = "x"


STEP_VALIDATION_CASES = [
    # order: an integer, not a bool and not anything else
    (dict(order=True, instruction="x"),
     "Step order must be an integer, got True"),
    (dict(order="1", instruction="x"),
     "Step order must be an integer, got '1'"),
    (dict(order=None, instruction="x"),
     "Step order must be an integer, got None"),
    (dict(order=1.5, instruction="x"),
     "Step order must be an integer, got 1.5"),
    # instruction: a non-empty string
    (dict(order=1, instruction=""),
     "Step instruction must be a non-empty string, got ''"),
    (dict(order=1, instruction="   "),
     "Step instruction must be a non-empty string, got '   '"),
    (dict(order=1, instruction=None),
     "Step instruction must be a non-empty string, got None"),
    # tool: a non-empty string or None
    (dict(order=1, instruction="x", tool=""),
     "Step tool must be a non-empty string or None, got ''"),
    (dict(order=1, instruction="x", tool=5),
     "Step tool must be a non-empty string or None, got 5"),
]


@pytest.mark.parametrize("kwargs,expected", STEP_VALIDATION_CASES)
def test_step_validation_raises_the_exact_message(kwargs, expected):
    exact_error(lambda: Step(**kwargs), expected)


def test_step_accepts_a_tool_name():
    step = make_step(tool="git")
    assert step.tool == "git"
    assert make_step().tool is None


# --- Procedure: construction and validation ----------------------------------------


def test_procedure_is_frozen():
    procedure = make()
    with pytest.raises(FrozenInstanceError):
        procedure.id = "other"
    with pytest.raises(FrozenInstanceError):
        procedure.successes = 5


VALIDATION_CASES = [
    # identity and name
    (dict(id="", name="x"),
     "Procedure id must be a non-empty string, got ''"),
    (dict(id=None, name="x"),
     "Procedure id must be a non-empty string, got None"),
    (dict(id="p", name=""),
     "Procedure name must be a non-empty string, got ''"),
    (dict(id="p", name="   "),
     "Procedure name must be a non-empty string, got '   '"),
    (dict(id="p", name=None),
     "Procedure name must be a non-empty string, got None"),
    # steps: a non-empty tuple of Step with unique order values
    (dict(id="p", name="x", steps=[]),
     "Procedure steps must be a non-empty tuple of Step, got []"),
    (dict(id="p", name="x", steps=42),
     "Procedure steps must be a non-empty tuple of Step, got 42"),
    (dict(id="p", name="x", steps=None),
     "Procedure steps must be a non-empty tuple of Step, got None"),
    (dict(id="p", name="x", steps=(make_step(), "not-a-step")),
     "Procedure steps must be Step values, got str at position 1"),
    (dict(id="p", name="x",
          steps=(make_step(order=1), make_step(order=1, instruction="again"))),
     "Procedure steps must have unique order values, got duplicate order 1"),
    # tags: a tuple of non-empty strings
    (dict(id="p", name="x", tags="deploy"),
     "Procedure tags must be a tuple of non-empty strings, got 'deploy'"),
    (dict(id="p", name="x", tags=["deploy"]),
     "Procedure tags must be a tuple of non-empty strings, got ['deploy']"),
    (dict(id="p", name="x", tags=("deploy", "")),
     "Procedure tags must be a tuple of non-empty strings, got ('deploy', '')"),
    # created_at
    (dict(id="p", name="x", created_at="yesterday"),
     "Procedure created_at must be a timezone-aware ISO-8601 instant, "
     "got 'yesterday'"),
    (dict(id="p", name="x", created_at="2026-07-15T00:00:00"),
     "Procedure created_at must be a timezone-aware ISO-8601 instant, "
     "got '2026-07-15T00:00:00'"),
    (dict(id="p", name="x", created_at=5),
     "Procedure created_at must be a timezone-aware ISO-8601 instant, got 5"),
    # the success-feedback counters: non-negative integers, not bools
    (dict(id="p", name="x", successes=-1),
     "Procedure successes must be a non-negative integer, got -1"),
    (dict(id="p", name="x", successes=True),
     "Procedure successes must be a non-negative integer, got True"),
    (dict(id="p", name="x", successes=1.5),
     "Procedure successes must be a non-negative integer, got 1.5"),
    (dict(id="p", name="x", failures=-2),
     "Procedure failures must be a non-negative integer, got -2"),
    # last_outcome_at
    (dict(id="p", name="x", last_outcome_at="garbage"),
     "Procedure last_outcome_at must be a timezone-aware ISO-8601 instant, "
     "got 'garbage'"),
    (dict(id="p", name="x", last_outcome_at="2026-07-15"),
     "Procedure last_outcome_at must be a timezone-aware ISO-8601 instant, "
     "got '2026-07-15'"),
]


@pytest.mark.parametrize("kwargs,expected", VALIDATION_CASES)
def test_procedure_validation_raises_the_exact_message(kwargs, expected):
    # Every case starts from one valid step; cases that name ``steps`` override it.
    kwargs = {"steps": (make_step(),), **kwargs}
    exact_error(lambda: Procedure(**kwargs), expected)


def test_procedure_defaults_are_no_trials_and_no_stamps():
    procedure = make()
    assert procedure.tags == ()
    assert procedure.created_at is None
    assert (procedure.successes, procedure.failures) == (0, 0)
    assert procedure.last_outcome_at is None


def test_procedure_steps_keep_their_given_tuple_order():
    # The documented approach: ``order`` is an explicit per-step field, not a
    # position derived from the tuple -- construction validates uniqueness and
    # never reorders, so the tuple the caller wrote is the tuple that ships.
    steps = (make_step(order=2, instruction="second"),
             make_step(order=1, instruction="first"))
    procedure = make(steps=steps)
    assert procedure.steps == steps


# --- record_outcome: the success-feedback surface ------------------------------------


def test_record_outcome_success_bumps_exactly_one_and_stamps_now():
    procedure = make(id="p", successes=3, failures=1)
    result = record_outcome((procedure,), "p", success=True, now=NOW)
    assert len(result) == 1
    assert result[0].successes == 4
    assert result[0].failures == 1  # untouched
    assert result[0].last_outcome_at == NOW  # the caller's string, verbatim
    # The input is never mutated and the result is a new tuple.
    assert procedure.successes == 3
    assert procedure.failures == 1
    assert procedure.last_outcome_at is None
    assert result is not (procedure,)
    assert result[0] is not procedure


def test_record_outcome_failure_bumps_failures_only():
    procedure = make(id="p", successes=3, failures=1)
    result = record_outcome((procedure,), "p", success=False, now=NOW)
    assert result[0].failures == 2
    assert result[0].successes == 3
    assert result[0].last_outcome_at == NOW


def test_record_outcome_is_not_idempotent_every_call_is_one_trial():
    procedure = make(id="p")
    once = record_outcome((procedure,), "p", success=True, now=NOW)
    twice = record_outcome(once, "p", success=True, now=NOW)
    assert twice[0].successes == 2
    assert twice[0].failures == 0
    # The stamp is overwritten by the latest trial's injected now.
    later = "2026-07-16T00:00:00+00:00"
    thrice = record_outcome(twice, "p", success=False, now=later)
    assert thrice[0].successes == 2
    assert thrice[0].failures == 1
    assert thrice[0].last_outcome_at == later


def test_record_outcome_leaves_other_procedures_untouched():
    a = make(id="a")
    b = make(id="b")
    result = record_outcome((a, b), "b", success=True, now=NOW)
    assert result[0] is a  # position kept, identity kept
    assert result[1].successes == 1
    assert result[1].last_outcome_at == NOW


def test_record_outcome_unknown_id_raises_loudly():
    exact_error(
        lambda: record_outcome((make(id="p"),), "nope", success=True, now=NOW),
        "record_outcome: unknown procedure id 'nope'",
    )
    exact_error(
        lambda: record_outcome((make(id="p"),), "", success=True, now=NOW),
        "record_outcome: procedure_id must be a non-empty string, got ''",
    )
    exact_error(
        lambda: record_outcome((make(id="p"),), None, success=True, now=NOW),
        "record_outcome: procedure_id must be a non-empty string, got None",
    )


def test_record_outcome_duplicate_id_raises_loudly():
    dupes = (make(id="x"), make(id="x"))
    exact_error(
        lambda: record_outcome(dupes, "x", success=True, now=NOW),
        "record_outcome: duplicate procedure id 'x'; "
        "procedure ids must be unique",
    )


def test_record_outcome_success_must_be_a_bool():
    exact_error(
        lambda: record_outcome((make(id="p"),), "p", success=1, now=NOW),
        "record_outcome: success must be a bool, got 1",
    )
    exact_error(
        lambda: record_outcome((make(id="p"),), "p", success="yes", now=NOW),
        "record_outcome: success must be a bool, got 'yes'",
    )


@pytest.mark.parametrize(
    "bad_now", ["garbage", None, 123, "2026-07-15T00:00:00", True, ""]
)
def test_record_outcome_now_must_be_a_timezone_aware_iso8601_instant(bad_now):
    exact_error(
        lambda: record_outcome((make(id="p"),), "p", success=True, now=bad_now),
        f"now must be a timezone-aware ISO-8601 instant, got {bad_now!r}",
    )


def test_record_outcome_accepts_lists_and_a_container():
    p = make(id="p")
    as_list = [p]
    assert record_outcome(as_list, "p", success=True, now=NOW)[0].successes == 1
    assert p.successes == 0  # the list's element is untouched
    mem = ProcedureMemory((p,))
    assert record_outcome(mem, "p", success=True, now=NOW)[0].successes == 1


# --- success_rate: the boundaries ------------------------------------------------------


def test_success_rate_boundaries():
    assert success_rate(make(id="p")) == 0.0  # no trials
    assert success_rate(make(id="p", successes=5)) == 1.0  # all successes
    assert success_rate(make(id="p", failures=4)) == 0.0  # all failures
    mixed = make(id="p", successes=3, failures=1)
    assert success_rate(mixed) == 0.75
    assert success_rate(make(id="p", successes=8, failures=1)) == 8 / 9


def test_success_rate_refuses_a_foreign_value():
    exact_error(
        lambda: success_rate("not-a-procedure"),
        "success_rate needs a Procedure, got str",
    )
    exact_error(lambda: success_rate(None), "success_rate needs a Procedure, got NoneType")


# --- rank_procedures: matching, tie-breaks and the total order ------------------------


def test_rank_procedures_matches_on_keyword_overlap():
    rollback = make(id="rollback", name="Roll back the deploy",
                    tags=("deploy", "rollback"),
                    steps=(make_step(1, "Restore the previous deploy image."),))
    canary = make(id="canary", name="Canary the deploy", tags=("deploy", "canary"),
                  steps=(make_step(1, "Watch the canary health probes."),))
    logs = make(id="logs", name="Rotate the service logs", tags=("logging",),
                steps=(make_step(1, "Compress yesterday's log files."),))
    ranked = rank_procedures((logs, canary, rollback), query="deploy rollback")
    # The rollback procedure carries both query tokens; the canary one, "deploy";
    # the logs one, none -- and zero-overlap procedures are still ranked.
    assert [p.id for p in ranked] == ["rollback", "canary", "logs"]


def test_rank_procedures_tie_breaks_are_success_rate_then_id():
    # Equal overlap (both carry "deploy"), equal success_rate -> id asc.
    twin_a = make(id="twin-b", name="Deploy the service", tags=("deploy",),
                  successes=1, failures=1)
    twin_b = make(id="twin-a", name="Deploy the tool", tags=("deploy",),
                  successes=1, failures=1)
    assert [p.id for p in rank_procedures((twin_a, twin_b), query="deploy")] == [
        "twin-a",
        "twin-b",
    ]
    # Equal overlap, different success_rate -> the better rate wins.
    good = make(id="z-good", name="Deploy the service", tags=("deploy",),
                successes=9, failures=1)
    poor = make(id="a-poor", name="Deploy the tool", tags=("deploy",),
                successes=1, failures=9)
    assert [p.id for p in rank_procedures((poor, good), query="deploy")] == [
        "z-good",
        "a-poor",
    ]


def test_rank_procedures_without_a_query_is_the_tie_break_order():
    no_trials = make(id="b-no-trials", name="One", tags=("x",))
    half = make(id="a-half", name="Two", tags=("y",), successes=1, failures=1)
    perfect = make(id="c-perfect", name="Three", tags=("z",), successes=2)
    # success_rate desc, then id asc: perfect (1.0), half (0.5), no trials (0.0).
    assert [p.id for p in rank_procedures((no_trials, half, perfect))] == [
        "c-perfect",
        "a-half",
        "b-no-trials",
    ]
    # An empty query string is refused, not treated as None.
    exact_error(
        lambda: rank_procedures((), query=""),
        "rank_procedures needs a non-empty query string or None, got ''",
    )


def test_rank_procedures_limit_truncates():
    procedures = tuple(
        make(id=f"p{i}", name=f"procedure {i}", tags=("deploy",)) for i in range(5)
    )
    assert len(rank_procedures(procedures, query="deploy")) == 5
    assert [p.id for p in rank_procedures(procedures, query="deploy", limit=2)] == [
        "p0",
        "p1",
    ]
    assert rank_procedures(procedures, query="deploy", limit=0) == ()
    exact_error(
        lambda: rank_procedures(procedures, query="deploy", limit=-1),
        "rank_procedures limit must be a non-negative integer or None, got -1",
    )
    exact_error(
        lambda: rank_procedures(procedures, query="deploy", limit=True),
        "rank_procedures limit must be a non-negative integer or None, got True",
    )


def test_rank_procedures_is_total_regardless_of_insertion_order():
    a = make(id="a-proc", name="Deploy the service", tags=("deploy",),
             successes=2, failures=1)
    b = make(id="b-proc", name="Deploy the tool", tags=("deploy",),
             successes=2, failures=1)
    c = make(id="c-proc", name="Rotate the logs", tags=("logging",),
             successes=1, failures=3)
    forward = rank_procedures((a, b, c), query="deploy")
    backward = rank_procedures((c, b, a), query="deploy")
    assert forward == backward
    # Equal overlap and equal success_rate on a/b -> id asc.
    assert [p.id for p in forward] == ["a-proc", "b-proc", "c-proc"]


def test_rank_procedures_matching_ignores_stopwords_and_case():
    procedure = make(id="p", name="Roll Back The Deploy", tags=("deploy",),
                     steps=(make_step(1, "The service is down."),))
    # "the" and "is" are stopwords; "Roll Back" matches case-insensitively.
    assert [p.id for p in rank_procedures((procedure,), query="the ROLL BACK")] == ["p"]
    # A query whose tokens are all stopwords matches nothing but is still ranked.
    assert rank_procedures((procedure,), query="the and of") == (procedure,)


def test_rank_procedures_empty_and_bad_inputs():
    assert rank_procedures(()) == ()
    assert rank_procedures((), query="deploy", limit=3) == ()
    good = make(id="a")
    exact_error(
        lambda: rank_procedures((good, "not-a-procedure"), query="deploy"),
        "rank_procedures needs Procedure values, got str at position 1",
    )
    exact_error(
        lambda: rank_procedures(42, query="deploy"),
        "rank_procedures needs an iterable of Procedure, got 42",
    )


def test_functions_never_mutate_their_input():
    a = make(id="a", successes=1)
    b = make(id="b", failures=2)
    procedures = (a, b)
    as_list = [a, b]
    rank_procedures(procedures, query="deploy")
    rank_procedures(as_list)
    record_outcome(procedures, "a", success=True, now=NOW)
    success_rate(a)
    assert procedures == (a, b)
    assert as_list == [a, b]
    assert (a.successes, a.failures, b.successes, b.failures) == (1, 0, 0, 2)


# --- the ProcedureMemory container -----------------------------------------------------


def test_procedure_memory_container_is_immutable_and_curates_explicitly():
    mem = ProcedureMemory()
    assert len(mem) == 0
    procedure = make(id="x", name="Deploy the service", tags=("deploy",))
    added = mem.add(procedure)
    # add returns a new container; the original is untouched.
    assert len(mem) == 0
    assert len(added) == 1
    exact_error(
        lambda: added.add(make(id="x", name="Other")),
        "duplicate procedure id 'x'; procedure ids must be unique",
    )
    exact_error(
        lambda: added.add("not-a-procedure"),
        "add needs a Procedure, got str",
    )
    recorded = added.record_outcome("x", success=True, now=NOW)
    assert recorded.procedures[0].successes == 1
    assert recorded.procedures[0].last_outcome_at == NOW
    assert added.procedures[0].successes == 0  # untouched
    # The constructor refuses duplicate ids too.
    exact_error(
        lambda: ProcedureMemory(
            (make(id="x", name="One"), make(id="x", name="Two"))
        ),
        "duplicate procedure id 'x'; procedure ids must be unique",
    )
    # The query surfaces delegate to the pure functions; the ranking is total,
    # so the zero-overlap procedure stays ranked behind the matching one.
    other = make(id="y", name="Rotate the logs", tags=("logging",))
    both = added.add(other)
    assert [p.id for p in both.rank(query="deploy")] == ["x", "y"]
    assert both.best(query="deploy").id == "x"
    assert both.best(query="nothing-matches-here").id == "x"  # total order, never empty
    assert ProcedureMemory().best(query="deploy") is None


def test_procedure_memory_refuses_foreign_elements():
    exact_error(
        lambda: ProcedureMemory(("not-a-procedure",)),
        "ProcedureMemory needs Procedure values, got str",
    )


# --- module hygiene and packaging (S2) ---------------------------------------------------


def test_module_is_stdlib_only_and_has_no_environment_knob():
    source = open(os.path.join(SRC, "rhizoma", "memory", "memory_procedural.py"), encoding="utf-8").read()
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
        "    raise AssertionError('memory_procedural opened a socket')\n"
        "socket.socket = _no_socket\n"
        "socket.create_connection = _no_socket\n"
        "import sys\n"
        "before = set(sys.modules)\n"
        "import memory_procedural as m\n"
        "assert callable(m.record_outcome)\n"
        "assert callable(m.rank_procedures)\n"
        "assert callable(m.success_rate)\n"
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
    assert "memory_procedural" in new_roots
    assert new_roots.isdisjoint(FORBIDDEN_ROOTS)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All procedural memory tests passed.")