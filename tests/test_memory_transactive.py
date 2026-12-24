"""Focused contract tests for the transactive memory surface (T38, S11).

Spec: ``odd/tasks/brain-memory.md`` T38 (S11 transactive memory --
who-knows-what index across the existing scopes, read-only queries; S2 zero
dependency, inert by default).

Rules pinned here, through the public interface only:

* a ``KnowsRecord`` is a frozen dataclass with a non-empty ``id``/``owner``, a
  ``scope_kind`` from the closed vocabulary ``("agent", "project", "user")``
  (aligned with the scope identity fields ``candidate_store.normalize_scope``
  carries), a tuple of non-empty ``topics``/``tags``, optional ``title`` and
  ``content`` strings for keyword overlap and an optional ``salience`` in
  ``[0.0, 1.0]``; every field is validated loudly with an exact message and
  nothing is silently coerced;
* ``build_index`` accepts only ``KnowsRecord`` values (a mapping is refused
  loudly with its position -- there is no mapping input form), refuses a
  duplicated record id, never mutates its input, and builds one
  ``TransactiveIndex`` whose topic/tag slug maps and record order are a
  function of the data: two insertion orders cannot disagree;
* topic and tag normalization is the documented slug rule (lowercased, runs of
  non-alphanumerics collapsed to ``-`` and trimmed), so ``"Deploy Ops"``,
  ``"deploy ops"`` and ``"deploy-ops"`` share one slug;
* ``who_knows`` ranks owners by the documented evidence -- one point per topic
  exact match, one per tag exact match, one per distinct overlapping keyword
  token, score = points / 4 capped at 1.0 -- with ties broken by owner asc,
  only owners with positive evidence, an empty query as the empty result and a
  loud refusal for anything invalid; the ``scope_kind`` filter never widens
  and never leaks across kinds;
* ``topic_holders`` gives the sorted owners of one exact normalized topic;
  ``scope_summary`` gives one deterministic row per scope kind (owners and
  topics as data); ``owners_for_scope_kind`` gives the sorted owners of one
  kind;
* the index is read-only (the slug maps are mappings that refuse writes), is
  never on any default retrieval path, reads no environment knob, is
  stdlib-only and registered in ``pyproject.toml`` ``py-modules`` (S2);
  authorisation stays the caller's existing scope filter -- the index does not
  hide or expose across scope boundaries by itself;
* ``salience`` is carried as data and the scoring never reads it.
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

import rhizoma.memory.memory_transactive as memory_transactive  # noqa: E402
from memory_transactive import (  # noqa: E402
    OVERLAP_POINT_PER_TOKEN,
    SCORE_CAP_POINTS,
    TAG_EXACT_POINTS,
    TOPIC_EXACT_POINTS,
    KnowsRecord,
    ScopeSummaryRow,
    TransactiveIndex,
    build_index,
    owners_for_scope_kind,
    scope_summary,
    topic_holders,
    who_knows,
)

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

SCOPES = ("agent", "project", "user")


def rec(
    id="r1",
    owner="owner-1",
    scope_kind="agent",
    topics=(),
    tags=(),
    title="",
    content="",
    salience=None,
):
    """One knows-record: the construction helper every case below starts from."""
    return KnowsRecord(
        id=id,
        owner=owner,
        scope_kind=scope_kind,
        topics=topics,
        tags=tags,
        title=title,
        content=content,
        salience=salience,
    )


def exact_error(fn, expected):
    """Assert *fn* raises ``ValueError`` with exactly *expected* as its text."""
    with pytest.raises(ValueError) as excinfo:
        fn()
    assert str(excinfo.value) == expected


# --- KnowsRecord: construction and validation ------------------------------------


def test_knows_record_is_frozen():
    record = rec(id="r1", owner="atlas", topics=("deploy",))
    with pytest.raises(FrozenInstanceError):
        record.owner = "other"
    with pytest.raises(FrozenInstanceError):
        record.topics = ("other",)


def test_knows_record_defaults_are_empty_text_and_no_salience():
    record = KnowsRecord(id="r1", owner="atlas", scope_kind="agent")
    assert record.topics == ()
    assert record.tags == ()
    assert record.title == ""
    assert record.content == ""
    assert record.salience is None


def test_knows_record_scope_kind_vocabulary_matches_the_repo_scopes():
    """The closed vocabulary is exactly the repo's scope identity fields."""
    assert memory_transactive.SCOPE_KINDS == SCOPES


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"id": ""}, "KnowsRecord id must be a non-empty string, got ''"),
        ({"id": "   "}, "KnowsRecord id must be a non-empty string, got '   '"),
        ({"id": 7}, "KnowsRecord id must be a non-empty string, got 7"),
        ({"owner": ""}, "KnowsRecord owner must be a non-empty string, got ''"),
        ({"owner": None}, "KnowsRecord owner must be a non-empty string, got None"),
        (
            {"scope_kind": "team"},
            "KnowsRecord scope_kind must be one of 'agent', 'project', "
            "'user', got 'team'",
        ),
        (
            {"scope_kind": "personal"},
            "KnowsRecord scope_kind must be one of 'agent', 'project', "
            "'user', got 'personal'",
        ),
        (
            {"topics": ["deploy"]},
            "KnowsRecord topics must be a tuple of non-empty strings, "
            "got ['deploy']",
        ),
        (
            {"topics": ("deploy", "")},
            "KnowsRecord topics must be a tuple of non-empty strings, "
            "got ('deploy', '')",
        ),
        (
            {"tags": ("ops", 3)},
            "KnowsRecord tags must be a tuple of non-empty strings, got ('ops', 3)",
        ),
        (
            {"title": 1},
            "KnowsRecord title must be a string, got 1",
        ),
        (
            {"content": None},
            "KnowsRecord content must be a string, got None",
        ),
        (
            {"salience": "high"},
            "KnowsRecord salience must be a finite number or None, got 'high'",
        ),
        (
            {"salience": True},
            "KnowsRecord salience must be a finite number or None, got True",
        ),
        (
            {"salience": 1.5},
            "KnowsRecord salience must be within [0.0, 1.0], got 1.5",
        ),
        (
            {"salience": -0.1},
            "KnowsRecord salience must be within [0.0, 1.0], got -0.1",
        ),
    ],
)
def test_knows_record_validation_messages_are_exact(kwargs, expected):
    base = {"id": "r1", "owner": "atlas", "scope_kind": "agent"}
    base.update(kwargs)
    exact_error(lambda: KnowsRecord(**base), expected)


def test_knows_record_accepts_boundary_values():
    record = KnowsRecord(
        id="r1",
        owner="atlas",
        scope_kind="user",
        topics=("deploy",),
        tags=("ops",),
        title="",
        content="",
        salience=0.0,
    )
    assert record.salience == 0.0
    assert KnowsRecord(
        id="r2", owner="a", scope_kind="agent", salience=1.0
    ).salience == 1.0


# --- build_index: construction, validation, determinism ---------------------------


def test_build_index_rejects_non_iterable_input():
    exact_error(
        lambda: build_index("r1"),
        "build_index needs an iterable of KnowsRecord, got 'r1'",
    )
    exact_error(
        lambda: build_index(7),
        "build_index needs an iterable of KnowsRecord, got 7",
    )


def test_build_index_refuses_foreign_elements_loudly_with_position():
    """KnowsRecord only: a mapping is refused, not coerced (no mapping form)."""
    exact_error(
        lambda: build_index([rec(), {"id": "r2", "owner": "x", "scope_kind": "agent"}]),
        "build_index needs KnowsRecord values, got dict at position 1",
    )
    exact_error(
        lambda: build_index([rec(), "r2"]),
        "build_index needs KnowsRecord values, got str at position 1",
    )


def test_build_index_refuses_duplicate_record_ids():
    exact_error(
        lambda: build_index([rec(id="r1"), rec(id="r1", owner="other")]),
        "build_index: duplicate record id 'r1'; record ids must be unique",
    )


def test_build_index_is_deterministic_across_insertion_orders():
    records = (
        rec(id="r3", owner="cobalt", scope_kind="project", topics=("deploy",)),
        rec(id="r1", owner="atlas", scope_kind="agent", topics=("Deploy Ops",)),
        rec(id="r2", owner="beacon", scope_kind="agent", tags=("monitoring",)),
    )
    first = build_index(records)
    second = build_index(tuple(reversed(records)))
    assert first == second
    # One documented total order: records sorted by (owner, id).
    assert [r.id for r in first.records] == ["r1", "r2", "r3"]


def test_build_index_never_mutates_its_input():
    records = [
        rec(id="r1", owner="atlas", topics=("deploy",)),
        rec(id="r2", owner="beacon", tags=("monitoring",)),
    ]
    before = tuple(records)
    build_index(records)
    assert tuple(records) == before
    for record in before:
        with pytest.raises(FrozenInstanceError):
            record.owner = "someone-else"


def test_build_index_of_no_records_is_the_empty_index():
    index = build_index([])
    assert index.records == ()
    assert dict(index.topic_owners) == {}
    assert dict(index.tag_owners) == {}
    assert who_knows(index, "deploy") == ()
    assert topic_holders(index, "deploy") == ()
    assert scope_summary(index) == (
        ScopeSummaryRow(scope_kind="agent", owners=(), topics=()),
        ScopeSummaryRow(scope_kind="project", owners=(), topics=()),
        ScopeSummaryRow(scope_kind="user", owners=(), topics=()),
    )


def test_topic_and_tag_normalisation_shares_one_slug():
    """'Deploy Ops', 'deploy ops' and 'deploy-ops' are one topic."""
    records = (
        rec(id="r1", owner="atlas", topics=("Deploy Ops",)),
        rec(id="r2", owner="beacon", topics=("deploy ops",)),
        rec(id="r3", owner="cobalt", topics=("deploy-ops",)),
    )
    index = build_index(records)
    assert dict(index.topic_owners) == {"deploy-ops": ("atlas", "beacon", "cobalt")}
    assert topic_holders(index, "DEPLOY  OPS") == ("atlas", "beacon", "cobalt")


def test_blank_and_unsluggable_topics_are_no_topics():
    """A whitespace-only topic is refused at construction; a punctuation-only
    tag slug is no tag: it never enters the index."""
    exact_error(
        lambda: rec(topics=("   ",)),
        "KnowsRecord topics must be a tuple of non-empty strings, got ('   ',)",
    )
    index = build_index([rec(id="r1", owner="atlas", topics=("---",))])
    assert dict(index.topic_owners) == {}
    assert topic_holders(index, "---") == ()


def test_index_slug_maps_are_read_only():
    """The index is read-only by construction: the maps refuse writes."""
    index = build_index([rec(id="r1", owner="atlas", topics=("deploy",))])
    with pytest.raises(TypeError):
        index.topic_owners["deploy"] = ("intruder",)
    with pytest.raises(TypeError):
        index.tag_owners["deploy"] = ("intruder",)


def test_transactive_index_validates_its_own_fields():
    records = (rec(id="r1"),)
    exact_error(
        lambda: TransactiveIndex(records=(), topic_owners=None, tag_owners={}),
        "TransactiveIndex topic_owners must be a mapping of slug to owners, "
        "got None",
    )
    exact_error(
        lambda: TransactiveIndex(
            records=("not-a-record",), topic_owners={}, tag_owners={}
        ),
        "TransactiveIndex records must be a tuple of KnowsRecord, "
        "got ('not-a-record',)",
    )
    index = TransactiveIndex(records=records, topic_owners={}, tag_owners={})
    assert index.records == records


# --- who_knows: ranking, tie-breaks, filters --------------------------------------


def test_who_knows_ranks_exact_matches_above_keyword_overlap():
    records = (
        rec(id="r1", owner="zeta", topics=("deploy",)),
        rec(id="r2", owner="alpha", tags=("deploy",)),
        rec(id="r3", owner="mid", title="deploy guide", content="deploy guide"),
    )
    index = build_index(records)
    assert who_knows(index, "deploy") == (
        ("zeta", TOPIC_EXACT_POINTS / SCORE_CAP_POINTS),
        ("alpha", TAG_EXACT_POINTS / SCORE_CAP_POINTS),
        ("mid", OVERLAP_POINT_PER_TOKEN / SCORE_CAP_POINTS),
    )


def test_who_knows_scores_are_exact_and_capped_at_one():
    records = (
        rec(id="r1", owner="top", topics=("deploy",), tags=("deploy",),
            content="deploy deploy"),
        rec(id="r2", owner="over", topics=("deploy",), tags=("deploy",),
            content="deploy runbook guide extra"),
    )
    index = build_index(records)
    scores = dict(who_knows(index, "deploy"))
    # top: 2 (topic) + 1 (tag) + 1 (one distinct overlap token) = 4 -> 1.0
    assert scores["top"] == 1.0
    # over: 2 + 1 + 3 = 6 points -> capped at 1.0, never above.
    assert scores["over"] == 1.0
    for score in scores.values():
        assert 0.0 <= score <= 1.0


def test_who_knows_ties_break_by_owner_ascending():
    records = (
        rec(id="r1", owner="zulu", topics=("deploy",)),
        rec(id="r2", owner="alpha", topics=("deploy",)),
        rec(id="r3", owner="mike", tags=("deploy",), content="deploy"),
    )
    index = build_index(records)
    ranked = who_knows(index, "deploy")
    # alpha and zulu tie at the topic score; mike adds an overlap point but the
    # tag match only reaches his level when the overlap token is distinct:
    # alpha 2, zulu 2, mike 1 + 1 = 2 -> all three tie at 0.5, owner asc.
    assert ranked == (
        ("alpha", 0.5),
        ("mike", 0.5),
        ("zulu", 0.5),
    )


def test_who_knows_scope_kind_filter_never_leaks_across_kinds():
    records = (
        rec(id="r1", owner="atlas", scope_kind="agent", topics=("deploy",)),
        rec(id="r2", owner="cobalt", scope_kind="project", topics=("deploy",)),
        rec(id="r3", owner="dana", scope_kind="user", topics=("deploy",)),
    )
    index = build_index(records)
    assert who_knows(index, "deploy", scope_kind="project") == (("cobalt", 0.5),)
    assert who_knows(index, "deploy", scope_kind="user") == (("dana", 0.5),)
    assert who_knows(index, "deploy", scope_kind="agent") == (("atlas", 0.5),)
    # An unknown kind is refused, not silently treated as "no filter".
    exact_error(
        lambda: who_knows(index, "deploy", scope_kind="team"),
        "who_knows scope_kind must be one of 'agent', 'project', 'user' "
        "or None, got 'team'",
    )


def test_who_knows_limit_cuts_the_ranked_order():
    records = (
        rec(id="r1", owner="a", topics=("deploy",)),
        rec(id="r2", owner="b", topics=("deploy",)),
        rec(id="r3", owner="c", topics=("deploy",)),
    )
    index = build_index(records)
    assert who_knows(index, "deploy", limit=2) == (("a", 0.5), ("b", 0.5))
    assert who_knows(index, "deploy", limit=10) == (
        ("a", 0.5), ("b", 0.5), ("c", 0.5),
    )


def test_who_knows_empty_query_is_the_empty_result():
    index = build_index([rec(id="r1", owner="atlas", topics=("deploy",))])
    assert who_knows(index, "") == ()
    assert who_knows(index, "   ") == ()


def test_who_knows_no_match_is_the_empty_result():
    index = build_index(
        [rec(id="r1", owner="atlas", topics=("deploy",), content="runbooks")]
    )
    assert who_knows(index, "quarterly budget totals") == ()


def test_who_knows_validation_messages_are_exact():
    index = build_index([rec(id="r1", owner="atlas", topics=("deploy",))])
    exact_error(
        lambda: who_knows({}, "deploy"),
        "who_knows needs a TransactiveIndex, got dict",
    )
    exact_error(
        lambda: who_knows(index, 42),
        "who_knows query must be a string, got 42",
    )
    exact_error(
        lambda: who_knows(index, "deploy", limit=0),
        "who_knows limit must be a positive integer or None, got 0",
    )
    exact_error(
        lambda: who_knows(index, "deploy", limit=True),
        "who_knows limit must be a positive integer or None, got True",
    )
    exact_error(
        lambda: who_knows(index, "deploy", limit="2"),
        "who_knows limit must be a positive integer or None, got '2'",
    )


def test_who_knows_on_the_empty_index_is_the_empty_result():
    assert who_knows(build_index([]), "deploy") == ()


def test_salience_is_carried_and_never_read_by_the_scoring():
    records = (
        rec(id="r1", owner="atlas", topics=("deploy",), salience=1.0),
        rec(id="r2", owner="beacon", topics=("deploy",), salience=0.0),
    )
    ranked = who_knows(build_index(records), "deploy")
    # Both owners tie on evidence; salience does not move the ranking, and the
    # owner-asc tie-break decides.
    assert ranked == (("atlas", 0.5), ("beacon", 0.5))


# --- topic_holders, scope_summary, owners_for_scope_kind ---------------------------


def test_topic_holders_gives_the_sorted_owners_of_one_exact_topic():
    records = (
        rec(id="r3", owner="cobalt", topics=("deploy",)),
        rec(id="r1", owner="atlas", topics=("Deploy Ops",)),
        rec(id="r2", owner="beacon", topics=("unrelated",)),
    )
    index = build_index(records)
    assert topic_holders(index, "deploy ops") == ("atlas",)
    assert topic_holders(index, "DEPLOY-OPS") == ("atlas",)
    assert topic_holders(index, "unrelated") == ("beacon",)
    assert topic_holders(index, "missing") == ()


def test_topic_holders_validation_messages_are_exact():
    index = build_index([rec(id="r1", owner="atlas", topics=("deploy",))])
    exact_error(
        lambda: topic_holders([], "deploy"),
        "topic_holders needs a TransactiveIndex, got list",
    )
    exact_error(
        lambda: topic_holders(index, 42),
        "topic_holders topic must be a string, got 42",
    )


def test_scope_summary_is_one_deterministic_row_per_scope_kind():
    records = (
        rec(id="r2", owner="cobalt", scope_kind="project", topics=("deploy", "ops")),
        rec(id="r1", owner="atlas", scope_kind="agent", topics=("deploy",)),
        rec(id="r3", owner="beacon", scope_kind="agent", topics=("monitoring",)),
    )
    index = build_index(records)
    assert scope_summary(index) == (
        ScopeSummaryRow(
            scope_kind="agent",
            owners=("atlas", "beacon"),
            topics=("deploy", "monitoring"),
        ),
        ScopeSummaryRow(
            scope_kind="project",
            owners=("cobalt",),
            topics=("deploy", "ops"),
        ),
        ScopeSummaryRow(scope_kind="user", owners=(), topics=()),
    )
    # Deterministic across insertion orders.
    assert scope_summary(build_index(tuple(reversed(records)))) == scope_summary(index)


def test_scope_summary_validation_message_is_exact():
    exact_error(
        lambda: scope_summary("index"),
        "scope_summary needs a TransactiveIndex, got str",
    )


def test_owners_for_scope_kind_gives_the_sorted_owners():
    records = (
        rec(id="r2", owner="cobalt", scope_kind="project"),
        rec(id="r1", owner="atlas", scope_kind="project"),
        rec(id="r3", owner="beacon", scope_kind="agent"),
    )
    index = build_index(records)
    assert owners_for_scope_kind(index, "project") == ("atlas", "cobalt")
    assert owners_for_scope_kind(index, "agent") == ("beacon",)
    assert owners_for_scope_kind(index, "user") == ()
    exact_error(
        lambda: owners_for_scope_kind(index, "team"),
        "owners_for_scope_kind scope_kind must be one of 'agent', 'project', "
        "'user', got 'team'",
    )
    exact_error(
        lambda: owners_for_scope_kind(None, "agent"),
        "owners_for_scope_kind needs a TransactiveIndex, got NoneType",
    )


# --- module hygiene and packaging (S2) -----------------------------------------------


def test_module_is_stdlib_only_and_has_no_environment_knob():
    source = open(os.path.join(SRC, "rhizoma", "memory", "memory_transactive.py"), encoding="utf-8").read()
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


def test_module_documents_its_boundaries():
    """A read-only index over existing scopes -- never a permission engine."""
    docstring = memory_transactive.__doc__ or ""
    lowered = docstring.lower()
    assert "read-only" in lowered
    assert "authorisation" in lowered
    assert "never" in lowered
    assert "deterministic" in lowered
    assert "scope" in lowered


def test_import_pulls_no_external_driver_and_opens_no_socket():
    script = (
        "import socket\n"
        "def _no_socket(*args, **kwargs):\n"
        "    raise AssertionError('memory_transactive opened a socket')\n"
        "socket.socket = _no_socket\n"
        "socket.create_connection = _no_socket\n"
        "import sys\n"
        "before = set(sys.modules)\n"
        "import memory_transactive as m\n"
        "assert callable(m.build_index)\n"
        "assert callable(m.who_knows)\n"
        "assert callable(m.topic_holders)\n"
        "assert callable(m.scope_summary)\n"
        "assert callable(m.owners_for_scope_kind)\n"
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
    assert "memory_transactive" in new_roots
    assert new_roots.isdisjoint(FORBIDDEN_ROOTS)


def test_the_module_is_not_imported_by_the_default_retrieval_path():
    """Inert by default (S2): importing the retrieval path pulls nothing in."""
    probe = (
        "import sys; sys.path.insert(0, %r); "
        "import rhizoma_core; "
        "assert 'memory_transactive' not in sys.modules, "
        "'transactive leaked into the default path'"
    ) % SRC
    proc = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_no_other_src_module_imports_memory_transactive():
    """Nothing on any retrieval path references the module (S2: inert).

    studio.py is exempt: it is the explicit opt-in read-only Agent Network
    inspector (audit backlog B4/S7), not a default retrieval path --
    rhizoma_cli imports it lazily inside `rhiz studio` only, so the default
    wiring stays inert.
    """
    for name in sorted(os.listdir(SRC)):
        if not name.endswith(".py") or name in (
            "memory_transactive.py", "__init__.py", "studio.py",
        ):
            continue
        source = open(os.path.join(SRC, name), encoding="utf-8").read()
        assert "memory_transactive" not in source, (
            f"src/{name} references the transactive module: the surface must "
            "stay off every default path"
        )


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All transactive memory tests passed.")