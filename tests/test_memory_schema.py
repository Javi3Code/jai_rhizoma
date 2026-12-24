"""Focused contract tests for the schema/generalization surface (T37, S10).

Spec: ``odd/tasks/brain-memory.md`` T37 (S10 schema/generalization --
deterministic episode->schema gist extraction measured for compression vs
coverage; S2 zero dependency, inert by default).

Rules pinned here, through the public interface only:

* a ``SchemaRecord`` is a frozen dataclass with a non-empty ``id``/``topic``/
  ``gist``, a non-empty tuple of non-empty ``source_ids``, a tuple of
  non-empty ``tags`` and an optional derived ``token_count``; every field is
  validated loudly with an exact error message and nothing is silently coerced;
* ``derive_schemas`` groups episodes by shared tag (tags normalized to a slug
  before grouping; tags that normalize to the same slug share a group), skips
  groups below ``min_support``, skips untagged episodes, filters empty
  content, and builds one deterministic gist per group: content tokens by
  frequency desc, ties by first-seen position over members in ``id`` asc
  order, limited by ``max_gist_tokens``;
* the schema id is ``schema:<topic-slug>``, ``source_ids`` and ``tags`` are
  sorted, and the returned schemas are ordered by ``(topic, id)`` -- one
  documented total order, so two insertion orders cannot disagree;
* ``derive_schemas`` never mutates its input, accepts empty input as the empty
  tuple, accepts mapping or attribute (``Observation``) episodes with the same
  results, and refuses invalid inputs loudly with exact messages;
* ``gist_coverage``/``gist_coverage_all`` give the deterministic fraction of
  source content tokens covered by the gist, in ``[0.0, 1.0]``, with the
  documented ``0.0`` boundary when the sources carry no tokens;
* ``compression_ratio`` gives schema tokens / episode tokens, bounded by
  ``1.0`` for derived schemas (a gist is a subset of its sources' tokens) and
  ``0.0`` when the sources carry no tokens;
* the module is stdlib-only, reads no environment knob, is inert (nothing on
  any default retrieval path imports it) and registered in ``pyproject.toml``
  ``py-modules`` (S2); it is explicit curation only -- never an inference
  engine, no LLM.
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

import rhizoma.memory.memory_schema as memory_schema  # noqa: E402
from memory_schema import (  # noqa: E402
    DEFAULT_MAX_GIST_TOKENS,
    DEFAULT_MIN_SUPPORT,
    SchemaRecord,
    compression_ratio,
    derive_schemas,
    gist_coverage,
    gist_coverage_all,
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


def make(id="e1", title="t", content="the content", tags=()):
    """One episode as a plain mapping -- the mapping input form."""
    return {"id": id, "title": title, "content": content, "tags": tags}


def exact_error(fn, expected):
    """Assert *fn* raises ``ValueError`` with exactly *expected* as its text."""
    with pytest.raises(ValueError) as excinfo:
        fn()
    assert str(excinfo.value) == expected


# --- SchemaRecord: construction and validation ------------------------------------


def test_schema_record_is_frozen():
    record = SchemaRecord(
        id="schema:deploy",
        topic="deploy",
        gist="alpha beta",
        source_ids=("e1",),
    )
    with pytest.raises(FrozenInstanceError):
        record.topic = "other"


def test_schema_record_defaults_are_empty_tags_and_no_token_count():
    record = SchemaRecord(
        id="schema:deploy",
        topic="deploy",
        gist="alpha beta",
        source_ids=("e1",),
    )
    assert record.tags == ()
    assert record.token_count is None


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (
            {"id": "", "topic": "t", "gist": "g", "source_ids": ("e1",)},
            "SchemaRecord id must be a non-empty string, got ''",
        ),
        (
            {"id": None, "topic": "t", "gist": "g", "source_ids": ("e1",)},
            "SchemaRecord id must be a non-empty string, got None",
        ),
        (
            {"id": "s", "topic": "", "gist": "g", "source_ids": ("e1",)},
            "SchemaRecord topic must be a non-empty string, got ''",
        ),
        (
            {"id": "s", "topic": "t", "gist": " ", "source_ids": ("e1",)},
            "SchemaRecord gist must be a non-empty string, got ' '",
        ),
        (
            {"id": "s", "topic": "t", "gist": "g", "source_ids": ()},
            "SchemaRecord source_ids must be a non-empty tuple of non-empty "
            "strings, got ()",
        ),
        (
            {"id": "s", "topic": "t", "gist": "g", "source_ids": ["e1"]},
            "SchemaRecord source_ids must be a non-empty tuple of non-empty "
            "strings, got ['e1']",
        ),
        (
            {"id": "s", "topic": "t", "gist": "g", "source_ids": ("",)},
            "SchemaRecord source_ids must be a non-empty tuple of non-empty "
            "strings, got ('',)",
        ),
        (
            {"id": "s", "topic": "t", "gist": "g", "source_ids": ("e1",), "tags": ["a"]},
            "SchemaRecord tags must be a tuple of non-empty strings, got ['a']",
        ),
        (
            {"id": "s", "topic": "t", "gist": "g", "source_ids": ("e1",), "tags": ("",)},
            "SchemaRecord tags must be a tuple of non-empty strings, got ('',)",
        ),
        (
            {"id": "s", "topic": "t", "gist": "g", "source_ids": ("e1",), "token_count": -1},
            "SchemaRecord token_count must be a non-negative integer or None, got -1",
        ),
        (
            {"id": "s", "topic": "t", "gist": "g", "source_ids": ("e1",), "token_count": True},
            "SchemaRecord token_count must be a non-negative integer or None, got True",
        ),
        (
            {"id": "s", "topic": "t", "gist": "g", "source_ids": ("e1",), "token_count": "3"},
            "SchemaRecord token_count must be a non-negative integer or None, got '3'",
        ),
    ],
)
def test_schema_record_validation_raises_the_exact_message(kwargs, expected):
    exact_error(lambda: SchemaRecord(**kwargs), expected)


def test_schema_record_accepts_the_full_field_set():
    record = SchemaRecord(
        id="schema:deploy",
        topic="deploy",
        gist="alpha beta",
        source_ids=("e1", "e2"),
        tags=("deploy", "ops"),
        token_count=2,
    )
    assert record.token_count == 2
    assert record.tags == ("deploy", "ops")


# --- derive_schemas: grouping, support and the deterministic gist ------------------


def test_derive_groups_by_shared_tag_and_skips_below_support():
    """One tag group at the support boundary derives; a singleton does not."""
    episodes = (
        make("e1", content="alpha beta gamma", tags=("deploy",)),
        make("e2", content="alpha beta delta", tags=("deploy",)),
        make("e3", content="lonely epsilon zeta", tags=("other",)),
    )
    schemas = derive_schemas(episodes)
    assert len(schemas) == 1, "a one-episode group is below min_support=2"
    assert schemas[0].id == "schema:deploy"
    assert schemas[0].topic == "deploy"
    assert schemas[0].source_ids == ("e1", "e2")
    assert schemas[0].tags == ("deploy",)


def test_derive_min_support_boundary_is_exact():
    pair = (
        make("e1", content="alpha beta", tags=("grp",)),
        make("e2", content="alpha gamma", tags=("grp",)),
    )
    assert len(derive_schemas(pair, min_support=2)) == 1
    assert derive_schemas(pair, min_support=3) == ()
    assert len(derive_schemas(pair, min_support=1)) == 1
    singleton = (make("e1", content="alpha beta", tags=("grp",)),)
    assert derive_schemas(singleton, min_support=1)[0].source_ids == ("e1",)


def test_derive_gist_is_frequency_desc_then_first_seen_over_id_ordered_members():
    """The documented gist order, pinned across two insertion orders.

    Frequencies: alpha 3, beta 2, the rest 1. Ties resolve by first-seen
    position over the members in ``id`` asc order (e1, e2, e3), whatever the
    insertion order: alpha, beta, gamma, delta, epsilon, zeta.
    """
    e1 = make("e1", content="alpha beta gamma", tags=("grp",))
    e2 = make("e2", content="alpha beta delta", tags=("grp",))
    e3 = make("e3", content="alpha epsilon zeta", tags=("grp",))
    expected_gist = "alpha beta gamma delta epsilon zeta"
    forward = derive_schemas((e1, e2, e3), max_gist_tokens=6)
    reversed_order = derive_schemas((e3, e1, e2), max_gist_tokens=6)
    assert forward[0].gist == expected_gist
    assert reversed_order == forward, (
        "the gist order must not depend on the episode insertion order"
    )


def test_derive_gist_limit_cuts_the_tail():
    episodes = (
        make("e1", content="alpha beta gamma", tags=("grp",)),
        make("e2", content="alpha beta delta", tags=("grp",)),
        make("e3", content="alpha epsilon zeta", tags=("grp",)),
    )
    limited = derive_schemas(episodes, max_gist_tokens=3)
    assert limited[0].gist == "alpha beta gamma"
    assert limited[0].token_count == 3
    single = derive_schemas(episodes, max_gist_tokens=1)
    assert single[0].gist == "alpha"
    assert single[0].token_count == 1


def test_derive_schema_id_and_slug_normalization_are_deterministic():
    """Tags normalize to a slug before grouping; the id is ``schema:<slug>``.

    ``"Deploy Ops"``, ``"deploy ops"`` and ``"deploy-ops"`` all normalize to
    the slug ``deploy-ops``, so they share one group: the topic is the
    lexicographically smallest raw tag and ``tags`` is the sorted unique set.
    """
    episodes = (
        make("e1", content="alpha beta", tags=("Deploy Ops",)),
        make("e2", content="alpha gamma", tags=("deploy-ops",)),
        make("e3", content="alpha delta", tags=("deploy ops",)),
    )
    schemas = derive_schemas(episodes, max_gist_tokens=10)
    assert len(schemas) == 1
    assert schemas[0].id == "schema:deploy-ops"
    assert schemas[0].topic == "Deploy Ops"
    assert schemas[0].tags == ("Deploy Ops", "deploy ops", "deploy-ops")
    assert schemas[0].source_ids == ("e1", "e2", "e3")


def test_derive_output_order_is_topic_then_id_asc():
    episodes = (
        make("e1", content="alpha beta", tags=("zeta",)),
        make("e2", content="alpha gamma", tags=("zeta",)),
        make("e3", content="alpha delta", tags=("alpha",)),
        make("e4", content="alpha epsilon", tags=("alpha",)),
    )
    schemas = derive_schemas(episodes)
    assert [(record.topic, record.id) for record in schemas] == [
        ("alpha", "schema:alpha"),
        ("zeta", "schema:zeta"),
    ]


def test_derive_skips_untagged_episodes():
    """Episodes without tags are skipped -- the documented bucket rule."""
    episodes = (
        make("e1", content="alpha beta", tags=("grp",)),
        make("e2", content="alpha gamma", tags=("grp",)),
        make("e3", content="untagged epsilon", tags=()),
        {"id": "e4", "title": "no tags key", "content": "untagged zeta"},
    )
    schemas = derive_schemas(episodes)
    assert len(schemas) == 1
    assert schemas[0].source_ids == ("e1", "e2")
    assert derive_schemas((make("e1", content="alpha", tags=()),)) == ()
    # Whitespace-only tags are no tags either.
    assert derive_schemas((make("e1", content="alpha", tags=("  ",)),)) == ()


def test_derive_multi_tag_episode_joins_each_group():
    episodes = (
        make("e1", content="alpha beta", tags=("grp", "ops")),
        make("e2", content="alpha gamma", tags=("grp", "ops")),
    )
    schemas = derive_schemas(episodes)
    by_topic = {record.topic: record for record in schemas}
    assert set(by_topic) == {"grp", "ops"}
    assert by_topic["grp"].source_ids == ("e1", "e2")
    assert by_topic["ops"].source_ids == ("e1", "e2")


def test_derive_filters_empty_content():
    """Empty/whitespace content is filtered; a group with no tokens derives nothing."""
    episodes = (
        make("e1", content="alpha beta", tags=("grp",)),
        make("e2", content="alpha gamma", tags=("grp",)),
        make("e3", content="", tags=("grp",)),
        make("e4", content="   ", tags=("grp",)),
    )
    schemas = derive_schemas(episodes)
    assert len(schemas) == 1
    assert schemas[0].source_ids == ("e1", "e2")
    # Stopword-only content carries no tokens: the group has no gist to derive.
    assert derive_schemas(
        (
            make("e1", content="the of", tags=("grp",)),
            make("e2", content="the and", tags=("grp",)),
        )
    ) == ()
    # An episode whose every sibling has empty content never forms a group.
    assert derive_schemas(
        (make("e1", content="", tags=("grp",)), make("e2", content="", tags=("grp",)))
    ) == ()


def test_derive_on_empty_input_returns_the_empty_tuple():
    assert derive_schemas(()) == ()
    assert derive_schemas([]) == ()


def test_derive_never_mutates_its_input():
    episodes = [
        make("e1", content="alpha beta", tags=("grp",)),
        make("e2", content="alpha gamma", tags=("grp",)),
    ]
    before = [dict(row) for row in episodes]
    derive_schemas(episodes)
    assert episodes == before, "derive_schemas must not mutate the input list"
    frozen = tuple(before)
    derive_schemas(frozen)
    assert frozen == tuple(before)


def test_mapping_and_object_forms_agree():
    """Observation (attribute form) and mapping episodes derive the same schemas."""
    from memory_stack import Observation

    as_observations = (
        Observation(id="e1", title="t1", content="alpha beta", tags=("grp",)),
        Observation(id="e2", title="t2", content="alpha gamma", tags=("grp",)),
    )
    as_mappings = (
        make("e1", content="alpha beta", tags=("grp",)),
        make("e2", content="alpha gamma", tags=("grp",)),
    )

    class Bare:
        """An attribute-form episode that is not an Observation."""

        def __init__(self, id, content, tags):
            self.id = id
            self.title = "t"
            self.content = content
            self.tags = tags

    as_bare = (Bare("e1", "alpha beta", ("grp",)), Bare("e2", "alpha gamma", ("grp",)))
    expected = derive_schemas(as_mappings)
    assert derive_schemas(as_observations) == expected
    assert derive_schemas(as_bare) == expected


def test_derive_refuses_invalid_inputs():
    exact_error(
        lambda: derive_schemas(42),
        "derive_schemas needs an iterable of Observation or mapping episodes, got 42",
    )
    exact_error(
        lambda: derive_schemas("e1"),
        "derive_schemas needs an iterable of Observation or mapping episodes, got 'e1'",
    )
    exact_error(
        lambda: derive_schemas((make("e1"), 7)),
        "derive_schemas needs Observation or mapping episodes, got int at position 1",
    )
    exact_error(
        lambda: derive_schemas(({"title": "t", "content": "c", "tags": ()},)),
        "derive_schemas episode at position 0 needs a non-empty string id, got None",
    )
    exact_error(
        lambda: derive_schemas(({"id": "", "title": "t", "content": "c"},)),
        "derive_schemas episode at position 0 needs a non-empty string id, got ''",
    )
    exact_error(
        lambda: derive_schemas(({"id": "e1", "content": "c"},)),
        "derive_schemas episode at position 0 needs a non-empty string title, got None",
    )
    exact_error(
        lambda: derive_schemas(({"id": "e1", "title": "t"},)),
        "derive_schemas episode at position 0 needs a string content, got None",
    )
    exact_error(
        lambda: derive_schemas(({"id": "e1", "title": "t", "content": 7},)),
        "derive_schemas episode at position 0 needs a string content, got 7",
    )
    exact_error(
        lambda: derive_schemas(({"id": "e1", "title": "t", "content": "c", "tags": 7},)),
        "derive_schemas episode at position 0 tags must be a sequence of strings, got 7",
    )
    exact_error(
        lambda: derive_schemas(
            ({"id": "e1", "title": "t", "content": "c", "tags": ("ok", 7)},)
        ),
        "derive_schemas episode at position 0 tags must be a sequence of strings, got ('ok', 7)",
    )
    exact_error(
        lambda: derive_schemas(
            (make("e1", content="a", tags=("grp",)), make("e1", content="b", tags=("grp",)))
        ),
        "derive_schemas: duplicate episode id 'e1'; episode ids must be unique",
    )
    exact_error(
        lambda: derive_schemas((), min_support=-1),
        "derive_schemas min_support must be a non-negative integer, got -1",
    )
    exact_error(
        lambda: derive_schemas((), min_support=True),
        "derive_schemas min_support must be a non-negative integer, got True",
    )
    exact_error(
        lambda: derive_schemas((), min_support=1.5),
        "derive_schemas min_support must be a non-negative integer, got 1.5",
    )
    exact_error(
        lambda: derive_schemas((), max_gist_tokens=0),
        "derive_schemas max_gist_tokens must be a positive integer, got 0",
    )
    exact_error(
        lambda: derive_schemas((), max_gist_tokens="6"),
        "derive_schemas max_gist_tokens must be a positive integer, got '6'",
    )


def test_derive_defaults_are_the_documented_priors():
    assert DEFAULT_MIN_SUPPORT == 2
    assert DEFAULT_MAX_GIST_TOKENS == 6


# --- coverage and compression -------------------------------------------------------


def _pinned_schema():
    """One schema over two episodes sharing every token but the last."""
    episodes = (
        make("e1", content="alpha beta", tags=("grp",)),
        make("e2", content="alpha beta gamma", tags=("grp",)),
    )
    schema = derive_schemas(episodes, max_gist_tokens=2)[0]
    assert schema.gist == "alpha beta"
    return episodes, schema


def test_gist_coverage_is_an_exact_fraction():
    episodes, schema = _pinned_schema()
    # Source tokens: alpha(2) beta(2) gamma(1) = 5 occurrences; the gist
    # covers alpha and beta = 4 of them.
    assert gist_coverage(episodes, schema) == 4 / 5


def test_gist_coverage_boundaries_zero_and_one():
    # Full coverage: the gist carries every source token.
    episodes = (make("e1", content="alpha", tags=("grp",)),)
    full = derive_schemas(episodes, min_support=1, max_gist_tokens=10)[0]
    assert gist_coverage(episodes, full) == 1.0
    # Zero boundary: sources whose content carries no tokens at all.
    stopword_only = (make("e1", content="the of", tags=("grp",)),)
    hand_built = SchemaRecord(
        id="schema:grp", topic="grp", gist="alpha", source_ids=("e1",), tags=("grp",)
    )
    assert gist_coverage(stopword_only, hand_built) == 0.0
    # An unknown source id is no source: no evidence to cover, 0.0.
    unknown = SchemaRecord(
        id="schema:grp", topic="grp", gist="alpha", source_ids=("nope",), tags=("grp",)
    )
    assert gist_coverage(episodes, unknown) == 0.0


def test_gist_coverage_ignores_non_source_episodes():
    episodes, schema = _pinned_schema()
    outsider = make("e9", content="gamma delta", tags=("other",))
    assert gist_coverage(episodes + (outsider,), schema) == 4 / 5


def test_gist_coverage_refuses_foreign_schemas():
    exact_error(
        lambda: gist_coverage((make("e1"),), {"id": "schema:x"}),
        "gist_coverage needs a SchemaRecord, got dict",
    )


def test_gist_coverage_all_is_per_schema_and_ordered():
    episodes = (
        make("e1", content="alpha beta", tags=("grp",)),
        make("e2", content="alpha beta gamma", tags=("grp",)),
        make("e3", content="alpha delta", tags=("other",)),
        make("e4", content="alpha epsilon", tags=("other",)),
    )
    schemas = derive_schemas(episodes, max_gist_tokens=2)
    coverage = gist_coverage_all(episodes, schemas)
    assert coverage == tuple(
        gist_coverage(episodes, schema) for schema in schemas
    )
    assert len(coverage) == len(schemas) == 2
    assert all(0.0 <= value <= 1.0 for value in coverage)
    assert gist_coverage_all(episodes, ()) == ()
    exact_error(
        lambda: gist_coverage_all(episodes, (42,)),
        "gist_coverage_all needs SchemaRecord values, got int at position 0",
    )


def test_compression_ratio_is_schema_tokens_over_episode_tokens():
    episodes, schema = _pinned_schema()
    # Schema tokens: 2; episode tokens: 2 + 3 = 5.
    assert compression_ratio(episodes, schema) == 2 / 5
    # Bounded by 1.0 for derived schemas: a gist is a subset of its sources'
    # tokens, so the ratio can never exceed one on derived data.
    full = derive_schemas(episodes, min_support=1, max_gist_tokens=10)
    assert all(compression_ratio(episodes, record) <= 1.0 for record in full)
    # Zero boundary: sources without tokens.
    stopword_only = (make("e1", content="the of", tags=("grp",)),)
    hand_built = SchemaRecord(
        id="schema:grp", topic="grp", gist="alpha", source_ids=("e1",), tags=("grp",)
    )
    assert compression_ratio(stopword_only, hand_built) == 0.0
    exact_error(
        lambda: compression_ratio(episodes, "schema:grp"),
        "compression_ratio needs a SchemaRecord, got str",
    )


# --- module hygiene and packaging (S2) ---------------------------------------------------


def test_module_is_stdlib_only_and_has_no_environment_knob():
    source = open(os.path.join(SRC, "rhizoma", "memory", "memory_schema.py"), encoding="utf-8").read()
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
    """Extraction over explicit fields -- never an inference engine, no LLM."""
    docstring = memory_schema.__doc__ or ""
    lowered = docstring.lower()
    assert "no llm" in lowered
    assert "inference" in lowered
    assert "deterministic" in lowered
    assert "explicit curation" in lowered


def test_import_pulls_no_external_driver_and_opens_no_socket():
    script = (
        "import socket\n"
        "def _no_socket(*args, **kwargs):\n"
        "    raise AssertionError('memory_schema opened a socket')\n"
        "socket.socket = _no_socket\n"
        "socket.create_connection = _no_socket\n"
        "import sys\n"
        "before = set(sys.modules)\n"
        "import memory_schema as m\n"
        "assert callable(m.derive_schemas)\n"
        "assert callable(m.gist_coverage)\n"
        "assert callable(m.gist_coverage_all)\n"
        "assert callable(m.compression_ratio)\n"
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
    assert "memory_schema" in new_roots
    assert new_roots.isdisjoint(FORBIDDEN_ROOTS)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All schema memory tests passed.")