"""Focused contract tests for structure-aware context compaction (E10, S19).

Spec: ``odd/tasks/product-evolution.md`` E10 (S19 structure-aware compaction,
S23(a) the three-level deterministic ladder with tau_soft/tau_hard, S15
configurable lego pieces, S7 cross-cutting invariants: ``dependencies = []``,
stdlib-only, inert by default, shipped ``build_context`` path untouched).

Rules pinned here, through the public interface only:

* ``compact_context(items, max_tokens, *, mode="structure_aware",
  compactable_kinds=("episode",), pinned=(), now=None)`` — two documented
  modes; an unknown mode or a bad kind/pinned list raises ``ValueError`` with
  the exact documented message;
* ``mode="deterministic"`` delegates to the shipped ``build_context`` and is
  byte-identical to it on the same inputs (the differential pin), plus an
  empty compaction record;
* ``mode="structure_aware"`` runs the S23(a) ladder: above ``TAU_SOFT`` the
  compactable items are replaced by their gist derived through the shipped
  ``memory_schema.derive_schemas`` (never an invented summary, and each gist
  records its ``source_ids``); still above ``TAU_HARD`` the remaining
  compactable detail is pruned deterministically — protected, canonical and
  pinned items are never compacted, and protected/pinned items that alone
  exceed the budget are reported in ``dropped`` with reason ``budget``;
* the three named mechanisms are recorded: ``summarised`` (gist
  replacements), ``pruned`` (items dropped to fit, with reason) and
  ``retracted`` (items the shipped bi-temporal invalidation says are
  invalidated — recorded, never deleted);
* the result shape carries a stable key order and ``tokens_used <=
  max_tokens`` strictly on every positive-budget fixture; identical input
  produces byte-identical JSON; input items are never mutated;
* the module is stdlib-only plus the shipped siblings it composes, reads no
  environment knob, is inert (import registers nothing, opens nothing, writes
  nothing) and is registered in ``pyproject.toml`` ``py-modules`` (S7).
"""

import copy
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rhizoma.context.context_builder import build_context  # noqa: E402
from rhizoma.context.context_compaction import (  # noqa: E402
    DEFAULT_COMPACTABLE_KINDS,
    MODES,
    TAU_HARD,
    TAU_SOFT,
    compact_context,
)
from memory_schema import derive_schemas  # noqa: E402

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

# The shipped siblings context_compaction may compose (and nothing else).
SHIPPED_COMPOSED = frozenset(
    {"rhizoma.context.context_builder", "rhizoma.memory.memory_schema",
     "rhizoma.memory.contradiction"}
)


def exact_error(fn, expected):
    """Assert *fn* raises ``ValueError`` with exactly *expected* as its text."""
    with pytest.raises(ValueError) as excinfo:
        fn()
    assert str(excinfo.value) == expected


def episode(id, title, content, tags=("deploy",), kind="episode", **extra):
    """One compactable episode item (the mapping form the builder accepts)."""
    item = {"id": id, "title": title, "content": content, "tags": tags, "kind": kind}
    item.update(extra)
    return item


def protected(id, content, title=None, kind="fact", **extra):
    """One protected item: a kind outside the compactable vocabulary."""
    item = {"id": id, "content": content, "kind": kind}
    if title is not None:
        item["title"] = title
    item.update(extra)
    return item


def json_of(value):
    """Deterministic JSON of *value* for the byte-identity pins."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def ids_of(bundle_items):
    return [item.get("id") for item in bundle_items]


# --- constants and modes ------------------------------------------------------


def test_constants_are_the_documented_priors():
    assert TAU_SOFT == 0.9
    assert TAU_HARD == 1.0
    assert MODES == ("deterministic", "structure_aware")
    assert DEFAULT_COMPACTABLE_KINDS == ("episode",)


def test_unknown_mode_raises_the_exact_message():
    exact_error(
        lambda: compact_context([], 10, mode="smart"),
        "compact_context mode must be 'deterministic' or 'structure_aware', got 'smart'",
    )
    exact_error(
        lambda: compact_context([], 10, mode=None),
        "compact_context mode must be 'deterministic' or 'structure_aware', got None",
    )
    exact_error(
        lambda: compact_context([], 10, mode=42),
        "compact_context mode must be 'deterministic' or 'structure_aware', got 42",
    )


def test_bad_compactable_kinds_raise_the_exact_message():
    for bad in (42, "episode", ("",), (None,), (7,), b"episode"):
        exact_error(
            lambda bad=bad: compact_context([], 10, compactable_kinds=bad),
            "compact_context compactable_kinds must be an iterable of "
            f"non-empty strings, got {bad!r}",
        )


def test_bad_pinned_raises_the_exact_message():
    for bad in (42, "pin", ("",), (None,)):
        exact_error(
            lambda bad=bad: compact_context([], 10, pinned=bad),
            f"compact_context pinned must be an iterable of non-empty "
            f"strings, got {bad!r}",
        )


# --- deterministic mode: the differential pin -----------------------------------


def test_deterministic_mode_is_byte_identical_to_the_shipped_builder():
    """The PRESERVE differential: the builder's five fields, byte for byte."""
    fixture = [
        episode("e1", "t1", "alpha beta gamma delta " * 20),
        episode("e2", "t2", "alpha beta epsilon zeta " * 20),
        protected("p1", "P" * 80, title="tp"),
        {"id": "pin", "content": "pin content", "kind": "episode", "tags": ("deploy",)},
    ]
    for budget in (0, 5, 40, 10_000):
        result = compact_context(fixture, budget, mode="deterministic")
        bundle = build_context(fixture, max_tokens=budget)
        shipped = {
            "text": bundle.text,
            "items": bundle.items,
            "dropped": bundle.dropped,
            "tokens_used": bundle.tokens_used,
            "max_tokens": bundle.max_tokens,
        }
        carried = {
            "text": result["text"],
            "items": result["items"],
            "dropped": result["dropped"],
            "tokens_used": result["tokens_used"],
            "max_tokens": result["max_tokens"],
        }
        assert json_of(carried) == json_of(shipped), f"budget {budget}"
        assert result["mode"] == "deterministic"
        assert result["compaction"] == {
            "summarised": [],
            "pruned": [],
            "retracted": [],
            "level": 0,
        }


def test_deterministic_mode_never_runs_the_ladder():
    """Even above both thresholds, deterministic mode compacts nothing."""
    fixture = [episode(f"e{n}", f"t{n}", "alpha beta gamma " * 40) for n in range(4)]
    result = compact_context(fixture, 10, mode="deterministic")
    assert result["compaction"]["level"] == 0
    assert result["compaction"]["summarised"] == []
    assert result["compaction"]["pruned"] == []
    assert result["compaction"]["retracted"] == []
    assert result["tokens_used"] <= 10


# --- result shape and key order ---------------------------------------------------


def test_result_shape_has_the_documented_stable_key_order():
    result = compact_context([episode("e1", "t1", "c")], 100)
    assert list(result) == [
        "mode",
        "text",
        "items",
        "dropped",
        "tokens_used",
        "max_tokens",
        "compaction",
    ]
    assert list(result["compaction"]) == ["summarised", "pruned", "retracted", "level"]
    assert result["mode"] == "structure_aware"


# --- the ladder: level 0 ---------------------------------------------------------


def test_level_zero_when_usage_is_within_the_soft_threshold():
    fixture = [
        episode("e1", "t1", "alpha beta " * 5),
        episode("e2", "t2", "alpha gamma " * 5),
        protected("p1", "P" * 20, title="tp"),
    ]
    usage = build_context(fixture, max_tokens=1 << 40).tokens_used
    result = compact_context(fixture, usage * 2, mode="structure_aware")
    assert result["compaction"]["level"] == 0
    assert result["compaction"]["summarised"] == []
    assert result["compaction"]["pruned"] == []
    assert sorted(ids_of(result["items"])) == ["e1", "e2", "p1"]
    assert result["tokens_used"] <= result["max_tokens"]


# --- the ladder: level 1, gist replacement ----------------------------------------


def test_level_one_replaces_compactable_episodes_with_the_shipped_gist():
    """Above TAU_SOFT the episodes become gists derived through the shipped
    ``derive_schemas`` -- never an invented summary -- and each gist records
    its ``source_ids`` (the original episode ids)."""
    c1 = "alpha beta gamma delta " * 20
    c2 = "alpha beta epsilon zeta " * 20
    fixture = [
        episode("e1", "t1", c1),
        episode("e2", "t2", c2),
        protected("p1", "P" * 40, title="tp"),
    ]
    usage = build_context(fixture, max_tokens=1 << 40).tokens_used
    # usage > 0.9 * budget (triggers the ladder) and the gisted working set
    # still fits the budget (stays at level 1).
    budget = usage // 2
    assert usage > TAU_SOFT * budget

    result = compact_context(fixture, budget, mode="structure_aware")
    assert result["compaction"]["level"] == 1

    # The gist text comes from the shipped derivation, computed here the same
    # way -- not an invented summary.
    expected = derive_schemas(
        [
            {"id": "e1", "title": "t1", "content": c1, "tags": ("deploy",)},
            {"id": "e2", "title": "t2", "content": c2, "tags": ("deploy",)},
        ]
    )[0]
    assert result["compaction"]["summarised"] == [
        {
            "id": expected.id,
            "topic": expected.topic,
            "gist": expected.gist,
            "source_ids": list(expected.source_ids),
            "token_count": expected.token_count,
        }
    ]
    assert expected.id == "schema:deploy"
    assert expected.source_ids == ("e1", "e2")

    item_ids = ids_of(result["items"])
    assert expected.id in item_ids
    assert "e1" not in item_ids and "e2" not in item_ids
    assert expected.gist in result["text"]
    assert c1 not in result["text"] and c2 not in result["text"]
    assert "P" * 40 in result["text"]  # the protected item survives
    assert result["tokens_used"] <= budget


def test_level_one_keeps_untagged_and_singleton_episodes_ungisted():
    """The shipped derivation skips untagged episodes and groups below
    ``min_support``: those compactable items stay as detail (level 2 prunes
    them), they are never silently dropped at level 1."""
    fixture = [
        episode("solo", "ts", "alpha beta gamma " * 5, tags=("solo",)),
        episode("bare", "tb", "alpha beta gamma " * 5, tags=()),
        protected("p1", "P" * 20, title="tp"),
    ]
    usage = build_context(fixture, max_tokens=1 << 40).tokens_used
    budget = usage // 2
    result = compact_context(fixture, budget, mode="structure_aware")
    # The gist cannot cover them; whether the ladder lands at 1 or 2, the
    # episodes are never summarised and nothing is invented.
    assert result["compaction"]["summarised"] == []
    assert result["compaction"]["level"] in (1, 2)
    if result["compaction"]["level"] == 1:
        assert sorted(ids_of(result["items"])) == ["bare", "p1", "solo"]


def test_level_two_prunes_compactable_detail_only():
    """Still above TAU_HARD after the gisting: the remaining compactable
    detail is pruned deterministically; protected and pinned items survive."""
    pair_content = "alpha beta gamma delta " * 20
    fixture = [
        episode("e1", "t1", pair_content),
        episode("e2", "t2", "alpha beta epsilon zeta " * 20),
        episode("solo", "ts", "alpha beta gamma " * 40, tags=("solo",)),
        protected("p1", "P" * 60, title="tp"),
    ]
    usage = build_context(fixture, max_tokens=1 << 40).tokens_used
    budget = 80
    assert usage > TAU_SOFT * budget

    result = compact_context(fixture, budget, mode="structure_aware")
    assert result["compaction"]["level"] == 2

    pruned = result["compaction"]["pruned"]
    assert [entry["id"] for entry in pruned] == ["solo"]
    assert pruned[0]["reason"] == "budget"
    assert pruned[0]["kind"] == "episode"
    assert pruned[0]["source_ids"] == []

    # The gisted pair is recorded with its provenance.
    assert result["compaction"]["summarised"][0]["source_ids"] == ["e1", "e2"]
    # Protected survives with full detail; pruned detail is gone from the text.
    assert "P" * 60 in result["text"]
    assert "alpha beta gamma " * 40 not in result["text"]
    assert result["tokens_used"] <= budget


def test_pinned_episode_survives_with_full_detail():
    """A pinned id is never compacted, even of a compactable kind above the
    thresholds: it keeps its full content while its gisterable peers collapse."""
    pin_content = "alpha beta gamma delta " * 40
    fixture = [
        episode("pin", "tp", pin_content),
        episode("e1", "t1", "alpha beta gamma delta " * 20),
        episode("e2", "t2", "alpha beta epsilon zeta " * 20),
    ]
    usage = build_context(fixture, max_tokens=1 << 40).tokens_used
    # One token below the full usage: the ladder triggers (usage > 0.9 * b)
    # and the gisted working set still fits, so the pinned item is never
    # touched at any level.
    budget = usage - 1
    assert usage > TAU_SOFT * budget

    result = compact_context(fixture, budget, pinned=("pin",), mode="structure_aware")
    item_ids = ids_of(result["items"])
    assert "pin" in item_ids
    assert pin_content in result["text"]
    # The peers still collapse through the shipped derivation.
    assert result["compaction"]["summarised"][0]["source_ids"] == ["e1", "e2"]
    assert result["compaction"]["level"] in (1, 2)
    assert result["tokens_used"] <= budget


def test_protected_items_survive_at_every_level():
    fixture = [
        episode("e1", "t1", "alpha beta gamma " * 40),
        episode("e2", "t2", "alpha beta gamma " * 40),
        protected("p1", "PROTECTED-CONTENT " * 10, title="tp"),
    ]
    usage = build_context(fixture, max_tokens=1 << 40).tokens_used
    for budget in (usage // 2, usage // 4, 10_000):
        result = compact_context(fixture, budget, mode="structure_aware")
        assert "PROTECTED-CONTENT " * 10 in result["text"], f"budget {budget}"
        assert result["tokens_used"] <= budget


def test_over_budget_protected_items_are_reported_dropped_with_reason_budget():
    """Protected/pinned items that alone exceed the budget are reported in
    ``dropped`` with reason ``budget`` -- never silently cut."""
    fixture = [
        protected("big", "B" * 400, title="tb"),
        protected("small", "S" * 20, title="ts"),
    ]
    result = compact_context(fixture, 30, mode="structure_aware")
    assert result["compaction"]["level"] == 2
    assert result["compaction"]["pruned"] == []
    dropped_ids = [entry.get("id") for entry in result["dropped"]]
    assert "big" in dropped_ids
    for entry in result["dropped"]:
        assert entry["reason"] == "budget"
    assert "B" * 400 not in result["text"]
    assert "S" * 20 in result["text"]
    assert result["tokens_used"] <= 30


# --- canonical signals -------------------------------------------------------------


def test_canonical_records_are_never_compacted():
    """The shipped canonical signals: the ``memory_schema`` derived-id prefix
    ``schema:`` and the durable provenance sources ``knowledge``/``ontology``."""
    fixture = [
        {
            "id": "schema:archive",
            "title": "archive",
            "content": "CANONICAL-CONTENT " * 20,
            "kind": "episode",
            "tags": ("deploy",),
        },
        {"id": "know", "source": "knowledge", "content": "K" * 80, "kind": "episode"},
        {"id": "onto", "source": "ontology", "content": "O" * 80, "kind": "episode"},
        episode("e1", "t1", "alpha beta gamma " * 20),
        episode("e2", "t2", "alpha beta gamma " * 20),
    ]
    usage = build_context(fixture, max_tokens=1 << 40).tokens_used
    # One token below the full usage: the ladder triggers and the gisted set
    # fits, so the canonical items are the ones that must survive untouched.
    budget = usage - 1
    result = compact_context(fixture, budget, mode="structure_aware")
    text = result["text"]
    assert "CANONICAL-CONTENT " * 20 in text  # the canonical schema: item survives
    assert "K" * 80 in text and "O" * 80 in text
    pruned_ids = [entry["id"] for entry in result["compaction"]["pruned"]]
    summarised_source_ids = {
        source
        for entry in result["compaction"]["summarised"]
        for source in entry["source_ids"]
    }
    assert not ({"schema:archive", "know", "onto"} & set(pruned_ids))
    assert not ({"schema:archive", "know", "onto"} & summarised_source_ids)
    # The genuinely compactable peers still collapse through the derivation.
    assert result["compaction"]["summarised"][0]["source_ids"] == ["e1", "e2"]
    assert result["tokens_used"] <= budget


def test_custom_compactable_kinds_vocabulary():
    """The compactable vocabulary is the caller's: ``kind="fact"`` items are
    gisted when ``("fact",)`` is declared compactable."""
    fixture = [
        {
            "id": "f1",
            "title": "t1",
            "content": "alpha beta gamma delta " * 20,
            "kind": "fact",
            "tags": ("grp",),
        },
        {
            "id": "f2",
            "title": "t2",
            "content": "alpha beta epsilon zeta " * 20,
            "kind": "fact",
            "tags": ("grp",),
        },
        protected("p1", "P" * 40, title="tp"),
    ]
    usage = build_context(fixture, max_tokens=1 << 40).tokens_used
    result = compact_context(
        fixture, usage // 2, mode="structure_aware", compactable_kinds=("fact",)
    )
    assert result["compaction"]["level"] == 1
    assert result["compaction"]["summarised"][0]["source_ids"] == ["f1", "f2"]


def test_kind_is_read_from_kind_then_layer_and_never_guessed():
    """An item declaring its layer instead of its kind is compactable; an item
    declaring no kind at all is protected -- compaction never guesses."""
    layer_item = {
        "id": "l1",
        "title": "t1",
        "content": "alpha beta gamma delta " * 20,
        "layer": "episode",
        "tags": ("grp",),
    }
    no_kind = {
        "id": "n1",
        "title": "t1",
        "content": "alpha beta gamma delta " * 20,
        "tags": ("grp",),
    }
    peer = episode("e3", "t3", "alpha beta epsilon zeta " * 20, tags=("grp",))
    fixture = [layer_item, no_kind, peer]
    usage = build_context(fixture, max_tokens=1 << 40).tokens_used
    result = compact_context(fixture, usage // 2, mode="structure_aware")
    summarised_sources = {
        source
        for entry in result["compaction"]["summarised"]
        for source in entry["source_ids"]
    }
    # The layer-declaring item is gisted alongside its kind-declaring peer...
    assert "l1" in summarised_sources
    # ...while the untyped item is protected: never gisted whatever the ladder.
    assert "n1" not in summarised_sources


# --- retracted: the bi-temporal invalidation record --------------------------------


def test_retracted_items_are_recorded_not_deleted():
    """The shipped contradiction layer says the earlier memory of the pair is
    invalidated (``temporal_change``): the compaction record carries the
    invalidation marker and the item stays in the pool -- never deleted."""
    fixture = [
        {
            "id": "a",
            "title": "ta",
            "content": "El usuario trabaja con Python.",
            "created_at": 100,
            "kind": "fact",
        },
        {
            "id": "b",
            "title": "tb",
            "content": "El usuario ha migrado a Rust.",
            "created_at": 200,
            "kind": "fact",
        },
        {
            "id": "c",
            "title": "tc",
            "content": "El servidor corre en el puerto 8000.",
            "created_at": 50,
            "kind": "fact",
        },
    ]
    result = compact_context(fixture, 10_000, mode="structure_aware", now=999.0)
    assert result["compaction"]["retracted"] == [
        {
            "id": "a",
            "kind": "temporal_change",
            "relation": "supersedes",
            "superseded_by": "b",
            "weight": 1.0,
            "valid_at": 100.0,
            "invalid_at": 200.0,
        }
    ]
    # Recorded, never deleted: both memories stay in the pool.
    assert sorted(ids_of(result["items"])) == ["a", "b", "c"]
    assert "El usuario trabaja con Python." in result["text"]


def test_retracted_record_carries_no_clock_derived_field():
    """The sidecar entry's transaction stamp ``expired_at`` is clock-derived;
    the compaction record drops it so identical input stays byte-identical."""
    fixture = [
        {"id": "a", "content": "El usuario trabaja con Python.", "created_at": 100},
        {"id": "b", "content": "El usuario ha migrado a Rust.", "created_at": 200},
    ]
    result = compact_context(fixture, 10_000, mode="structure_aware")
    assert result["compaction"]["retracted"]
    assert "expired_at" not in result["compaction"]["retracted"][0]


# --- strict budget, determinism, immutability --------------------------------------


@pytest.mark.parametrize(
    "fixture,budget",
    [
        ([episode("e1", "t1", "alpha beta " * 40), protected("p1", "P" * 40)], 25),
        ([episode("e1", "t1", "c", tags=("g",)), episode("e2", "t2", "c2", tags=("g",))], 5),
        ([protected("p1", "P" * 400)], 10),
        ([], 10),
    ],
)
def test_tokens_used_never_exceeds_max_tokens(fixture, budget):
    result = compact_context(fixture, budget, mode="structure_aware")
    assert result["tokens_used"] <= budget
    assert result["max_tokens"] == budget


def test_identical_input_produces_byte_identical_json():
    fixture = [
        episode("e1", "t1", "alpha beta gamma delta " * 20),
        episode("e2", "t2", "alpha beta epsilon zeta " * 20, created_at=50),
        protected("p1", "P" * 40, title="tp"),
        {"id": "a", "content": "El usuario trabaja con Python.", "created_at": 100},
        {"id": "b", "content": "El usuario ha migrado a Rust.", "created_at": 200},
    ]
    first = compact_context(fixture, 120, mode="structure_aware", now=7.0)
    second = compact_context(fixture, 120, mode="structure_aware", now=7.0)
    assert json_of(first) == json_of(second)
    # The record carries no clock-derived field, so even the wall-clock default
    # (now=None) is byte-identical across calls.
    wall1 = compact_context(fixture, 120, mode="structure_aware")
    wall2 = compact_context(fixture, 120, mode="structure_aware")
    assert json_of(wall1) == json_of(wall2)
    det1 = compact_context(fixture, 120, mode="deterministic")
    det2 = compact_context(fixture, 120, mode="deterministic")
    assert json_of(det1) == json_of(det2)


def test_input_items_are_never_mutated():
    fixture = [
        episode("e1", "t1", "alpha beta gamma delta " * 20),
        episode("e2", "t2", "alpha beta epsilon zeta " * 20),
        protected("p1", "P" * 400, title="tp"),
        {"id": "a", "content": "El usuario trabaja con Python.", "created_at": 100},
        {"id": "b", "content": "El usuario ha migrado a Rust.", "created_at": 200},
    ]
    snapshot = copy.deepcopy(fixture)
    compact_context(fixture, 120, mode="structure_aware", now=7.0)
    compact_context(fixture, 120, mode="deterministic")
    compact_context(fixture, 0, mode="structure_aware")
    assert fixture == snapshot


# --- degenerate budgets ---------------------------------------------------------------


def test_non_positive_budget_reports_everything_dropped_with_reason_budget():
    fixture = [episode("e1", "t1", "c"), protected("p1", "P")]
    result = compact_context(fixture, 0, mode="structure_aware")
    assert result["text"] == ""
    assert result["items"] == []
    assert [entry.get("id") for entry in result["dropped"]] == ["e1", "p1"]
    assert all(entry["reason"] == "budget" for entry in result["dropped"])
    assert result["tokens_used"] == 0
    assert result["compaction"]["level"] == 0


# --- module hygiene and packaging (S7) -------------------------------------------------


def test_module_is_stdlib_plus_shipped_and_has_no_environment_knob():
    import ast

    source = open(os.path.join(SRC, "rhizoma", "context", "context_compaction.py"), encoding="utf-8").read()
    tree = ast.parse(source)
    allowed = set(sys.stdlib_module_names) | SHIPPED_COMPOSED
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name in allowed, alias.name
        elif isinstance(node, ast.ImportFrom) and not node.level:
            assert (node.module or "") in allowed, node.module
    # Inert by default: no environment knob exists, unset or otherwise.
    assert "os.environ" not in source
    assert "getenv" not in source


def test_module_documents_its_boundaries():
    """Compaction is a composition of shipped surfaces -- never a new engine,
    no model, no deletion."""
    import rhizoma.context.context_compaction as context_compaction

    docstring = (context_compaction.__doc__ or "").lower()
    assert "deterministic" in docstring
    assert "never" in docstring
    assert "delete" in docstring or "deletion" in docstring
    assert "provenance" in docstring


def test_import_pulls_no_external_driver_opens_no_socket_and_writes_nothing():
    script = (
        "import socket\n"
        "def _no_socket(*args, **kwargs):\n"
        "    raise AssertionError('context_compaction opened a socket')\n"
        "socket.socket = _no_socket\n"
        "socket.create_connection = _no_socket\n"
        "import os\n"
        "before = dict(os.environ)\n"
        "import sys\n"
        "before_mods = set(sys.modules)\n"
        "import rhizoma.context.context_compaction as m\n"
        "assert callable(m.compact_context)\n"
        "assert m.TAU_SOFT == 0.9 and m.TAU_HARD == 1.0\n"
        "assert m.MODES == ('deterministic', 'structure_aware')\n"
        "assert dict(os.environ) == before, 'import changed the environment'\n"
        "after = set(sys.modules)\n"
        "print('ok')\n"
        "print(','.join(sorted(after - before_mods)))\n"
    )
    env = {"PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=scratch,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr
        # Inert: the import wrote nothing anywhere.
        assert os.listdir(scratch) == [], "import wrote files into the cwd"
    lines = completed.stdout.splitlines()
    assert lines[0] == "ok"
    new_mods = {name for name in lines[1].split(",") if name}
    new_roots = {name.split(".")[0] for name in new_mods}
    assert "rhizoma.context.context_compaction" in new_mods
    assert new_roots.isdisjoint(FORBIDDEN_ROOTS)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All context compaction tests passed.")