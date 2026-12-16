"""Agent-contextual retrieval filters (audit S3, task T2) over the T1 scope API.

Spec: ``odd/tasks/audit-improvements.md`` S3 -- a coding agent must not
retrieve exactly what a research agent retrieves -- with the filter fields the
task contract names: agent, project, user, kind (memory/source type), date
window (``since``/``until``, inclusive), ``min_trust``, permissions
(private/shared/public visibility, ``include_private``) and the expiry handling
``candidate_store.scope_matches`` already defines.

Rules pinned here, and nothing else:

* ``SmartRetrieval.smart_search`` and ``SmartRetrieval.find_related`` accept an
  optional ``scope`` mapping (keyword and positional compatible with existing
  calls) and filter candidates/results via ``candidate_store.scope_matches``;
* filtering applies to caller-supplied keyword/corpus results **and** to the
  DB/source candidate path (which reaches the core as keyword_results/corpus):
  a filtered-out candidate never reaches scoring or output;
* a filter that excludes everything returns ``[]`` without error;
* ``scope=None`` or an empty mapping leaves behavior byte-for-byte unchanged;
* an unknown ``kind``/``visibility``, or a non-mapping scope, fails loudly;
* ``ContextRetrieval.search`` / ``ContextRetrieval.related`` accept and forward
  ``scope`` to the retrieval core;
* the MCP tools publish an optional ``scope`` object in their input schema,
  forward it through ``handle_call``/``run_smart_search``/``run_find_related``,
  and reject an unknown kind/visibility through the handlers' error path.

Stdlib only; every provider is a deterministic fake, no test opens a socket,
touches ``~/.engram`` or writes outside ``tmp_path``.
"""

import json
import os
import re
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(REPO, "src"))
sys.path.append(os.path.join(REPO, "tools", "mcp"))

from candidate_store import (  # noqa: E402  (path setup must run first)
    SOURCE_KINDS,
    VISIBILITY_LEVELS,
)
from providers import KeywordProvider, Provider  # noqa: E402
from smart_retrieval import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

from jai_context_retrieval import ContextRetrieval  # noqa: E402


class FakeSemanticProvider(Provider):
    """Deterministic 2-dim embed that records every text it was asked to embed.

    dim0 fires on "isolation", dim1 on "worktree", so the ranking is the same
    on every machine, and ``embedded`` is how a test observes which candidates
    actually reached the scoring stage.
    """

    def __init__(self):
        self.embedded = []

    def embed(self, texts):
        self.embedded.extend(texts)
        return [
            [1.0 if "isolation" in t else 0.0, 1.0 if "worktree" in t else 0.0]
            for t in texts
        ]

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "fake-semantic"


def make_retrieval(provider=None):
    """A retriever with in-memory caches: no I/O at all."""
    return SmartRetrieval(
        provider=FakeSemanticProvider() if provider is None else provider,
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )


def keyword_retrieval(provider=None):
    """The keyword fallback branch, for tests that must stay I/O-free."""
    return SmartRetrieval(
        provider=KeywordProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )


def row(rid, content="worktree isolation notes", **scope_fields):
    """One candidate row, its scope nested under ``scope``."""
    r = {"id": rid, "title": "t%d" % rid, "content": content, "keyword_score": 0.5}
    if scope_fields:
        r["scope"] = scope_fields
    return r


def flat_row(rid, **scope_fields):
    """The same row with the scope fields sitting directly on it."""
    r = {"id": rid, "title": "t%d" % rid, "content": "worktree isolation notes"}
    r.update(scope_fields)
    return r


# A corpus that exercises every filter field at once.
SCOPED_ROWS = [
    row(1, "worktree isolation notes", kind="project", project="alpha",
        user="javi", agent="coder", visibility="shared", trust=0.9,
        created_at="2026-06-15T00:00:00+00:00"),
    row(2, "worktree dataset study", kind="project", project="beta",
        user="ana", agent="researcher", visibility="shared", trust=0.4,
        created_at="2026-06-10T00:00:00+00:00"),
    row(3, "worktree unrelated jargon", kind="technical", project="alpha",
        user="javi", agent="coder", visibility="private", trust=0.95,
        created_at="2026-06-20T00:00:00+00:00"),
    row(4, "worktree recipe", kind="documentation", project="beta",
        user="ana", agent="researcher", visibility="public", trust=0.8,
        created_at="2026-05-01T00:00:00+00:00"),
]

QUERY = "worktree isolation"


# --------------------------------------------------------------------------
# 1. Backward compatibility: no filter changes nothing.
# --------------------------------------------------------------------------


def test_smart_search_without_scope_is_byte_identical():
    retrieval = keyword_retrieval()
    baseline = retrieval.smart_search(QUERY, keyword_results=SCOPED_ROWS)
    explicit_none = retrieval.smart_search(QUERY, keyword_results=SCOPED_ROWS, scope=None)
    empty = retrieval.smart_search(QUERY, keyword_results=SCOPED_ROWS, scope={})

    # Both json.dumps calls without sort_keys: key *order* is part of the bytes.
    assert json.dumps(explicit_none) == json.dumps(baseline)
    assert json.dumps(empty) == json.dumps(baseline)


def test_find_related_without_scope_is_byte_identical():
    retrieval = make_retrieval()
    baseline = retrieval.find_related(
        1, content="worktree isolation notes", corpus=SCOPED_ROWS, top_k=3
    )
    explicit_none = retrieval.find_related(
        1, content="worktree isolation notes", corpus=SCOPED_ROWS, top_k=3, scope=None
    )
    empty = retrieval.find_related(
        1, content="worktree isolation notes", corpus=SCOPED_ROWS, top_k=3, scope={}
    )
    assert baseline
    assert json.dumps(explicit_none) == json.dumps(baseline)
    assert json.dumps(empty) == json.dumps(baseline)


def test_smart_search_scope_is_keyword_and_positional_compatible():
    retrieval = keyword_retrieval()
    positional = retrieval.smart_search(QUERY, SCOPED_ROWS, 10, {"agent": "coder"})
    keyword = retrieval.smart_search(
        QUERY, SCOPED_ROWS, top_k=10, scope={"agent": "coder"}
    )
    assert json.dumps(positional) == json.dumps(keyword)
    assert [r["id"] for r in positional] == [1, 3]


# --------------------------------------------------------------------------
# 2. Each S3 filter field, on the keyword branch (no scoring involved).
# --------------------------------------------------------------------------


def _ids(results):
    return [r["id"] for r in results]


def test_scope_filters_by_agent():
    retrieval = keyword_retrieval()
    results = retrieval.smart_search(
        QUERY, keyword_results=SCOPED_ROWS, scope={"agent": "coder"}
    )
    assert _ids(results) == [1, 3]


def test_scope_filters_by_project():
    retrieval = keyword_retrieval()
    results = retrieval.smart_search(
        QUERY, keyword_results=SCOPED_ROWS, scope={"project": "beta"}
    )
    assert _ids(results) == [2, 4]


def test_scope_filters_by_user():
    retrieval = keyword_retrieval()
    results = retrieval.smart_search(
        QUERY, keyword_results=SCOPED_ROWS, scope={"user": "ana"}
    )
    assert _ids(results) == [2, 4]


def test_scope_filters_by_kind():
    retrieval = keyword_retrieval()
    results = retrieval.smart_search(
        QUERY, keyword_results=SCOPED_ROWS, scope={"kind": "project"}
    )
    assert _ids(results) == [1, 2]
    results = retrieval.smart_search(
        QUERY, keyword_results=SCOPED_ROWS, scope={"kind": "documentation"}
    )
    assert _ids(results) == [4]


def test_scope_date_window_is_inclusive_on_both_bounds():
    retrieval = keyword_retrieval()
    rows = [row(1, created_at="2026-06-15T00:00:00+00:00")]
    # An item carrying no created_at is never excluded by the window.
    rows.append(row(2))

    # since == created_at keeps it (inclusive).
    kept = retrieval.smart_search(
        QUERY, keyword_results=rows, scope={"since": "2026-06-15T00:00:00+00:00"}
    )
    assert _ids(kept) == [1, 2]
    # until == created_at keeps it (inclusive).
    kept = retrieval.smart_search(
        QUERY, keyword_results=rows, scope={"until": "2026-06-15T00:00:00+00:00"}
    )
    assert _ids(kept) == [1, 2]
    # A window that ends before the item excludes it...
    kept = retrieval.smart_search(
        QUERY, keyword_results=rows, scope={"until": "2026-06-14T23:59:59+00:00"}
    )
    assert _ids(kept) == [2]
    # ...and one that starts after it excludes it.
    kept = retrieval.smart_search(
        QUERY, keyword_results=rows, scope={"since": "2026-06-16T00:00:00+00:00"}
    )
    assert _ids(kept) == [2]


def test_scope_min_trust_is_at_least_and_excludes_trustless_items():
    retrieval = keyword_retrieval()
    rows = [
        row(1, trust=0.9),
        row(2, trust=0.5),
        row(3, trust=0.49),
        row(4),  # no trust at all
    ]
    results = retrieval.smart_search(QUERY, keyword_results=rows, scope={"min_trust": 0.5})
    assert _ids(results) == [1, 2]


def test_scope_visibility_shared_and_public_match_exactly():
    retrieval = keyword_retrieval()
    shared = retrieval.smart_search(
        QUERY, keyword_results=SCOPED_ROWS, scope={"visibility": "shared"}
    )
    assert _ids(shared) == [1, 2]
    public = retrieval.smart_search(
        QUERY, keyword_results=SCOPED_ROWS, scope={"visibility": "public"}
    )
    assert _ids(public) == [4]


def test_scope_private_rules():
    retrieval = keyword_retrieval()
    rows = [
        # Private with an agent identity: only a filter carrying the same agent
        # (or the same user) sees it.
        row(1, visibility="private", agent="coder"),
        # Private with a user identity: only the same user sees it.
        row(2, visibility="private", user="javi"),
        # Private declaring neither identity: only include_private sees it.
        row(3, visibility="private"),
    ]

    kept = retrieval.smart_search(QUERY, keyword_results=rows, scope={"agent": "coder"})
    assert _ids(kept) == [1]

    kept = retrieval.smart_search(QUERY, keyword_results=rows, scope={"user": "javi"})
    assert _ids(kept) == [2]

    # A non-matching identity never sees the private row, and include_private
    # does not help a row that declares an identity the filter does not carry.
    kept = retrieval.smart_search(
        QUERY, keyword_results=rows,
        scope={"agent": "researcher", "include_private": True},
    )
    assert _ids(kept) == []

    # include_private admits the identity-less private row, and nothing else
    # does.
    kept = retrieval.smart_search(
        QUERY, keyword_results=rows, scope={"include_private": True}
    )
    assert _ids(kept) == [3]

    # Any other filter without the matching identity excludes every private row.
    kept = retrieval.smart_search(QUERY, keyword_results=rows, scope={"kind": "project"})
    assert _ids(kept) == []


def test_scope_expiry_rules():
    retrieval = keyword_retrieval()
    # A non-empty filter that the rows must pass for another reason: give every
    # row the same user so the only difference under test is expiry.
    rows = [
        row(1, user="javi", expires_at="2000-01-01T00:00:00+00:00"),  # long expired
        row(2, user="javi", expires_at="2999-01-01T00:00:00+00:00"),  # still valid
        row(3, user="javi"),                                          # no expiry at all
    ]
    kept = retrieval.smart_search(QUERY, keyword_results=rows, scope={"user": "javi"})
    assert _ids(kept) == [2, 3]
    kept = retrieval.smart_search(
        QUERY, keyword_results=rows,
        scope={"user": "javi", "include_expired": True},
    )
    assert _ids(kept) == [1, 2, 3]


def test_scope_combination_of_fields():
    retrieval = keyword_retrieval()
    results = retrieval.smart_search(
        QUERY,
        keyword_results=SCOPED_ROWS,
        scope={"project": "alpha", "kind": "project", "min_trust": 0.5, "visibility": "shared"},
    )
    assert _ids(results) == [1]


def test_scope_accepts_a_flat_row_scope_and_a_nested_one():
    retrieval = keyword_retrieval()
    flat = [flat_row(1, kind="project", project="alpha"), flat_row(2, kind="technical")]
    results = retrieval.smart_search(QUERY, keyword_results=flat, scope={"kind": "project"})
    assert _ids(results) == [1]


# --------------------------------------------------------------------------
# 3. Excluding everything is an empty list, never an error; filtered-out
#    candidates never reach scoring.
# --------------------------------------------------------------------------


def test_scope_excluding_everything_returns_an_empty_list():
    retrieval = keyword_retrieval()
    results = retrieval.smart_search(
        QUERY, keyword_results=SCOPED_ROWS, scope={"agent": "nobody"}
    )
    assert results == []


def test_filtered_candidates_never_reach_the_scoring_stage():
    provider = FakeSemanticProvider()
    retrieval = make_retrieval(provider)
    results = retrieval.smart_search(
        QUERY,
        keyword_results=[
            row(1, "worktree isolation notes", agent="coder"),
            row(2, "worktree secret draft", agent="researcher"),
        ],
        scope={"agent": "coder"},
    )
    assert _ids(results) == [1]
    assert provider.embedded == [QUERY, "worktree isolation notes"], (
        "a filtered-out candidate must never be embedded: %r" % (provider.embedded,)
    )


def test_find_related_filters_the_corpus_and_never_embeds_the_rest():
    provider = FakeSemanticProvider()
    retrieval = make_retrieval(provider)
    results = retrieval.find_related(
        1,
        content="worktree isolation notes",
        corpus=[
            row(2, "worktree dataset isolation", agent="coder"),
            row(3, "worktree private draft", agent="researcher"),
        ],
        scope={"agent": "coder"},
    )
    assert _ids(results) == [2]
    assert "worktree private draft" not in provider.embedded


def test_find_related_scope_excluding_everything_is_an_empty_answer():
    retrieval = make_retrieval()
    results = retrieval.find_related(
        1, content="worktree isolation notes", corpus=SCOPED_ROWS, scope={"agent": "nobody"}
    )
    assert results == []
    # An explainable empty, through the existing reason vocabulary: nothing in
    # the corpus was left to compare against.
    assert retrieval.related_diagnostics["reason"] == "no_candidates"


def test_find_related_scope_is_keyword_and_positional_compatible():
    retrieval = make_retrieval()
    positional = retrieval.find_related(
        1, "worktree isolation notes", SCOPED_ROWS, 10, {"agent": "coder"}
    )
    keyword = retrieval.find_related(
        1,
        content="worktree isolation notes",
        corpus=SCOPED_ROWS,
        top_k=10,
        scope={"agent": "coder"},
    )
    assert json.dumps(positional) == json.dumps(keyword)
    # Row 1 passes the scope but is the observation itself, so it is excluded;
    # row 3 (private, agent coder) passes the private rule via the same agent.
    assert _ids(positional) == [3]


# --------------------------------------------------------------------------
# 4. A bad scope fails loudly instead of looking like a working filter.
# --------------------------------------------------------------------------


def test_an_unknown_scope_kind_raises_naming_the_allowed_values():
    retrieval = keyword_retrieval()
    with pytest.raises(ValueError) as excinfo:
        retrieval.smart_search(QUERY, keyword_results=SCOPED_ROWS, scope={"kind": "banana"})
    message = str(excinfo.value)
    assert "unknown scope kind" in message
    assert "banana" in message
    for kind in SOURCE_KINDS:
        assert repr(kind) in message


def test_an_unknown_scope_visibility_raises_naming_the_allowed_values():
    retrieval = keyword_retrieval()
    with pytest.raises(ValueError) as excinfo:
        retrieval.find_related(
            1, content="worktree isolation notes", corpus=SCOPED_ROWS,
            scope={"visibility": "secret"},
        )
    message = str(excinfo.value)
    assert "unknown scope visibility" in message
    assert "secret" in message
    for level in VISIBILITY_LEVELS:
        assert repr(level) in message


def test_a_non_mapping_scope_raises():
    retrieval = keyword_retrieval()
    with pytest.raises(TypeError):
        retrieval.smart_search(QUERY, keyword_results=SCOPED_ROWS, scope=["project"])


def test_filtering_never_mutates_the_callers_rows():
    retrieval = keyword_retrieval()
    rows = [dict(r) for r in SCOPED_ROWS]
    snapshot = json.dumps(rows)
    retrieval.smart_search(QUERY, keyword_results=rows, scope={"agent": "coder"})
    retrieval.find_related(1, content=QUERY, corpus=rows, scope={"agent": "coder"})
    assert json.dumps(rows) == snapshot


# --------------------------------------------------------------------------
# 5. The facade forwards scope to the retrieval core.
# --------------------------------------------------------------------------


class RecordingCore:
    """A duck-typed retrieval core that records what the facade forwarded."""

    def __init__(self):
        self.search_calls = []
        self.related_calls = []

    def smart_search(self, query, keyword_results=None, top_k=None, scope=None):
        self.search_calls.append(
            {"query": query, "keyword_results": keyword_results, "top_k": top_k, "scope": scope}
        )
        return []

    def find_related(self, obs_id, content=None, corpus=None, top_k=5, scope=None):
        self.related_calls.append(
            {
                "obs_id": obs_id,
                "content": content,
                "corpus": corpus,
                "top_k": top_k,
                "scope": scope,
            }
        )
        return []


def test_facade_search_forwards_scope():
    core = RecordingCore()
    facade = ContextRetrieval(retrieval=core, env={})
    facade.search(QUERY, keyword_results=SCOPED_ROWS, top_k=3, scope={"agent": "coder"})
    assert core.search_calls == [
        {"query": QUERY, "keyword_results": SCOPED_ROWS, "top_k": 3, "scope": {"agent": "coder"}}
    ]


def test_facade_related_forwards_scope():
    core = RecordingCore()
    facade = ContextRetrieval(retrieval=core, env={})
    facade.related(
        1, content=QUERY, corpus=SCOPED_ROWS, top_k=2, scope={"agent": "coder"}
    )
    assert core.related_calls == [
        {
            "obs_id": 1,
            "content": QUERY,
            "corpus": SCOPED_ROWS,
            "top_k": 2,
            "scope": {"agent": "coder"},
        }
    ]


def test_facade_search_and_related_filter_with_scope_end_to_end():
    facade = ContextRetrieval(
        retrieval=make_retrieval(), env={"JAI_CTX_MODE": "read"}
    )
    search = facade.search(QUERY, keyword_results=SCOPED_ROWS, scope={"agent": "coder"})
    assert _ids(search) == [1, 3]
    related = facade.related(
        1, content="worktree isolation notes", corpus=SCOPED_ROWS, scope={"agent": "coder"}
    )
    # Rows 1 and 3 pass the scope; row 1 is the observation itself, so only 3.
    assert _ids(related) == [3]


# --------------------------------------------------------------------------
# 6. The MCP transport: schema, forwarding, and rejection through the existing
#    error path.
# --------------------------------------------------------------------------


def test_mcp_tools_publish_an_optional_scope_object():
    import jai_context_retrieval_mcp as mcp

    for name in ("smart_search", "find_related"):
        schema = mcp.TOOLS[name]["inputSchema"]
        assert schema["properties"]["scope"] == {"type": "object"}
        assert "scope" not in schema["required"]
    # The existing parameters and required lists are untouched.
    assert set(mcp.TOOLS["smart_search"]["inputSchema"]["properties"]) >= {
        "query",
        "top_k",
        "keyword_results",
        "scope",
    }
    assert set(mcp.TOOLS["find_related"]["inputSchema"]["properties"]) >= {
        "obs_id",
        "content",
        "corpus",
        "top_k",
        "scope",
    }


@pytest.fixture
def mcp_env(monkeypatch):
    """The hermetic environment the MCP suite itself pins, in-process."""
    monkeypatch.setenv("NAN_PROVIDER", "keyword")
    monkeypatch.setenv("NAN_CACHE_PATH", "-")
    monkeypatch.setenv("NAN_RERANK_CACHE_PATH", "-")
    monkeypatch.setenv("NAN_USE_ENGRAM_CANDIDATES", "false")
    import jai_context_retrieval_mcp as mcp

    return mcp


def test_handle_call_smart_search_forwards_and_applies_scope(mcp_env, monkeypatch):
    mcp = mcp_env
    rows = [
        row(1, "worktree isolation notes", agent="coder"),
        row(2, "worktree secret draft", agent="researcher"),
    ]
    response = mcp.handle_call(
        "smart_search",
        {"query": QUERY, "keyword_results": rows, "scope": {"agent": "coder"}},
    )
    results = json.loads(response["content"][0]["text"])
    assert _ids(results) == [1]

    # Without the scope, both rows come back: the parameter is what filtered.
    response = mcp.handle_call("smart_search", {"query": QUERY, "keyword_results": rows})
    results = json.loads(response["content"][0]["text"])
    assert _ids(results) == [1, 2]


def test_handle_call_find_related_forwards_and_applies_scope(mcp_env, monkeypatch):
    mcp = mcp_env
    retrieval = make_retrieval()
    monkeypatch.setattr(mcp, "get_smart_retrieval", lambda: retrieval)
    corpus = [
        row(2, "worktree dataset isolation", agent="coder"),
        row(3, "worktree private draft", agent="researcher"),
    ]
    response = mcp.handle_call(
        "find_related",
        {
            "obs_id": 1,
            "content": "worktree isolation notes",
            "corpus": corpus,
            "scope": {"agent": "coder"},
        },
    )
    results = json.loads(response["content"][0]["text"])
    assert _ids(results) == [2]


def test_handle_call_rejects_an_unknown_scope_kind(mcp_env):
    mcp = mcp_env
    with pytest.raises(ValueError, match="unknown scope kind"):
        mcp.handle_call(
            "smart_search",
            {"query": QUERY, "keyword_results": [row(1)], "scope": {"kind": "banana"}},
        )
    with pytest.raises(ValueError, match="unknown scope kind"):
        mcp.handle_call(
            "find_related",
            {"obs_id": 1, "content": QUERY, "corpus": [row(1)], "scope": {"kind": "banana"}},
        )


def test_handle_call_rejects_an_unknown_scope_visibility(mcp_env):
    mcp = mcp_env
    with pytest.raises(ValueError, match="unknown scope visibility"):
        mcp.handle_call(
            "smart_search",
            {"query": QUERY, "keyword_results": [row(1)], "scope": {"visibility": "secret"}},
        )


def test_run_smart_search_validates_scope_before_any_read(mcp_env, monkeypatch):
    """The rejection happens before the Engram pool is fetched, not after."""
    mcp = mcp_env

    def forbid(*args, **kwargs):
        raise AssertionError("no read may happen for an invalid scope")

    monkeypatch.setattr(mcp, "get_engram_source", forbid)
    monkeypatch.setattr(mcp, "get_candidate_store", forbid)
    with pytest.raises(ValueError, match="unknown scope kind"):
        mcp.run_smart_search(QUERY, keyword_results=None, scope={"kind": "banana"})


def test_run_find_related_validates_scope_before_any_read(mcp_env, monkeypatch):
    mcp = mcp_env

    def forbid(*args, **kwargs):
        raise AssertionError("no read may happen for an invalid scope")

    monkeypatch.setattr(mcp, "get_engram_source", forbid)
    monkeypatch.setattr(mcp, "get_candidate_store", forbid)
    with pytest.raises(ValueError, match="unknown scope visibility"):
        mcp.run_find_related(1, scope={"visibility": "secret"})


def test_run_find_related_filters_the_resolved_pool_with_scope(mcp_env, monkeypatch):
    """The DB/source candidate path is filtered too: the resolved pool never
    reaches scoring with a candidate the scope excludes."""
    mcp = mcp_env
    provider = FakeSemanticProvider()
    retrieval = SmartRetrieval(
        provider=provider,
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )
    monkeypatch.setattr(mcp, "get_smart_retrieval", lambda: retrieval)

    from candidate_store import Candidate, InMemoryCandidateStore

    # A fake Engram source for the observation row, and a candidate store whose
    # pool carries the scope metadata, so the filtering is observed on the
    # resolved path itself.
    class FakeSource:
        last_error = None

        def is_available(self):
            return True

        def get(self, obs_id):
            return {"id": 1, "title": "t1", "content": "worktree isolation notes"}

    pool = InMemoryCandidateStore(
        [
            Candidate(
                id=2,
                title="t2",
                content="worktree dataset isolation",
                score=1.0,
                metadata={"scope": {"agent": "coder"}},
            ),
            Candidate(
                id=3,
                title="t3",
                content="worktree private draft",
                score=1.0,
                metadata={"scope": {"agent": "researcher"}},
            ),
        ]
    )

    monkeypatch.setattr(mcp, "get_engram_source", lambda: FakeSource())
    monkeypatch.setattr(mcp, "get_candidate_store", lambda name, source=None: pool)
    monkeypatch.setattr(mcp, "get_memory_graph", lambda retriever: None)

    results, error = mcp.run_find_related(
        1, scope={"agent": "coder"}, top_k=5
    )
    assert error is None
    assert _ids(results) == [2]
    assert "worktree private draft" not in provider.embedded


# --------------------------------------------------------------------------
# 7. The settings-bridge transport: the native Pi tools reach the same
#    instrumented path through `settings_bridge._call`, so `scope` must travel
#    through it too, and the Pi extension must expose it in its tool schemas.
# --------------------------------------------------------------------------

BRIDGE = os.path.join(REPO, "tools", "settings", "settings_bridge.py")
EXTENSION = os.path.join(REPO, "pi", "jai-context-retrieval", "index.ts")

# Everything that could let the developer's own shell change what these tests
# observe: a credential, an endpoint, a cache path, or a switch left exported.
SCRUBBED_PREFIXES = ("NAN_", "JAI_CTX_", "OPENAI_", "SMART_RETRIEVAL_")


def bridge_env(**extra):
    """The hermetic environment the bridge tests in test_tool_loading pin."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(SCRUBBED_PREFIXES)
    }
    env.update(
        {
            "NAN_PROVIDER": "keyword",
            "NAN_CACHE_PATH": "-",
            "NAN_RERANK_CACHE_PATH": "-",
            "NAN_USE_ENGRAM_CANDIDATES": "false",
            "NAN_TELEMETRY_MODE": "test",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    env.update(extra)
    return env


def run_bridge_call(settings_content, tool, args, tmp_path):
    """One real subprocess invocation, the way the Pi extension drives it."""
    settings_path = os.path.join(str(tmp_path), "settings.json")
    with open(settings_path, "w", encoding="utf-8") as handle:
        handle.write(settings_content)
    return subprocess.run(
        [
            sys.executable,
            BRIDGE,
            settings_path,
            "--call",
            tool,
            "--args",
            json.dumps(args),
        ],
        capture_output=True,
        text=True,
        cwd=REPO,
        env=bridge_env(),
    )


def test_settings_bridge_cli_forwards_scope_and_filters_the_search(tmp_path):
    """The native transport applies the same S3 filter the MCP transport does."""
    rows = [
        row(1, "worktree isolation notes", agent="coder"),
        row(2, "worktree secret draft", agent="researcher"),
    ]
    arguments = {"query": QUERY, "top_k": 10, "keyword_results": rows}

    filtered = run_bridge_call(
        "{}", "smart_search", dict(arguments, scope={"agent": "coder"}), tmp_path
    )
    assert filtered.returncode == 0, filtered.stderr
    assert _ids(json.loads(filtered.stdout)) == [1]

    # The control: without the scope both rows come back, so the parameter is
    # what filtered, not the transport.
    unfiltered = run_bridge_call("{}", "smart_search", arguments, tmp_path)
    assert unfiltered.returncode == 0, unfiltered.stderr
    assert _ids(json.loads(unfiltered.stdout)) == [1, 2]


def test_settings_bridge_cli_refuses_an_invalid_scope_through_the_error_path(tmp_path):
    """An unusable scope fails loudly on the bridge's own error path -- the one
    any invalid argument already travels (the exception leaves the process;
    nothing is printed as if it had worked)."""
    result = run_bridge_call(
        "{}",
        "smart_search",
        {
            "query": QUERY,
            "keyword_results": [row(1)],
            "scope": {"kind": "banana"},
        },
        tmp_path,
    )
    assert result.returncode != 0
    assert "unknown scope kind" in result.stderr
    assert result.stdout == ""


def test_settings_bridge_call_forwards_scope_to_find_related(monkeypatch, capsys):
    """`_call` -- the function the bridge CLI runs for the native tools --
    forwards the scope into `run_find_related`, which filters the corpus before
    any embedding runs."""
    sys.path.append(os.path.join(REPO, "tools", "settings"))
    import settings_bridge
    import jai_context_retrieval_mcp as mcp

    provider = FakeSemanticProvider()
    retrieval = SmartRetrieval(
        provider=provider,
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )
    monkeypatch.setattr(mcp, "get_smart_retrieval", lambda *a, **k: retrieval)
    monkeypatch.setattr(mcp, "get_memory_graph", lambda retriever: None)
    monkeypatch.setenv("NAN_USE_ENGRAM_CANDIDATES", "false")

    exit_code = settings_bridge._call(
        {},
        "find_related",
        json.dumps(
            {
                "obs_id": 1,
                "content": "worktree isolation notes",
                "corpus": [
                    row(2, "worktree dataset isolation", agent="coder"),
                    row(3, "worktree private draft", agent="researcher"),
                ],
                "top_k": 5,
                "scope": {"agent": "coder"},
            }
        ),
    )
    assert exit_code == 0
    results = json.loads(capsys.readouterr().out)
    assert _ids(results) == [2]
    assert "worktree private draft" not in provider.embedded


def test_extension_tool_schemas_expose_an_optional_scope():
    """The Pi extension's own tool schemas carry the optional `scope` object,
    so a client sees the same parameter surface over both transports."""
    with open(EXTENSION, encoding="utf-8") as handle:
        content = handle.read()
    for name in ("smartSearchParams", "findRelatedParams"):
        match = re.search(rf"const {name} = Type\.Object\(\{{(.*?)\n\}}\);", content, re.S)
        assert match, f"could not locate {name} in index.ts"
        assert "scope: Type.Optional(" in match.group(1), name


if __name__ == "__main__":
    pytest.main([__file__])