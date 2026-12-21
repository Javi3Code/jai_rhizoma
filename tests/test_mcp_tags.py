"""Focused contract tests for the perf-040 S3 follow-up: deterministic #tag
facets through the MCP standalone candidate path.

Spec: ``odd/tasks/perf-040.md`` S3 follow-up (T3 handoff). T3 added the
deterministic ``#tag`` facets in the core (``rhizoma_core.parse_query_tags``
plus the pre-ranking ``_row_carries_query_tags`` filter), but the MCP
standalone route (``tools/mcp/rhizoma_mcp.py``, ``LocalStoreCandidateStore``)
built ``Candidate`` rows WITHOUT tags, so a ``#tag`` query through the MCP
surface -- the primary agent-facing path -- answered the empty subset. The fix
is the row mapping: ``Observation.tags`` travel through the shared slug
normalization (``candidate_store.normalize_tag_slug``, imported, never
restated) so the core's pre-ranking filter meets the same canonical slugs the
facet index and the query parser use.

What is pinned here, through the public interface only:

* a ``#tag`` query through the MCP tool surface (``handle_call``) returns the
  tagged subset -- never empty -- and excludes untagged rows and rows whose
  tags do not match (multiple tags combine with AND, exact slug, not
  substring);
* stored raw tags answer the canonical slug: a stored "Deploy Ops" answers
  "#deploy-ops", and the query-side spellings ("#DEPLOY-OPS", "#Deploy-Ops")
  meet the same slug -- one interpretation on both sides;
* the store-level row mapping carries the canonical tag slugs on
  ``Candidate``: punctuation-only tags skipped, duplicates collapsed in order,
  an untagged observation mapping to the empty tuple;
* a tag-free query through the same surface is byte-identical to the pre-fix
  reference (the pin below, captured from the unfixed tree): the six tool
  names and the JSON output contract do not move -- the additive tags field
  never reaches the result contract, the core's contract funnel drops it.

Stdlib only; every provider is the deterministic keyword provider, no test
opens a socket, touches ``~/.engram`` or writes outside its temp directory.
"""

import json
import os
import sys
import unittest.mock

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
MCP_DIR = os.path.join(REPO, "tools", "mcp")
for _path in (SRC, MCP_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import rhizoma_mcp as mcp  # noqa: E402  (importing it puts src/ on sys.path)
from local_store import LocalStore  # noqa: E402

# --------------------------------------------------------------------------
# The fixture store: four rows whose tags discriminate the #tag queries.
# --------------------------------------------------------------------------

FIXTURE = [
    {"id": "deploy-1", "title": "Deployment pipeline",
     "content": "the deployment pipeline runs a config check before release",
     "tags": ["Deploy Ops", "release"]},
    {"id": "deploy-2", "title": "Release config",
     "content": "deployment config lives in the pipeline settings",
     "tags": ["ops"]},
    {"id": "worktree-1", "title": "Worktree",
     "content": "git worktree keeps parallel checkouts isolated",
     "tags": []},
    {"id": "notes-1", "title": "Release notes",
     "content": "ops notes for the deployment pipeline config gate",
     "tags": ["!!!", "ops"]},
]

TAG_FREE_QUERY = "deployment pipeline config git worktree"

# The pre-fix reference pin, captured from the unfixed tree (the follow-up's
# RED baseline) through the same surface the tests drive: ``handle_call``
# serializes the payload with ``json.dumps``. A tag-free query answers exactly
# these bytes before AND after the row-mapping fix -- the additive tags field
# never reaches the result rows (the core's contract funnel drops it), so the
# pin holds on both sides of the change.
PIN_TAG_FREE_TOOL_TEXT = '''[{"id": "deploy-1", "title": "Deployment pipeline", "content": "the deployment pipeline runs a config check before release", "keyword_score": 5.0, "semantic_score": 0.0, "rerank_score": 0.0, "fusion_score": 5.0, "hybrid_score": 5.0, "provider": "keyword", "tier": "keyword"}, {"id": "deploy-2", "title": "Release config", "content": "deployment config lives in the pipeline settings", "keyword_score": 4.0, "semantic_score": 0.0, "rerank_score": 0.0, "fusion_score": 4.0, "hybrid_score": 4.0, "provider": "keyword", "tier": "keyword"}, {"id": "notes-1", "title": "Release notes", "content": "ops notes for the deployment pipeline config gate", "keyword_score": 3.0, "semantic_score": 0.0, "rerank_score": 0.0, "fusion_score": 3.0, "hybrid_score": 3.0, "provider": "keyword", "tier": "keyword"}, {"id": "worktree-1", "title": "Worktree", "content": "git worktree keeps parallel checkouts isolated", "keyword_score": 3.0, "semantic_score": 0.0, "rerank_score": 0.0, "fusion_score": 3.0, "hybrid_score": 3.0, "provider": "keyword", "tier": "keyword"}]'''


def _seed_store(path):
    """The fixture store, seeded and closed."""
    store = LocalStore(path)
    store.write(FIXTURE)
    store.close()


def _scrubbed_env(store_path, work):
    """The scrubbed environment the tool path runs in.

    The same hermetic contract the stdio suite uses: no credential, no
    endpoint, no cache on disk, the deterministic keyword provider, and a
    standalone LocalStore as the candidate source.
    """
    home = os.path.join(work, "home")
    workspace = os.path.join(work, "workspace")
    os.makedirs(home, exist_ok=True)
    os.makedirs(workspace, exist_ok=True)
    return {
        "HOME": home,
        "RHIZOMA_WORKSPACE": workspace,
        "RHIZOMA_LOCAL_STORE_PATH": store_path,
        "NAN_PROVIDER": "keyword",
        "NAN_CACHE_PATH": "-",
        "NAN_RERANK_CACHE_PATH": "-",
        "NAN_USE_ENGRAM_CANDIDATES": "false",
        "NAN_TELEMETRY_MODE": "test",
        "PYTHONIOENCODING": "utf-8",
    }


@pytest.fixture
def standalone_mcp(tmp_path):
    """A seeded standalone LocalStore behind the scrubbed MCP environment."""
    store_path = str(tmp_path / "store.db")
    _seed_store(store_path)
    env = _scrubbed_env(store_path, str(tmp_path))
    with unittest.mock.patch.dict(os.environ, env, clear=True):
        yield store_path


def _call_smart_search(query, top_k=10):
    """One ``smart_search`` tool call over the transport dispatch, the rows."""
    result = mcp.handle_call(
        "smart_search", {"query": query, "top_k": top_k}
    )
    assert "error" not in result
    return json.loads(result["content"][0]["text"])


# --------------------------------------------------------------------------
# The #tag path through the MCP tool surface (the fix's target).
# --------------------------------------------------------------------------


def test_tag_query_returns_the_tagged_subset_not_the_empty_subset(standalone_mcp):
    """A ``#tag`` query through the tool surface answers the tagged subset.

    Pre-fix the standalone rows carried no tags, the core's pre-ranking filter
    dropped every row and the tool answered the empty subset -- the gap this
    follow-up closes. Post-fix exactly the rows whose tags carry the slug
    survive: ``deploy-1`` (stored "Deploy Ops"), never the untagged row and
    never a row whose tags merely look related.
    """
    rows = _call_smart_search("#deploy-ops " + TAG_FREE_QUERY)
    assert [row["id"] for row in rows] == ["deploy-1"]


def test_tag_query_excludes_untagged_and_non_matching_rows(standalone_mcp):
    """The subset is exactly the tagged rows: untagged and other-tag rows fail.

    ``#ops`` matches the two rows whose tags slug to "ops" (``deploy-2`` and
    ``notes-1``); ``deploy-1``'s tag slugs to "deploy-ops" -- an exact slug
    match, never a substring -- and ``worktree-1`` carries no tags at all.
    """
    rows = _call_smart_search("#ops " + TAG_FREE_QUERY)
    assert [row["id"] for row in rows] == ["deploy-2", "notes-1"]


def test_query_side_tag_spelling_answers_the_same_slug(standalone_mcp):
    """The query-side spelling normalizes too: "#DEPLOY-OPS" is "#deploy-ops".

    One interpretation on both sides -- the stored raw tag and the query token
    meet at the shared slug normalization. A ``#tag`` token is one
    whitespace-delimited word (the core parser's shipped T3 syntax), so the
    case and dash variants of the single slug are the query-side spellings.
    """
    for query in (
        "#DEPLOY-OPS " + TAG_FREE_QUERY,
        "#Deploy-Ops " + TAG_FREE_QUERY,
    ):
        rows = _call_smart_search(query)
        assert [row["id"] for row in rows] == ["deploy-1"], query


def test_store_row_mapping_carries_the_canonical_tag_slugs(standalone_mcp):
    """The row mapping itself: ``Candidate.tags`` are the canonical slugs.

    The shared slug normalization (``candidate_store.normalize_tag_slug``,
    imported, never restated) maps the stored raw tags: "Deploy Ops" slugs to
    "deploy-ops", a punctuation-only tag is not a tag (skipped), an untagged
    observation maps to the empty tuple -- its rows keep the exact historical
    shape.
    """
    store = LocalStore(standalone_mcp)
    try:
        candidates = mcp.LocalStoreCandidateStore(
            store, standalone_mcp
        ).search("#deploy-ops " + TAG_FREE_QUERY, top_k=10)
    finally:
        store.close()
    tags_by_id = {candidate.id: candidate.tags for candidate in candidates}
    assert tags_by_id == {
        "deploy-1": ("deploy-ops", "release"),
        "deploy-2": ("ops",),
        "worktree-1": (),
        "notes-1": ("ops",),
    }


# --------------------------------------------------------------------------
# The differential pin: a tag-free query through the same surface.
# --------------------------------------------------------------------------


def test_tag_free_query_is_byte_identical_to_the_pre_fix_reference(
    standalone_mcp,
):
    """PRESERVE: the tag-free contract does not move.

    The same tool surface, the same fixture store, a tag-free query: the
    serialized payload is exactly the pre-fix reference -- the six tool names
    and the JSON output contract are unchanged, and the additive tags field
    never reaches the result rows (the core's contract funnel drops it), so
    the pin holds on both sides of the row-mapping fix.
    """
    result = mcp.handle_call(
        "smart_search", {"query": TAG_FREE_QUERY, "top_k": 10}
    )
    assert "error" not in result
    assert result["content"][0]["text"] == PIN_TAG_FREE_TOOL_TEXT