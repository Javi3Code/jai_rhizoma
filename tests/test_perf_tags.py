"""Focused contract tests for perf-040 T3 (S3): deterministic TAG facets.

Spec: ``odd/tasks/perf-040.md`` S3 -- a query carrying deterministic ``#tag``
tokens restricts the semantic scan to the tagged subset BEFORE ranking
("texto indeterminado + TAG determinista"), turning a 100k scan into a subset
scan. The pieces pinned here, through the public interface only:

* ``candidate_store.Candidate`` carries a ``tags`` field (additive, default
  the empty tuple) and ``candidate_row`` surfaces it on the row only when
  non-empty, so the default path stays byte-identical; the Engram candidate
  store path leaves tags empty (documented);
* ``local_store`` keeps a derived facet table ``tags(tag, key)`` with an
  index on ``tag``, populated and kept in sync on observation
  write/update/delete in the same transaction, plus an in-memory inverted
  index (``keys_for_tags`` / ``tag_index``) for the standalone candidate
  path; a legacy store without the table is backfilled on the first writable
  open, and a read-only open of a legacy store still answers through the
  rebuild fallback;
* ``rhizoma_core.parse_query_tags`` parses ``#tag`` tokens out of the query
  text (case-normalized with the ``memory_transactive`` slug precedent),
  strips them from the semantic query, and ``smart_search`` applies the
  resulting key-set filter -- multiple tags combine with AND -- before every
  ranking stage, in the same slot as the compiled scope filter; ranking
  within the filtered subset is unchanged;
* a tag-free query is byte-identical to the pre-change reference run (the
  pinned fixtures below, captured from the unchanged tree);
* ``rhiz search "#tag rest of query"`` works end-to-end through the core
  parsing with no new flag, exit codes and output format unchanged.

Stdlib only; every provider is the deterministic keyword provider, no test
opens a socket or touches ``~/.engram``.
"""

import contextlib
import io
import json
import os
import sqlite3
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import local_store  # noqa: E402
import rhizoma_cli  # noqa: E402
from candidate_store import Candidate, candidate_row  # noqa: E402
from local_store import LocalStore  # noqa: E402
from providers import KeywordProvider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

# --------------------------------------------------------------------------
# The pre-change reference pins, captured from the unchanged tree (T3 RED
# baseline). A tag-free query must reproduce these bytes exactly.
# --------------------------------------------------------------------------

PIN_POOL = [
    {"id": "a1", "title": "Deployment pipeline",
     "content": "the deployment pipeline runs a config check before release",
     "keyword_score": 2.0},
    {"id": "a2", "title": "Release config",
     "content": "deployment config lives in the pipeline settings",
     "keyword_score": 1.0},
    {"id": "a3", "title": "Worktree",
     "content": "git worktree keeps parallel checkouts isolated",
     "keyword_score": 0.0},
    {"id": "a4", "title": "Pipeline notes",
     "content": "pipeline deployment needs a config gate",
     "keyword_score": 1.0},
]

PIN_SMART_SEARCH = '''[
  {
    "id": "a1",
    "title": "Deployment pipeline",
    "content": "the deployment pipeline runs a config check before release",
    "keyword_score": 2.0,
    "semantic_score": 0.0,
    "rerank_score": 0.0,
    "fusion_score": 2.0,
    "hybrid_score": 2.0,
    "provider": "keyword",
    "tier": "keyword"
  },
  {
    "id": "a2",
    "title": "Release config",
    "content": "deployment config lives in the pipeline settings",
    "keyword_score": 1.0,
    "semantic_score": 0.0,
    "rerank_score": 0.0,
    "fusion_score": 1.0,
    "hybrid_score": 1.0,
    "provider": "keyword",
    "tier": "keyword"
  },
  {
    "id": "a4",
    "title": "Pipeline notes",
    "content": "pipeline deployment needs a config gate",
    "keyword_score": 1.0,
    "semantic_score": 0.0,
    "rerank_score": 0.0,
    "fusion_score": 1.0,
    "hybrid_score": 1.0,
    "provider": "keyword",
    "tier": "keyword"
  },
  {
    "id": "a3",
    "title": "Worktree",
    "content": "git worktree keeps parallel checkouts isolated",
    "keyword_score": 0.0,
    "semantic_score": 0.0,
    "rerank_score": 0.0,
    "fusion_score": 0.0,
    "hybrid_score": 0.0,
    "provider": "keyword",
    "tier": "keyword"
  }
]'''

PIN_CLI_SEARCH = '''[
  {
    "id": "deploy-1",
    "title": "Deployment pipeline",
    "content": "the deployment pipeline runs a config check before release",
    "keyword_score": 5.0,
    "semantic_score": 0.0,
    "rerank_score": 0.0,
    "fusion_score": 5.0,
    "hybrid_score": 5.0,
    "provider": "keyword",
    "tier": "keyword",
    "degraded_reason": "no_semantic_provider"
  },
  {
    "id": "deploy-2",
    "title": "Release config",
    "content": "deployment config lives in the pipeline settings",
    "keyword_score": 4.0,
    "semantic_score": 0.0,
    "rerank_score": 0.0,
    "fusion_score": 4.0,
    "hybrid_score": 4.0,
    "provider": "keyword",
    "tier": "keyword",
    "degraded_reason": "no_semantic_provider"
  }
]'''

# The CLI environment scrub, the same one the standalone-mode tests use: the
# real user config never decides what these tests resolve.
SCRUB = (
    "RHIZOMA_LOCAL_STORE_PATH", "RHIZOMA_LOCAL_ONLY", "RHIZOMA_PROVIDER",
    "RHIZOMA_EMBED_BASE_URL", "RHIZOMA_EMBED_API_KEY", "RHIZOMA_EMBED_MODEL",
    "RHIZOMA_RERANK_BASE_URL", "RHIZOMA_RERANK_API_KEY", "RHIZOMA_RERANK_MODEL",
    "RHIZOMA_CANDIDATE_EXPANSION", "RHIZOMA_EXPANSION_POOL",
    "RHIZOMA_EXPANSION_LIMIT", "RHIZOMA_SETTINGS", "SMART_RETRIEVAL_SETTINGS",
    "JAI_CTX_LOCAL_ONLY", "JAI_CTX_PROVIDER",
    "NAN_ENGRAM_DB", "NAN_CANDIDATE_SOURCE", "NAN_USE_ENGRAM_CANDIDATES",
    "NAN_API_KEY", "NAN_EMBED_API_KEY", "NAN_PROVIDER", "NAN_BASE_URL",
    "NAN_EMBED_BASE_URL", "NAN_RERANK_BASE_URL",
    "NAN_CACHE_PATH", "NAN_RERANK_CACHE_PATH", "NAN_TELEMETRY_PATH",
    "NAN_MEMORY_GRAPH_PATH",
    "OPENAI_API_KEY", "OPENAI_BASE_URL",
)


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    """A scrubbed environment for an in-process ``rhiz`` CLI run."""
    for name in SCRUB:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAN_PROVIDER", "keyword")
    monkeypatch.setenv("NAN_CACHE_PATH", "off")
    monkeypatch.setenv("NAN_RERANK_CACHE_PATH", "off")
    monkeypatch.setenv("NAN_MEMORY_GRAPH_PATH", "off")
    monkeypatch.setenv("HOME", str(tmp_path / "cli-home"))
    return monkeypatch


def _run_cli(argv):
    """``rhizoma_cli.main(argv)`` with captured streams, as ``(code, out, err)``."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def _seed_tagged_store(path):
    """A seeded LocalStore: one release record, one ops record, one git record.

    The tags discriminate: a ``#ops`` query must return only ``deploy-2``, so
    a build that ignores the tag (the pre-change behavior) fails the test.
    """
    store = LocalStore(path)
    store.write([
        {"id": "deploy-1", "title": "Deployment pipeline",
         "content": "the deployment pipeline runs a config check before release",
         "tags": ["release"]},
        {"id": "deploy-2", "title": "Release config",
         "content": "deployment config lives in the pipeline settings",
         "tags": ["ops"]},
        {"id": "worktree-1", "title": "Worktree",
         "content": "git worktree keeps parallel checkouts isolated",
         "tags": ["git"]},
    ])
    store.close()
    return store


def _keyword_retrieval():
    return SmartRetrieval(
        provider=KeywordProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )


def _tagged_pool():
    """A candidate pool carrying tags: two ops, one git, one untagged."""
    return [
        {"id": "t1", "title": "Deployment pipeline",
         "content": "deployment pipeline config check", "keyword_score": 2.0,
         "tags": ["ops", "release"]},
        {"id": "t2", "title": "Release config",
         "content": "deployment config lives in pipeline settings",
         "keyword_score": 1.0, "tags": ["ops"]},
        {"id": "t3", "title": "Worktree",
         "content": "git worktree keeps checkouts isolated",
         "keyword_score": 0.0, "tags": ["git"]},
        {"id": "t4", "title": "Pipeline notes",
         "content": "pipeline deployment needs a config gate",
         "keyword_score": 1.0},
    ]


def _tags_rows(path):
    """The derived facet table rows, as a sorted list of (tag, key)."""
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute(
            "SELECT tag, key FROM tags ORDER BY tag, key"
        ).fetchall()
    finally:
        conn.close()


# --------------------------------------------------------------------------
# (a) The differential pin: a tag-free query is byte-identical to the
# pre-change reference run.
# --------------------------------------------------------------------------


def test_tag_free_smart_search_is_byte_identical_to_the_reference():
    retrieval = _keyword_retrieval()
    results = retrieval.smart_search(
        "deployment pipeline config", keyword_results=PIN_POOL, top_k=4
    )
    assert json.dumps(results, indent=2, ensure_ascii=False) == PIN_SMART_SEARCH


def test_tag_free_cli_search_is_byte_identical_to_the_reference(
    cli_env, tmp_path
):
    store_path = tmp_path / "store.sqlite3"
    _seed_tagged_store(store_path)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store_path))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))
    code, out, err = _run_cli(["search", "--query", "deployment pipeline config"])
    assert code == 0, err
    assert err == ""
    assert out == PIN_CLI_SEARCH + "\n"


# --------------------------------------------------------------------------
# Query parsing: the deterministic #tag syntax.
# --------------------------------------------------------------------------


def test_parse_query_tags_normalizes_and_strips():
    from rhizoma_core import parse_query_tags

    # A #tag token is a standalone whitespace-delimited word; the slug rule
    # (the memory_transactive precedent) normalizes "Deploy_Ops" to
    # "deploy-ops". "Ops" alone is a plain query word, not part of the tag.
    query, tags = parse_query_tags("#Deploy_Ops rest of query")
    assert tags == ("deploy-ops",)
    assert query == "rest of query"


def test_parse_query_tags_deduplicates_case_insensitively():
    from rhizoma_core import parse_query_tags

    query, tags = parse_query_tags("#ops #OPS #release x")
    assert tags == ("ops", "release")
    assert query == "x"


def test_parse_query_tags_leaves_tag_free_queries_untouched():
    from rhizoma_core import parse_query_tags

    # A tag-free query comes back as the very same string, and a lone "#" or
    # an attached "#" is not a tag token.
    assert parse_query_tags("plain query") == ("plain query", ())
    assert parse_query_tags("no tags here #") == ("no tags here #", ())
    assert parse_query_tags("foo#bar") == ("foo#bar", ())


# --------------------------------------------------------------------------
# (b) #tag restricts to the tagged subset; the subset ranking equals the
# unfiltered ranking restricted to that subset.
# --------------------------------------------------------------------------


def test_tag_restricts_results_to_the_tagged_subset():
    retrieval = _keyword_retrieval()
    results = retrieval.smart_search(
        "#ops deployment pipeline config", keyword_results=_tagged_pool(), top_k=10
    )
    assert [r["id"] for r in results] == ["t1", "t2"]
    # The subset ranking equals the unfiltered ranking restricted to it.
    unfiltered = retrieval.smart_search(
        "deployment pipeline config", keyword_results=_tagged_pool(), top_k=10
    )
    restricted = [r for r in unfiltered if r["id"] in ("t1", "t2")]
    assert results == restricted


def test_multiple_tags_combine_with_and():
    retrieval = _keyword_retrieval()
    results = retrieval.smart_search(
        "#ops #release deployment pipeline", keyword_results=_tagged_pool(), top_k=10
    )
    # Only t1 carries both tags; t2 is ops-only and t4 is untagged.
    assert [r["id"] for r in results] == ["t1"]


def test_tag_with_no_matches_returns_empty_not_an_error():
    retrieval = _keyword_retrieval()
    results = retrieval.smart_search(
        "#nonexistent deployment pipeline", keyword_results=_tagged_pool(), top_k=10
    )
    assert results == []


def test_untagged_rows_are_excluded_by_a_tag_filter():
    retrieval = _keyword_retrieval()
    results = retrieval.smart_search(
        "#ops pipeline config", keyword_results=_tagged_pool(), top_k=10
    )
    # t4 matches the terms but carries no tags: the filter excludes it.
    assert "t4" not in [r["id"] for r in results]


# --------------------------------------------------------------------------
# (e) The facet index stays in sync after write/update/delete.
# --------------------------------------------------------------------------


def test_facet_table_is_populated_and_normalized_on_write(tmp_path):
    store_path = tmp_path / "store.sqlite3"
    store = LocalStore(store_path)
    store.write([
        {"id": "k1", "content": "alpha", "tags": ["Deploy Ops", "release"]},
        {"id": "k2", "content": "beta", "tags": ["git"]},
    ])
    # The derived table stores canonical slugs (the memory_transactive
    # precedent): "Deploy Ops" -> "deploy-ops".
    assert _tags_rows(store_path) == [
        ("deploy-ops", "k1"),
        ("git", "k2"),
        ("release", "k1"),
    ]
    # The index on tag exists.
    conn = sqlite3.connect(str(store_path))
    try:
        indexed = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='tags'"
        ).fetchall()
    finally:
        conn.close()
    assert indexed, "the derived tags table must carry an index on tag"
    store.close()


def test_facet_table_stays_in_sync_on_update_and_delete(tmp_path):
    store_path = tmp_path / "store.sqlite3"
    store = LocalStore(store_path)
    store.write([
        {"id": "k1", "content": "alpha", "tags": ["deploy-ops", "release"]},
        {"id": "k2", "content": "beta", "tags": ["git"]},
    ])
    # An update replaces the key's tag set in the same transaction.
    store.write([{"id": "k1", "content": "alpha v2", "tags": ["release"]}])
    assert _tags_rows(store_path) == [("git", "k2"), ("release", "k1")]
    # A delete removes the key's facet rows.
    store.delete("k2")
    assert _tags_rows(store_path) == [("release", "k1")]
    store.close()


def test_keys_for_tags_intersects_and_normalizes(tmp_path):
    store_path = tmp_path / "store.sqlite3"
    store = LocalStore(store_path)
    store.write([
        {"id": "k1", "content": "alpha", "tags": ["Deploy Ops", "release"]},
        {"id": "k2", "content": "beta", "tags": ["git"]},
    ])
    assert store.keys_for_tags(["deploy-ops"]) == {"k1"}
    # The query-side tag normalizes with the same slug rule: "Deploy Ops"
    # names the stored "Deploy Ops" tag.
    assert store.keys_for_tags(["Deploy Ops"]) == {"k1"}
    assert store.keys_for_tags(["DEPLOY-OPS"]) == {"k1"}
    # Multiple tags combine with AND.
    assert store.keys_for_tags(["release", "deploy-ops"]) == {"k1"}
    assert store.keys_for_tags(["release", "git"]) == set()
    # An unknown tag is the empty set, never an error.
    assert store.keys_for_tags(["nonexistent"]) == set()
    # A missing store file answers empty and creates nothing.
    missing = LocalStore(tmp_path / "missing.sqlite3")
    assert missing.keys_for_tags(["ops"]) == set()
    assert not (tmp_path / "missing.sqlite3").exists()
    store.close()


def test_legacy_store_without_the_facet_table_is_backfilled(tmp_path):
    # A store written before the facet table existed (the table dropped here
    # simulates the legacy file): the first writable open recreates it and
    # backfills every stored observation, so the derived table is complete.
    store_path = tmp_path / "store.sqlite3"
    store = LocalStore(store_path)
    store.write([{"id": "k1", "content": "alpha", "tags": ["ops"]}])
    store.close()
    conn = sqlite3.connect(str(store_path))
    try:
        conn.execute("DROP TABLE tags")
        conn.commit()
    finally:
        conn.close()
    store = LocalStore(store_path)
    store.write([{"id": "k2", "content": "beta", "tags": ["git"]}])
    assert _tags_rows(store_path) == [("git", "k2"), ("ops", "k1")]
    store.close()


def test_read_only_open_of_a_legacy_store_answers_through_the_fallback(tmp_path):
    # A legacy store (no facet table) opened read-only still answers the
    # standalone candidate path: the in-memory index rebuilds from the
    # observations' tags column.
    store_path = tmp_path / "store.sqlite3"
    store = LocalStore(store_path)
    store.write([
        {"id": "k1", "content": "alpha", "tags": ["ops"]},
        {"id": "k2", "content": "beta", "tags": ["git"]},
    ])
    store.close()
    conn = sqlite3.connect(str(store_path))
    try:
        conn.execute("DROP TABLE tags")
        conn.commit()
    finally:
        conn.close()
    reader = LocalStore(store_path)
    assert reader.keys_for_tags(["ops"]) == {"k1"}
    assert reader.keys_for_tags(["ops", "git"]) == set()
    reader.close()


def test_observations_accepts_a_key_subset(tmp_path):
    store_path = tmp_path / "store.sqlite3"
    store = LocalStore(store_path)
    store.write([
        {"id": "k1", "content": "alpha"},
        {"id": "k2", "content": "beta"},
        {"id": "k3", "content": "gamma"},
    ])
    subset = store.observations(keys=["k3", "k1"])
    # Deterministic key order, missing keys are skipped, the rest is untouched.
    assert [obs.id for obs in subset] == ["k1", "k3"]
    assert [obs.id for obs in store.observations()] == ["k1", "k2", "k3"]
    store.close()


# --------------------------------------------------------------------------
# (f) Tags surface on the Candidate through the standalone path.
# --------------------------------------------------------------------------


def test_candidate_carries_tags_with_a_safe_default():
    assert Candidate(id="x").tags == ()
    tagged = Candidate(id="x", title="t", content="c", score=1.0, tags=("ops",))
    assert tagged.tags == ("ops",)


def test_candidate_row_surfaces_tags_only_when_non_empty():
    row = candidate_row(
        Candidate(id="x", title="t", content="c", score=1.0, tags=("ops", "release"))
    )
    assert row["tags"] == ["ops", "release"]
    # The default path keeps the exact historical row shape: no tags key.
    plain = candidate_row(Candidate(id="x", title="t", content="c", score=1.0))
    assert "tags" not in plain


def test_standalone_candidate_rows_carry_the_observation_tags(tmp_path):
    store_path = tmp_path / "store.sqlite3"
    _seed_tagged_store(store_path)
    rows = rhizoma_cli._local_store_candidate_rows(
        "deployment pipeline config", str(store_path)
    )
    by_id = {row["id"]: row for row in rows}
    assert by_id["deploy-1"]["tags"] == ["release"]
    assert by_id["deploy-2"]["tags"] == ["ops"]


def test_standalone_candidate_rows_carry_canonical_slug_tags(tmp_path):
    # perf-040 S3 follow-up: the CLI standalone path maps the observation
    # tags through the shared slug normalization AT MAPPING TIME, like the
    # MCP standalone route -- a stored "Deploy Ops" reaches the Candidate as
    # the canonical slug "deploy-ops", never the raw tag. Empty slugs
    # (punctuation-only) are not tags and duplicates collapse in order, the
    # same canonicalization the store's facet index applies.
    store_path = tmp_path / "store.sqlite3"
    store = LocalStore(store_path)
    store.write([
        {"id": "deploy-1", "title": "Deployment pipeline",
         "content": "the deployment pipeline runs a config check before release",
         "tags": ["Deploy Ops", "release", "!!", "Deploy Ops"]},
    ])
    store.close()
    rows = rhizoma_cli._local_store_candidate_rows(
        "#deploy-ops deployment pipeline config", str(store_path)
    )
    assert [row["id"] for row in rows] == ["deploy-1"]
    assert rows[0]["tags"] == ["deploy-ops", "release"]


# --------------------------------------------------------------------------
# (g) The CLI end-to-end: ``rhiz search "#tag rest"`` on a temp store.
# --------------------------------------------------------------------------


def test_cli_search_with_tag_works_end_to_end(cli_env, tmp_path):
    store_path = tmp_path / "store.sqlite3"
    _seed_tagged_store(store_path)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store_path))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    code, out, err = _run_cli(
        ["search", "--query", "#ops deployment pipeline config"]
    )
    assert code == 0, err
    assert err == ""
    results = json.loads(out)
    # Only the ops-tagged record survives the deterministic facet filter.
    assert [r["id"] for r in results] == ["deploy-2"]
    # The output format is unchanged: the frozen contract keys, no tags leak.
    for result in results:
        assert "tags" not in result
        assert set(result) >= {
            "id", "title", "content", "keyword_score", "provider", "tier",
        }


def test_cli_search_with_a_tag_that_matches_nothing_is_empty(cli_env, tmp_path):
    store_path = tmp_path / "store.sqlite3"
    _seed_tagged_store(store_path)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store_path))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    code, out, err = _run_cli(
        ["search", "--query", "#nonexistent deployment pipeline config"]
    )
    assert code == 0, err
    assert err == ""
    assert json.loads(out) == []