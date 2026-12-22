"""The shipped-transport surface of the keyword-index opt-in (the RHIZOMA_ANN pattern).

The retriever-level ``keyword_index`` opt-in (P3b) used to be a constructor
flag only. This suite pins its exposure as a shipped-transport surface, field
for field on the ``RHIZOMA_ANN`` pattern:

* ``RHIZOMA_KEYWORD_INDEX`` follows the ANN knob rule -- only the literal ``1``
  (surrounding whitespace ignored) turns it on, an explicit argument wins, and
  every other value (unset, blank, ``0``, ``true``, ``yes``, a typo) leaves the
  shipped path off instead of raising;
* ``SmartRetrieval`` resolves the knob when its ``keyword_index`` argument is
  ``None`` (the default), exactly like ``ann`` resolves ``RHIZOMA_ANN``;
* the MCP transport (``get_smart_retrieval``) passes no flag: the retriever
  argument stays ``None`` and ``SmartRetrieval.__init__`` is the single
  resolution point, resolving ``RHIZOMA_KEYWORD_INDEX`` from ``os.environ``
  with the same literal-1 rule (the facade ``ContextRetrieval`` keeps its own
  resolution because it injects ``self.env``), so the shipped transport still
  engages the opt-in KeywordIndex bound (44-95x measured,
  ``bench/candidate_bound_bench.py``);
* default off / unset stays byte-identical: the default exhaustive loop runs,
  the retriever's ``_keyword_index_cache`` is never built, and the results are
  the reference default retriever's;
* the process-level retriever cache is keyed on (plan, environment snapshot):
  an environment change of the flag is a miss and a fresh build that honours
  the new value, and the same configuration reuses the cached instance;
* the settings bridge maps ``keywordIndex`` to ``RHIZOMA_KEYWORD_INDEX`` and
  prints the literal ``1``/``0`` the resolver honours (the ``jaiStrict``
  rule: a ``true``/``false`` spelling would be a silent no-op); ``null`` and
  an absent key emit nothing.

No test reads ``~/.engram`` and no test touches the network.
"""

import json
import os
import subprocess
import sys
import tempfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (
    os.path.join(REPO, "src"),
    os.path.join(REPO, "tests"),
    os.path.join(REPO, "tools", "mcp"),
):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import rhizoma_core  # noqa: E402
import rhizoma_mcp as mcp  # noqa: E402  (importing it puts src/ on sys.path)
from _offline_env import OFFLINE_RETRIEVER_ENV  # noqa: E402
from fusion import WeightedFusion  # noqa: E402
from providers import KeywordProvider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

SETTINGS_BRIDGE = os.path.join(REPO, "tools", "settings", "settings_bridge.py")
SETTINGS_EXAMPLE = os.path.join(REPO, "pi", "rhizoma", "settings.example.json")

# The transport tests own their corpus end to end: a minimal deterministic
# pool with graded overlap against the query -- enough hits that the bound's
# threshold selection and top-k slicing are exercised, a zero-overlap doc the
# pool must carry through untouched -- and a local overlap scorer. Nothing is
# imported from the bench module, so a change to the bench corpus's shape or
# size cannot break these tests.
QUERY = "memory vector index"

CORPUS = (
    {"id": 1, "title": "note 1", "content": "memory vector index"},
    {"id": 2, "title": "note 2", "content": "memory vector"},
    {"id": 3, "title": "note 3", "content": "memory index"},
    {"id": 4, "title": "note 4", "content": "vector index"},
    {"id": 5, "title": "note 5", "content": "memory"},
    {"id": 6, "title": "note 6", "content": "vector"},
    {"id": 7, "title": "note 7", "content": "index"},
    {"id": 8, "title": "note 8", "content": "unrelated tokens"},
)


def _pool(query: str = QUERY) -> list:
    """The candidate pool: every doc scored with a plain overlap coefficient.

    The same class of scorer the bench's ``keyword_score`` uses, defined here
    so the transport tests never import the bench module. The scores only
    need to be consistent across the retriever runs a test compares: the
    byte-equality assertion puts two retrievers over this one pool.
    """
    q = set(query.lower().split())
    rows = []
    for doc in CORPUS:
        d = set(f"{doc['title']} {doc['content']}".lower().split())
        rows.append(
            {**doc, "keyword_score": len(q & d) / len(q) if q else 0.0}
        )
    return rows


def _cache() -> "dict | None":
    """The module cache, or ``None`` while the cache does not exist yet."""
    return getattr(mcp, "_RETRIEVER_CACHE", None)


def _reference_retriever() -> SmartRetrieval:
    """The default-path reference: the exhaustive loop, pinned off explicitly.

    ``keyword_index=False`` is explicit, so the reference is the shipped path
    whatever the environment carries -- the byte-identity comparison below is
    against the default path, never against another opt-in build.
    """
    return SmartRetrieval(
        provider=KeywordProvider(),
        fusion=WeightedFusion(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        rerank_depth=20,
        top_k=10,
        keyword_index=False,
    )


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """The offline keyword configuration, with the retriever cache cleared.

    The scrub list is the shared ``OFFLINE_RETRIEVER_ENV`` tuple from
    ``tests/_offline_env.py`` -- the same single source
    ``tests/test_mcp_retriever_cache.py``'s fixture iterates -- plus
    ``RHIZOMA_KEYWORD_INDEX``: the host environment must never decide what
    these tests resolve.
    """
    for name in (*OFFLINE_RETRIEVER_ENV, "RHIZOMA_KEYWORD_INDEX"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAN_PROVIDER", "keyword")
    monkeypatch.setenv("NAN_CACHE_PATH", str(tmp_path / "embeddings.json"))
    monkeypatch.setenv("NAN_RERANK_CACHE_PATH", str(tmp_path / "rerank.json"))
    cache = _cache()
    if cache is not None:
        cache.clear()
    yield tmp_path
    cache = _cache()
    if cache is not None:
        cache.clear()


def _run_bridge(settings: dict) -> subprocess.CompletedProcess:
    """Run the bridge over *settings* exactly as the plugin does."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as handle:
        json.dump(settings, handle)
        path = handle.name
    try:
        return subprocess.run(
            [sys.executable, SETTINGS_BRIDGE, path],
            capture_output=True,
            text=True,
            cwd=REPO,
        )
    finally:
        os.unlink(path)


# --- the resolver: the ANN knob rule, field for field ------------------------


def test_resolve_keyword_index_follows_the_ann_knob_rule():
    """``RHIZOMA_KEYWORD_INDEX`` reads exactly like ``RHIZOMA_ANN``: only the
    literal ``1`` (whitespace ignored) turns it on; an explicit argument wins;
    every other value is off, never an error.
    """
    resolve = rhizoma_core.resolve_keyword_index
    assert rhizoma_core.KEYWORD_INDEX_ENV == "RHIZOMA_KEYWORD_INDEX"

    assert resolve(env={}) is False, "unset is off"
    for value in ("", " ", "0", "true", "yes", "on", "2", "1x", "TRUE", "1 1"):
        assert resolve(env={"RHIZOMA_KEYWORD_INDEX": value}) is False, (
            f"{value!r} is not the literal 1 and must stay off"
        )
    assert resolve(env={"RHIZOMA_KEYWORD_INDEX": "1"}) is True
    assert resolve(env={"RHIZOMA_KEYWORD_INDEX": " 1 "}) is True, (
        "surrounding whitespace is ignored, like the ANN knob"
    )
    assert resolve(env={"RHIZOMA_KEYWORD_INDEX": "0"}, explicit=True) is True
    assert resolve(env={"RHIZOMA_KEYWORD_INDEX": "1"}, explicit=False) is False


def test_retriever_resolves_the_env_knob_like_the_ann_knob(monkeypatch):
    """``SmartRetrieval`` resolves the knob when its argument is ``None`` --
    the ``ann``/``RHIZOMA_ANN`` shape -- and an explicit argument wins.
    """
    monkeypatch.setenv("RHIZOMA_KEYWORD_INDEX", "1")
    on = SmartRetrieval(
        provider=KeywordProvider(), store=EmbeddingStore(cache_path=None)
    )
    assert on.keyword_index is True, "the environment turns the knob on"

    monkeypatch.setenv("RHIZOMA_KEYWORD_INDEX", "0")
    off = SmartRetrieval(
        provider=KeywordProvider(), store=EmbeddingStore(cache_path=None)
    )
    assert off.keyword_index is False

    monkeypatch.delenv("RHIZOMA_KEYWORD_INDEX")
    unset = SmartRetrieval(
        provider=KeywordProvider(), store=EmbeddingStore(cache_path=None)
    )
    assert unset.keyword_index is False, "unset is the shipped default"

    monkeypatch.setenv("RHIZOMA_KEYWORD_INDEX", "1")
    explicit_off = SmartRetrieval(
        provider=KeywordProvider(),
        store=EmbeddingStore(cache_path=None),
        keyword_index=False,
    )
    assert explicit_off.keyword_index is False, "an explicit argument wins"


# --- the MCP transport engages the bound -------------------------------------


def test_mcp_transport_engages_the_indexed_path_when_the_env_is_on(
    clean_env, monkeypatch
):
    """The shipped transport: with ``RHIZOMA_KEYWORD_INDEX=1`` in the
    environment the retriever resolves the knob itself, the keyword branch
    builds the KeywordIndex bound, and the answers are byte-identical to the
    default path.
    """
    monkeypatch.setenv("RHIZOMA_KEYWORD_INDEX", "1")
    retriever = mcp.get_smart_retrieval()
    assert retriever.keyword_index is True, (
        "the retriever the transport built must resolve the env knob on"
    )

    pool = _pool()
    results, error = mcp.run_smart_search(
        QUERY, keyword_results=pool, top_k=5
    )
    assert error is None
    assert retriever._keyword_index_cache is not None, (
        "the env knob must engage the indexed selection path"
    )

    expected = _reference_retriever().smart_search(
        "memory vector index", keyword_results=pool, top_k=5
    )
    assert json.dumps(results) == json.dumps(expected), (
        "the indexed path is byte-identical to the default path"
    )


@pytest.mark.parametrize("value", [None, "", "0", "true", "yes", "on"])
def test_mcp_transport_default_path_when_env_is_off_or_unset(
    clean_env, monkeypatch, value
):
    """PRESERVE: unset, blank, ``0`` and every non-``1`` spelling keep the
    shipped default path -- the index is never built and the results are the
    reference default retriever's, byte for byte.
    """
    if value is None:
        monkeypatch.delenv("RHIZOMA_KEYWORD_INDEX", raising=False)
    else:
        monkeypatch.setenv("RHIZOMA_KEYWORD_INDEX", value)

    retriever = mcp.get_smart_retrieval()
    assert retriever.keyword_index is False

    pool = _pool()
    results, error = mcp.run_smart_search(
        QUERY, keyword_results=pool, top_k=5
    )
    assert error is None
    assert retriever._keyword_index_cache is None, (
        "the default path must never build the index"
    )

    expected = _reference_retriever().smart_search(
        "memory vector index", keyword_results=pool, top_k=5
    )
    assert json.dumps(results) == json.dumps(expected), (
        "the default path is byte-identical to the reference"
    )


# --- the retriever cache honours the flag change ------------------------------


def test_keyword_index_env_change_invalidates_the_retriever_cache(
    clean_env, monkeypatch
):
    """The cache is keyed on (plan, environment snapshot): the flag travels in
    the snapshot, so flipping it is a miss and a fresh build that honours the
    new value -- and the same configuration reuses the instance it built.
    """
    off = mcp.get_smart_retrieval()
    assert off.keyword_index is False

    monkeypatch.setenv("RHIZOMA_KEYWORD_INDEX", "1")
    on = mcp.get_smart_retrieval()
    assert on is not off, "an environment change of the flag is a cache miss"
    assert on.keyword_index is True, "the fresh build honours the new value"

    monkeypatch.delenv("RHIZOMA_KEYWORD_INDEX")
    back = mcp.get_smart_retrieval()
    assert back is not on
    assert back is off, (
        "the returning configuration hits its own cached entry -- the flag "
        "change invalidated the on-build, not the off-build"
    )
    assert back.keyword_index is False

    again = mcp.get_smart_retrieval()
    assert again is back, "the same configuration reuses the cached instance"


# --- the settings bridge ------------------------------------------------------


def test_settings_bridge_maps_keyword_index_to_the_env_literal():
    """``keywordIndex`` prints the literal ``1``/``0`` the resolver honours
    (the ``jaiStrict`` rule); ``null`` and an absent key emit nothing; a
    non-boolean value is refused at load time.
    """
    result = _run_bridge({"keywordIndex": True})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "RHIZOMA_KEYWORD_INDEX=1\n", (
        "the resolver reads only the literal 1; a boolean spelling would be a "
        "silent no-op"
    )

    off = _run_bridge({"keywordIndex": False})
    assert off.returncode == 0, off.stderr
    assert off.stdout == "RHIZOMA_KEYWORD_INDEX=0\n", (
        "an explicit off must stay explicable"
    )

    silent = _run_bridge({"keywordIndex": None})
    assert silent.returncode == 0, silent.stderr
    assert silent.stdout == "", "null emits nothing"

    absent = _run_bridge({"provider": "keyword"})
    assert absent.returncode == 0, absent.stderr
    assert absent.stdout == "NAN_PROVIDER=keyword\n", (
        "a settings file that never mentions the key emits no line"
    )

    bad = _run_bridge({"keywordIndex": "yes"})
    assert bad.returncode != 0
    assert "Validation Error" in bad.stderr
    assert "keywordIndex" in bad.stderr


def test_shipped_example_carries_keyword_index_null_and_still_validates():
    """The shipped example documents the key with the default off (``null``),
    and the example as a whole still passes bridge validation.
    """
    with open(SETTINGS_EXAMPLE, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    assert "keywordIndex" in document, (
        "the example must document the key with the default off"
    )
    assert document["keywordIndex"] is None, (
        "the documented default is off: the example carries null"
    )

    result = subprocess.run(
        [sys.executable, SETTINGS_BRIDGE, SETTINGS_EXAMPLE],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stderr
    assert "RHIZOMA_KEYWORD_INDEX" not in result.stdout, (
        "the null default emits no line"
    )
