"""Cache paths expand a leading ``~`` at resolution time (installer-skills I3b / S3).

The shipped default -- ``DEFAULT_CACHE_PATH`` in ``tools/mcp/rhizoma_mcp.py`` and
the ``cachePath`` in ``pi/rhizoma/settings.example.json`` -- is
``~/.engram/smart-retrieval/embeddings.json``. Handed to ``Path(...)``/``open``
unexpanded, the literal ``~`` is a directory name: the installer smoke call and
any run from any cwd created a ``./~/`` tree in the current directory instead of
writing under ``$HOME`` (the stray ``./~/`` the installer tests caught).

The rule pinned here, at every point a cache path becomes a filesystem path:

* a leading ``~`` or ``~user`` expands to the user's home (``expanduser``);
* blank/unset still means the default on-disk cache, ``-``/``off`` still means
  in-memory only, and ``env_value`` precedence is unchanged;
* relative and absolute paths without a leading ``~`` pass through verbatim.
"""

import os
import sys

import pytest

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(_REPO, "src"))
sys.path.append(os.path.join(_REPO, "tools", "mcp"))

import rhizoma_mcp  # noqa: E402
from stores import EmbeddingStore, RerankStore, resolve_rerank_cache_path  # noqa: E402


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    """A temporary HOME, so no test touches the developer's real state dir."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home


class _FakeEmbedProvider:
    def name(self):
        return "fake-embed"

    def embed(self, texts):
        return [[float(len(text))] for text in texts]


class _FakeRerankProvider:
    def name(self):
        return "fake-rerank"

    def rerank_fingerprint(self):
        return "fake-rerank-v1"

    def rerank(self, query, documents):
        return [
            {"index": i, "score": 1.0 / (i + 1)} for i in range(len(documents))
        ]


# --- resolve_cache_path (NAN_CACHE_PATH -> EmbeddingStore.cache_path) --------


def test_resolve_cache_path_expands_a_tilde_env_value(fake_home):
    """The shipped settings example carries ``~`` in cachePath: the resolver
    must expand it, not hand the literal to the store."""
    assert (
        rhizoma_mcp.resolve_cache_path("~/x/embeddings.json")
        == str(fake_home / "x" / "embeddings.json")
    )


def test_resolve_cache_path_default_constant_expands(fake_home):
    """Unset/blank keeps the default on-disk cache, expanded under HOME."""
    expected = str(
        fake_home / ".engram" / "smart-retrieval" / "embeddings.json"
    )
    assert rhizoma_mcp.DEFAULT_CACHE_PATH == "~/.engram/smart-retrieval/embeddings.json"
    for value in (None, "", "   "):
        assert rhizoma_mcp.resolve_cache_path(value) == expected


def test_resolve_cache_path_disable_and_blank_semantics_unchanged(fake_home):
    """``-``/``off`` still mean in-memory only; a relative path stays relative."""
    for value in ("-", "off", "OFF", " Off "):
        assert rhizoma_mcp.resolve_cache_path(value) is None, value
    assert rhizoma_mcp.resolve_cache_path("rel/cache.json") == "rel/cache.json"


# --- resolve_rerank_cache_path (NAN_RERANK_CACHE_PATH -> RerankStore) --------


def test_resolve_rerank_sibling_derivation_expands_a_tilde_embedding_path(fake_home):
    """A ``~`` embedding path still yields the sibling rerank path, expanded:
    the warm-cache-beside-the-warm-cache contract survives the fix."""
    assert (
        resolve_rerank_cache_path(
            None, embedding_cache_path="~/emb/embeddings.json"
        )
        == str(fake_home / "emb" / "rerank.json")
    )


def test_resolve_rerank_explicit_value_and_semantics(fake_home):
    """An explicit ``~`` value expands; disable tokens and the in-memory
    embedding store keep their documented meanings."""
    assert (
        resolve_rerank_cache_path("~/other/scores.json", embedding_cache_path=None)
        == str(fake_home / "other" / "scores.json")
    )
    for value in ("-", "off"):
        assert (
            resolve_rerank_cache_path(value, embedding_cache_path="~/emb/e.json")
            is None
        ), value
    assert resolve_rerank_cache_path(None, embedding_cache_path=None) is None
    assert (
        resolve_rerank_cache_path("rel/scores.json", embedding_cache_path="rel/e.json")
        == "rel/scores.json"
    )


# --- the stores: no literal `~` directory is ever created --------------------


def _run_from_temp_cwd(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


def test_embedding_store_persists_under_expanded_home(fake_home, tmp_path, monkeypatch):
    """``EmbeddingStore("~/...")`` persists under $HOME, never in a literal
    ``./~/`` directory under the cwd the process runs from."""
    cwd = _run_from_temp_cwd(tmp_path, monkeypatch)
    store = EmbeddingStore("~/emb/embeddings.json")
    assert store.cache_path == fake_home / "emb" / "embeddings.json"
    store.vectors(_FakeEmbedProvider(), ["hello world"])
    assert (fake_home / "emb" / "embeddings.json").exists()
    assert "~" not in [entry.name for entry in cwd.iterdir()]
    assert "~" not in [entry.name for entry in fake_home.iterdir()]


def test_rerank_store_persists_under_expanded_home(fake_home, tmp_path, monkeypatch):
    """Same contract for ``RerankStore("~/...")``: the score file lands under
    $HOME, and a run from any cwd leaves no literal ``~`` directory behind."""
    cwd = _run_from_temp_cwd(tmp_path, monkeypatch)
    store = RerankStore("~/rerank/rerank.json")
    assert store.cache_path == fake_home / "rerank" / "rerank.json"
    store.scores(_FakeRerankProvider(), "query", ["doc a", "doc b"])
    assert (fake_home / "rerank" / "rerank.json").exists()
    assert "~" not in [entry.name for entry in cwd.iterdir()]
    assert "~" not in [entry.name for entry in fake_home.iterdir()]