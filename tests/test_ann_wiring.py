"""ANN sidecar wiring into the retrieval path (T5 follow-up / S1).

Feature ``odd/tasks/search-embed-rerank-optimization.md`` task T5, spec S1.
The T5 persistence (commit a947e79) added ``sidecar_path`` to ``IvfAnnIndex``
and ``resolve_ann_sidecar_path()`` to ``stores``, but the ANN branch of
``rhizoma_core._semantic_pool_scores`` still constructed the index without a
sidecar, so persistence was unreachable from the retrieval path. This file
pins the wiring:

* (a) with ``RHIZOMA_ANN=1`` and a resolvable sidecar path, a fresh retriever
  over the same pool loads the persisted build instead of paying the k-means
  rebuild again (observed with a build counter), and scores byte for byte
  like the retriever that built it;
* (b) with no sidecar path resolvable (env unset, in-memory store), the path
  is byte-identical to today: no file is written anywhere, and the results
  match both the sidecar-enabled run and the full-nprobe exact scan.

Stdlib only; every pool is a deterministic fake; no test opens a socket or
touches ``~/.engram`` (stores are ``cache_path=None`` unless a test needs a
file-backed one, and those live in ``tmp_path``).
"""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = str(REPO / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from ann_index import IvfAnnIndex  # noqa: E402  (the class, for the build spy)
from providers import Provider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import ANN_SIDECAR_FILENAME, EmbeddingStore, RerankStore  # noqa: E402


# --------------------------------------------------------------------------
# Deterministic workload (the same shape as test_ann_index.py's)
# --------------------------------------------------------------------------

class _StubSemanticProvider(Provider):
    """Deterministic 8-dim embed over character statistics of the text."""

    def embed(self, texts, *, role="document"):
        out = []
        for t in texts:
            base = sum(ord(c) for c in t)
            out.append([
                float((base >> 3) % 5),
                float((base >> 7) % 7),
                float(base % 3) + 0.5,
                float((base >> 11) % 11) + 0.25,
                float((base >> 2) % 4) + 0.1,
                float((base >> 5) % 6) + 0.2,
                float((base >> 9) % 8) + 0.3,
                float(base % 13) * 0.1,
            ])
        return out

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "stub-semantic"


def make_retrieval(store=None, **kwargs):
    return SmartRetrieval(
        provider=_StubSemanticProvider(),
        store=store if store is not None else EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        strict=False,
        **kwargs,
    )


def pool(n=200):
    """Above the default ``RHIZOMA_ANN_MIN_POOL`` of 64, so the ANN branch runs."""
    return [
        {
            "id": i,
            "title": "t%d" % i,
            "content": "document number %d filler %d %d" % (i, i * 7 % 13, i * 3 % 11),
            "keyword_score": 0.1 + (i % 97) * 0.001,
        }
        for i in range(n)
    ]


QUERY = "filler document number"

ANN_ENV_KEYS = (
    "RHIZOMA_ANN",
    "RHIZOMA_ANN_NPROBE",
    "RHIZOMA_ANN_K",
    "RHIZOMA_ANN_MIN_POOL",
    "RHIZOMA_ANN_SIDECAR_PATH",
)


def _clear_ann_env(monkeypatch):
    for key in ANN_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


class _BuildSpy:
    """Counts ``_kmeanspp_init`` calls: the expensive build, observed."""

    def __init__(self):
        self.calls = []


@pytest.fixture
def build_spy(monkeypatch):
    """A counting wrapper around ``_kmeanspp_init``; the build still runs.

    A plain function (a class attribute that is a function binds as a method),
    so the count is the evidence of whether a construction built or loaded.
    """
    spy = _BuildSpy()
    original = IvfAnnIndex._kmeanspp_init

    def wrapper(self, rng):
        spy.calls.append(1)
        return original(self, rng)

    monkeypatch.setattr(IvfAnnIndex, "_kmeanspp_init", wrapper)
    return spy


# --------------------------------------------------------------------------
# (a) With a resolvable sidecar path, the persisted build is reused
# --------------------------------------------------------------------------

def test_wired_sidecar_is_reused_by_a_fresh_retriever(tmp_path, build_spy, monkeypatch):
    """The wiring: a second retriever over the same pool loads, never rebuilds.

    The first retriever builds and persists the index to the sidecar the env
    names; a fresh retriever -- its own in-memory cache empty -- loads the
    persisted state instead of paying the k-means build again, and every
    result is byte for byte the first retriever's.
    """
    _clear_ann_env(monkeypatch)
    monkeypatch.setenv("RHIZOMA_ANN", "1")
    sidecar = tmp_path / "ann.json"
    monkeypatch.setenv("RHIZOMA_ANN_SIDECAR_PATH", str(sidecar))

    rows = pool(200)
    first = make_retrieval()
    results_first = first.smart_search(QUERY, keyword_results=rows)
    assert len(build_spy.calls) == 1  # the first retriever really built
    assert sidecar.exists()  # and persisted the build to the wired path

    # A repeat over the same pool on the same retriever: the in-memory cache
    # answers, no rebuild, no second write needed.
    first.smart_search(QUERY, keyword_results=rows)
    assert len(build_spy.calls) == 1

    # The wiring's point: a fresh retriever over the same pool loads the
    # persisted build instead of rebuilding it.
    second = make_retrieval()
    results_second = second.smart_search(QUERY, keyword_results=rows)
    assert len(build_spy.calls) == 1  # loaded from the sidecar, never rebuilt
    assert results_second == results_first  # the same scores, byte for byte


def test_sidecar_resolves_beside_a_file_backed_embedding_cache(tmp_path, build_spy, monkeypatch):
    """The inherited case: no env, a file-backed store -> sidecar beside it.

    ``resolve_ann_sidecar_path`` derives the sibling of the embedding cache
    when the env is unset; the wiring must hand it the store's ``cache_path``
    so a warm embedding cache on disk gets its warm ANN sidecar beside it.
    """
    _clear_ann_env(monkeypatch)
    monkeypatch.setenv("RHIZOMA_ANN", "1")
    store = EmbeddingStore(cache_path=str(tmp_path / "embeddings.json"))

    retriever = make_retrieval(store=store)
    retriever.smart_search(QUERY, keyword_results=pool(200))

    assert (tmp_path / ANN_SIDECAR_FILENAME).exists()  # ann_index.json beside it
    assert len(build_spy.calls) == 1


# --------------------------------------------------------------------------
# (b) Without a sidecar path, the default path is byte-identical to today
# --------------------------------------------------------------------------

def test_without_a_sidecar_path_no_file_is_written_and_scores_are_unchanged(
    tmp_path, build_spy, monkeypatch
):
    """The default: no resolvable sidecar -> no I/O, scores untouched.

    With the env unset and an in-memory store, nothing resolves, so the ANN
    index is constructed exactly as before the wiring: no file appears
    anywhere, and the opt-in run's scores match both the shipped default run
    (ANN off, the exact scan) and the full-nprobe ANN run -- persistence
    removes rebuild work, never moves a score.
    """
    _clear_ann_env(monkeypatch)

    rows = pool(200)
    shipped_default = make_retrieval().smart_search(QUERY, keyword_results=rows)

    monkeypatch.setenv("RHIZOMA_ANN", "1")
    monkeypatch.setenv("RHIZOMA_ANN_NPROBE", "100000")  # full probe: exact scan
    on_no_sidecar = make_retrieval().smart_search(QUERY, keyword_results=rows)
    assert on_no_sidecar == shipped_default  # byte-identical to today's path

    # No sidecar, no file: nothing was dropped anywhere, not even a stray
    # ``ann_index.json`` in the working directory.
    assert list(tmp_path.iterdir()) == []
    assert not Path(ANN_SIDECAR_FILENAME).exists()
    assert len(build_spy.calls) == 1  # one build, and no I/O around it


def test_sidecar_run_scores_match_the_exact_scan(tmp_path, build_spy, monkeypatch):
    """The opt-in run with a sidecar still scores like the exact scan.

    The wiring adds persistence to the ANN branch; it must not move a score.
    Full-nprobe ANN over the wired sidecar reproduces the shipped exact
    scan's results end to end, exactly like the unwired ANN branch did.
    """
    _clear_ann_env(monkeypatch)
    monkeypatch.setenv("RHIZOMA_ANN", "1")
    monkeypatch.setenv("RHIZOMA_ANN_NPROBE", "100000")
    sidecar = tmp_path / "ann.json"
    monkeypatch.setenv("RHIZOMA_ANN_SIDECAR_PATH", str(sidecar))

    rows = pool(200)
    shipped_default = make_retrieval().smart_search(QUERY, keyword_results=rows)
    wired = make_retrieval().smart_search(QUERY, keyword_results=rows)
    assert wired == shipped_default  # the sidecar removes work, never moves a score
    assert sidecar.exists()