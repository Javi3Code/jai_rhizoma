"""ANN build-cost persistence (T5 / S1) — the rules pinned here.

Feature ``odd/tasks/search-embed-rerank-optimization.md`` task T5, spec S1:
amortize or persist the pure-Python IVF ANN build cost. The bench records the
build at 1.8 / 6.9 / 14.1 s for 2k / 4k / 8k pools, paid per process, while
the single-slot cache is never persisted. This file pins option (a): the IVF
centroids and cell assignments persist to a JSON sidecar, revalidated by the
existing pool fingerprint, so an unchanged pool reuses the persisted build and
a changed pool rebuilds.

The vocabulary pinned here:

* a persisted index loads and scores byte for byte like a fresh build on the
  same pool -- the sidecar removes rebuild work, never moves a score;
* a changed pool -- a row added, removed, or replaced by a new vector object
  -- invalidates the sidecar through ``pool_fingerprint`` and rebuilds;
* a missing, corrupt, or wrongly shaped sidecar falls back to a fresh build
  without raising, and a failed write never fails the build;
* determinism across processes: the fingerprint key is a stable content
  digest, so a sidecar written by one process loads in another;
* the default path is untouched: with no ``sidecar_path`` the index does no
  I/O at all, and the constructor's public signature only grew the additive
  optional parameter.

Stdlib only; every pool is a deterministic fake; no test opens a socket or
touches ``~/.engram`` (caches are ``cache_path=None``).
"""

import inspect
import json
import os
import random
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = str(REPO / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import ann_index  # noqa: E402  (the module object, for the build spy)
from ann_index import (  # noqa: E402
    ANN_SIDECAR_VERSION,
    IvfAnnIndex,
    pool_fingerprint,
)
from stores import (  # noqa: E402
    ANN_SIDECAR_FILENAME,
    EmbeddingStore,
    resolve_ann_sidecar_path,
)


# --------------------------------------------------------------------------
# Deterministic workload helpers (the same shape as test_ann_index.py's)
# --------------------------------------------------------------------------

def _clustered_vectors(n, dim=16, clusters=8, seed=7):
    """Well-separated cluster workload: centers + small noise, deterministic."""
    rng = random.Random(seed)
    centers = [
        [rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(clusters)
    ]
    vectors = []
    for i in range(n):
        center = centers[i % clusters]
        vectors.append([c + rng.gauss(0.0, 0.05) for c in center])
    return vectors


def _queries(n, dim=16, clusters=8, seed=99):
    """Query vectors near the cluster centers, deterministic."""
    rng = random.Random(seed)
    centers = [
        [rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(clusters)
    ]
    return [
        [c + rng.gauss(0.0, 0.05) for c in centers[i % clusters]]
        for i in range(n)
    ]


def _query_bytes(index, queries, probes):
    """Every query's full result as packed bytes: the byte-identity lens.

    Indices and scores are packed float64/int32, so two indexes agree here
    exactly when they agree bit for bit -- never with a tolerance.
    """
    out = bytearray()
    for q in queries:
        for nprobe in probes:
            result = index.query(q, nprobe=nprobe)
            out += struct.pack("<%di" % len(result.indices), *result.indices)
            out += struct.pack("<%dd" % len(result.scores), *result.scores)
    return bytes(out)


class _BuildSpy:
    """Counts ``_kmeanspp_init`` calls: the expensive build, observed."""

    def __init__(self):
        self.calls = []


def _install_build_spy(monkeypatch):
    """Install a counting wrapper around ``_kmeanspp_init``; return the spy.

    The wrapper is a plain function (a class attribute that is a function
    binds as a method), so the build still runs and produces the real index;
    the count is the evidence of whether a construction built or loaded.
    """
    spy = _BuildSpy()
    original = IvfAnnIndex._kmeanspp_init

    def wrapper(self, rng):
        spy.calls.append(1)
        return original(self, rng)

    monkeypatch.setattr(IvfAnnIndex, "_kmeanspp_init", wrapper)
    return spy


@pytest.fixture
def build_spy(monkeypatch):
    return _install_build_spy(monkeypatch)


# --------------------------------------------------------------------------
# (a) A persisted index loads and scores byte-identically to a fresh build
# --------------------------------------------------------------------------

def test_persisted_index_loads_and_scores_byte_identically(tmp_path, build_spy):
    vectors = _clustered_vectors(300)
    queries = _queries(5)
    sidecar = tmp_path / "ann.json"

    fresh = IvfAnnIndex(vectors, seed=1234)
    fresh_bytes = _query_bytes(fresh, queries, [1, 3, fresh.n_cells])
    assert len(build_spy.calls) == 1  # the fresh build really built

    first = IvfAnnIndex(vectors, seed=1234, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 2  # cold sidecar: built once
    assert sidecar.exists()

    second = IvfAnnIndex(vectors, seed=1234, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 2  # warm sidecar: loaded, never rebuilt
    # The loaded state is the built state, exactly: same centroids, same
    # assignments, and every query byte for byte.
    assert second.centroids == fresh.centroids
    assert second.assignments == fresh.assignments
    assert second.n_cells == fresh.n_cells
    assert (
        _query_bytes(second, queries, [1, 3, second.n_cells]) == fresh_bytes
    )


def test_sidecar_holds_the_build_state_and_the_pool_fingerprint(tmp_path):
    vectors = _clustered_vectors(120, seed=3)
    sidecar = tmp_path / "ann.json"
    index = IvfAnnIndex(vectors, seed=5, k=4, sidecar_path=str(sidecar))

    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["sidecar_version"] == ANN_SIDECAR_VERSION
    # The fingerprint is the existing pool fingerprint's key, so the sidecar
    # is revalidated by the very signal the in-process cache uses.
    assert payload["fingerprint"] == list(pool_fingerprint(vectors))
    assert payload["k"] == 4
    assert payload["seed"] == 5
    assert payload["n"] == 120
    assert payload["dim"] == 16
    assert payload["centroids"] == index.centroids
    assert payload["assignments"] == index.assignments


def test_default_construction_writes_no_sidecar(tmp_path):
    """No ``sidecar_path``: the shipped path does no I/O, file or otherwise."""
    vectors = _clustered_vectors(50)
    IvfAnnIndex(vectors, seed=5)
    IvfAnnIndex(vectors, seed=5, k=3)
    assert list(tmp_path.iterdir()) == []  # nothing was dropped anywhere


def test_empty_pool_writes_no_sidecar(tmp_path):
    sidecar = tmp_path / "ann.json"
    index = IvfAnnIndex([], sidecar_path=str(sidecar))
    assert not sidecar.exists()
    assert index.query([1.0, 0.0], nprobe=4).n_scored == 0


# --------------------------------------------------------------------------
# (b) A changed pool invalidates and rebuilds
# --------------------------------------------------------------------------

def test_changed_pool_invalidates_and_rebuilds(tmp_path, build_spy):
    vectors = _clustered_vectors(200)
    queries = _queries(5)
    sidecar = tmp_path / "ann.json"

    IvfAnnIndex(vectors, seed=5, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 1

    # Added row: the fingerprint moves, the sidecar rebuilds.
    added = vectors + [[0.25] * 16]
    idx_added = IvfAnnIndex(added, seed=5, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 2
    fresh_added = IvfAnnIndex(added, seed=5)
    assert len(build_spy.calls) == 3
    assert (
        _query_bytes(idx_added, queries, [1, idx_added.n_cells])
        == _query_bytes(fresh_added, queries, [1, fresh_added.n_cells])
    )
    assert json.loads(sidecar.read_text())["fingerprint"] == list(
        pool_fingerprint(added)
    )
    # The changed pool now loads without rebuilding.
    IvfAnnIndex(added, seed=5, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 3

    # Removed row: invalidates again.
    removed = vectors[:-1]
    idx_removed = IvfAnnIndex(removed, seed=5, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 4
    fresh_removed = IvfAnnIndex(removed, seed=5)
    assert (
        _query_bytes(idx_removed, queries, [1, idx_removed.n_cells])
        == _query_bytes(fresh_removed, queries, [1, fresh_removed.n_cells])
    )

    # Modified row (a new vector object for the changed row): invalidates.
    # (the count carries the removed pool's reference build too)
    modified = [list(v) for v in vectors]
    modified[3][0] += 1.0
    idx_modified = IvfAnnIndex(modified, seed=5, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 6
    fresh_modified = IvfAnnIndex(modified, seed=5)
    assert (
        _query_bytes(idx_modified, queries, [1, idx_modified.n_cells])
        == _query_bytes(fresh_modified, queries, [1, fresh_modified.n_cells])
    )

    # Back to the original pool: the sidecar now holds the modified pool, so
    # the original pool rebuilds too -- a stale index is never reused.
    idx_original = IvfAnnIndex(vectors, seed=5, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 8
    fresh_original = IvfAnnIndex(vectors, seed=5)
    assert (
        _query_bytes(idx_original, queries, [1, idx_original.n_cells])
        == _query_bytes(fresh_original, queries, [1, fresh_original.n_cells])
    )


def test_parameter_mismatch_invalidates(tmp_path, build_spy):
    """Same pool, different build parameters: the sidecar does not apply."""
    vectors = _clustered_vectors(100)
    sidecar = tmp_path / "ann.json"

    IvfAnnIndex(vectors, seed=5, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 1

    # A different seed builds a different index: rebuild, and the sidecar
    # now records the new seed.
    IvfAnnIndex(vectors, seed=6, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 2
    assert json.loads(sidecar.read_text())["seed"] == 6
    IvfAnnIndex(vectors, seed=6, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 2  # the new seed loads

    # A different cell count: rebuild again.
    IvfAnnIndex(vectors, seed=6, k=3, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 3
    assert json.loads(sidecar.read_text())["k"] == 3
    IvfAnnIndex(vectors, seed=6, k=3, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 3  # k=3 loads

    # The default cell count no longer matches the stored k=3: rebuild.
    IvfAnnIndex(vectors, seed=6, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 4


# --------------------------------------------------------------------------
# (c) A corrupt or missing sidecar falls back to a fresh build, never raises
# --------------------------------------------------------------------------

def test_missing_sidecar_builds_fresh_without_raising(tmp_path, build_spy):
    vectors = _clustered_vectors(80)
    queries = _queries(3)
    sidecar = tmp_path / "missing.json"
    assert not sidecar.exists()

    index = IvfAnnIndex(vectors, seed=5, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 1
    assert sidecar.exists()  # the fresh build persisted itself
    fresh = IvfAnnIndex(vectors, seed=5)
    assert (
        _query_bytes(index, queries, [1, index.n_cells])
        == _query_bytes(fresh, queries, [1, fresh.n_cells])
    )


@pytest.mark.parametrize(
    "bad_bytes",
    [
        b"not json at all",
        b"",
        b"\x00\xff\xfe garbage bytes",
        b'{"sidecar_version": 1, "centroids": [',  # truncated mid-document
        b"[]",  # a list, not an object
        b"null",
        b'{"sidecar_version": 999}',  # a future version this build refuses
        b'{"sidecar_version": true}',  # a bool is not a version
        b'{"sidecar_version": "1"}',  # a string is not a version
        b'{"sidecar_version": 1, "fingerprint": [1, 2, "x"]}',  # no state
    ],
)
def test_corrupt_sidecar_falls_back_to_fresh_build(tmp_path, build_spy, bad_bytes):
    vectors = _clustered_vectors(80)
    queries = _queries(3)
    sidecar = tmp_path / "ann.json"
    sidecar.write_bytes(bad_bytes)

    index = IvfAnnIndex(vectors, seed=5, sidecar_path=str(sidecar))  # never raises
    assert len(build_spy.calls) == 1
    fresh = IvfAnnIndex(vectors, seed=5)
    assert len(build_spy.calls) == 2
    assert (
        _query_bytes(index, queries, [1, index.n_cells])
        == _query_bytes(fresh, queries, [1, fresh.n_cells])
    )
    # The damaged file was replaced by a valid one for this pool.
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["fingerprint"] == list(pool_fingerprint(vectors))
    # And the replacement loads without building.
    IvfAnnIndex(vectors, seed=5, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == 2


def _valid_payload(vectors, **overrides):
    """A well-formed sidecar payload for *vectors*, with field overrides."""
    index = IvfAnnIndex(vectors, seed=5)
    payload = {
        "sidecar_version": ANN_SIDECAR_VERSION,
        "fingerprint": list(pool_fingerprint(vectors)),
        "k": index.k,
        "seed": 5,
        "max_iter": ann_index.DEFAULT_ANN_MAX_ITER,
        "n": len(vectors),
        "dim": len(vectors[0]),
        "centroids": index.centroids,
        "assignments": index.assignments,
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(
    "override",
    [
        {"fingerprint": [999, 16, "deadbeef"]},  # another pool's fingerprint
        {"fingerprint": [1, 2]},  # wrong shape
        {"k": 3},  # wrong cell count for this pool
        {"seed": 6},  # another seed's build
        {"max_iter": 2},  # another iteration bound
        {"n": 79},  # wrong pool size
        {"dim": 8},  # wrong dimension
        {"centroids": [[0.0] * 16]},  # too few centroids
        {"centroids": [[0.0] * 15] * 4},  # wrong centroid width
        {"centroids": [[float("nan")] * 16] * 4},  # non-finite centroid
        {"centroids": [["x"] * 16] * 4},  # non-numeric centroid
        {"assignments": [0] * 10},  # too few assignments
        {"assignments": [0, 1, 2, 3, 99] + [0] * 75},  # assignment out of range
        {"assignments": [True] + [0] * 79},  # a bool is not an assignment
        {"assignments": None},  # missing state
    ],
)
def test_wrongly_shaped_sidecar_falls_back_to_fresh_build(
    tmp_path, build_spy, override
):
    vectors = _clustered_vectors(80)
    queries = _queries(3)
    sidecar = tmp_path / "ann.json"
    sidecar.write_text(json.dumps(_valid_payload(vectors, **override)))
    calls_before = len(build_spy.calls)  # the payload's own build

    index = IvfAnnIndex(vectors, seed=5, sidecar_path=str(sidecar))  # never raises
    # The wrongly shaped sidecar was refused: the build ran again.
    assert len(build_spy.calls) == calls_before + 1
    # (the payload's own build is counted too; the fallback added exactly one)
    fresh = IvfAnnIndex(vectors, seed=5)
    assert (
        _query_bytes(index, queries, [1, index.n_cells])
        == _query_bytes(fresh, queries, [1, fresh.n_cells])
    )
    # The damaged file was replaced by the valid one.
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["fingerprint"] == list(pool_fingerprint(vectors))
    # And the replacement loads without building (the count still holds the
    # payload build, the fallback build, and the fresh reference build).
    IvfAnnIndex(vectors, seed=5, sidecar_path=str(sidecar))
    assert len(build_spy.calls) == calls_before + 2


def test_sidecar_path_pointing_at_a_directory_falls_back(tmp_path, build_spy):
    vectors = _clustered_vectors(40)
    sidecar = tmp_path / "a_directory"
    sidecar.mkdir()

    index = IvfAnnIndex(vectors, seed=5, sidecar_path=str(sidecar))  # never raises
    assert len(build_spy.calls) == 1
    fresh = IvfAnnIndex(vectors, seed=5)
    assert index.centroids == fresh.centroids


def test_unwritable_sidecar_still_builds(tmp_path, build_spy):
    """A write that cannot happen costs only the persistence, never the build."""
    vectors = _clustered_vectors(40)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    sidecar = blocker / "ann.json"  # parent is a file: mkdir/open must fail

    index = IvfAnnIndex(vectors, seed=5, sidecar_path=str(sidecar))  # never raises
    assert len(build_spy.calls) == 1
    fresh = IvfAnnIndex(vectors, seed=5)
    assert index.centroids == fresh.centroids
    assert not blocker.exists() or blocker.is_file()  # the blocker is intact


# --------------------------------------------------------------------------
# (d) Determinism across processes
# --------------------------------------------------------------------------

_CHILD_SCRIPT = r"""
import json, random, struct, sys
sys.path.insert(0, {src!r})
import ann_index
from ann_index import IvfAnnIndex, pool_fingerprint

def make_pool(n=400, dim=16, clusters=8, seed=7):
    rng = random.Random(seed)
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(clusters)]
    vectors = []
    for i in range(n):
        center = centers[i % clusters]
        vectors.append([c + rng.gauss(0.0, 0.05) for c in center])
    return vectors

def score_bytes(index):
    out = bytearray()
    for q in ([0.5] * 16, [-1.0] * 16, [0.0] * 16):
        for nprobe in (1, 4, index.n_cells):
            r = index.query(q, nprobe=nprobe)
            out += struct.pack("<%di" % len(r.indices), *r.indices)
            out += struct.pack("<%dd" % len(r.scores), *r.scores)
    return out.hex()

mode = sys.argv[1]
vectors = make_pool()
if mode == "fresh":
    index = IvfAnnIndex(vectors, seed=1234)
    print(json.dumps({{"scores": score_bytes(index),
                      "fingerprint": list(pool_fingerprint(vectors))}}))
elif mode == "save":
    sidecar = sys.argv[2]
    index = IvfAnnIndex(vectors, seed=1234, sidecar_path=sidecar)
    print(json.dumps({{"scores": score_bytes(index),
                      "fingerprint": list(pool_fingerprint(vectors))}}))
elif mode == "load":
    sidecar = sys.argv[2]
    calls = []
    original = IvfAnnIndex._kmeanspp_init
    def spy(self, rng):
        calls.append(1)
        return original(self, rng)
    IvfAnnIndex._kmeanspp_init = spy
    index = IvfAnnIndex(vectors, seed=1234, sidecar_path=sidecar)
    print(json.dumps({{"scores": score_bytes(index),
                      "fingerprint": list(pool_fingerprint(vectors)),
                      "rebuilt": len(calls) > 0}}))
else:
    raise SystemExit("unknown mode")
"""


def _run_child(mode, sidecar, hash_seed):
    script = _CHILD_SCRIPT.format(src=SRC)
    env = dict(os.environ)
    # Deliberately different hash seeds per process: the fingerprint key must
    # not depend on the per-process hash randomization.
    env["PYTHONHASHSEED"] = str(hash_seed)
    proc = subprocess.run(
        [sys.executable, "-c", script, mode, str(sidecar)],
        capture_output=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    return json.loads(proc.stdout.decode("utf-8"))


def test_determinism_across_processes(tmp_path):
    sidecar = tmp_path / "ann.json"

    fresh = _run_child("fresh", sidecar, 0)
    saved = _run_child("save", sidecar, 1)
    loaded = _run_child("load", sidecar, 2)

    # The same pool keys identically in every process: the fingerprint is a
    # stable content digest, not a per-process hash.
    assert saved["fingerprint"] == fresh["fingerprint"]
    assert loaded["fingerprint"] == fresh["fingerprint"]
    # The sidecar written by one process loads in another without rebuilding.
    assert loaded["rebuilt"] is False
    # And every process scores byte for byte the same.
    assert saved["scores"] == fresh["scores"]
    assert loaded["scores"] == fresh["scores"]


# --------------------------------------------------------------------------
# The sidecar lives next to the embedding cache (stores.py convention)
# --------------------------------------------------------------------------

def test_resolve_ann_sidecar_path_rules():
    # Inherited: next to the embedding cache, in the same directory.
    assert (
        resolve_ann_sidecar_path(None, embedding_cache_path="/x/y/embeddings.json")
        == "/x/y/" + ANN_SIDECAR_FILENAME
    )
    # An in-memory embedding cache has no sibling: no sidecar.
    assert resolve_ann_sidecar_path(None) is None
    assert resolve_ann_sidecar_path(None, embedding_cache_path=None) is None
    # The disable vocabulary disables the sidecar too.
    assert resolve_ann_sidecar_path("-") is None
    assert resolve_ann_sidecar_path("off") is None
    # An explicit path wins over the sibling derivation.
    assert (
        resolve_ann_sidecar_path("/explicit/ann.json", "/x/embeddings.json")
        == "/explicit/ann.json"
    )
    # A leading ``~`` expands, exactly like the rerank cache's rule.
    home = Path.home()
    assert (
        resolve_ann_sidecar_path(None, "~/x/embeddings.json")
        == str(home / "x" / ANN_SIDECAR_FILENAME)
    )


def test_sidecar_lands_next_to_the_embedding_cache(tmp_path, monkeypatch):
    store = EmbeddingStore(cache_path=str(tmp_path / "embeddings.json"))
    sidecar_path = resolve_ann_sidecar_path(
        None, embedding_cache_path=store.cache_path
    )
    assert sidecar_path == str(tmp_path / ANN_SIDECAR_FILENAME)
    vectors = _clustered_vectors(60)
    IvfAnnIndex(vectors, seed=5, sidecar_path=sidecar_path)
    assert (tmp_path / ANN_SIDECAR_FILENAME).exists()
    # The warm sidecar loads for the same pool: no rebuild.
    spy = _install_build_spy(monkeypatch)
    IvfAnnIndex(vectors, seed=5, sidecar_path=sidecar_path)
    assert spy.calls == []  # loaded, never rebuilt


# --------------------------------------------------------------------------
# The additive-signature constraint
# --------------------------------------------------------------------------

def test_constructor_signature_only_grew_the_optional_sidecar_parameter():
    params = list(inspect.signature(IvfAnnIndex.__init__).parameters)
    assert params == [
        "self",
        "vectors",
        "k",
        "seed",
        "max_iter",
        "sidecar_path",
    ]
    signature = inspect.signature(IvfAnnIndex.__init__)
    assert signature.parameters["sidecar_path"].default is None


def test_sidecar_version_is_public_api():
    assert "ANN_SIDECAR_VERSION" in ann_index.__all__
    assert ANN_SIDECAR_VERSION == 1