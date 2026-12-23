"""Opt-in pure-Python IVF approximate nearest-neighbor index (perf-040 T4 / S4).

An inverted-file index over the candidate pool: k-means cells with a
deterministic seeded initialization (k-means++ over a fixed ``random.Random``),
each vector assigned to its nearest centroid cell by cosine, and a query that
scans exactly -- with the shipped hoisted-norm dot product -- only the
``nprobe`` cells nearest the query's centroid. The sublinear bet is measured,
never assumed: ``bench/ann_parity_bench.py`` reports top-k recall against the
exact scan next to every latency number, and ``nprobe >= n_cells`` reproduces
the exact scan's scores byte for byte.

Stdlib only: ``math``, ``random``, ``heapq``, ``struct``. No new dependencies,
no I/O, no threads. Determinism: the same pool and the same seed build the
same centroids, the same assignments and the same query results; a different
seed may build a different index, which is why the seed is a parameter and a
module constant, not a hidden default.

Degenerate pools are first-class, not crashes: an empty pool answers an empty
query, ``n < k`` clamps the cell count, zero vectors score ``0.0`` exactly as
the exact path scores them, and duplicate vectors get identical scores.
"""

import heapq
import math
import random
import struct
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

__all__ = [
    "DEFAULT_ANN_SEED",
    "DEFAULT_ANN_MAX_ITER",
    "AnnQueryResult",
    "IvfAnnIndex",
    "default_cell_count",
    "pool_fingerprint",
    "invalidate_pool_fingerprint",
]

# The fixed initialization seed: the same pool always builds the same index
# unless a caller states another one. A constant, so a measurement run and a
# replay of it agree by construction.
DEFAULT_ANN_SEED: int = 20250401

# Lloyd iterations for the k-means refinement; the loop stops early when the
# assignments stop moving, so this is a bound, not a cost.
DEFAULT_ANN_MAX_ITER: int = 8


def default_cell_count(n: int) -> int:
    """The default cell count: ``sqrt(n)``, clamped to ``[1, n]`` (``0`` for empty)."""
    if n <= 0:
        return 0
    k = int(math.isqrt(n))
    return max(1, min(k, n))


# Single-slot cache of the last fingerprint: ``(signal, key, rows)``. The
# ``rows`` leg keeps the fingerprinted pool's vector objects alive, so their
# ``id()`` values cannot be recycled by a later pool while the entry lives:
# a signal match therefore means "these exact vector objects again", never
# "different objects that happen to reuse an address". Derived data, bounded
# to one entry, never persisted -- the same posture as the retriever's own
# single-slot index cache.
_fingerprint_cache: Optional[Tuple[Any, Any, Any]] = None


def _pool_signal(vectors: Sequence[Sequence[float]]) -> Tuple[Any, ...]:
    """The O(N) change signal of a pool: per-row object identity and length.

    Reads no vector bytes -- ``id`` and ``len`` are O(1) per row -- so a
    fingerprint over an unchanged pool costs the signal's O(N), never the
    pack's O(N*d). The signal is exact for the pool's lifecycle in this
    system: vectors are immutable values produced by the content-addressed
    embedding cache and never mutated in place (nothing in ``src/`` or
    ``tools/`` assigns into a vector), and a changed pool is either a
    membership change (an added/removed row moves ``n``) or a new vector
    object for the changed row (a content change is an embedding-cache miss,
    which embeds a fresh vector). The cache holds the rows, so a live entry's
    ids cannot be recycled under it.
    """
    return tuple((id(v), len(v)) for v in vectors)


def pool_fingerprint(vectors: Sequence[Sequence[float]]) -> Any:
    """A stable, content-sensitive key for a pool of vectors.

    The key is the float64 content hash -- it packs every coordinate (no
    precision lost, so two pools that differ in any bit differ in the key)
    -- but the pack is paid at most once per pool: a module-level single-slot
    cache remembers the last pool's signal and key, and a signal match (the
    same vector objects again) returns the cached key without re-packing. A
    changed pool -- a row added, removed, or replaced by a new vector object
    -- changes the signal and pays the pack once, so an entry can only ever
    match a pool whose vectors are identical.

    Immutability contract: vectors handed to the store must not be mutated in
    place after insertion. The signal reads only ``id`` and ``len`` per row,
    so an in-place mutation of a live vector -- same object, same length --
    leaves the signal unchanged and the cached key stale; the signal cannot
    see it. A caller that does mutate a vector in place must call
    ``invalidate_pool_fingerprint()`` before the next fingerprint, which
    drops the single-slot cache and forces the next call to miss and re-pack
    the current bytes. With the seam never called, the default path is
    byte-identical to what it was before the seam existed.

    Cost: O(N) per call on an unchanged pool (the signal), O(N*d) only when
    the pool actually changed (the pack).
    """
    global _fingerprint_cache
    n = len(vectors)
    if n == 0:
        return (0, 0, b"")
    dim = len(vectors[0])
    signal = (n, dim, _pool_signal(vectors))
    cache = _fingerprint_cache
    if cache is not None and cache[0] == signal:
        return cache[1]
    flat = struct.pack("<%dd" % (n * dim), *(x for vec in vectors for x in vec))
    key = (n, dim, hash(flat))
    _fingerprint_cache = (signal, key, list(vectors))
    return key


def invalidate_pool_fingerprint() -> None:
    """Drop the single-slot fingerprint cache so the next call re-packs.

    The immutability contract's explicit seam (S7): the fingerprint's
    identity signal reads only ``id`` and ``len`` per row, so an in-place
    mutation of a live vector -- same object, same length -- leaves the
    signal unchanged and the cached key stale. Vectors handed to the store
    must not be mutated in place after insertion; a caller that does mutate
    one in place must call this before the next fingerprint, which forces
    the next ``pool_fingerprint`` call to miss and re-pack the current
    bytes.

    Additive and stdlib-only: nothing on the default path calls this, and
    clearing an already-empty cache is a no-op that never raises.
    """
    global _fingerprint_cache
    _fingerprint_cache = None


class AnnQueryResult(NamedTuple):
    """What one ANN query returned, and what it touched.

    ``indices``/``scores`` are parallel lists over the vectors that were
    actually scanned (the ones inside the probed cells), in scan order;
    ``scanned_cells`` discloses which cells were scanned, for honest reporting
    of the approximation; ``n_scored`` is ``len(indices)``.
    """

    indices: List[int]
    scores: List[float]
    scanned_cells: List[int]
    n_scored: int


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity, the shipped formula: 0.0 on mismatch or zero norm."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


class IvfAnnIndex:
    """An IVF index over a fixed pool of vectors.

    Build: k-means++ initialization from ``random.Random(seed)`` (the first
    centroid uniform over the pool, each later centroid proportional to its
    squared distance -- ``1 - cosine`` -- to the nearest chosen centroid),
    then bounded Lloyd refinement with cosine assignment: every vector joins
    its most similar centroid (ties to the lower index), centroids are the
    mean of their members, and an empty cell keeps its previous centroid.
    The loop stops early when the assignments stop moving.

    Query: the ``nprobe`` cells whose centroid is most similar to the query
    (ties to the lower cell index), scanned exactly with the hoisted-norm dot
    product -- the same expression, and therefore the same bits, as
    ``rhizoma_core.SmartRetrieval._score_candidate_pool``. Vectors outside the
    probed cells are never scored; that is the approximation, and the caller
    discloses it (``scanned_cells``).
    """

    def __init__(
        self,
        vectors: Sequence[Sequence[float]],
        k: Optional[int] = None,
        seed: int = DEFAULT_ANN_SEED,
        max_iter: int = DEFAULT_ANN_MAX_ITER,
    ) -> None:
        self.vectors: List[List[float]] = [list(v) for v in vectors]
        self.n = len(self.vectors)
        self.dim = len(self.vectors[0]) if self.n else 0
        self.k = default_cell_count(self.n) if k is None else max(0, min(int(k), self.n))
        self.seed = seed
        self.doc_norms = [_norm(v) for v in self.vectors]
        self.centroids: List[List[float]] = []
        self.assignments: List[int] = []
        # cell index -> pool indices assigned to it, ascending; built once so a
        # query touches only the probed cells' members.
        self._cells: List[List[int]] = []
        if self.n and self.k:
            self._build(max_iter)

    # -- build -------------------------------------------------------------

    def _kmeanspp_init(self, rng: random.Random) -> List[List[float]]:
        """k-means++ over cosine distance: uniform first, then D^2-proportional.

        The nearest-chosen-centroid similarity is maintained incrementally --
        each new centroid updates every vector's best similarity once -- so the
        initialization is O(k·n·d) instead of O(k²·n·d). The values, the RNG
        stream (one ``random()`` per centroid) and therefore the built index
        are bit-identical to the recompute-everything form.
        """
        n = self.n
        first = rng.randrange(n)
        centroids = [list(self.vectors[first])]
        # Cosine of every vector to the nearest chosen centroid so far; the
        # D^2 weight is 1 - it, clamped at 0.
        nearest = [_cosine(vec, centroids[0]) for vec in self.vectors]
        while len(centroids) < self.k:
            weights = [max(0.0, 1.0 - s) for s in nearest]
            total = sum(weights)
            if total <= 0.0:
                # Every vector is equidistant (all zero, or all identical):
                # fall back to uniform choice so the build still terminates.
                idx = rng.randrange(n)
            else:
                threshold = rng.random() * total
                idx = n - 1
                acc = 0.0
                for i, w in enumerate(weights):
                    acc += w
                    if acc >= threshold:
                        idx = i
                        break
            new = list(self.vectors[idx])
            centroids.append(new)
            for i, vec in enumerate(self.vectors):
                sim = _cosine(vec, new)
                if sim > nearest[i]:
                    nearest[i] = sim
        return centroids

    def _build(self, max_iter: int) -> None:
        rng = random.Random(self.seed)
        self.centroids = self._kmeanspp_init(rng)
        previous: Optional[List[int]] = None
        for _ in range(max(0, max_iter)):
            self.assignments = [
                self._nearest_cell(vec) for vec in self.vectors
            ]
            if previous == self.assignments:
                break
            previous = list(self.assignments)
            self._recompute_centroids()
        self._cells = [[] for _ in range(self.k)]
        for i, cell in enumerate(self.assignments):
            self._cells[cell].append(i)

    def _nearest_cell(self, vec: Sequence[float]) -> int:
        best_cell = 0
        best_sim = -2.0
        for cell, centroid in enumerate(self.centroids):
            sim = _cosine(vec, centroid)
            if sim > best_sim:
                best_sim = sim
                best_cell = cell
        return best_cell

    def _recompute_centroids(self) -> None:
        dim = self.dim
        sums = [[0.0] * dim for _ in range(self.k)]
        counts = [0] * self.k
        for vec, cell in zip(self.vectors, self.assignments):
            if len(vec) != dim:
                continue  # ragged pools: only full-dim vectors move a centroid
            counts[cell] += 1
            row = sums[cell]
            for j, x in enumerate(vec):
                row[j] += x
        for cell in range(self.k):
            if counts[cell] == 0:
                continue  # an empty cell keeps its previous centroid
            row = sums[cell]
            count = float(counts[cell])
            self.centroids[cell] = [x / count for x in row]

    # -- query -------------------------------------------------------------

    @property
    def n_cells(self) -> int:
        """The number of cells the index actually holds (``0`` for an empty pool)."""
        return len(self._cells)

    def query(
        self,
        query_vec: Sequence[float],
        nprobe: int = 1,
        top_k: Optional[int] = None,
    ) -> AnnQueryResult:
        """Scan the ``nprobe`` cells nearest the query; return what was scored.

        ``nprobe`` is clamped to the cell count; ``top_k=None`` (the default)
        scores every vector in the probed cells, which is what the wiring in
        ``rhizoma_core`` needs -- the sublinearity comes from the scanned
        fraction of the pool, not from a truncated result. Ties break to the
        lower index, so the same input always yields the same output.
        """
        if self.n == 0 or self.k == 0:
            return AnnQueryResult([], [], [], 0)
        nprobe = max(1, min(int(nprobe), self.k))
        # Cell selection by centroid cosine, ties to the lower cell index.
        cell_scores = [
            (max(0.0, min(1.0, _cosine(query_vec, c))), -cell)
            for cell, c in enumerate(self.centroids)
        ]
        picked = heapq.nlargest(nprobe, range(self.k), key=lambda c: cell_scores[c])
        scanned_cells = sorted(picked)
        # The hoisted-norm scan, the exact path's own expression, over the
        # probed cells' members only.
        query_norm = _norm(query_vec)
        indices: List[int] = []
        scores: List[float] = []
        for cell in scanned_cells:
            for i in self._cells[cell]:
                vec = self.vectors[i]
                if len(vec) != len(query_vec) or not query_vec:
                    score = 0.0
                else:
                    doc_norm = self.doc_norms[i]
                    if query_norm == 0 or doc_norm == 0:
                        score = 0.0
                    else:
                        dot_product = sum(a * b for a, b in zip(query_vec, vec))
                        score = max(0.0, min(1.0, dot_product / (query_norm * doc_norm)))
                indices.append(i)
                scores.append(score)
        if top_k is not None and top_k < len(indices):
            order = heapq.nsmallest(
                top_k,
                range(len(indices)),
                key=lambda j: (-scores[j], indices[j]),
            )
            indices = [indices[j] for j in order]
            scores = [scores[j] for j in order]
        return AnnQueryResult(indices, scores, scanned_cells, len(indices))