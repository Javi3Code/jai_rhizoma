"""ANN pool fingerprint immutability contract and explicit invalidation (S7 / T6).

Feature ``odd/tasks/consolidation-guarantees.md`` task T6, spec S7:
"Contrato de inmutabilidad o invalidación explícita de vectores ANN." The
pool fingerprint's identity signal (``src/ann_index.py``: per-row
``(id(v), len(v))`` behind a single-slot cache, commit a63426f) detects
structural changes and object substitutions, but NOT an in-place mutation of
a vector that keeps its identity and length. This file pins both halves of
the contract:

* the gap, honestly: an in-place mutation of a live vector is invisible to
  the signal -- the cached key is stale by construction;
* the explicit seam: ``invalidate_pool_fingerprint()`` drops the single-slot
  cache, so the next fingerprint misses, re-packs the current bytes, and the
  new values are seen;
* the default path: with the seam never called, fingerprint behavior is
  exactly what it was before the seam existed.

Stdlib only; every pool is a deterministic fake; no test opens a socket or
touches ``~/.engram``.
"""

import random
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = str(REPO / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.core.ann_index as ann_index  # noqa: E402  (the module object, for the seam and patching)
from ann_index import pool_fingerprint  # noqa: E402


def _pool(n=12, dim=8, seed=3):
    """A small deterministic pool of plain lists."""
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n)]


class _CountingStruct:
    """``struct`` stand-in that counts packs, to see the pack being paid."""

    def __init__(self):
        self.calls = 0

    def pack(self, fmt, *args):
        self.calls += 1
        return struct.pack(fmt, *args)


# --------------------------------------------------------------------------
# The gap, documented honestly
# --------------------------------------------------------------------------

def test_inplace_mutation_with_unchanged_id_and_len_is_not_detected():
    """The honest gap: same object, same length, new bytes -- stale key.

    The identity signal reads only ``id(v)`` and ``len(v)`` per row, so a
    vector mutated in place after insertion keeps the signal that produced
    the cached key. This test documents the gap on purpose: the fingerprint
    of the mutated pool still equals the pre-mutation key, while the same
    mutated content in fresh objects keys differently. The contract's answer
    is not detection -- it is the explicit seam pinned below.
    """
    pool = _pool()
    key_before = pool_fingerprint(pool)

    pool[3][0] = pool[3][0] + 1.0  # in place: same object, same length

    key_after = pool_fingerprint(pool)
    assert key_after == key_before  # the gap: the signal cannot see the mutation

    # The same mutated content in fresh objects is a different pool to the
    # signal (new ids), and keys by its real content -- proving the stale
    # key above really is stale, not an artifact of the test.
    fresh_copy = [list(v) for v in pool]
    assert pool_fingerprint(fresh_copy) != key_before


# --------------------------------------------------------------------------
# The explicit invalidation seam
# --------------------------------------------------------------------------

def test_invalidate_pool_fingerprint_forces_a_miss_and_shows_new_values(monkeypatch):
    """The seam: after an in-place mutation, invalidation forces a re-pack.

    The caller that does mutate a vector in place calls
    ``invalidate_pool_fingerprint()``; the next fingerprint misses the
    single-slot cache, pays the pack once, and keys the current bytes -- the
    new values are seen, and the key equals the one fresh copies of the
    mutated content produce.
    """
    pool = _pool()
    key_before = pool_fingerprint(pool)

    counter = _CountingStruct()
    monkeypatch.setattr(ann_index, "struct", counter)

    pool[3][0] = pool[3][0] + 1.0  # in place: same object, same length
    assert pool_fingerprint(pool) == key_before  # without the seam: stale (the gap)

    ann_index.invalidate_pool_fingerprint()  # the explicit seam

    key_after = pool_fingerprint(pool)
    assert counter.calls == 1  # the miss paid the pack exactly once
    assert key_after != key_before
    # The cache is warm again: the very same objects hit, no re-pack.
    assert pool_fingerprint(pool) == key_after
    assert counter.calls == 1
    # The new values are seen: the key equals the content hash fresh copies
    # of the mutated pool produce.
    assert key_after == pool_fingerprint([list(v) for v in pool])


def test_invalidate_on_a_cold_cache_is_a_no_op():
    """The seam never raises and never poisons: cold cache, empty cache."""
    ann_index.invalidate_pool_fingerprint()  # nothing cached: no-op
    ann_index.invalidate_pool_fingerprint()
    pool = _pool()
    key = pool_fingerprint(pool)
    assert key == pool_fingerprint([list(v) for v in pool])


def test_seam_is_public_api():
    """The seam is a documented public name, exported like the rest."""
    assert "invalidate_pool_fingerprint" in ann_index.__all__
    assert callable(ann_index.invalidate_pool_fingerprint)


# --------------------------------------------------------------------------
# The default path, unchanged when the seam is never called
# --------------------------------------------------------------------------

def test_default_behavior_unchanged_when_the_seam_is_never_called():
    """The default path: the seam's absence changes nothing.

    Same pool objects -> the same key; the same content in fresh objects ->
    the same key; a membership change -> a different key. Every one of these
    is the behavior the fingerprint had before the seam existed, pinned here
    so the additive change cannot drift it.
    """
    pool = _pool()
    key_a = pool_fingerprint(pool)
    key_b = pool_fingerprint(pool)  # same objects: hit
    assert key_b == key_a
    assert key_b == pool_fingerprint([list(v) for v in pool])  # same content

    added = pool_fingerprint(pool + [[0.25] * 8])
    removed = pool_fingerprint(pool[:-1])
    assert added != key_a
    assert removed != key_a
