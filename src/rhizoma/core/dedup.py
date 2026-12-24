"""Semantic candidate deduplication: collapse near-duplicates inside the pool.

Spec: ``odd/tasks/advanced-retrieval.md`` T9 and
``docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md`` card P1-8.

The pipeline already ranked candidates but never asked whether two of them were
the same memory reworded. Two paraphrases of one fact took two slots of
``top_k``, inflated recall and pushed different evidence out. The only dedup in
the stack was a content hash at write time, which cannot see a paraphrase.

Shape, and why each piece is here:

* ``normalize_tokens`` folds case, accents and punctuation. The corpus is
  Spanish as often as English, so ``Configuración`` and ``configuracion`` must
  be the same token before any comparison happens; without it a Spanish
  paraphrase looks like a spelling difference first.
* ``shingles`` turns the token list into overlapping windows (3 tokens by
  default). Windows, not tokens, because a bag of shared words is not a shared
  sentence: "el servidor reinicia la caché" and "la caché reinicia el servidor"
  must not collapse.
* ``minhash`` gives one 64-integer signature per candidate from ``hashlib``.
  Builtin ``hash()`` is salted per process, so a duplicate set would collapse
  differently on every run; ``hashlib`` is stable and the signature therefore is.
* Banded LSH proposes the candidate pairs and an explicit ``jaccard`` on the
  shingle sets decides them. The decision is the documented rule
  ``jaccard >= threshold``, never a signature estimate: the signature only saves
  comparisons, it does not vote. A pair the bands miss is a false negative, so the
  band layout is derived from the threshold to keep that probability low (at the
  default ``0.8``, ``rows = floor(log 0.5 / log 0.8) = 3`` and 21 bands, so a pair
  at the threshold shares a band with probability ~1 - 1.6e-7).
* ``find_duplicates`` closes groups transitively (A~B and B~C put A and C in one
  group even when A~C alone is below the cut) and ``SemanticDedup`` keeps the
  highest ``hybrid_score`` of each group. A tie is broken by arrival order, so two
  runs over the same pool cannot disagree about which id survived.

Deliberate boundaries:

* **Zero dependencies.** ``hashlib``, ``re``, ``unicodedata`` and ``math`` only.
* **Off by default.** ``SmartRetrieval(dedup=None)`` — the default — runs no such
  stage at all; the option waits for the ``duplicadas`` benchmark to accept it.
  Enabling it is an injection, exactly like ``fusion``, so no result changes
  behind a caller's back.
* **Suppression, not rewriting.** A suppressed candidate is removed from the
  returned list; nothing is merged into the survivor and no key is added to the
  result contract.
* **No evidence is not duplication.** A candidate with no content has no
  shingles, so its ``jaccard`` against anything — including another empty one —
  is ``0.0`` and it is never suppressed.
* **Bounded signature cache.** A ``SemanticDedup`` stage carries an LRU cache
  of at most ``DEDUP_SIGNATURE_CACHE_SIZE`` content signatures (E14/S24), so
  repeat calls over overlapping pools do not recompute them. The cache saves
  computation only: the decisions are the stateless rule's, and a miss
  recomputes to the same value.
"""

import hashlib
import math
import os
import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

__all__ = [
    "DEFAULT_DEDUP_THRESHOLD",
    "DEFAULT_NUM_HASHES",
    "DEFAULT_SHINGLE_SIZE",
    "DEDUP_SIGNATURE_CACHE_SIZE",
    "NAN_DEDUP_THRESHOLD",
    "DuplicateGroup",
    "SemanticDedup",
    "find_duplicates",
    "jaccard",
    "minhash",
    "normalize_tokens",
    "resolve_dedup_threshold",
    "shingles",
]

# The setting that moves the cut. It is only read when a dedup stage is actually
# constructed: with the default ``dedup=None`` a stale variable in the
# environment changes nothing and cannot fail a search.
NAN_DEDUP_THRESHOLD = "NAN_DEDUP_THRESHOLD"

# 0.8 keeps paraphrases (one clause appended: ~0.875 with 3-shingles) while
# leaving paraphrases that merely share the topic apart. A lower cut collapses
# complementary memories, which is the documented risk of this stage.
DEFAULT_DEDUP_THRESHOLD: float = 0.8

# 64 hashes: inside the card's 32-64 range and divisible by the band layouts the
# threshold interpolation produces for common cuts.
DEFAULT_NUM_HASHES: int = 64

DEFAULT_SHINGLE_SIZE: int = 3

# The bound of the signature cache a ``SemanticDedup`` stage carries (E14/S24):
# shingling and the MinHash signature are pure functions of the content's token
# list, so a stage held across calls over overlapping pools reuses them instead
# of recomputing. Bounded at this many entries with LRU eviction -- a miss
# recomputes to the same value because the rule is pure, and the bound keeps a
# stage's memory flat no matter how many pools pass through it. The entry shape
# (a token tuple, a shingle set, a 64-integer signature) is documented in
# ``design/efficiency.md``; the same 4096-entry bound the canonical-key cache
# in ``memory_ontology`` already uses.
DEDUP_SIGNATURE_CACHE_SIZE: int = 4096

_WORD = re.compile(r"\w+", re.UNICODE)


def normalize_tokens(text: Any) -> List[str]:
    """Lower-cased, accent-folded tokens of *text*; ``[]`` for anything else.

    Non-string content (``None``, a number, a dict) is no content, not an error:
    a malformed candidate must not break a search by raising here.
    """
    if not isinstance(text, str):
        return []
    folded = unicodedata.normalize("NFKD", text)
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    return _WORD.findall(folded.lower())


def shingles(
    tokens: Sequence[str], size: int = DEFAULT_SHINGLE_SIZE
) -> Set[str]:
    """Overlapping token windows of *size* tokens, as a set.

    A token list shorter than the window falls back to its own tokens, so a
    one-line memory still has a signature instead of an empty set. ``size < 1``
    is rejected: a zero-width window is not a shingle punctuation convention, it
    is a comparison that would declare every text identical.
    """
    if size < 1:
        raise ValueError(f"shingle size must be positive, got {size!r}")
    tokens = list(tokens)
    if len(tokens) < size:
        return set(tokens)
    return {
        " ".join(tokens[start : start + size])
        for start in range(len(tokens) - size + 1)
    }


def minhash(
    shingle_set: Set[str], num_hashes: int = DEFAULT_NUM_HASHES
) -> Tuple[int, ...]:
    """MinHash signature of *shingle_set*: one minimum per hash family.

    Deterministic by construction: the shingles are sorted before hashing (so set
    iteration order cannot matter) and each family is a ``hashlib.blake2b`` over a
    fixed per-family prefix, not a salted builtin ``hash()``. An empty shingle set
    yields an empty signature — "no vector" rather than a vector of zeros that
    would collide with every other empty candidate.
    """
    if num_hashes < 1:
        raise ValueError(f"num_hashes must be positive, got {num_hashes!r}")
    items = sorted(shingle_set)
    if not items:
        return ()
    encoded = [item.encode("utf-8") for item in items]
    signature = []
    for family in range(num_hashes):
        prefix = f"dedup-minhash:{family}:".encode("utf-8")
        signature.append(
            min(
                int.from_bytes(
                    hashlib.blake2b(prefix + item, digest_size=8).digest(), "big"
                )
                for item in encoded
            )
        )
    return tuple(signature)


def jaccard(left: Set[str], right: Set[str]) -> float:
    """Jaccard similarity of two shingle sets, in ``[0, 1]``.

    An empty side has no evidence to compare, so the answer is ``0.0`` — including
    when *both* sides are empty. Returning ``1.0`` there would declare every
    content-less candidate a duplicate of every other one.
    """
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _rows_for_threshold(threshold: float, num_hashes: int) -> int:
    """LSH rows per band, chosen so the band curve's midpoint sits at *threshold*.

    ``rows`` is the window size at which a pair of similarity ``s`` shares a band
    with probability ``s ** rows``; taking ``log(0.5) / log(threshold)`` puts that
    at one half exactly at the cut. Rounded down, so the proposal step errs
    towards *more* candidate pairs (extra comparisons) rather than fewer
    (silently missed duplicates): the cut itself is still decided by ``jaccard``.
    """
    if threshold >= 1.0:
        # At a cut of 1.0 only identical shingle sets qualify, and those agree on
        # every band whatever the layout; one row keeps the bands maximal.
        return 1
    ratio = math.log(0.5) / math.log(threshold)
    return max(1, min(num_hashes, int(math.floor(ratio))))


@dataclass(frozen=True)
class DuplicateGroup:
    """One duplication group: the survivor and the candidates it suppressed.

    ``similarity`` is the highest jaccard between the winner and any suppressed
    member, reported for auditability; it never reorders anything.
    """

    winner_index: int
    suppressed_indices: Tuple[int, ...]
    similarity: float
    winner_id: Any = None
    suppressed_ids: Tuple[Any, ...] = ()


def _score(candidate: Mapping[str, Any]) -> float:
    try:
        return float(candidate.get("hybrid_score") or 0.0)
    except (TypeError, ValueError):
        # Unreadable score metadata is no score: it loses every comparison, and
        # it never raises out of the retrieval path.
        return 0.0


def find_duplicates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DEFAULT_DEDUP_THRESHOLD,
    num_hashes: int = DEFAULT_NUM_HASHES,
    shingle_size: int = DEFAULT_SHINGLE_SIZE,
) -> List[DuplicateGroup]:
    """Duplication groups in *candidates*, winners by ``hybrid_score``.

    Only candidates that carry content take part: without shingles there is
    nothing to compare and the candidate always survives. Groups are closed
    transitively, so a chain of near-duplicates collapses once instead of leaving
    the two ends behind as separate survivors. Within a group the highest
    ``hybrid_score`` wins and an exact tie goes to the earlier candidate, which is
    the one ordering the caller can reproduce. The returned groups are sorted by
    survivor index, so the report is stable.
    """
    count = len(candidates)
    if count < 2:
        return []

    shingle_sets, signatures = _resolve_signatures(
        candidates, shingle_size=shingle_size, num_hashes=num_hashes
    )
    return _group_from_signatures(
        candidates,
        shingle_sets,
        signatures,
        threshold=threshold,
        num_hashes=num_hashes,
    )


def _resolve_signatures(
    candidates: Sequence[Mapping[str, Any]],
    *,
    shingle_size: int,
    num_hashes: int,
    cache: Optional["OrderedDict[Tuple[str, ...], Tuple[Set[str], Tuple[int, ...]]]"] = None,
) -> Tuple[List[Set[str]], List[Tuple[int, ...]]]:
    """The shingle sets and signatures of *candidates*, from *cache* where possible.

    Both are pure functions of the content's token list, so an entry keyed by
    the token tuple can be reused across calls: a miss computes the same value
    the uncached path computes, and a hit returns it. The cache is the caller's
    (a ``SemanticDedup`` stage carries one); ``None`` runs uncached, which is
    the stateless ``find_duplicates`` contract. Insert-and-evict keeps the
    length at ``DEDUP_SIGNATURE_CACHE_SIZE`` in LRU order: the oldest entry
    goes when the bound is exceeded. Like the repo's other derived-data
    caches, this one carries no lock -- a concurrent race costs at most a
    redundant recompute or an extra eviction, never a different decision,
    because the rule is pure.
    """
    shingle_sets: List[Set[str]] = []
    signatures: List[Tuple[int, ...]] = []
    for candidate in candidates:
        tokens = tuple(normalize_tokens(candidate.get("content")))
        hit = cache.get(tokens) if cache is not None else None
        if hit is None:
            current = shingles(list(tokens), size=shingle_size)
            signature = minhash(current, num_hashes=num_hashes)
            hit = (current, signature)
            if cache is not None:
                cache[tokens] = hit
                while len(cache) > DEDUP_SIGNATURE_CACHE_SIZE:
                    cache.popitem(last=False)
        else:
            cache.move_to_end(tokens)
        shingle_sets.append(hit[0])
        signatures.append(hit[1])
    return shingle_sets, signatures


def _group_from_signatures(
    candidates: Sequence[Mapping[str, Any]],
    shingle_sets: List[Set[str]],
    signatures: List[Tuple[int, ...]],
    *,
    threshold: float,
    num_hashes: int,
) -> List[DuplicateGroup]:
    """Duplication groups from precomputed shingle sets and signatures.

    The rest of ``find_duplicates``' rule, verbatim: banded LSH proposes, an
    explicit jaccard decides, components close transitively, and the winner is
    the highest ``hybrid_score`` with arrival order breaking ties.
    """
    count = len(candidates)

    # Banded LSH: only candidates sharing a band are ever compared. A candidate
    # with no signature proposes nothing and can therefore never be suppressed.
    rows = _rows_for_threshold(threshold, num_hashes)
    bands = max(1, num_hashes // rows)
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
    for index, signature in enumerate(signatures):
        if not signature:
            continue
        for band in range(bands):
            start = band * rows
            key = (band, signature[start : start + rows])
            buckets.setdefault(key, []).append(index)

    proposed: Set[Tuple[int, int]] = set()
    for members in buckets.values():
        for left_position, left in enumerate(members):
            for right in members[left_position + 1 :]:
                proposed.add((min(left, right), max(left, right)))

    verified = [
        pair
        for pair in sorted(proposed)
        if jaccard(shingle_sets[pair[0]], shingle_sets[pair[1]]) >= threshold
    ]

    # Connected components over the verified pairs (union-find, smallest root).
    parent = list(range(count))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right in verified:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    members_by_root: Dict[int, List[int]] = {}
    for index in range(count):
        members_by_root.setdefault(find(index), []).append(index)

    groups: List[DuplicateGroup] = []
    for members in members_by_root.values():
        if len(members) < 2:
            continue
        # Highest score wins; a tie goes to the earliest arrival.
        winner = min(members, key=lambda index: (-_score(candidates[index]), index))
        suppressed = tuple(index for index in members if index != winner)
        # Reported against the survivor directly, not through the verified pair
        # list: a transitively grouped member may never have been compared with
        # the winner, and the honest number there is its own similarity to the
        # survivor (possibly below the cut) rather than an invented 1.0.
        similarity = max(
            jaccard(shingle_sets[winner], shingle_sets[index])
            for index in suppressed
        )
        groups.append(
            DuplicateGroup(
                winner_index=winner,
                suppressed_indices=suppressed,
                similarity=similarity,
                winner_id=candidates[winner].get("id"),
                suppressed_ids=tuple(candidates[index].get("id") for index in suppressed),
            )
        )
    groups.sort(key=lambda group: group.winner_index)
    return groups


def resolve_dedup_threshold(env: Optional[Mapping[str, str]] = None) -> float:
    """The cut from ``NAN_DEDUP_THRESHOLD``, or the default when unset.

    A value outside ``(0, 1]`` or one that is not a number raises instead of
    falling back: the threshold decides what disappears from a result set, so a
    mistyped setting must fail loudly rather than silently deduplicate more (or
    less) than asked.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    raw = source.get(NAN_DEDUP_THRESHOLD)
    if raw is None or not str(raw).strip():
        return DEFAULT_DEDUP_THRESHOLD
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        raise ValueError(
            f"{NAN_DEDUP_THRESHOLD} must be a number in (0, 1], got {raw!r}"
        ) from None
    _check_threshold(value, NAN_DEDUP_THRESHOLD)
    return value


def _check_threshold(value: float, variable: str) -> None:
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{variable} must be in (0, 1], got {value!r}")


class SemanticDedup:
    """MinHash + banded LSH dedup stage, injectable like a fusion strategy.

    The interface a retriever depends on is ``keep_indices(candidates)``: given the
    post-fusion pool it returns the indices to keep, in arrival order. ``groups``
    exposes the same decision as data, so an experiment can report which ids
    collapsed and how similar they were.
    """

    def __init__(
        self,
        threshold: Optional[float] = None,
        num_hashes: int = DEFAULT_NUM_HASHES,
        shingle_size: int = DEFAULT_SHINGLE_SIZE,
        env: Optional[Mapping[str, str]] = None,
    ):
        """
        Args:
            threshold: Jaccard cut in ``(0, 1]``. Omitted reads
                ``NAN_DEDUP_THRESHOLD``; a malformed or out-of-range value raises.
            num_hashes: Signature length (``32``-``64`` in the card's range).
            shingle_size: Tokens per window.
            env: Environment mapping to read the threshold from. Defaults to
                ``os.environ``; tests pass their own.
        """
        resolved = resolve_dedup_threshold(env) if threshold is None else float(threshold)
        _check_threshold(resolved, "dedup threshold")
        if num_hashes < 1:
            raise ValueError(f"num_hashes must be positive, got {num_hashes!r}")
        if shingle_size < 1:
            raise ValueError(f"shingle size must be positive, got {shingle_size!r}")
        self.threshold = resolved
        self.num_hashes = num_hashes
        self.shingle_size = shingle_size
        # Bounded LRU of content -> (shingle set, signature): the expensive
        # part of the rule, reusable across calls over overlapping pools. The
        # bound and its eviction are documented at ``DEDUP_SIGNATURE_CACHE_SIZE``.
        self._signature_cache: "OrderedDict[Tuple[str, ...], Tuple[Set[str], Tuple[int, ...]]]" = OrderedDict()

    def groups(self, candidates: Sequence[Mapping[str, Any]]) -> List[DuplicateGroup]:
        """The duplication groups of *candidates*, in survivor order.

        The signatures come from the stage's bounded cache (E14/S24): a stage
        held across calls over overlapping pools reuses the shingle sets and
        signatures of the contents it has seen, instead of recomputing them per
        call. The decisions are the stateless rule's -- the cache only saves
        the computation, it never changes a decision -- and a miss recomputes
        to the same value.
        """
        count = len(candidates)
        if count < 2:
            return []
        shingle_sets, signatures = _resolve_signatures(
            candidates,
            shingle_size=self.shingle_size,
            num_hashes=self.num_hashes,
            cache=self._signature_cache,
        )
        return _group_from_signatures(
            candidates,
            shingle_sets,
            signatures,
            threshold=self.threshold,
            num_hashes=self.num_hashes,
        )

    def keep_indices(self, candidates: Sequence[Mapping[str, Any]]) -> List[int]:
        """Indices of *candidates* to keep, in arrival order."""
        count = len(candidates)
        if count == 0:
            return []
        suppressed = {
            index
            for group in self.groups(candidates)
            for index in group.suppressed_indices
        }
        return [index for index in range(count) if index not in suppressed]

    def name(self) -> str:
        """The effective configuration, so a run states what it deduplicated with."""
        return (
            f"MinHash(threshold={self.threshold}, hashes={self.num_hashes}, "
            f"shingles={self.shingle_size})"
        )
