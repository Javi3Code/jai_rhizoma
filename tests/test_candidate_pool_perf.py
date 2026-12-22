"""Differential pin for the candidate-pool optimization (memory-migration T4, S2).

Spec: ``odd/tasks/memory-migration.md`` T4 (S2 — «Todo lo que nos pueda
optimizar y tenga sentido ontologico»). The shared candidate-build pool
(``candidate_store._ScoredMixin._search_list`` and
``rhizoma_mcp.LocalStoreCandidateStore.search``) enumerated every stored row
per query, materialised a ``Candidate`` per row and fully sorted the scored
pool before slicing ``top_k`` — work the core's indexed fast path then had to
undo. The optimization (T4) defers ``Candidate`` materialisation to the rows
the top-k selection keeps and replaces the full sort with a bounded
selection. The contract it must not move is the ranking itself: the output is
byte-identical, score descending with ties keeping the store's own order.

What is pinned here, through the public interface only:

* the OLD (pre-change) scoring is reimplemented verbatim below —
  ``_old_search_list`` for the mixin adapters and ``_old_local_store_search``
  for the standalone path — and the NEW ``search`` must return exactly the
  same ranked candidates (same ids, same order, same scores, same titles,
  contents, tags and metadata) over a seeded fixture that exercises ties,
  zero-score rows, ``None``/empty texts, case folding, unicode, pools larger
  than ``top_k``, and every degenerate input (empty query, no surviving term,
  ``top_k <= 0``, ``top_k is None``, ``top_k`` above the pool size);
* the pin runs over all three list-backed surfaces — ``InMemoryCandidateStore``
  (insertion-order tie-break), ``CallerCandidateStore`` (raw caller pool) and
  ``LocalStoreCandidateStore`` (a seeded version-1 store, key-order
  tie-break) — because the change touches the shared mixin and the standalone
  search alike.

No timing assertion: a correctness pin is the contract here; a wall-clock
assertion would be flaky and proves nothing about output identity. Stdlib
plus the repo's own modules; the LocalStore fixture lives in ``tmp_path``.
"""

import dataclasses
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
MCP_DIR = os.path.join(REPO, "tools", "mcp")
for _path in (SRC, MCP_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import candidate_store  # noqa: E402
import rhizoma_mcp as mcp  # noqa: E402  (importing it puts src/ on sys.path)
from local_store import LocalStore  # noqa: E402


# --------------------------------------------------------------------------
# The OLD behavior, captured verbatim from the pre-change tree.
#
# ``_old_search_list`` is the pre-change ``_ScoredMixin._search_list``: every
# row through ``_as_candidate``, ``keyword_score`` per row, zero-score rows
# dropped, the full pool sorted by ``(-score, position)`` and sliced to
# ``top_k``. ``_old_local_store_search`` is the pre-change
# ``LocalStoreCandidateStore.search`` scoring loop over the whole-store read.
# If the NEW code ever drifts from these, the differential below fails.
# --------------------------------------------------------------------------


def _old_search_list(rows, query, top_k):
    """The pre-change ``_ScoredMixin._search_list``, verbatim."""
    terms = candidate_store.query_terms(query)
    if not terms or top_k is None or top_k <= 0:
        return []
    scored = []
    for position, item in enumerate(rows):
        candidate = candidate_store._as_candidate(item)
        score = candidate_store.keyword_score(
            terms, candidate.title, candidate.content
        )
        if score <= 0.0:
            continue
        scored.append((dataclasses.replace(candidate, score=score), position))
    ordered = sorted(scored, key=lambda pair: (-pair[0].score, pair[1]))
    return [candidate for candidate, _position in ordered][:top_k]


def _old_local_store_search(store, query, top_k):
    """The pre-change ``LocalStoreCandidateStore.search``, verbatim."""
    if top_k is None or top_k <= 0:
        return []
    stored = store.observations()
    terms = candidate_store.query_terms(query)
    if not terms:
        return []
    scored = []
    for position, obs in enumerate(stored):
        score = candidate_store.keyword_score(
            terms, obs.title or "", obs.content or ""
        )
        if score <= 0.0:
            continue
        scored.append(
            (
                candidate_store.Candidate(
                    id=obs.id,
                    title=obs.title,
                    content=obs.content,
                    score=score,
                    tags=mcp._canonical_observation_tags(obs),
                ),
                position,
            )
        )
    ranked = sorted(scored, key=lambda pair: (-pair[0].score, pair[1]))
    return [candidate for candidate, _ in ranked[:top_k]]


# --------------------------------------------------------------------------
# The seeded fixture: ties, zero-score rows, None/empty texts, case folding,
# unicode, and enough matching rows to overflow every ``top_k`` below.
# --------------------------------------------------------------------------


def _fixture_rows():
    rows = [
        # Edge rows: None and empty texts score zero on every query; unicode
        # and case variants must fold exactly the way ``keyword_score`` folds.
        {"id": "edge-none", "title": None, "content": None},
        {"id": "edge-empty", "title": "", "content": ""},
        {"id": "edge-unicode", "title": "Ünïcöde Tïtle",
         "content": "contenïdo ünicöde con pipeline"},
        {"id": "edge-case", "title": "DePlOyMeNt",
         "content": "deplöyMENT case fold pipeline"},
        {"id": "edge-partial", "title": "pipeline",
         "content": "only the title carries the term"},
        {"id": "edge-both", "title": "deployment",
         "content": "deployment in the content too"},
    ]
    # A generated tail: every row matches "deployment" and most match
    # "pipeline"/"config", so the scored pool overflows every top_k and the
    # tie-break (store order) decides the cut — the exact regime the bounded
    # selection must reproduce bit for bit.
    for i in range(120):
        rows.append(
            {
                "id": f"row-{i:03d}",
                "title": f"Deployment pipeline note {i}" if i % 3 else f"Note {i}",
                "content": (
                    f"deployment config gate {i}"
                    if i % 2
                    else f"deployment pipeline release {i}"
                ),
            }
        )
    return rows


FIXTURE_ROWS = _fixture_rows()

# The standalone store refuses empty content, so its fixture is the same pool
# minus the rows ``LocalStore.write`` would reject; the mixin adapters cover
# the None/empty-text rows above.
LOCAL_STORE_ROWS = [
    row for row in FIXTURE_ROWS
    if isinstance(row.get("content"), str) and row["content"].strip()
]

QUERIES = [
    "deployment pipeline config",   # many matches, ties, overflow
    "deployment",                   # every generated row matches
    "config gate release",          # mixed matches
    "ünïcöde",                      # unicode folding
    "note",                         # title-only matches in the tail
    "the a of go",                  # no surviving term -> []
    "",                             # empty query -> []
]

TOP_KS = [1, 2, 3, 7, 25, 1000, 0, -3, None]


def _assert_same_ranked(new, old, label):
    """Byte-identical ranking: same ids, order, scores and every field."""
    assert [c.id for c in new] == [c.id for c in old], label
    assert [c.score for c in new] == [c.score for c in old], label
    assert new == old, label  # full dataclass equality: title/content/tags/metadata


# --------------------------------------------------------------------------
# The mixin adapters: InMemoryCandidateStore and CallerCandidateStore.
# --------------------------------------------------------------------------


def test_inmemory_search_is_identical_to_the_pre_change_ranking():
    """The memory adapter's output does not move over the whole query grid."""
    store = candidate_store.InMemoryCandidateStore(FIXTURE_ROWS)
    rows = store.candidates  # insertion order: the store's own tie-break
    for query in QUERIES:
        for top_k in TOP_KS:
            new = store.search(query, top_k=top_k)
            old = _old_search_list(rows, query, top_k)
            _assert_same_ranked(new, old, f"memory {query!r} top_k={top_k!r}")


def test_caller_search_is_identical_to_the_pre_change_ranking():
    """The caller adapter scores the raw pool to the same ranking."""
    pool = list(FIXTURE_ROWS)
    store = candidate_store.CallerCandidateStore(pool)
    for query in QUERIES:
        for top_k in TOP_KS:
            new = store.search(query, top_k=top_k)
            old = _old_search_list(pool, query, top_k)
            _assert_same_ranked(new, old, f"caller {query!r} top_k={top_k!r}")
    # The caller's pool is never mutated by a search.
    assert pool == FIXTURE_ROWS


def test_degenerate_inputs_answer_empty_on_both_sides():
    """Empty query, no surviving term, top_k <= 0 and None: [] everywhere."""
    store = candidate_store.InMemoryCandidateStore(FIXTURE_ROWS)
    for query in ("", "the a of go", "x y"):
        for top_k in (0, -3, None):
            assert store.search(query, top_k=top_k) == []
            assert _old_search_list(store.candidates, query, top_k) == []
            assert store.last_error is None


# --------------------------------------------------------------------------
# The standalone path: LocalStoreCandidateStore over a seeded version-1 store.
# --------------------------------------------------------------------------


@pytest.fixture
def seeded_store(tmp_path):
    """A seeded standalone LocalStore (key order is the tie-break)."""
    store = LocalStore(str(tmp_path / "pool.db"))
    try:
        store.write(LOCAL_STORE_ROWS)
    finally:
        store.close()
    return str(tmp_path / "pool.db")


def test_local_store_search_is_identical_to_the_pre_change_ranking(seeded_store):
    """The standalone search does not move over the whole query grid."""
    store = LocalStore(seeded_store)
    try:
        candidates = mcp.LocalStoreCandidateStore(store, seeded_store)
        for query in QUERIES:
            for top_k in TOP_KS:
                new = candidates.search(query, top_k=top_k)
                old = _old_local_store_search(store, query, top_k)
                _assert_same_ranked(
                    new, old, f"local_store {query!r} top_k={top_k!r}"
                )
    finally:
        store.close()


def test_local_store_degenerate_inputs_answer_empty(seeded_store):
    """The standalone degenerate contract: [] and a cleared last_error."""
    store = LocalStore(seeded_store)
    try:
        candidates = mcp.LocalStoreCandidateStore(store, seeded_store)
        for query in ("", "the a of go"):
            for top_k in (0, -3, None):
                assert candidates.search(query, top_k=top_k) == []
                assert candidates.last_error is None
    finally:
        store.close()


def test_local_store_tags_survive_the_selection(seeded_store):
    """The additive tags field rides the selected rows unchanged.

    The bounded selection must not drop or reorder the canonical tag slugs the
    standalone row mapping carries (perf-040 S3 follow-up).
    """
    tagged = LocalStore(seeded_store)
    try:
        tagged.write(
            [
                {"id": "tagged-1", "title": "Deployment pipeline",
                 "content": "deployment config", "tags": ["Deploy Ops", "release"]},
                {"id": "tagged-2", "title": "Deployment config",
                 "content": "deployment gate", "tags": ["ops"]},
            ]
        )
    finally:
        tagged.close()
    store = LocalStore(seeded_store)
    try:
        candidates = mcp.LocalStoreCandidateStore(store, seeded_store)
        rows = candidates.search("deployment", top_k=1000)
        by_id = {c.id: c.tags for c in rows}
        assert by_id["tagged-1"] == ("deploy-ops", "release")
        assert by_id["tagged-2"] == ("ops",)
        # And the ranking still equals the pre-change one on the same store.
        _assert_same_ranked(
            rows, _old_local_store_search(store, "deployment", 1000), "tags pin"
        )
    finally:
        store.close()


# --------------------------------------------------------------------------
# The opt-in indexed bound (ontological-perf T1, S1): with ``keyword_index=True``
# the store-level build uses ``keyword_index.KeywordIndex`` to bound WHICH rows
# get scored -- the postings union per query term -- then scores those rows with
# the same ``candidate_store.keyword_score`` and ranks with the same
# ``(-score, position)`` key, zero-drop and top-k slice. The contract pinned
# here, through the public interface:
#
# * opt-in output is byte-identical to the pre-change (default) ranking over
#   the whole query grid, on all three list-backed adapters -- the fixture's
#   compatible-term queries have index candidates exactly equal to the default
#   match set, so the bound moves nothing;
# * the index is built once per pool content and reused across searches (the
#   content-keyed single-slot cache), rebuilt only when the pool changes;
# * a query with a term the index tokenizer cannot represent as a single token
#   (an index stopword, non-ASCII) declines to the untouched default path --
#   byte-identical output and no index built;
# * the token bound's stated cost, pinned as documented behavior: a query term
#   that is a proper substring of a document token ("deploy" vs "deployment")
#   is outside the postings, so the opt-in path does not return that row while
#   the default (substring) scorer does. The core's opt-in
#   (``rhizoma_core._indexed_keyword_selection``) has the same token-exact
#   property; parity with it is the contract.
#
# The flag defaults off: with it absent the output is exactly what it was
# before the feature existed (the pre-existing pins above are the PRESERVE
# case and stay unchanged).
# --------------------------------------------------------------------------


def test_keyword_index_flag_defaults_off_and_cache_starts_empty():
    """The opt-in flag is off by default and the cache slot starts empty."""
    for store in (
        candidate_store.InMemoryCandidateStore(FIXTURE_ROWS),
        candidate_store.CallerCandidateStore(FIXTURE_ROWS),
    ):
        assert store.keyword_index is False
        assert store._keyword_index_cache is None


def test_inmemory_optin_is_identical_to_the_pre_change_ranking():
    """The memory adapter's opt-in output does not move over the whole grid."""
    store = candidate_store.InMemoryCandidateStore(FIXTURE_ROWS, keyword_index=True)
    rows = store.candidates  # insertion order: the store's own tie-break
    for query in QUERIES:
        for top_k in TOP_KS:
            new = store.search(query, top_k=top_k)
            old = _old_search_list(rows, query, top_k)
            _assert_same_ranked(new, old, f"memory optin {query!r} top_k={top_k!r}")


def test_caller_optin_is_identical_to_the_pre_change_ranking():
    """The caller adapter's opt-in output scores the raw pool to the ranking."""
    pool = list(FIXTURE_ROWS)
    store = candidate_store.CallerCandidateStore(pool, keyword_index=True)
    for query in QUERIES:
        for top_k in TOP_KS:
            new = store.search(query, top_k=top_k)
            old = _old_search_list(pool, query, top_k)
            _assert_same_ranked(new, old, f"caller optin {query!r} top_k={top_k!r}")
    # The caller's pool is never mutated by a search.
    assert pool == FIXTURE_ROWS


def test_optin_degenerate_inputs_answer_empty():
    """Empty query, no surviving term, top_k <= 0 and None: [] with the flag on."""
    store = candidate_store.InMemoryCandidateStore(FIXTURE_ROWS, keyword_index=True)
    for query in ("", "the a of go", "x y"):
        for top_k in (0, -3, None):
            assert store.search(query, top_k=top_k) == []
            assert store.last_error is None


def test_optin_index_is_built_once_per_pool_and_rebuilt_on_change():
    """The index build is one-time per pool content, like the core wiring.

    The content-keyed single-slot cache is reused across searches over an
    unchanged pool (the same index object) and rebuilt only when the pool's
    posting content changes.
    """
    store = candidate_store.InMemoryCandidateStore(FIXTURE_ROWS, keyword_index=True)
    assert store._keyword_index_cache is None
    store.search("deployment", top_k=5)
    first = store._keyword_index_cache
    assert first is not None, "the first search builds the pool index"
    store.search("deployment", top_k=5)
    store.search("config gate release", top_k=3)
    assert store._keyword_index_cache is first, "an unchanged pool reuses the index"
    store.add([candidate_store.Candidate(id="extra-row", title="deployment note", content="x")])
    store.search("deployment", top_k=5)
    assert store._keyword_index_cache is not first, "a changed pool rebuilds the index"


def test_optin_declines_to_default_on_index_incompatible_terms():
    """A term the index tokenizer cannot represent as one token declines.

    Index stopwords ("que", "como") and non-ASCII terms ("ünïcöde") are not
    single index tokens, so the opt-in path declines and runs the untouched
    default loop -- byte-identical output, and no index built (the decline is
    decided before the pool is enumerated).
    """
    store = candidate_store.InMemoryCandidateStore(FIXTURE_ROWS, keyword_index=True)
    rows = store.candidates
    for query in ("ünïcöde", "deployment que", "como deployment"):
        new = store.search(query, top_k=7)
        old = _old_search_list(rows, query, 7)
        _assert_same_ranked(new, old, f"decline {query!r}")
        assert store._keyword_index_cache is None, f"{query!r} must not build the index"


def test_optin_token_bound_misses_substring_only_matches():
    """The token bound's stated cost, pinned as documented opt-in behavior.

    "deploy" is a proper substring of the token "deployment", not a token
    itself, so it has no postings: the opt-in path abstains while the default
    (substring) scorer returns the row. The core's indexed opt-in has the same
    token-exact property; this is the bound's contract, not a regression.
    """
    pool = [
        {"id": "a", "title": "Deployment pipeline", "content": "config"},
        {"id": "b", "title": "Other", "content": "nothing here"},
    ]
    default_store = candidate_store.InMemoryCandidateStore(pool)
    optin_store = candidate_store.InMemoryCandidateStore(pool, keyword_index=True)
    # Default: "deploy" is a substring of "deployment" -> row a matches.
    assert [c.id for c in default_store.search("deploy", top_k=5)] == ["a"]
    # Opt-in: "deploy" is not a token -> no postings -> abstain.
    assert optin_store.search("deploy", top_k=5) == []
    # And the default path is unaffected by the opt-in store existing.
    assert [c.id for c in default_store.search("deploy", top_k=5)] == ["a"]


def test_local_store_optin_is_identical_to_the_pre_change_ranking(seeded_store):
    """The standalone opt-in search does not move over the whole grid."""
    store = LocalStore(seeded_store)
    try:
        candidates = mcp.LocalStoreCandidateStore(store, seeded_store, keyword_index=True)
        for query in QUERIES:
            for top_k in TOP_KS:
                new = candidates.search(query, top_k=top_k)
                old = _old_local_store_search(store, query, top_k)
                _assert_same_ranked(
                    new, old, f"local_store optin {query!r} top_k={top_k!r}"
                )
    finally:
        store.close()


def test_local_store_optin_degenerate_inputs_answer_empty(seeded_store):
    """The standalone opt-in degenerate contract: [] and a cleared last_error."""
    store = LocalStore(seeded_store)
    try:
        candidates = mcp.LocalStoreCandidateStore(store, seeded_store, keyword_index=True)
        for query in ("", "the a of go"):
            for top_k in (0, -3, None):
                assert candidates.search(query, top_k=top_k) == []
                assert candidates.last_error is None
    finally:
        store.close()


def test_local_store_optin_tags_survive_the_selection(seeded_store):
    """The additive tags field rides the opt-in selected rows unchanged."""
    tagged = LocalStore(seeded_store)
    try:
        tagged.write(
            [
                {"id": "tagged-1", "title": "Deployment pipeline",
                 "content": "deployment config", "tags": ["Deploy Ops", "release"]},
                {"id": "tagged-2", "title": "Deployment config",
                 "content": "deployment gate", "tags": ["ops"]},
            ]
        )
    finally:
        tagged.close()
    store = LocalStore(seeded_store)
    try:
        candidates = mcp.LocalStoreCandidateStore(store, seeded_store, keyword_index=True)
        rows = candidates.search("deployment", top_k=1000)
        by_id = {c.id: c.tags for c in rows}
        assert by_id["tagged-1"] == ("deploy-ops", "release")
        assert by_id["tagged-2"] == ("ops",)
        _assert_same_ranked(
            rows, _old_local_store_search(store, "deployment", 1000), "optin tags pin"
        )
    finally:
        store.close()


# --------------------------------------------------------------------------
# The T1b rework (ontological-perf T1b, S1): the opt-in bound's invalidation is
# an O(1) signal, not a per-query O(N) posting-content key. The in-memory
# adapters carry a write-time mutation counter (plus the pool size, the signal
# the read-only caller pool can offer); ``LocalStore`` carries a single-row write
# counter in a derived ``meta`` table, read through ``content_fingerprint()``.
# A fingerprint hit answers from the cached index and never re-reads the store;
# only a committed mutation -- write / write_batch / a real delete / a non-empty
# reset -- changes the fingerprint and rebuilds.
#
# The opt-in OUTPUT contract is unchanged from T1 and pinned above: byte-identical
# to the default ranking wherever the bound covers every match, and the token-bound
# divergence stays documented. What is new here is the invalidation mechanism and
# the store read it skips -- the whole point of the rework. The default path (flag
# off) is untouched and stays byte-identical.
# --------------------------------------------------------------------------


def test_local_store_content_fingerprint_is_o1_and_changes_on_write(tmp_path):
    """``content_fingerprint()`` is the opt-in's O(1) invalidation signal.

    It is a single-row write counter: stable while the store is unchanged, and
    changed by every committed mutation -- a write, a real delete, a non-empty
    reset. A missing store file reports ``None`` and creates nothing.
    """
    store = LocalStore(str(tmp_path / "fp.db"))
    try:
        store.write([{"id": "a", "title": "t", "content": "c"}])
        fp1 = store.content_fingerprint()
        assert fp1 is not None
        assert store.content_fingerprint() == fp1, "stable while unchanged"
        store.write([{"id": "b", "title": "t2", "content": "c2"}])
        fp2 = store.content_fingerprint()
        assert fp2 != fp1, "a write changes the fingerprint"
        store.delete("a")
        fp3 = store.content_fingerprint()
        assert fp3 != fp2, "a real delete changes the fingerprint"
        store.delete("does-not-exist")
        assert store.content_fingerprint() == fp3, "a no-op delete does not"
    finally:
        store.close()
    absent = LocalStore(str(tmp_path / "absent.db"))
    try:
        assert absent.content_fingerprint() is None, "a missing store reports None"
    finally:
        absent.close()


def test_local_store_optin_skips_the_read_on_a_fingerprint_hit(seeded_store):
    """The rework's whole point: a fingerprint hit never re-reads the store.

    The first search reads the rows once to build the index; subsequent searches
    over an unchanged store answer from the cached index with no further read;
    only a committed write changes the fingerprint and forces a re-read whose
    rebuild sees the new row.
    """
    store = LocalStore(seeded_store)
    try:
        candidates = mcp.LocalStoreCandidateStore(
            store, seeded_store, keyword_index=True
        )
        reads = []
        real_observations = store.observations

        def counting_observations(*args, **kwargs):
            reads.append(1)
            return real_observations(*args, **kwargs)

        store.observations = counting_observations
        first = candidates.search("deployment", top_k=5)
        assert first, "the fixture matches 'deployment'"
        assert len(reads) == 1, "the first search reads the store once"
        # Unchanged store: fingerprint hits answer from the cache, no re-read.
        again = candidates.search("deployment", top_k=5)
        other = candidates.search("config gate", top_k=5)
        assert len(reads) == 1, "a fingerprint hit must not re-read the store"
        assert [c.id for c in again] == [c.id for c in first]
        # A committed write changes the fingerprint: re-read and rebuild. A
        # unique term keeps the proof exact -- only the new row carries it, so a
        # stale cache could not return it and the rebuild must have seen it.
        store.write(
            [{"id": "fp-new-row", "title": "zephyrqa note",
              "content": "zephyrqa row"}]
        )
        after_write = candidates.search("zephyrqa", top_k=5)
        assert len(reads) == 2, "a write must invalidate the cached index"
        assert [c.id for c in after_write] == [
            "fp-new-row"
        ], "the rebuild sees the new row"
    finally:
        store.close()


def test_caller_optin_sees_pool_appends_via_the_size_signal():
    """The caller pool's append-between-searches contract survives the rework.

    ``CallerCandidateStore`` is read-only, so its invalidation signal is the pool
    size: a candidate the caller appends between two searches changes the size,
    which rebuilds the cached index and returns the new row. (An in-place edit
    that keeps the size is outside the caller contract -- the pool is read-only.)
    """
    pool = [{"id": "a", "title": "deployment", "content": "x"}]
    store = candidate_store.CallerCandidateStore(pool, keyword_index=True)
    assert [c.id for c in store.search("deployment", top_k=5)] == ["a"]
    pool.append({"id": "b", "title": "deployment", "content": "y"})
    ids = [c.id for c in store.search("deployment", top_k=5)]
    assert sorted(ids) == ["a", "b"], "an appended row is seen after the rebuild"