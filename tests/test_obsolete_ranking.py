"""T22 / S15+S17: the obsolete-recovery ranking fix, through the public interface.

The measured failure (``bench/memory_eval.py``, docs/benchmark.md §12): on the
keyword path a superseded fact beat its current replacement because the keyword
scores tied and stable arrival order won -- ``obsolete_recovered@1`` was 1.0 on
every query. These tests pin the repair at the level that was broken:

* the keyword branch keeps its primary sort by score, but on equal scores the
  more recent record leads, read from the row's own temporal view;
* ``keyword_score`` itself never moves, and the frozen ten-key result contract
  does not grow;
* rows without any temporal information keep the previous arrival order, so a
  caller that carries no dates sees byte-identical output;
* the opt-in invalidation stage applies on this branch too -- an invalidated
  memory is scored 0.0 and stays in the pool, never filtered out;
* the ``ContextRetrieval`` facade wires its recorded invalidations into the
  default retriever it constructs, so ``record_invalidations()`` output actually
  reaches retrieval, and stays inert when nothing is recorded.

Nothing here reads ``~/.engram`` and no test touches the network.
"""

import json
import os
import sys
import time

sys.path.append(os.path.abspath("src"))

import pytest  # noqa: E402

from contradiction import InvalidationStage, save_invalidations  # noqa: E402
from jai_context_retrieval import ContextRetrieval  # noqa: E402
from providers import KeywordProvider  # noqa: E402
from smart_retrieval import SmartRetrieval  # noqa: E402
from sources import TEMPORAL_METADATA_PREFIX, TemporalFields  # noqa: E402
from stores import EmbeddingStore  # noqa: E402

NOW = time.time()
DAY = 24 * 3600.0

# The frozen result contract (the same set tests/test_temporal_relevance.py
# pins): ten keys, no more, no less.
CONTRACT_KEYS = {
    "id",
    "title",
    "content",
    "keyword_score",
    "semantic_score",
    "rerank_score",
    "fusion_score",
    "hybrid_score",
    "provider",
    "tier",
}


def keyword_retriever(**kwargs):
    """The offline keyword path, exactly as the bench builds it."""
    return SmartRetrieval(
        provider=KeywordProvider(),
        store=EmbeddingStore(cache_path=None),
        **kwargs,
    )


def by_id(results, wanted):
    return next(r for r in results if r["id"] == wanted)


def _tied_pair(*, older_instant=None, newer_instant=None, view="dataclass"):
    """Two candidates with equal keyword scores, one older and one newer.

    The older row arrives first -- the arrival order that used to win the tie.
    The temporal view is carried in both shapes the project produces: the
    ``TemporalFields`` projection ``EngramSource`` attaches, and the plain
    mapping a caller may build by hand.
    """
    def view_of(instant):
        if view == "dataclass":
            return TemporalFields(created_at=instant, updated_at=None)
        return {"created_at": instant, "updated_at": None}

    older = {
        "id": 1,
        "title": "old fact",
        "content": "the project runs on python",
        "keyword_score": 2.0,
    }
    newer = {
        "id": 2,
        "title": "new fact",
        "content": "the project runs on python",
        "keyword_score": 2.0,
    }
    if older_instant is not None:
        older[TEMPORAL_METADATA_PREFIX] = view_of(older_instant)
    if newer_instant is not None:
        newer[TEMPORAL_METADATA_PREFIX] = view_of(newer_instant)
    return [older, newer]


# --- 1. the tie-break itself --------------------------------------------------


def test_keyword_tie_prefers_the_newer_temporal_record():
    """Equal keyword scores: the more recent record leads, in both view shapes."""
    for view in ("dataclass", "mapping"):
        retriever = keyword_retriever()
        results = retriever.smart_search(
            "the project runs", keyword_results=_tied_pair(
                older_instant=NOW - 400 * DAY,
                newer_instant=NOW - 10 * DAY,
                view=view,
            ),
            top_k=10,
        )
        assert [r["id"] for r in results] == [2, 1], view
        # The ordering key moves, the raw signal does not.
        assert results[0]["keyword_score"] == 2.0
        assert results[0]["hybrid_score"] == 2.0


def test_updated_at_wins_the_tie_over_created_at():
    """The view's ``updated_at`` is the instant the tie-break reads, as it is
    for the decay: an edited memory is as fresh as its last edit."""
    retriever = keyword_retriever()
    rows = [
        {"id": 1, "title": "a", "content": "servidor omlx", "keyword_score": 1.5,
         TEMPORAL_METADATA_PREFIX: TemporalFields(
             created_at=NOW - 400 * DAY, updated_at=NOW - 400 * DAY)},
        {"id": 2, "title": "b", "content": "servidor omlx", "keyword_score": 1.5,
         TEMPORAL_METADATA_PREFIX: TemporalFields(
             created_at=NOW - 300 * DAY, updated_at=NOW - 1 * DAY)},
    ]
    results = retriever.smart_search("servidor omlx", keyword_results=rows, top_k=10)
    assert [r["id"] for r in results] == [2, 1], (
        "id 2 was created later AND updated more recently; either reading puts it first"
    )


def test_keyword_non_tie_score_order_untouched():
    """A higher keyword score still leads whatever the dates say."""
    retriever = keyword_retriever()
    rows = [
        {"id": 1, "title": "weak but old", "content": "servidor omlx",
         "keyword_score": 1.0,
         TEMPORAL_METADATA_PREFIX: TemporalFields(created_at=NOW - 1 * DAY)},
        {"id": 2, "title": "strong but aged", "content": "servidor omlx",
         "keyword_score": 3.0,
         TEMPORAL_METADATA_PREFIX: TemporalFields(created_at=NOW - 400 * DAY)},
    ]
    results = retriever.smart_search("servidor omlx", keyword_results=rows, top_k=10)
    assert [r["id"] for r in results] == [2, 1]
    assert results[0]["hybrid_score"] == 3.0


def test_rows_without_temporal_fields_keep_the_previous_stable_order():
    """No dates anywhere: the tie keeps the arrival order, exactly as before."""
    retriever = keyword_retriever()
    rows = [
        {"id": 1, "title": "uno", "content": "servidor omlx", "keyword_score": 2.0},
        {"id": 2, "title": "dos", "content": "servidor omlx", "keyword_score": 2.0},
        {"id": 3, "title": "tres", "content": "servidor omlx", "keyword_score": 2.0},
    ]
    results = retriever.smart_search("servidor omlx", keyword_results=rows, top_k=10)
    assert [r["id"] for r in results] == [1, 2, 3]
    for result in results:
        assert result["hybrid_score"] == 2.0


def test_a_dated_row_outranks_an_undated_one_on_a_tie():
    """Mixed pool: the dated row leads the tie; the undated rows keep arrival order."""
    retriever = keyword_retriever()
    rows = [
        {"id": 1, "title": "undated", "content": "servidor omlx", "keyword_score": 2.0},
        {"id": 2, "title": "undated", "content": "servidor omlx", "keyword_score": 2.0},
        {"id": 3, "title": "dated", "content": "servidor omlx", "keyword_score": 2.0,
         TEMPORAL_METADATA_PREFIX: TemporalFields(created_at=NOW - 5 * DAY)},
    ]
    results = retriever.smart_search("servidor omlx", keyword_results=rows, top_k=10)
    assert [r["id"] for r in results] == [3, 1, 2]


# --- 2. the invalidation stage on the keyword branch ---------------------------


def _stage(tmp_path, entries):
    path = tmp_path / "invalidations.json"
    save_invalidations(str(path), entries)
    return InvalidationStage(path=str(path))


def test_invalidation_stage_supplies_zero_in_the_keyword_branch(tmp_path):
    """An invalidated memory is scored 0.0 and stays in the pool -- on this
    branch too, so it loses to its current replacement instead of leading it."""
    rows = [
        {"id": 1, "title": "old fact", "content": "the project runs on python",
         "keyword_score": 3.0},
        {"id": 2, "title": "new fact", "content": "the project migrated",
         "keyword_score": 1.0},
    ]
    stage = _stage(tmp_path, [{
        "id": 1, "kind": "temporal_change", "relation": "supersedes",
        "superseded_by": 2, "weight": 1.0,
        "invalid_at": NOW - DAY, "expired_at": NOW,
    }])
    retriever = keyword_retriever(invalidations=stage)
    results = retriever.smart_search("the project runs", keyword_results=rows, top_k=10)

    assert len(results) == 2, "an invalidated item is scored, not deleted"
    assert {r["id"] for r in results} == {1, 2}, "both stay retrievable"
    by_id = {r["id"]: r for r in results}
    assert by_id[1]["hybrid_score"] == 0.0
    assert by_id[1]["keyword_score"] == 3.0, "the raw signal stays readable"
    assert by_id[2]["hybrid_score"] == 1.0
    assert results[0]["id"] == 2, "the invalidated record loses to its replacement"
    assert [r["id"] for r in results][-1] == 1, "it sinks instead of disappearing"
    for result in results:
        assert set(result) == CONTRACT_KEYS


def test_invalidations_none_is_unchanged(tmp_path):
    """The default: no stage, no multiplier, and the ordering key stays the
    keyword score exactly (byte-identical to the pre-stage behaviour)."""
    rows = _tied_pair(older_instant=NOW - 400 * DAY, newer_instant=NOW - 10 * DAY)
    retriever = keyword_retriever()
    assert retriever.invalidations is None
    results = retriever.smart_search("the project runs", keyword_results=rows, top_k=10)
    for result in results:
        assert result["hybrid_score"] == result["keyword_score"]
    # With the recency tie-break the newer row leads; the stage is what must not
    # move anything here, and it does not.
    assert [r["id"] for r in results] == [2, 1]


def test_a_neutral_stage_reproduces_the_default_output_exactly():
    """A supplied stage that multiplies 1.0 moves no number on this branch."""
    class _Neutral:
        def factors(self, items):
            return [1.0 for _ in items]

    rows = _tied_pair(older_instant=NOW - 400 * DAY, newer_instant=NOW - 10 * DAY)
    baseline = keyword_retriever().smart_search(
        "the project runs", keyword_results=rows, top_k=10
    )
    staged = keyword_retriever(invalidations=_Neutral()).smart_search(
        "the project runs", keyword_results=rows, top_k=10
    )
    assert json.dumps(staged) == json.dumps(baseline)


# --- 3. the frozen contract ----------------------------------------------------


def test_contract_keys_unchanged_with_stage_and_temporal_view(tmp_path):
    """The repair adds no result key: temporal views are stripped, the stage
    scales a score, and the ten frozen keys are all a result carries."""
    rows = _tied_pair(older_instant=NOW - 400 * DAY, newer_instant=NOW - 10 * DAY)
    stage = _stage(tmp_path, [{
        "id": 1, "kind": "temporal_change", "relation": "supersedes",
        "superseded_by": 2, "weight": 1.0,
        "invalid_at": NOW - DAY, "expired_at": NOW,
    }])
    results = keyword_retriever(invalidations=stage).smart_search(
        "the project runs", keyword_results=rows, top_k=10
    )
    assert results
    for result in results:
        assert set(result) == CONTRACT_KEYS, set(result) - CONTRACT_KEYS


# --- 4. the facade wiring -------------------------------------------------------


_ENDPOINT_ENV_VARS = (
    "NAN_API_KEY",
    "NAN_BASE_URL",
    "NAN_EMBED_BASE_URL",
    "NAN_EMBED_API_KEY",
    "NAN_RERANK_BASE_URL",
    "NAN_RERANK_API_KEY",
    "NAN_PROVIDER",
    "JAI_CTX_PROVIDER",
    "JAI_CTX_EMBED_API_KEY",
    "NAN_INVALIDATIONS_PATH",
    "NAN_MEMORY_GRAPH_PATH",
    "JAI_CTX_MODE",
    "JAI_CTX_WIKI_PATH",
    "JAI_CTX_SIDECAR_PATH",
    "JAI_CTX_STRICT",
    "NAN_STRICT",
)


def _clean_env(tmp_path, monkeypatch, extra=None):
    for name in _ENDPOINT_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    env = {
        "JAI_CTX_MODE": "read",
        "JAI_CTX_WIKI_PATH": str(tmp_path / "wiki.json"),
        "JAI_CTX_SIDECAR_PATH": str(tmp_path / "provenance.json"),
    }
    env.update(extra or {})
    return env


def test_facade_wires_recorded_invalidations_into_the_default_retriever(
    tmp_path, monkeypatch
):
    """The construction at the facade no longer drops the recorded state: a
    ``supersedes`` entry written to the sidecar the facade owns demotes the old
    record below its replacement on the keyword path."""
    sidecar = tmp_path / "invalidations.json"
    env = _clean_env(tmp_path, monkeypatch, {"NAN_INVALIDATIONS_PATH": str(sidecar)})
    facade = ContextRetrieval(env=env)
    assert isinstance(facade.retrieval.invalidations, InvalidationStage)

    rows = [
        {"id": 1, "title": "old fact", "content": "the project runs on python",
         "keyword_score": 3.0},
        {"id": 2, "title": "new fact", "content": "the project migrated",
         "keyword_score": 1.0},
    ]
    before = facade.search("the project runs", keyword_results=rows, top_k=10)
    assert [r["id"] for r in before] == [1, 2], (
        "with nothing recorded the higher keyword score still leads"
    )

    save_invalidations(str(sidecar), [{
        "id": 1, "kind": "temporal_change", "relation": "supersedes",
        "superseded_by": 2, "weight": 1.0,
        "invalid_at": NOW - DAY, "expired_at": NOW,
    }])
    after = facade.search("the project runs", keyword_results=rows, top_k=10)
    assert [r["id"] for r in after] == [2, 1]
    assert by_id(after, 1)["hybrid_score"] == 0.0
    assert len(after) == 2, "the invalidated record stays retrievable"



def test_facade_default_retriever_is_inert_when_nothing_is_recorded(
    tmp_path, monkeypatch
):
    """Nothing recorded: the wired stage multiplies 1.0 for every candidate and
    the facade's answer is the keyword answer it always was."""
    env = _clean_env(tmp_path, monkeypatch)
    facade = ContextRetrieval(env=env)
    rows = _tied_pair(older_instant=NOW - 400 * DAY, newer_instant=NOW - 10 * DAY)
    results = facade.search("the project runs", keyword_results=rows, top_k=10)
    assert [r["id"] for r in results] == [2, 1]
    for result in results:
        assert result["hybrid_score"] == result["keyword_score"]
        assert set(result) <= CONTRACT_KEYS | {"degraded_reason"}

