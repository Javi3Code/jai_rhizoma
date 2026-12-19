"""Tests for ``bench/expansion_eval.py`` -- the E3 paired evaluation.

Every test here is offline except the one that pins the unreachable-server
contract: the report is built with the established marker-style stub provider
(the ``_offline`` pattern of ``bench/test_bench.py``), no test contacts the
local omlx server, and the unreachable path injects a closed loopback port.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

# The test file lives in bench/, so its own directory is importable whatever
# the cwd is.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import expansion_eval as ee  # noqa: E402
import run_benchmark as rb  # noqa: E402
from engram_engine import EngramEngine  # noqa: E402
from providers import Provider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

# The schema the module docstring documents; the tests pin it literally.
TOP_KEYS = [
    "corpus_size",
    "query_count",
    "pool_width",
    "final_top_k",
    "expansion_limits",
    "provider",
    "arms",
    "overall",
    "per_class",
    "paired",
    "cost",
]
PROVIDER_KEYS = ["base_url", "model", "credential", "rerank"]
ARM_CONFIG_KEYS = [
    "pool",
    "final_top_k",
    "fusion",
    "rerank_depth",
    "expansion_limit",
    "provider",
]
STATS_KEYS = ["pool_recall", "final_recall@10", "counts"]
COUNTS_KEYS = ["queries", "relevant_total", "pool_hits", "final_hits"]
ARM_NAMES = ["baseline", "expansion@20", "expansion@40"]
PAIRED_KEYS = ["improved", "regressed", "unchanged"]
COST_KEYS = ["texts_embedded", "cache_hits", "cache_size"]

PROVIDER_INFO = {
    "base_url": "http://stub.invalid/v1",
    "model": "stub-embedding",
    "credential": "none (stub)",
    "rerank": "offline stub",
}


class VectorStubProvider(Provider):
    """Deterministic 2-dim embed over a fixed vocabulary; records every text."""

    def __init__(self):
        self.embedded = []

    def embed(self, texts, *, role="document"):
        self.embedded.extend(texts)
        return [
            [1.0 if "isolation" in t else 0.0, 1.0 if "worktree" in t else 0.0]
            for t in texts
        ]

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "vector-stub"


def _synthetic(tmp_path: Path):
    """A small corpus + queries + engine on a tmp database."""
    corpus = [
        {"id": 1, "title": "isolation one", "content": "worktree isolation notes"},
        {"id": 2, "title": "isolation two", "content": "worktree isolation study"},
        {"id": 3, "title": "unrelated", "content": "alpha beta gamma"},
    ]
    queries = [
        {"query": "worktree isolation", "relevant_ids": [1], "class": "lexical"},
        {"query": "isolation", "relevant_ids": [2], "class": "paraphrase"},
    ]
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(
        "\n".join(json.dumps(item) for item in corpus) + "\n", encoding="utf-8"
    )
    queries_path = tmp_path / "queries.jsonl"
    queries_path.write_text(
        "\n".join(json.dumps(q) for q in queries) + "\n", encoding="utf-8"
    )
    engine = EngramEngine(corpus_path, db_path=tmp_path / "synth.db")
    return corpus, queries, engine


def _retriever(provider=None, store=None):
    return SmartRetrieval(
        provider=provider if provider is not None else VectorStubProvider(),
        store=store if store is not None else EmbeddingStore(),
        rerank_store=RerankStore(),
        rerank_depth=rb.DEFAULT_RERANK_DEPTH,
        strict=False,
        explain=False,
        reranker="provider",
    )


def _report(tmp_path: Path, store=None) -> dict:
    corpus, queries, engine = _synthetic(tmp_path)
    retriever = _retriever(store=store)
    return ee.build_report(corpus, queries, engine, retriever, PROVIDER_INFO)


# --------------------------------------------------------------------------
# 1. Schema, keys and stable order.
# --------------------------------------------------------------------------


def test_schema_keys_and_stable_order(tmp_path):
    report = _report(tmp_path)

    assert list(report.keys()) == TOP_KEYS
    assert report["corpus_size"] == 3
    assert report["query_count"] == 2
    assert report["pool_width"] == ee.POOL_WIDTH == 40
    assert report["final_top_k"] == ee.FINAL_TOP_K == 10
    assert report["expansion_limits"] == [20, 40]

    assert list(report["provider"].keys()) == PROVIDER_KEYS

    assert list(report["arms"].keys()) == ARM_NAMES
    for arm in ARM_NAMES:
        assert list(report["arms"][arm].keys()) == ARM_CONFIG_KEYS
        assert report["arms"][arm]["final_top_k"] == 10
        assert report["arms"][arm]["rerank_depth"] == rb.DEFAULT_RERANK_DEPTH
    assert report["arms"]["baseline"]["expansion_limit"] is None
    assert report["arms"]["expansion@20"]["expansion_limit"] == 20
    assert report["arms"]["expansion@40"]["expansion_limit"] == 40

    assert list(report["overall"].keys()) == ARM_NAMES
    for arm in ARM_NAMES:
        stats = report["overall"][arm]
        assert list(stats.keys()) == STATS_KEYS
        assert list(stats["counts"].keys()) == COUNTS_KEYS
        assert stats["counts"]["queries"] == 2

    classes = rb.query_classes(_synthetic(tmp_path)[1])
    assert list(report["per_class"].keys()) == list(classes)
    for cls in classes:
        entry = report["per_class"][cls]
        assert list(entry.keys()) == ["query_count"] + ARM_NAMES
        for arm in ARM_NAMES:
            assert list(entry[arm].keys()) == STATS_KEYS

    assert list(report["paired"].keys()) == ["expansion@20", "expansion@40"]
    for arm in report["paired"].values():
        assert list(arm.keys()) == PAIRED_KEYS

    assert list(report["cost"].keys()) == COST_KEYS

    # The serialisation keeps the same order: two builds are byte-identical.
    again = _report(tmp_path)
    assert json.dumps(again, indent=2, ensure_ascii=False) == json.dumps(
        report, indent=2, ensure_ascii=False
    )


# --------------------------------------------------------------------------
# 2. Paired arithmetic and rate identities.
# --------------------------------------------------------------------------


def test_paired_counts_and_rate_identities(tmp_path):
    report = _report(tmp_path)
    total = report["query_count"]
    for arm in ("expansion@20", "expansion@40"):
        paired = report["paired"][arm]
        assert paired["improved"] + paired["regressed"] + paired["unchanged"] == total

    for arm in ARM_NAMES:
        stats = report["overall"][arm]
        assert 0.0 <= stats["pool_recall"] <= 1.0
        assert 0.0 <= stats["final_recall@10"] <= stats["pool_recall"] <= 1.0
        counts = stats["counts"]
        assert counts["pool_hits"] <= counts["relevant_total"]
        assert counts["final_hits"] <= counts["queries"] * ee.FINAL_TOP_K

    # The stub fires cosine 1.0 on every isolation/worktree text, so the
    # expansion only widens the pool: it never loses a relevant hit.
    baseline_pool = report["overall"]["baseline"]["counts"]["pool_hits"]
    for arm in ("expansion@20", "expansion@40"):
        assert report["overall"][arm]["counts"]["pool_hits"] >= baseline_pool


# --------------------------------------------------------------------------
# 3. The deterministic summary.
# --------------------------------------------------------------------------


def test_summary_is_deterministic(tmp_path):
    report = _report(tmp_path)
    first = ee.render_summary(report)
    second = ee.render_summary(report)
    assert first == second
    assert any("expansion@20" in line for line in first)
    assert any("expansion@40" in line for line in first)
    # No timestamps anywhere in the summary or the JSON.
    blob = json.dumps(report, ensure_ascii=False) + "\n".join(first)
    assert "generated_at" not in blob
    assert "timestamp" not in blob


# --------------------------------------------------------------------------
# 4. Server unreachable -> exit 1, no numbers, no cache written.
# --------------------------------------------------------------------------


def test_server_unreachable_exits_1_without_numbers(tmp_path, capsys):
    corpus, queries, engine = _synthetic(tmp_path)
    cache_path = tmp_path / "cache" / "embeddings.json"
    rc = ee.main(
        [
            "--corpus",
            str(tmp_path / "corpus.jsonl"),
            "--queries",
            str(tmp_path / "queries.jsonl"),
            "--db-path",
            str(tmp_path / "unreachable.db"),
            # Port 9 (discard) is closed: the connection is refused at once.
            "--embed-base-url",
            "http://127.0.0.1:9/v1",
            "--cache-path",
            str(cache_path),
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    # No numbers: stdout stays empty, and the reason is documented on stderr.
    assert captured.out == ""
    assert "unreachable" in captured.err
    assert "127.0.0.1:9" in captured.err
    # Nothing was written: the probe runs before the evaluation cache exists.
    assert not cache_path.exists()


# --------------------------------------------------------------------------
# 5. Determinism for a fixed fixture, cold and warm.
# --------------------------------------------------------------------------


def test_report_determinism_fixed_fixture(tmp_path):
    first = json.dumps(_report(tmp_path), indent=2, ensure_ascii=False)
    second = json.dumps(_report(tmp_path), indent=2, ensure_ascii=False)
    assert first == second


def test_warm_cache_reproduces_every_measured_number(tmp_path):
    """A rerun on the same cache file answers identically -- cost aside."""
    corpus, queries, engine = _synthetic(tmp_path)
    cache_path = tmp_path / "cache" / "embeddings.json"

    cold_store = EmbeddingStore(cache_path=str(cache_path))
    cold = ee.build_report(corpus, queries, engine, _retriever(store=cold_store), PROVIDER_INFO)

    warm_store = EmbeddingStore(cache_path=str(cache_path))
    warm = ee.build_report(corpus, queries, engine, _retriever(store=warm_store), PROVIDER_INFO)

    for section in ("corpus_size", "query_count", "pool_width", "final_top_k",
                    "expansion_limits", "arms", "overall", "per_class", "paired"):
        assert json.dumps(cold[section], indent=2, ensure_ascii=False) == json.dumps(
            warm[section], indent=2, ensure_ascii=False
        ), f"section {section} moved on a warm cache"
    # The cache did its job: the warm run embedded nothing and served hits.
    assert warm["cost"]["texts_embedded"] == 0
    assert warm["cost"]["cache_hits"] > 0


# --------------------------------------------------------------------------
# 6. No remote host can be contacted.
# --------------------------------------------------------------------------


def test_no_remote_host_contacted(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a network call was attempted during the evaluation")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)

    # The report builds with the stub provider and no socket.
    report = _report(tmp_path)
    assert report["query_count"] == 2

    # All network in the instrument goes through the shipped provider: the
    # bench module itself imports no network client on any path.
    source = (REPO_ROOT / "bench" / "expansion_eval.py").read_text(encoding="utf-8")
    for forbidden in ("urllib.request", "http.client", "import socket",
                      "import requests", "aiohttp"):
        assert forbidden not in source, f"network client import: {forbidden}"


# --------------------------------------------------------------------------
# 7. The measured pool is the core's own expansion merge.
# --------------------------------------------------------------------------


def test_expansion_pool_superset_of_the_baseline_pool(tmp_path):
    corpus, queries, engine = _synthetic(tmp_path)
    retriever = _retriever()
    pool = engine.search(queries[0]["query"], k=ee.POOL_WIDTH)
    pool_ids = {row["id"] for row in pool}
    for limit in ee.EXPANSION_LIMITS:
        merged = retriever._expand_candidate_pool(queries[0]["query"], pool, None, corpus, limit)
        merged_ids = {row["id"] for row in merged}
        assert pool_ids <= merged_ids
        assert len(merged_ids) <= len(pool_ids) + limit