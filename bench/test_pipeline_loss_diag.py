"""Tests for ``bench/pipeline_loss_diag.py`` -- the E1 read-only diagnosis.

Every test here is offline: the semantic provider is the established marker
stub (the ``_offline`` pattern of ``bench/test_bench.py``), no socket is ever
opened, and the script itself is run with ``NAN_API_KEY`` unset.
"""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

# The test file lives in bench/, so its own directory is importable whatever
# the cwd is (test_bench.py appends the cwd-relative 'bench'; this is stronger).
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline_loss_diag as pld  # noqa: E402
import run_benchmark as rb  # noqa: E402
from engram_engine import EngramEngine  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

# The schema the module docstring documents; the tests pin it literally.
TOP_KEYS = ["query_count", "corpus_size", "pool_widths", "arms", "decomposition", "per_class"]
ARM_CONFIG_KEYS = ["pool", "final_top_k", "fusion", "rerank_depth", "provider"]
FULL_STATS_KEYS = [
    "reachability",
    "pool_recall",
    "semantic_stage_recall@10",
    "final_recall@10",
    "stage_loss",
    "ceiling_loss",
    "counts",
]
FULL_COUNTS_KEYS = [
    "queries",
    "relevant_total",
    "in_pool",
    "reachable_queries",
    "ceiling_loss_total",
    "semantic_stage_hits",
    "final_hits",
]
CEILING_STATS_KEYS = ["reachability", "pool_recall", "counts"]
CEILING_COUNTS_KEYS = [
    "queries",
    "relevant_total",
    "in_pool",
    "reachable_queries",
    "ceiling_loss_total",
]
ENGRAM_ARMS = ["engram+vectors", "engram+pipeline"]
ALL_ARMS = ["engram+vectors", "engram+pipeline", "semantic"]


def _write_synthetic(tmp_path: Path):
    """A 70-document corpus built for the pool-width distinction.

    * ids 1..60: short decoys, each exactly ``zzquery`` -- BM25 length
      normalisation keeps them above the long relevant document.
    * id 61: ``zzquery`` buried in filler text -- ranked ~61st, so it is
      reachable at k=100 and NOT at k=40 (verified before writing this test).
    * id 62: the only ``alpha`` document -- a clean full-recall query.
    * ids 63..70: unrelated.

    Returns (corpus, queries, engine) with the engine on a tmp_path database.
    """
    corpus = []
    for i in range(1, 61):
        corpus.append({"id": i, "title": f"decoy {i}", "content": "zzquery"})
    corpus.append({"id": 61, "title": "relevant long", "content": "zzquery " + "fillerword " * 60})
    corpus.append({"id": 62, "title": "alpha doc", "content": "alpha beta"})
    for i in range(63, 71):
        corpus.append({"id": i, "title": f"other {i}", "content": f"nothing here number {i}"})

    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(
        "\n".join(json.dumps(item) for item in corpus) + "\n", encoding="utf-8"
    )
    queries = [
        {"query": "zzquery", "relevant_ids": [61], "class": "lexical", "rationale": "width test"},
        {"query": "alpha", "relevant_ids": [62], "class": "lexical", "rationale": "clean recall"},
    ]
    engine = EngramEngine(corpus_path, db_path=tmp_path / "synth.db")
    return corpus, queries, engine


def _report(tmp_path: Path) -> dict:
    corpus, queries, engine = _write_synthetic(tmp_path)
    return pld.build_report(corpus, queries, engine)


def _real_data():
    corpus = rb.load_jsonl(rb.BENCH_DIR / "corpus.jsonl")
    queries = rb.load_jsonl(rb.BENCH_DIR / "queries.jsonl")
    return corpus, queries


def test_schema_keys_and_stable_order(tmp_path):
    report = _report(tmp_path)

    assert list(report.keys()) == TOP_KEYS
    assert report["query_count"] == 2
    assert report["corpus_size"] == 70
    assert report["pool_widths"] == [40, 100]

    assert list(report["arms"].keys()) == ALL_ARMS
    for arm in ALL_ARMS:
        assert list(report["arms"][arm].keys()) == ARM_CONFIG_KEYS
        assert report["arms"][arm]["final_top_k"] == 10
        assert report["arms"][arm]["rerank_depth"] == rb.DEFAULT_RERANK_DEPTH

    assert list(report["decomposition"].keys()) == ALL_ARMS
    for arm in ENGRAM_ARMS:
        assert list(report["decomposition"][arm].keys()) == ["40", "100"]
        assert list(report["decomposition"][arm]["40"].keys()) == CEILING_STATS_KEYS
        assert list(report["decomposition"][arm]["40"]["counts"].keys()) == CEILING_COUNTS_KEYS
        assert list(report["decomposition"][arm]["100"].keys()) == FULL_STATS_KEYS
        assert list(report["decomposition"][arm]["100"]["counts"].keys()) == FULL_COUNTS_KEYS
    assert list(report["decomposition"]["semantic"].keys()) == ["corpus"]
    assert list(report["decomposition"]["semantic"]["corpus"].keys()) == FULL_STATS_KEYS

    # The JSON serialisation keeps the same order: two builds must be byte-identical.
    corpus, queries, engine = _write_synthetic(tmp_path)
    again = pld.build_report(corpus, queries, engine)
    assert json.dumps(again, indent=2, ensure_ascii=False) == json.dumps(report, indent=2, ensure_ascii=False)


def test_decomposition_arithmetic_identity(tmp_path):
    report = _report(tmp_path)

    for arm in ENGRAM_ARMS + ["semantic"]:
        width = "100" if arm in ENGRAM_ARMS else "corpus"
        stats = report["decomposition"][arm][width]
        counts = stats["counts"]
        # final_recall = pool_recall - stage_loss (rates, over the same group).
        assert stats["stage_loss"] == pytest.approx(
            stats["pool_recall"] - stats["final_recall@10"], abs=1e-9
        )
        # ceiling_loss = relevant_total - in_pool, exactly, in counts.
        assert counts["ceiling_loss_total"] == counts["relevant_total"] - counts["in_pool"]
        # Nothing can survive a stage that was never in the pool.
        assert counts["final_hits"] <= counts["in_pool"]
        assert counts["semantic_stage_hits"] <= counts["queries"]
        # The abstention-style zero-relevant query contributes 0 to every rate.
        assert 0.0 <= stats["final_recall@10"] <= stats["pool_recall"] <= 1.0

    # The synthetic fixture: q1's target sits at rank ~61 of the k=100 pool
    # (in pool, lost by ranking), q2's target tops its pool (no stage loss).
    pipeline = report["decomposition"]["engram+pipeline"]["100"]
    assert pipeline["counts"]["relevant_total"] == 2
    assert pipeline["counts"]["in_pool"] == 2
    assert pipeline["counts"]["final_hits"] == 1
    assert pipeline["pool_recall"] == pytest.approx(1.0)
    assert pipeline["final_recall@10"] == pytest.approx(0.5)
    assert pipeline["stage_loss"] == pytest.approx(0.5)
    assert pipeline["ceiling_loss"] == pytest.approx(0.0)

    # The semantic arm pools the whole corpus: its ceiling is never lost.
    semantic = report["decomposition"]["semantic"]["corpus"]
    assert semantic["pool_recall"] == pytest.approx(1.0)
    assert semantic["ceiling_loss"] == pytest.approx(0.0)
    assert semantic["reachability"] == pytest.approx(1.0)


def test_pool_width_reachable_at_100_not_40(tmp_path):
    """A relevant document reachable at k=100 but not at k=40 -- the E1 point."""
    corpus, queries, engine = _write_synthetic(tmp_path)
    queries = [queries[0]]  # only the width-sensitive query
    report = pld.build_report(corpus, queries, engine)

    for arm in ENGRAM_ARMS:
        at40 = report["decomposition"][arm]["40"]
        at100 = report["decomposition"][arm]["100"]
        # The ceiling at the published width misses the target entirely...
        assert at40["reachability"] == 0.0
        assert at40["pool_recall"] == 0.0
        assert at40["counts"]["ceiling_loss_total"] == 1
        # ...and at the width the arm actually uses it is reachable.
        assert at100["reachability"] == 1.0
        assert at100["pool_recall"] == 1.0
        assert at100["counts"]["ceiling_loss_total"] == 0
        # In pool at 100 but ranked ~61st: the stage loses it, not the ceiling.
        assert at100["final_recall@10"] == 0.0
        assert at100["stage_loss"] == pytest.approx(1.0)


def test_determinism_two_builds_byte_identical(tmp_path):
    first = json.dumps(_report(tmp_path), indent=2, ensure_ascii=False)
    second = json.dumps(_report(tmp_path), indent=2, ensure_ascii=False)
    assert first == second


def test_determinism_subprocess_byte_identical_without_api_key(tmp_path):
    """Two consecutive real-corpus runs produce byte-identical stdout."""
    env = dict(os.environ)
    env.pop("NAN_API_KEY", None)
    env.pop("JAI_CTX_API_KEY", None)
    cmd = [sys.executable, str(REPO_ROOT / "bench" / "pipeline_loss_diag.py")]
    first = subprocess.run(cmd, capture_output=True, env=env, cwd=str(REPO_ROOT), timeout=300)
    assert first.returncode == 0, first.stderr.decode(errors="replace")
    second = subprocess.run(cmd, capture_output=True, env=env, cwd=str(REPO_ROOT), timeout=300)
    assert second.returncode == 0, second.stderr.decode(errors="replace")
    assert first.stdout == second.stdout, "two runs differ"
    report = json.loads(first.stdout.decode("utf-8"))
    assert report["query_count"] == 79
    assert report["corpus_size"] == 70
    # The human summary is deterministic too, and never on stdout.
    assert first.stderr == second.stderr
    assert b"engram+pipeline" in first.stderr


def test_offline_purity_no_network(tmp_path, monkeypatch):
    """The report builds with no key, no socket and no network-client import."""
    monkeypatch.delenv("NAN_API_KEY", raising=False)
    monkeypatch.delenv("JAI_CTX_API_KEY", raising=False)

    def refuse(*args, **kwargs):
        raise AssertionError("a network call was attempted during the diagnosis")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)

    # The stub itself: the established _offline pattern, no live endpoint.
    provider = pld.offline_provider()
    assert provider.embed(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert provider.rerank("q", ["a"]) == []

    corpus, queries = _real_data()
    engine = EngramEngine(rb.BENCH_DIR / "corpus.jsonl", db_path=tmp_path / "real.db")
    report = pld.build_report(corpus, queries, engine, provider=provider)
    assert report["query_count"] == 79

    # No module-level import of a network client on the default path.
    source = (REPO_ROOT / "bench" / "pipeline_loss_diag.py").read_text(encoding="utf-8")
    for forbidden in ("urllib.request", "http.client", "import requests", "import socket", "aiohttp"):
        assert forbidden not in source, f"network client import on the default path: {forbidden}"


def test_per_class_covers_every_query_class(tmp_path):
    corpus, queries = _real_data()
    engine = EngramEngine(rb.BENCH_DIR / "corpus.jsonl", db_path=tmp_path / "real2.db")
    report = pld.build_report(corpus, queries, engine)

    classes = rb.query_classes(queries)
    assert list(report["per_class"].keys()) == list(classes)
    counts = {cls: sum(1 for q in queries if q.get("class") == cls) for cls in classes}
    for cls in classes:
        entry = report["per_class"][cls]
        assert entry["query_count"] == counts[cls]
        assert list(entry["arms"].keys()) == ALL_ARMS
        for arm in ALL_ARMS:
            widths = ["40", "100"] if arm in ENGRAM_ARMS else ["corpus"]
            assert list(entry["arms"][arm].keys()) == widths
            for width in widths:
                stats = entry["arms"][arm][width]
                assert stats["counts"]["queries"] == counts[cls]

    # The abstention query has no relevant ids: every rate is 0 and the
    # decomposition identity still holds on it.
    abstention = report["per_class"]["abstention"]["arms"]["engram+pipeline"]["100"]
    assert abstention["counts"]["relevant_total"] == 0
    assert abstention["pool_recall"] == 0.0
    assert abstention["stage_loss"] == pytest.approx(
        abstention["pool_recall"] - abstention["final_recall@10"], abs=1e-9
    )


def test_summary_is_deterministic(tmp_path):
    report = _report(tmp_path)
    first = pld.render_summary(report)
    second = pld.render_summary(report)
    assert first == second
    assert any("engram+pipeline" in line for line in first)


def test_main_writes_json_to_stdout_and_summary_to_stderr(tmp_path, capsys):
    corpus, queries, engine = _write_synthetic(tmp_path)
    # The queries file has to exist on disk for main(); _write_synthetic only
    # returned the in-memory pair, so write it here.
    (tmp_path / "queries.jsonl").write_text(
        "\n".join(json.dumps(q) for q in queries) + "\n", encoding="utf-8"
    )
    rc = pld.main(
        [
            "--corpus",
            str(tmp_path / "corpus.jsonl"),
            "--queries",
            str(tmp_path / "queries.jsonl"),
            "--db-path",
            str(tmp_path / "main.db"),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert list(report.keys()) == TOP_KEYS
    # stdout carries only the JSON document; the human summary is on stderr.
    # (The arm names appear in the JSON too; the summary-only marker is the
    # "ceiling reachability@40" line, which never serialises into the JSON.)
    assert "ceiling reachability@40" not in captured.out
    assert "ceiling reachability@40" in captured.err
