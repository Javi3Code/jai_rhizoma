"""Offline paired evaluator (T14 / P1-13): replay, determinism, refusal, no network.

The evaluator answers one question the benchmark runner cannot: *given the
rankings a run already recorded, does another fusion strategy order them
better, and is the difference larger than query-sampling noise?* Everything here
is therefore a test of the replay contract, not of retrieval quality:

* the replay reproduces a recorded arm exactly (rank for rank, metric for
  metric) -- otherwise "offline" would mean "a second, different benchmark";
* the output is byte for byte reproducible, carries the seed it used, and never
  names a ``latest.*`` artifact;
* a malformed artifact is refused loudly instead of being scored partially;
* a query missing one of the two signals is excluded **and counted**, never
  silently averaged;
* no socket is opened and no provider method is reached.
"""

import json
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))

import paired_eval  # noqa: E402  (path setup must run first)


# --- fixtures ---------------------------------------------------------------


def _rec(arm, query, relevant, retrieved, klass="lexical", error=None, scores=None):
    record = {
        "arm": arm,
        "query": query,
        "class": klass,
        "relevant": relevant,
        "retrieved": retrieved,
        "latency_ms": 0.0,
        "error": error,
    }
    if scores is not None:
        record["scores"] = scores
    return record


def _tiny_records():
    """Two arms over three queries, small enough to compute by hand.

    ``alpha``: the keyword arm puts the relevant id second, the semantic arm
    first. ``beta``: keyword second, semantic first. ``gamma``: no hit in either
    arm. A correct replay therefore scores keyword ``recall@1`` at 0 and a
    weighted fusion at 2/3.
    """
    return [
        _rec("keyword", "alpha", [2], [1, 2, 3]),
        _rec("semantic", "alpha", [2], [2, 1, 3]),
        _rec("keyword", "beta", [5], [4, 5]),
        _rec("semantic", "beta", [5], [5, 4]),
        _rec("keyword", "gamma", [99], [6, 7]),
        _rec("semantic", "gamma", [99], [6, 7]),
    ]


def _write_artifact(directory: Path, records, metadata=None, name="artifact.json") -> Path:
    path = directory / name
    path.write_text(
        json.dumps({"per_query": records, "metadata": metadata or {}}), encoding="utf-8"
    )
    return path


def _artifact(tmp_path, records=None, metadata=None):
    return paired_eval.load_artifact(
        _write_artifact(tmp_path, _tiny_records() if records is None else records, metadata)
    )


# --- the replay reproduces what was recorded ---------------------------------


def test_replay_reproduces_the_recorded_keyword_arm(tmp_path):
    replay = paired_eval.replay_arm(_artifact(tmp_path), "keyword")

    assert replay.rankings["alpha"] == [1, 2, 3]
    assert replay.rankings["beta"] == [4, 5]
    assert replay.rankings["gamma"] == [6, 7]
    assert replay.fusion_name == "Keyword-Only"

    rows = {row["query"]: row for row in replay.rows}
    assert rows["alpha"]["recall@1"] == 0.0
    assert rows["beta"]["recall@5"] == 1.0
    assert rows["beta"]["mrr@10"] == 0.5
    assert rows["gamma"]["recall@10"] == 0.0


def test_weighted_fusion_orders_the_pool_by_the_two_recorded_signals(tmp_path):
    replay = paired_eval.replay_arm(_artifact(tmp_path), "weighted")

    # alpha: keyword 1 > 2 > 3, semantic 2 > 1 > 3. 0.2 * rank(kw) + 0.5 *
    # rank(sem) puts 2 first and keeps 3 last.
    assert replay.rankings["alpha"] == [2, 1, 3]
    assert replay.rankings["beta"] == [5, 4]
    assert replay.fusion_name.startswith("Weighted(")


def test_recorded_scores_win_over_recorded_rank_order(tmp_path):
    records = [
        _rec("keyword", "alpha", [3], [1, 2, 3], scores={1: 0.1, 2: 0.2, 3: 0.9}),
        _rec("semantic", "alpha", [3], [3, 2, 1], scores={3: 0.9, 2: 0.2, 1: 0.1}),
    ]

    replay = paired_eval.replay_arm(_artifact(tmp_path, records), "keyword")

    assert replay.rankings["alpha"] == [3, 2, 1]


def test_a_query_missing_one_vector_is_excluded_and_counted(tmp_path):
    records = [
        record
        for record in _tiny_records()
        if not (record["arm"] == "semantic" and record["query"] == "gamma")
    ]
    report = paired_eval.evaluate(_artifact(tmp_path, records), iterations=100)

    assert report["queries"]["count"] == 2
    assert report["queries"]["excluded_count"] == 1
    excluded = report["queries"]["excluded"][0]
    assert excluded["query"] == "gamma"
    assert "semantic" in excluded["reason"]
    assert all(entry["queries"] == 2 for entry in report["strategies"].values())


def test_a_failed_arm_record_is_excluded_not_scored(tmp_path):
    records = [
        record
        for record in _tiny_records()
        if not (record["arm"] == "semantic" and record["query"] == "beta")
    ]
    records.append(_rec("semantic", "beta", [5], [], error="HTTP 429"))
    report = paired_eval.evaluate(_artifact(tmp_path, records), iterations=100)

    assert report["queries"]["count"] == 2
    assert report["queries"]["excluded"][0]["query"] == "beta"


# --- paired bootstrap --------------------------------------------------------


def test_paired_deltas_are_against_the_weighted_baseline(tmp_path):
    report = paired_eval.evaluate(_artifact(tmp_path), iterations=400, seed=42)

    assert report["config"]["seed"] == 42
    assert report["config"]["baseline"] == "weighted"
    assert "weighted" not in report["paired"], "the baseline must not be compared to itself"
    assert report["strategies"]["keyword"]["recall@1"] == 0.0
    assert report["strategies"]["weighted"]["recall@1"] == round(2 / 3, 6)

    for entry in report["paired"].values():
        assert entry["vs"] == "weighted"
        for metric, delta in entry["deltas"].items():
            assert delta["low"] <= delta["mean"] <= delta["high"], metric


def test_paired_bootstrap_is_the_harness_bootstrap_with_seed_42(tmp_path):
    from run_benchmark import METRICS, bootstrap_metrics

    artifact = _artifact(tmp_path)
    report = paired_eval.evaluate(artifact, iterations=400, seed=42)
    keyword_rows = paired_eval.replay_arm(artifact, "keyword").rows
    weighted_rows = paired_eval.replay_arm(artifact, "weighted").rows

    expected = bootstrap_metrics(
        weighted_rows + keyword_rows,
        ["weighted", "keyword"],
        tuple(METRICS),
        ["lexical"],
        iterations=400,
        seed=42,
    )["bootstrap"]["difference"]

    for metric, (mean, half_width) in expected.items():
        delta = report["paired"]["keyword"]["deltas"][metric]
        assert delta["mean"] == round(mean, 6), metric
        assert delta["half_width"] == round(half_width, 6), metric


def test_a_constant_paired_difference_has_a_zero_width_interval(tmp_path):
    """Two queries with the identical difference: the bootstrap can only see -1."""
    records = [
        _rec("keyword", "alpha", [2], [1, 2]),
        _rec("semantic", "alpha", [2], [2, 1]),
        _rec("keyword", "beta", [4], [3, 4]),
        _rec("semantic", "beta", [4], [4, 3]),
    ]
    report = paired_eval.evaluate(
        _artifact(tmp_path, records),
        strategies=("weighted", "keyword"),
        iterations=200,
        seed=42,
    )

    delta = report["paired"]["keyword"]["deltas"]["recall@1"]
    assert delta == {"mean": -1.0, "half_width": 0.0, "low": -1.0, "high": -1.0}


# --- determinism, output location, artifact provenance ----------------------


def test_report_is_deterministic_and_never_writes_latest(tmp_path, capsys):
    artifact = _write_artifact(tmp_path, _tiny_records())
    first, second = tmp_path / "first", tmp_path / "second"

    for target in (first, second):
        assert (
            paired_eval.main(
                [
                    "--artifact", str(artifact),
                    "--out", str(target),
                    "--iterations", "200",
                    "--format", "json",
                    "--quiet",
                ]
            )
            == 0
        )
    capsys.readouterr()

    assert (first / "paired_eval.json").read_bytes() == (second / "paired_eval.json").read_bytes()
    assert (first / "paired_eval.md").read_bytes() == (second / "paired_eval.md").read_bytes()
    assert sorted(path.name for path in first.iterdir()) == [
        "paired_eval.json",
        "paired_eval.md",
    ]
    assert not any("latest" in path.name for path in first.iterdir())

    report = json.loads((first / "paired_eval.json").read_text(encoding="utf-8"))
    assert report["config"] == {
        "baseline": "weighted",
        "iterations": 200,
        "seed": 42,
        "strategies": list(paired_eval.STRATEGIES),
        "top_k": 10,
    }
    assert report["queries"]["count"] == 3
    assert report["artifact"]["sha256"] == paired_eval.sha256_of(artifact)
    assert report["artifact"]["records"] == 6


def test_two_processes_with_the_same_seed_write_the_same_report(tmp_path):
    (tmp_path / "art").mkdir()
    artifact = _write_artifact(tmp_path, _tiny_records(), name="art/artifact.json")

    def run(cwd):
        return subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "paired_eval.py"),
                "--artifact", str(artifact),
                "--iterations", "300",
                "--format", "json",
            ],
            capture_output=True,
            text=True,
            cwd=str(cwd),
            check=False,
        )

    first = run(tmp_path)
    second = run(tmp_path)

    assert first.returncode == 0, first.stderr
    assert first.stdout == second.stdout
    # Nothing lands in the caller's working directory: stdout is the output.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["art"]


def test_a_caller_supplied_directory_receives_both_reports(tmp_path, capsys):
    artifact = _write_artifact(tmp_path, _tiny_records())
    out = tmp_path / "out"

    assert paired_eval.main(
        ["--artifact", str(artifact), "--out", str(out), "--iterations", "100"]
    ) == 0
    printed = capsys.readouterr().out

    markdown = (out / "paired_eval.md").read_text(encoding="utf-8")
    assert printed == markdown
    assert "| strategy |" in markdown
    assert "recall@1" in markdown
    assert "weighted" in markdown


def test_dry_run_reads_the_artifact_and_writes_nothing(tmp_path, capsys):
    artifact = _write_artifact(tmp_path, _tiny_records())
    out = tmp_path / "out"

    assert paired_eval.main(
        ["--artifact", str(artifact), "--out", str(out), "--dry-run"]
    ) == 0
    printed = capsys.readouterr().out

    assert "queries=3" in printed
    assert "seed=42" in printed
    assert not out.exists()


def test_top_k_defaults_to_the_artifact_and_can_be_lowered(tmp_path):
    artifact = _artifact(tmp_path, metadata={"top_k": 2})

    assert list(paired_eval.replay_arm(artifact, "keyword").rankings["alpha"]) == [1, 2]
    assert paired_eval.replay_arm(artifact, "keyword").top_k == 2
    assert paired_eval.replay_arm(artifact, "keyword", top_k=3).rankings["alpha"] == [1, 2, 3]


# --- loud refusals -----------------------------------------------------------


def test_unknown_strategy_is_refused_and_nothing_is_written(tmp_path, capsys):
    artifact = _write_artifact(tmp_path, _tiny_records())
    out = tmp_path / "out"

    assert paired_eval.main(
        ["--artifact", str(artifact), "--strategies", "weighted,nope", "--out", str(out)]
    ) == 2
    error = capsys.readouterr().err

    assert "nope" in error
    assert "weighted" in error
    assert not out.exists()


def test_unknown_baseline_is_refused(tmp_path, capsys):
    artifact = _write_artifact(tmp_path, _tiny_records())

    assert paired_eval.main(["--artifact", str(artifact), "--baseline", "median"]) == 2
    assert "median" in capsys.readouterr().err


@pytest.mark.parametrize(
    "payload,needle",
    [
        ({"arms": {"keyword": {"recall@1": 0.42}}}, "per_query"),
        ({"per_query": []}, "per_query"),
        ({"per_query": {}}, "per_query"),
        ({"per_query": ["not a record"]}, "per_query[0]"),
        ({"per_query": [{"arm": "keyword", "query": "alpha", "relevant": [1]}]}, "retrieved"),
        ({"per_query": [{"arm": "keyword", "query": "alpha", "retrieved": [1]}]}, "relevant"),
        (
            {
                "per_query": [
                    {"arm": "keyword", "query": "alpha", "relevant": [1], "retrieved": ["1"]}
                ]
            },
            "retrieved[0]",
        ),
        (
            {"per_query": [{"arm": "", "query": "alpha", "relevant": [1], "retrieved": [1]}]},
            "arm",
        ),
        (
            {
                "per_query": [
                    _rec("keyword", "alpha", [1], [1]),
                    _rec("semantic", "alpha", [1], [1]),
                    _rec("keyword", "alpha", [1], [1]),
                ]
            },
            "duplicate",
        ),
        ({"per_query": [_rec("engram", "alpha", [1], [1])]}, "engram"),
        (
            {
                "per_query": [
                    _rec("keyword", "alpha", [1], [1, 2]),
                    _rec("semantic", "alpha", [2], [1, 2]),
                ]
            },
            "ground truth",
        ),
        (
            {
                "per_query": [
                    _rec("keyword", "alpha", [1], [1, 2], scores={1: 0.4}),
                    _rec("semantic", "alpha", [1], [1, 2]),
                ]
            },
            "scores",
        ),
        (
            {
                "per_query": [
                    _rec("keyword", "alpha", [1], [1]),
                    _rec("keyword", "beta", [2], [2]),
                ]
            },
            "no query",
        ),
    ],
)
def test_malformed_artifacts_are_refused(tmp_path, capsys, payload, needle):
    """Every malformed shape fails loudly; none of them is scored partially."""
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert paired_eval.main(["--artifact", str(path)]) == 2
    assert needle in capsys.readouterr().err.lower()


def test_an_unreadable_artifact_is_refused_loudly(tmp_path, capsys):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")

    assert paired_eval.main(["--artifact", str(broken)]) == 2
    assert "json" in capsys.readouterr().err.lower()

    assert paired_eval.main(["--artifact", str(tmp_path / "absent.json")]) == 2
    assert "absent.json" in capsys.readouterr().err


# --- zero network, zero provider --------------------------------------------


def test_evaluation_opens_no_socket_and_calls_no_provider(tmp_path, monkeypatch):
    import providers

    def refuse(*args, **kwargs):
        raise AssertionError("the evaluator attempted a network call")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(providers.NaNProvider, "embed", refuse)
    monkeypatch.setattr(providers.NaNProvider, "rerank", refuse)

    report = paired_eval.evaluate(_artifact(tmp_path), iterations=50)

    assert report["queries"]["count"] == 3
    assert "no provider call" in " ".join(report["limits"]).lower()


# --- the current record schema is what this reads ---------------------------


def test_the_current_bench_per_query_records_are_accepted_unchanged(tmp_path):
    from run_benchmark import per_query_records

    rows = [
        {
            "arm": "keyword",
            "query": "alpha",
            "class": "lexical",
            "relevant": [2],
            "retrieved": [1, 2, 3],
            "latency_ms": 0.1,
            "error": None,
        },
        {
            "arm": "semantic",
            "query": "alpha",
            "class": "lexical",
            "relevant": [2],
            "retrieved": [2, 1, 3],
            "latency_ms": 0.2,
            "error": None,
        },
    ]
    artifact = _artifact(tmp_path, per_query_records(rows))

    report = paired_eval.evaluate(artifact, iterations=50)

    assert report["queries"]["count"] == 1
    assert report["artifact"]["arms"] == ["keyword", "semantic"]
    assert report["strategies"]["weighted"]["recall@1"] == 1.0
