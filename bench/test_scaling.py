"""Tests for bench/scaling_bench.py: linear-scan scaling, measured offline.

Tiny corpus sizes keep the whole file fast; the real measurement runs use the
CLI defaults. No test in this file touches the network or an API key: the
scaling bench is the keyword path by construction, and the offline test below
proves it stays that way with every endpoint variable stripped.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.append(str(BENCH_DIR))

# Every endpoint knob the providers or the bench read: the scaling bench must
# not depend on any of them, and a leftover variable must not decide a test.
_ENDPOINT_ENV_VARS = (
    "NAN_API_KEY",
    "NAN_BASE_URL",
    "NAN_EMBED_BASE_URL",
    "NAN_EMBED_API_KEY",
    "NAN_RERANK_BASE_URL",
    "NAN_RERANK_API_KEY",
    "JAI_CTX_PROVIDER",
    "JAI_CTX_EMBED_API_KEY",
)


def _clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if k not in _ENDPOINT_ENV_VARS}
    env.update(extra or {})
    return env


def test_synthetic_corpus_is_deterministic_and_sized():
    """Same seed, same corpus: the scaling measurement is repeatable by seed."""
    from scaling_bench import build_synthetic_corpus

    first = build_synthetic_corpus(50, seed=42)
    again = build_synthetic_corpus(50, seed=42)
    assert first == again, "the same seed produced two different corpora"
    assert len(first) == 50
    ids = [doc["id"] for doc in first]
    assert ids == sorted(set(ids)), "document ids must be unique"
    assert all(doc["content"].strip() and doc["title"].strip() for doc in first)

    other = build_synthetic_corpus(50, seed=7)
    assert other != first, "a different seed must produce a different corpus"


def test_scaling_queries_are_deterministic_and_independent_of_the_corpus():
    """The query set is fixed by (count, seed), so every size sees the same queries."""
    from scaling_bench import build_scaling_queries

    first = build_scaling_queries(5, seed=42)
    assert first == build_scaling_queries(5, seed=42)
    assert len(first) == 5
    assert all(isinstance(q, str) and q.strip() for q in first)
    assert len(build_scaling_queries(5, seed=7)) == 5


def test_measure_reports_p50_and_p95_per_size():
    """The measurement carries the corpus size and the measured latencies."""
    from scaling_bench import run_scaling_bench

    report = run_scaling_bench(sizes=(20, 60, 120), query_count=3, seed=42, top_k=5)
    assert report["seed"] == 42
    assert report["top_k"] == 5
    assert [entry["corpus_size"] for entry in report["sizes"]] == [20, 60, 120]
    for entry in report["sizes"]:
        assert entry["queries"] == 3
        assert entry["p50_latency_ms"] >= 0.0
        assert entry["p95_latency_ms"] >= entry["p50_latency_ms"], entry
        assert entry["mean_latency_ms"] >= 0.0


def test_cli_runs_offline_without_an_api_key():
    """The documented offline path: no key, no network, JSON on stdout."""
    proc = subprocess.run(
        [
            sys.executable,
            "bench/scaling_bench.py",
            "--sizes",
            "20,60,120",
            "--queries",
            "3",
            "--seed",
            "42",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"the offline scaling run failed:\n{proc.stderr}"
    report = json.loads(proc.stdout)
    assert [entry["corpus_size"] for entry in report["sizes"]] == [20, 60, 120]
    assert report["seed"] == 42
    for entry in report["sizes"]:
        assert entry["p95_latency_ms"] >= entry["p50_latency_ms"] >= 0.0


def test_cli_writes_the_out_file_and_needs_no_key():
    """--out writes the same JSON to a file instead of stdout only."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "scaling.json"
        proc = subprocess.run(
            [
                sys.executable,
                "bench/scaling_bench.py",
                "--sizes",
                "20,60,120",
                "--queries",
                "2",
                "--out",
                str(out),
            ],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        report = json.loads(out.read_text(encoding="utf-8"))
        assert len(report["sizes"]) == 3


def test_cli_refuses_fewer_than_three_sizes():
    """The measurement needs at least three corpus sizes to say anything about scaling."""
    proc = subprocess.run(
        [sys.executable, "bench/scaling_bench.py", "--sizes", "20,60"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "sizes" in (proc.stderr + proc.stdout).lower()


def test_cli_refuses_invalid_sizes():
    """Every size is a positive integer; anything else is refused, not guessed."""
    for bad in ("0,5,10", "a,5,10", "20,,60"):
        proc = subprocess.run(
            [sys.executable, "bench/scaling_bench.py", "--sizes", bad],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, f"{bad!r} was accepted:\n{proc.stdout}"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All scaling bench tests passed.")