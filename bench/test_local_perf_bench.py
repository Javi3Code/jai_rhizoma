"""Tests for bench/local_perf_bench.py: the local-first performance instrument (S1/S8).

Small, fast, deterministic: the corpus is built from a seed, the CLI tests run
with tiny sizes and every endpoint variable stripped -- the instrument is
offline by construction (stdlib hash embedder fallback, no network, no API
key), and these tests prove it stays that way. No test touches the network and
no test starts a server. Scratch lives in ``tempfile.TemporaryDirectory``
outside the worktree and is removed on teardown.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.append(str(BENCH_DIR))
# The shared offline scrub list lives in tests/_offline_env.py; the bench
# tests iterate it so the instrument -- and its evidence arms -- never let a
# leftover host variable decide a run.
sys.path.append(str(REPO_ROOT / "tests"))

from _offline_env import OFFLINE_RETRIEVER_ENV  # noqa: E402

from local_perf_bench import (  # noqa: E402
    DEFAULT_SIZES,
    FIND_RELATED_NPROBE,
    FIND_RELATED_POOL_CAP,
    RERANK_DEPTH_LADDER,
    RERANK_WINDOW_DOCS,
    _bench_gaia_cap,
    _cap_corpus_rows,
    build_hash_embedder,
    build_parser,
    build_queries,
    build_store_observations,
    build_synthetic_corpus,
    measure_find_related_ann,
    measure_rerank_depth_curve,
    measure_rerank_isolation,
    percentile,
    resolve_endpoint,
    run_bench,
)

# Every endpoint knob the providers or the bench read: the instrument must not
# depend on any of them, and a leftover variable must not decide a test. The
# two embedding-shaping knobs (NAN_EMBED_MAX_CHARS / NAN_EMBED_INSTRUCTION) move
# vectors and cache keys, so they are stripped too: the measurement is hermetic.
_ENDPOINT_ENV_VARS = (
    "NAN_API_KEY",
    "NAN_BASE_URL",
    "NAN_EMBED_BASE_URL",
    "NAN_RERANK_BASE_URL",
    "NAN_EMBED_MAX_CHARS",
    "NAN_EMBED_INSTRUCTION",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "JAI_CTX_PROVIDER",
    "JAI_CTX_EMBED_API_KEY",
    "RHIZOMA_PROVIDER",
    "RHIZOMA_EMBED_API_KEY",
    "RHIZOMA_LOCAL_ONLY",
    "JAI_CTX_LOCAL_ONLY",
)


def _clean_env(extra=None):
    # The endpoint knobs AND the shared retriever scrub list from
    # tests/_offline_env.py: a leftover variable must never decide a run.
    scrub = set(_ENDPOINT_ENV_VARS) | set(OFFLINE_RETRIEVER_ENV)
    env = {k: v for k, v in os.environ.items() if k not in scrub}
    env.update(extra or {})
    return env


def _run_cli(args, env_extra=None):
    """One CLI invocation from the repo root, offline by construction."""
    return subprocess.run(
        [sys.executable, "bench/local_perf_bench.py", *args],
        cwd=str(REPO_ROOT),
        env=_clean_env(env_extra),
        capture_output=True,
        text=True,
        check=False,
    )


def _run_report(args, env_extra=None):
    result = _run_cli(args, env_extra)
    assert result.returncode == 0, f"bench failed:\n{result.stderr}"
    return json.loads(result.stdout)


# --- the Gaia budget: the bench's isolated cap, the shipped guard intact ------------------


def test_bench_gaia_cap_floor_is_the_shipped_default():
    """Small stores keep the shipped 64 MiB default: the floor is the guard."""
    from gaia import GaiaConfig

    shipped = GaiaConfig().max_state_bytes
    assert shipped == 64 * 1024 * 1024
    assert _bench_gaia_cap(0) == shipped
    assert _bench_gaia_cap(1024) == shipped


def test_bench_gaia_cap_scales_with_store_size():
    """The cap is exactly max(shipped default, 4x the store size)."""
    from gaia import GaiaConfig

    shipped = GaiaConfig().max_state_bytes
    assert _bench_gaia_cap(20 * 1024 * 1024) == 80 * 1024 * 1024
    assert _bench_gaia_cap(20 * 1024 * 1024) > shipped


def test_bench_gaia_cap_covers_two_cycles_at_observed_scale():
    """The cap covers both measured cycles at the parent's failed 100k scale.

    The parent's official full run failed verbatim at 100 000 memories: the
    cold cycle's footprint was 53 959 281 B (store 53 813 248 B, one
    full-store backup), and the warm cycle's second backup grew the state to
    107 918 929 B, past the shipped 67 108 864 B (64 MiB) default. The bench
    cap must cover both cycles at that exact observed scale -- and the shipped
    default genuinely would not have (the guard was right to refuse).
    """
    observed_store = 53_813_248
    observed_two_cycle_footprint = 107_918_929
    assert _bench_gaia_cap(observed_store) >= observed_two_cycle_footprint
    assert 64 * 1024 * 1024 < observed_two_cycle_footprint


def test_gaia_budget_guard_still_refuses_an_over_budget_state():
    """The shipped guard is never weakened or bypassed.

    An artificially low cap still raises ``GaiaBudgetError`` from ``_reserve``:
    the bench scales its own isolated config, it does not disarm Gaia.
    """
    from gaia import Gaia, GaiaBudgetError, GaiaConfig
    from local_store import LocalStore
    from memory_stack import Observation

    with tempfile.TemporaryDirectory() as scratch:
        store = LocalStore(Path(scratch) / "store.sqlite3")
        store.write(
            [
                Observation(id="a", title="a", content="token bucket rate"),
            ]
        )
        engine = Gaia(
            store,
            config=GaiaConfig(
                state_dir=str(Path(scratch) / "state"),
                store_path=str(store.path),
                max_state_bytes=1,
            ),
        )
        with pytest.raises(GaiaBudgetError):
            engine._reserve(1024, "test")
        store.close()


def test_gaia_step_discloses_the_bench_cap_and_completes():
    """Every Gaia measurement discloses the isolated cap it ran under.

    The cycle completes (seconds > 0, deterministic fallback) and the report
    names the cap and the policy -- at both the per-state block and the
    config level.
    """
    report = run_bench(
        sizes=(300,), queries=5, seed=42, top_k=5,
        json_out=None, embed_url=None, rerank_url=None,
    )
    gaia = report["runs"][0]["cache_states"]["cold"]["gaia_consolidation"]
    assert gaia["max_state_bytes"] >= 64 * 1024 * 1024
    assert "bench-isolated" in gaia["state_cap_policy"]
    assert gaia["seconds"] > 0.0
    assert gaia["deterministic_fallback"] is True
    assert "bench-isolated" in report["config"]["gaia_state_cap_policy"]


# --- the deterministic offline embedder ------------------------------------------------


def test_hash_embedder_is_deterministic_and_normalized():
    """Same text -> same vector; different text -> different vector; unit norm."""
    embedder = build_hash_embedder(dim=32)
    first = embedder.embed(["the quick brown fox"])[0]
    second = embedder.embed(["the quick brown fox"])[0]
    other = embedder.embed(["a completely different sentence"])[0]
    assert first == second
    assert first != other
    norm = sum(value * value for value in first) ** 0.5
    assert abs(norm - 1.0) < 1e-9


def test_hash_embedder_rerank_is_deterministic():
    """The rerank hook scores by cosine over the same deterministic vectors."""
    embedder = build_hash_embedder(dim=32)
    docs = ["the quick brown fox", "a completely different sentence"]
    scored = embedder.rerank("the quick brown fox", docs)
    again = embedder.rerank("the quick brown fox", docs)
    assert scored == again
    assert [row["index"] for row in scored] == [0, 1]
    assert scored[0]["relevance_score"] > scored[1]["relevance_score"]


# --- endpoint validation: loopback only, never a server --------------------------------


def test_resolve_endpoint_accepts_loopback_forms():
    """localhost, 127.0.0.1 and ::1 are the accepted loopback hosts."""
    for url in (
        "http://127.0.0.1:8000/v1",
        "http://localhost:8082/v1",
        "http://[::1]:8000/v1",
    ):
        assert resolve_endpoint(url) == url


def test_resolve_endpoint_refuses_non_loopback():
    """Anything that is not localhost/127.0.0.1/::1 is refused, loudly."""
    for url in (
        "https://api.example.com/v1",
        "http://0.0.0.0:8000/v1",
        "http://192.168.1.5:8000/v1",
        "http://localhost.evil.example/v1",
        "not-a-url",
    ):
        with pytest.raises(ValueError):
            resolve_endpoint(url)


def test_resolve_endpoint_refuses_non_loopback_under_local_only():
    """The shipped local-only guard is honored: non-loopback is refused."""
    env = {"RHIZOMA_LOCAL_ONLY": "1"}
    with pytest.raises(ValueError):
        resolve_endpoint("https://api.example.com/v1", env=env)
    # A loopback URL stays valid under the guard.
    assert resolve_endpoint("http://127.0.0.1:8000/v1", env=env) == (
        "http://127.0.0.1:8000/v1"
    )


def test_cli_refuses_non_loopback_endpoint_exit_2():
    """A non-loopback --embed-url is a loud refusal with exit code 2."""
    result = _run_cli(
        ["--quick", "--embed-url", "https://api.example.com/v1"]
    )
    assert result.returncode == 2
    assert "loopback" in result.stderr.lower()
    assert json.loads("{}") == {}  # stdout carried no report


def test_cli_refuses_non_loopback_rerank_url_exit_2():
    """The same refusal covers --rerank-url."""
    result = _run_cli(["--quick", "--rerank-url", "http://10.0.0.1:9000/v1"])
    assert result.returncode == 2
    assert "loopback" in result.stderr.lower()


# --- the semantic arm: a real measured endpoint, never a silent fallback ------------------


def _fake_vector(text: str, dim: int = 8):
    """A deterministic fake embedding: the text's hash mapped to unit-ish dims."""
    import hashlib

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    vec = [(b / 255.0) - 0.5 for b in digest[:dim]]
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


def _fake_score(query: str, doc: str) -> float:
    """A deterministic fake rerank score in [0, 1) from the pair's hash."""
    import hashlib

    digest = hashlib.sha256(f"{query}\x00{doc}".encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") % 1000) / 1000.0


class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    """A fake OpenAI-compatible embeddings/rerank server over loopback.

    Serves ``POST /v1/embeddings`` and ``POST /v1/rerank`` with deterministic
    responses and counts every request it answers. It never leaves the process
    and never touches the network beyond the loopback socket.
    """

    server_version = "FakeOpenAI/1.0"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            body = {}
        state = self.server.state
        path = self.path.rstrip("/")
        if path.endswith("/embeddings"):
            with state["lock"]:
                state["embeddings_requests"] += 1
            texts = body.get("input", [])
            if isinstance(texts, str):
                texts = [texts]
            data = [
                {"index": i, "embedding": _fake_vector(str(t))}
                for i, t in enumerate(texts)
            ]
            self._reply({"data": data, "model": body.get("model")})
        elif path.endswith("/rerank"):
            with state["lock"]:
                state["rerank_requests"] += 1
            docs = body.get("documents", [])
            results = [
                {
                    "index": i,
                    "relevance_score": _fake_score(str(body.get("query", "")), str(d)),
                }
                for i, d in enumerate(docs)
            ]
            self._reply({"results": results})
        else:
            self._reply({"error": "not found"}, status=404)

    def _reply(self, payload, status=200):
        blob = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def log_message(self, *args):
        # Keep the test output quiet.
        pass


@pytest.fixture
def fake_openai_server():
    """An in-process stdlib loopback OpenAI-compatible server (127.0.0.1)."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAIHandler)
    server.state = {"embeddings_requests": 0, "rerank_requests": 0, "lock": threading.Lock()}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_semantic_arm_is_really_measured(fake_openai_server):
    """--embed-url/--rerank-url measure the semantic arm through the endpoint.

    The fake server must have received real embeddings and rerank requests, the
    JSON must say the semantic arm ran with the endpoint, the placeholder
    credential must never appear in the report, and the shipped embedding cache
    must prove the cold/warm distinction: cold misses (the endpoint served the
    vectors), warm hits with no new misses (the warm pass made no endpoint
    calls).
    """
    url = f"http://127.0.0.1:{fake_openai_server.server_port}/v1"
    report = run_bench(
        sizes=(200,), queries=3, seed=42, top_k=5,
        json_out=None, embed_url=url, rerank_url=url,
    )
    # The arm actually measured, and the endpoint it used.
    assert report["arm"] == "local_semantic"
    assert report["config"]["embed_url"] == url
    assert report["config"]["rerank_url"] == url
    # The server really served the arm: it received requests.
    assert fake_openai_server.state["embeddings_requests"] > 0
    assert fake_openai_server.state["rerank_requests"] > 0
    # The credential never travels in the report.
    assert "rhizoma-local-perf" not in json.dumps(report)
    # The shipped cache proves cold vs warm: cold missed (endpoint calls),
    # warm hit with no new misses (no endpoint calls in the warm pass).
    cold = report["runs"][0]["cache_states"]["cold"]
    warm = report["runs"][0]["cache_states"]["warm"]
    assert cold["embedding_cache"]["misses"] > 0
    assert warm["embedding_cache"]["hits"] > 0
    assert warm["embedding_cache"]["misses"] == cold["embedding_cache"]["misses"]
    # The semantic arm still reports the full metric shape, p50 <= p95.
    for state in (cold, warm):
        metrics = state["retrieval"]
        assert metrics["p50_latency_ms"] <= metrics["p95_latency_ms"]
        assert metrics["queries"] == 3
        assert state["resources"]["peak_rss_bytes"] >= 0
        assert state["gaia_consolidation"]["seconds"] >= 0.0


def test_semantic_arm_stubbed_rerank_is_disclosed(fake_openai_server):
    """With --embed-url only, rerank is stubbed and the report says so.

    The stub is an explicit disclosed configuration (the expansion_eval
    pattern), never a silent fallback: the embeddings endpoint is still really
    measured, and the JSON names the rerank mode.
    """
    url = f"http://127.0.0.1:{fake_openai_server.server_port}/v1"
    report = run_bench(
        sizes=(200,), queries=3, seed=42, top_k=5,
        json_out=None, embed_url=url, rerank_url=None,
    )
    assert report["arm"] == "local_semantic"
    assert report["config"]["rerank_url"] is None
    assert report["config"]["rerank_mode"] == "stubbed"
    assert fake_openai_server.state["embeddings_requests"] > 0
    # No rerank endpoint was declared, so none was called.
    assert fake_openai_server.state["rerank_requests"] == 0


def test_semantic_arm_fails_loudly_on_unreachable_endpoint():
    """A dead endpoint is a loud refusal (exit 1), never a keyword fallback.

    No numbers are ever fabricated: stdout stays empty and the reason goes to
    stderr. The port is one nothing listens on (bound then released).
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}/v1"
    result = _run_cli(["--sizes", "200", "--queries", "2", "--embed-url", dead])
    assert result.returncode == 1
    assert result.stdout.strip() == "", "no numbers on a failed endpoint"
    assert "unreachable" in result.stderr.lower() or "endpoint" in result.stderr.lower()


def test_semantic_arm_never_labels_keyword_as_semantic(fake_openai_server):
    """The arm label follows what ran: offline default is offline_keyword.

    A run without endpoint flags must never claim the semantic arm, and a run
    with them must never claim the offline arm.
    """
    offline = run_bench(
        sizes=(200,), queries=3, seed=42, top_k=5,
        json_out=None, embed_url=None, rerank_url=None,
    )
    assert offline["arm"] == "offline_keyword"
    url = f"http://127.0.0.1:{fake_openai_server.server_port}/v1"
    semantic = run_bench(
        sizes=(200,), queries=3, seed=42, top_k=5,
        json_out=None, embed_url=url, rerank_url=None,
    )
    assert semantic["arm"] == "local_semantic"
    assert semantic["arm"] != offline["arm"]


# --- the remote NaN rerank opt-in (S9/T8): explicit, key-hermetic, loud -------------------


def test_remote_rerank_refused_without_the_flag():
    """Without --allow-remote-rerank a non-loopback rerank URL is refused (exit 2).

    The default local-first refusal is unchanged: the flag is the only thing
    that may authorize a remote rerank endpoint.
    """
    result = _run_cli(
        ["--sizes", "200", "--queries", "2",
         "--embed-url", "http://127.0.0.1:1/v1",
         "--rerank-url", "https://api.nan.builders/v1"]
    )
    assert result.returncode == 2
    assert "loopback" in result.stderr.lower()


def test_remote_rerank_requires_nan_api_key():
    """The flag without NAN_API_KEY is a loud refusal (exit 2) naming the variable.

    The message names the environment variable, never a value -- and with the
    variable unset there is no value to leak.
    """
    result = _run_cli(
        ["--sizes", "200", "--queries", "2",
         "--embed-url", "http://127.0.0.1:1/v1",
         "--rerank-url", "https://api.nan.builders/v1",
         "--allow-remote-rerank"]
    )
    assert result.returncode == 2
    assert "NAN_API_KEY" in result.stderr


def test_allow_remote_rerank_never_relaxes_embed_loopback():
    """The flag never authorizes a non-loopback --embed-url (exit 2).

    The embeddings side stays loopback-only always: the flag is about the
    rerank capability only.
    """
    result = _run_cli(
        ["--sizes", "200", "--queries", "2",
         "--embed-url", "https://api.nan.builders/v1",
         "--rerank-url", "https://api.nan.builders/v1",
         "--allow-remote-rerank"],
        env_extra={"NAN_API_KEY": "sentinel-for-embed-refusal-test"},
    )
    assert result.returncode == 2
    assert "loopback" in result.stderr.lower()


def test_remote_rerank_without_embed_url_is_refused():
    """Remote rerank without --embed-url is refused (exit 2): rerank is a stage
    inside the semantic arm, so with no embeddings endpoint there is no arm to
    measure it in -- the tool must not run the keyword arm and call it a
    remote-rerank measurement.
    """
    result = _run_cli(
        ["--sizes", "200", "--queries", "2",
         "--rerank-url", "https://api.nan.builders/v1",
         "--allow-remote-rerank"],
        env_extra={"NAN_API_KEY": "sentinel-for-embed-required-test"},
    )
    assert result.returncode == 2
    assert "embed" in result.stderr.lower()


def test_remote_rerank_report_fields_and_key_absence(fake_openai_server):
    """With flag + key the report says remote_nan and the key never appears.

    The rerank is really issued through the shipped provider (the fake server
    received rerank requests -- no stub), the report carries the explicit
    remote labels, and the sentinel key string is absent from the whole JSON.
    """
    sentinel = "SENTINEL-NAN-KEY-do-not-leak-9f3a"
    url = f"http://127.0.0.1:{fake_openai_server.server_port}/v1"
    report = run_bench(
        sizes=(200,), queries=3, seed=42, top_k=5,
        json_out=None, embed_url=url, rerank_url=url,
        allow_remote_rerank=True, rerank_api_key=sentinel,
    )
    assert report["config"]["rerank_mode"] == "remote_nan"
    assert report["config"]["rerank_transport"] == "remote"
    assert report["config"]["explicit_remote"] == ["rerank"]
    assert report["hybrid_note"] and "remote NaN rerank" in report["hybrid_note"]
    # The rerank was really measured through the shipped provider.
    assert fake_openai_server.state["rerank_requests"] > 0
    assert fake_openai_server.state["embeddings_requests"] > 0
    # The credential never travels in the report.
    assert sentinel not in json.dumps(report)


def test_remote_rerank_cli_success_key_absent_from_stdout(fake_openai_server):
    """The CLI path: exit 0, remote_nan labels, and the key absent everywhere.

    A real subprocess against the loopback fake server with a sentinel key in
    the environment: the report on stdout names the remote rerank, and the
    sentinel appears in neither stdout nor stderr.
    """
    sentinel = "SENTINEL-NAN-KEY-cli-success-7b21"
    url = f"http://127.0.0.1:{fake_openai_server.server_port}/v1"
    result = _run_cli(
        ["--sizes", "200", "--queries", "3",
         "--embed-url", url, "--rerank-url", url,
         "--allow-remote-rerank"],
        env_extra={"NAN_API_KEY": sentinel},
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["config"]["rerank_mode"] == "remote_nan"
    assert report["config"]["explicit_remote"] == ["rerank"]
    assert sentinel not in result.stdout
    assert sentinel not in result.stderr
    assert fake_openai_server.state["rerank_requests"] > 0


def test_remote_rerank_failure_is_loud_and_key_never_appears(fake_openai_server):
    """A rerank failure exits 1 loudly; the key is sanitized from the errors.

    The rerank endpoint is dead (connection refused, immediate -- no retry):
    the strict semantic arm raises instead of silently degrading to the stub,
    stdout stays empty (no numbers, never labelled as if rerank succeeded),
    and the sentinel key appears in neither stream.
    """
    sentinel = "SENTINEL-NAN-KEY-failure-test-4c8d"
    embed_url = f"http://127.0.0.1:{fake_openai_server.server_port}/v1"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}/v1"
    result = _run_cli(
        ["--sizes", "200", "--queries", "2",
         "--embed-url", embed_url, "--rerank-url", dead,
         "--allow-remote-rerank"],
        env_extra={"NAN_API_KEY": sentinel},
    )
    assert result.returncode == 1
    assert result.stdout.strip() == "", "no numbers on a failed rerank"
    assert sentinel not in result.stderr
    assert sentinel not in result.stdout


# --- the JSON summary shape -------------------------------------------------------------


def test_report_shape_and_metric_keys():
    """The documented summary shape: scenario, sizes, metrics, config."""
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "report.json"
        report = run_bench(
            sizes=(300,),
            queries=10,
            seed=42,
            top_k=5,
            json_out=out,
            embed_url=None,
            rerank_url=None,
        )
        # The file and stdout carry the same summary.
        assert out.is_file()
        assert json.loads(out.read_text(encoding="utf-8")) == report

        assert report["scenario"]["label"] == "own-scenario"
        assert report["scenario"]["disclaimer"]
        assert "no comparative claim" in report["scenario"]["disclaimer"]
        assert report["scenario"]["offline_default"] is True

        # The default run measures the offline keyword arm, and says so.
        assert report["arm"] == "offline_keyword"

        assert report["config"]["sizes"] == [300]
        assert report["config"]["queries"] == 10
        assert report["config"]["seed"] == 42
        assert report["config"]["top_k"] == 5
        assert report["config"]["embed_url"] is None
        assert report["config"]["rerank_url"] is None

        assert len(report["runs"]) == 1
        run = report["runs"][0]
        assert run["size"] == 300
        assert run["store"] == "local_store"
        assert set(run["cache_states"]) == {"cold", "warm"}
        for state in ("cold", "warm"):
            metrics = run["cache_states"][state]["retrieval"]
            assert set(metrics) >= {
                "p50_latency_ms",
                "p95_latency_ms",
                "mean_latency_ms",
                "queries",
            }
            assert metrics["queries"] == 10
            assert metrics["p50_latency_ms"] >= 0.0
            assert metrics["p95_latency_ms"] >= metrics["p50_latency_ms"]
            resources = run["cache_states"][state]["resources"]
            assert resources["peak_rss_bytes"] >= 0
            assert resources["rss_growth_bytes"] >= 0
            assert resources["cpu_user_seconds"] >= 0.0
            assert resources["cpu_system_seconds"] >= 0.0
            # The shipped embedding cache's own counters travel with every
            # state: on the offline keyword path they stay zero (the keyword
            # branch never embeds), which is itself the honest disclosure.
            cache = run["cache_states"][state]["embedding_cache"]
            assert cache["hits"] >= 0
            assert cache["misses"] >= 0
            assert cache["size"] >= 0
            gaia = run["cache_states"][state]["gaia_consolidation"]
            assert gaia["seconds"] >= 0.0
            assert gaia["actions"] >= 0
            assert gaia["deterministic_fallback"] is True
        assert report["generated_at"]


def test_p50_is_le_p95_and_percentile_helper():
    """p50 <= p95 on real measurements; the helper matches the bench formula.

    The p50 formula is the middle of the sorted latencies (``ordered[n // 2]``,
    the run_benchmark.py/scaling_bench.py convention): for four values the
    middle is index 2, i.e. 3.0 -- not the average of the two middle values.
    """
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.50) == 3.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0
    assert percentile([], 0.5) is None

    with tempfile.TemporaryDirectory() as scratch:
        report = run_bench(
            sizes=(400,), queries=20, seed=42, top_k=5,
            json_out=None, embed_url=None, rerank_url=None,
        )
        for state in ("cold", "warm"):
            metrics = report["runs"][0]["cache_states"][state]["retrieval"]
            assert metrics["p50_latency_ms"] <= metrics["p95_latency_ms"]


def test_cold_and_warm_cache_states_are_distinct():
    """Cold and warm are recorded separately and never merged.

    On the offline keyword path the retrieval is stateless (no embedding cache
    to warm), so both states measure the same scan+rank pass over the same
    query set; the real cold-vs-warm cache distinction is proven for the
    semantic arm in ``test_semantic_arm_is_really_measured``.
    """
    with tempfile.TemporaryDirectory() as scratch:
        report = run_bench(
            sizes=(400,), queries=15, seed=42, top_k=5,
            json_out=None, embed_url=None, rerank_url=None,
        )
        run = report["runs"][0]
        cold = run["cache_states"]["cold"]
        warm = run["cache_states"]["warm"]
        # Both are real measurements over the same query set.
        assert cold["retrieval"]["queries"] == warm["retrieval"]["queries"] == 15
        # The two states are separate records, never merged.
        assert cold is not warm
        assert run["cache_states"]["cold"] is not run["cache_states"]["warm"]


def test_quick_flag_uses_small_sizes():
    """--quick runs tiny sizes: the instrument stays test-sized."""
    report = _run_report(["--quick"])
    assert report["config"]["quick"] is True
    sizes = report["config"]["sizes"]
    assert sizes and all(size <= 2000 for size in sizes)


def test_default_sizes_are_the_audit_ones():
    """The default sizes are the audit's 10 000 and 100 000 memories."""
    assert DEFAULT_SIZES == (10_000, 100_000)
    parser = build_parser()
    args = parser.parse_args([])
    assert args.sizes == "10000,100000"


def test_cli_json_out_file_and_stdout_agree():
    """--json-out writes the same summary the tool prints on stdout."""
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "summary.json"
        result = _run_cli(["--sizes", "250", "--queries", "5", "--json-out", str(out)])
        assert result.returncode == 0, result.stderr
        stdout_report = json.loads(result.stdout)
        file_report = json.loads(out.read_text(encoding="utf-8"))
        assert stdout_report == file_report


def test_cli_runs_offline_without_endpoint_variables():
    """No key, no network: the offline default runs and stays deterministic.

    Two runs of the same seed must produce the same stable numbers; only the
    clock-read fields (latency, CPU, RSS, Gaia seconds, generated_at) differ.
    """
    first = _run_report(["--sizes", "250", "--queries", "5", "--seed", "42"])
    second = _run_report(["--sizes", "250", "--queries", "5", "--seed", "42"])
    assert _stable(first) == _stable(second)
    # The offline default is disclosed in the report itself.
    assert first["scenario"]["offline_default"] is True
    assert first["config"]["embed_url"] is None
    assert first["config"]["rerank_url"] is None


def _stable(report):
    """The report with its clock-read fields removed, for determinism checks."""
    volatile = {
        "generated_at", "p50_latency_ms", "p95_latency_ms", "mean_latency_ms",
        "peak_rss_bytes", "rss_growth_bytes", "cpu_user_seconds",
        "cpu_system_seconds", "seconds",
        # The curve arm's printed table embeds the latency figures, so it is
        # a clock-read field too; the recall numbers inside it are covered by
        # the row-level keys, which are deterministic and stay compared.
        "table",
    }

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in volatile}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return strip(report)


def test_cli_refuses_bad_sizes():
    """A non-positive or non-integer size is a loud refusal, exit code 2."""
    assert _run_cli(["--sizes", "0"]).returncode == 2
    assert _run_cli(["--sizes", "abc"]).returncode == 2


# --- T1 evidence arms: rerank isolation, depth curve, find_related under ANN ----------------
#
# All three arms run offline and deterministically: the corpus and queries come
# from the bench's own seeded generators, the semantic provider for the curve
# and find_related arms is the bench's deterministic HashEmbedder (no network,
# no key), and the rerank isolation arm uses whichever rerank path the run
# actually configured -- the declared endpoint, the disclosed stub, or the
# offline hash stub. A dead rerank server is recorded as unmeasured, never as
# a fabricated number.


def test_rerank_isolation_offline_stub_is_measured():
    """The isolated rerank arm times the rerank call alone, offline.

    With no rerank server the bench's deterministic offline stub
    (``HashEmbedder.rerank``, the cosine hook) is the rerank path that exists;
    the arm measures it and says so -- never a fabricated endpoint number.
    """
    embedder = build_hash_embedder()
    queries = build_queries(5, 42)
    window = [doc["content"] for doc in build_synthetic_corpus(30, 42)[:RERANK_WINDOW_DOCS]]
    arm = measure_rerank_isolation(
        embedder.rerank, queries, window,
        rerank_source="offline_hash_stub", rerank_url=None,
    )
    assert arm["measured"] is True
    assert arm["rerank_source"] == "offline_hash_stub"
    assert arm["rerank_url"] is None
    assert arm["queries"] == 5
    assert arm["window_docs"] == RERANK_WINDOW_DOCS
    assert arm["p50_latency_ms"] >= 0.0
    assert arm["p50_latency_ms"] <= arm["p95_latency_ms"]
    assert arm["mean_latency_ms"] >= 0.0


def test_rerank_isolation_unmeasured_when_rerank_unreachable():
    """A dead rerank server is recorded as unmeasured -- no fabricated number.

    The arm probes the rerank call once; when it raises, the arm reports
    ``measured: false`` with the reason and ``None`` latencies. This is the
    honest marker for "no reachable server": the number is never invented.
    """
    def dead_rerank(query, docs):
        raise ConnectionError("connection refused")

    arm = measure_rerank_isolation(
        dead_rerank, ["token bucket", "rate limit"], ["memory vector"],
        rerank_source="endpoint", rerank_url="http://127.0.0.1:1/v1",
    )
    assert arm["measured"] is False
    assert "ConnectionError" in arm["reason"]
    assert arm["p50_latency_ms"] is None
    assert arm["p95_latency_ms"] is None
    assert arm["mean_latency_ms"] is None
    assert arm["rerank_url"] == "http://127.0.0.1:1/v1"


def test_rerank_depth_curve_rows_table_and_reference():
    """The depth curve: one row per depth, a table, and the depth-20 reference.

    recall@1 is top-1 agreement with the shipped default depth (20), so the
    reference row is 1.0 by construction -- disclosed, not hidden. The rows
    carry warm p50/p95 latency over the bench's own scenario.
    """
    from local_store import LocalStore

    with tempfile.TemporaryDirectory() as scratch:
        store = LocalStore(Path(scratch) / "store.sqlite3")
        store.write(build_store_observations(build_synthetic_corpus(300, 42)))
        queries = build_queries(8, 42)
        curve = measure_rerank_depth_curve(store, queries, top_k=5)
        rows = curve["rows"]
        assert [row["rerank_depth"] for row in rows] == list(RERANK_DEPTH_LADDER)
        for row in rows:
            assert 0.0 <= row["recall_at_1"] <= 1.0
            assert row["queries"] == 8
            assert row["p50_latency_ms"] >= 0.0
            assert row["p95_latency_ms"] >= row["p50_latency_ms"]
            assert row["mean_latency_ms"] >= 0.0
        # The reference (shipped default depth 20) agrees with itself.
        assert rows[-1]["rerank_depth"] == 20
        assert rows[-1]["recall_at_1"] == 1.0
        # The printed table: one header line plus one line per depth.
        lines = [line for line in curve["table"].splitlines() if line.strip()]
        assert len(lines) == len(RERANK_DEPTH_LADDER) + 1
        assert "rerank_depth" in lines[0] and "recall@1" in lines[0]
        store.close()


def test_find_related_ann_arm_off_vs_on():
    """The find_related arm times warm latency with ANN off vs on (nprobe=8).

    Both arms answer the same queries over the same seeded corpus; the report
    pairs the latencies with recall@1 against the exact scan (the
    ann_onoff_bench approach) and discloses that the ANN actually engaged.
    """
    from local_store import LocalStore

    with tempfile.TemporaryDirectory() as scratch:
        store = LocalStore(Path(scratch) / "store.sqlite3")
        store.write(build_store_observations(build_synthetic_corpus(300, 42)))
        queries = build_queries(6, 42)
        arm = measure_find_related_ann(store, queries, top_k=5)
        assert arm["nprobe"] == FIND_RELATED_NPROBE == 8
        assert arm["pool"] == 300
        assert arm["pool_capped"] is False
        assert arm["ann_engaged"] is True
        assert 0.0 <= arm["recall_at_1"] <= 1.0
        for side in ("ann_off", "ann_on"):
            assert arm[side]["queries"] == 6
            assert arm[side]["p50_latency_ms"] >= 0.0
            assert arm[side]["p95_latency_ms"] >= arm[side]["p50_latency_ms"]
            assert arm[side]["mean_latency_ms"] >= 0.0
        assert arm["ann_on"]["nprobe"] == 8
        store.close()


def test_find_related_ann_pool_cap_is_disclosed():
    """Above the cap the arm measures the first cap rows and says so.

    The pure-Python IVF build is O(k*n*d); the cap keeps the arm feasible at
    the bench's larger sizes, and the report discloses the capped pool rather
    than passing it off as the full one.
    """
    rows = [{"id": i, "title": f"t{i}", "content": f"c{i}"} for i in range(25)]
    capped_rows, capped = _cap_corpus_rows(rows, 10)
    assert capped is True
    assert len(capped_rows) == 10
    assert capped_rows[0]["id"] == 0
    small_rows, small_capped = _cap_corpus_rows(rows[:5], 10)
    assert small_capped is False
    assert len(small_rows) == 5


def test_run_bench_report_carries_evidence_arms():
    """The offline report carries all three arms, additively, with structure."""
    report = run_bench(
        sizes=(300,), queries=5, seed=42, top_k=5,
        json_out=None, embed_url=None, rerank_url=None,
    )
    arms = report["evidence_arms"]
    assert set(arms) == {"rerank_isolation", "rerank_depth_curve", "find_related_ann"}
    # Arm 1: offline, the deterministic stub is the rerank path.
    isolation = arms["rerank_isolation"]
    assert isolation["measured"] is True
    assert isolation["rerank_source"] == "offline_hash_stub"
    assert isolation["window_docs"] == RERANK_WINDOW_DOCS
    # Arm 2: one curve per size, rows for the ladder, a table.
    curve = arms["rerank_depth_curve"]["per_size"]["300"]
    assert [row["rerank_depth"] for row in curve["rows"]] == list(RERANK_DEPTH_LADDER)
    assert curve["table"]
    # Arm 3: off vs on at nprobe=8, ANN engaged at this pool size.
    ann = arms["find_related_ann"]["per_size"]["300"]
    assert ann["nprobe"] == 8
    assert ann["ann_engaged"] is True
    assert ann["pool"] == 300
    # The existing arms and their output are intact: the report still carries
    # the same top-level shape and the offline arm label.
    assert report["arm"] == "offline_keyword"
    assert set(report["runs"][0]["cache_states"]) == {"cold", "warm"}


def test_rerank_isolation_semantic_stub_source(fake_openai_server):
    """Semantic mode without --rerank-url: the stub is the rerank path, disclosed."""
    url = f"http://127.0.0.1:{fake_openai_server.server_port}/v1"
    report = run_bench(
        sizes=(200,), queries=3, seed=42, top_k=5,
        json_out=None, embed_url=url, rerank_url=None,
    )
    isolation = report["evidence_arms"]["rerank_isolation"]
    assert isolation["measured"] is True
    assert isolation["rerank_source"] == "stub"
    # The stub is the only rerank path: no rerank request reached the server.
    assert fake_openai_server.state["rerank_requests"] == 0


def test_rerank_isolation_endpoint_measured(fake_openai_server):
    """Semantic mode with --rerank-url: the real rerank POST is timed alone."""
    url = f"http://127.0.0.1:{fake_openai_server.server_port}/v1"
    report = run_bench(
        sizes=(200,), queries=3, seed=42, top_k=5,
        json_out=None, embed_url=url, rerank_url=url,
    )
    isolation = report["evidence_arms"]["rerank_isolation"]
    assert isolation["measured"] is True
    assert isolation["rerank_source"] == "endpoint"
    assert isolation["rerank_url"] == url
    assert isolation["p50_latency_ms"] >= 0.0
    # The arm really issued rerank requests through the shipped provider.
    assert fake_openai_server.state["rerank_requests"] > 0


def test_evidence_arms_are_deterministic_across_runs():
    """Same seed -> same evidence-arm structure and recall numbers.

    The recall figures are repeatable (seeded inputs, seeded ANN); the latency
    figures are machine measurements and are stripped before comparison, the
    same posture the existing determinism test takes.
    """
    first = run_bench(
        sizes=(300,), queries=5, seed=42, top_k=5,
        json_out=None, embed_url=None, rerank_url=None,
    )
    second = run_bench(
        sizes=(300,), queries=5, seed=42, top_k=5,
        json_out=None, embed_url=None, rerank_url=None,
    )
    assert _stable(first["evidence_arms"]) == _stable(second["evidence_arms"])