"""Chunk-level parallel fan-out for ``NaNProvider.embed``: opt-in, ordered, off by default.

Spec: ``odd/tasks/search-embed-rerank-optimization.md`` T4 (S1) -- parallel
embedding batch fan-out (chunk-level threads) behind an env knob, default off.
The seam pattern is ``src/parallel.py`` / ``src/parallel_scoring.py``: the knob
(``RHIZOMA_EMBED_PARALLEL``, the repo's ``RHIZOMA_*`` env-chain head) defaults
to ``1`` = the plain sequential loop, byte-identical output; above ``1`` the
chunks fan out over threads and the results come back **in declaration order**,
whatever order the chunks finished in.

Three properties are load-bearing, and each is pinned below:

* the default arm is byte-identical to the sequential path that shipped before
  this knob existed -- same chunking (100 texts per request), same request
  bodies, same result order;
* the parallel arm returns results identical to the sequential arm on a fixed
  fixture: position is identity, not timing;
* ordering holds even when the chunks finish out of order -- a fake slow
  endpoint makes the first chunk the slowest, and the declaration order must
  survive it.

Every test talks to an in-process ``http.server`` that records the raw request
body: nothing here touches the network.
"""

import hashlib
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"),
)

from providers import (  # noqa: E402
    EMBED_PARALLEL_ENV,
    NaNProvider,
)

NAN_VARS = (
    "NAN_API_KEY",
    "NAN_BASE_URL",
    "NAN_EMBED_API_KEY",
    "NAN_EMBED_BASE_URL",
    "NAN_EMBED_MODEL",
    "NAN_EMBED_MAX_CHARS",
    "NAN_EMBED_INSTRUCTION",
    "NAN_RERANK_API_KEY",
    "NAN_RERANK_BASE_URL",
    "NAN_RERANK_MODEL",
    "NAN_RERANK_CACHE_PATH",
    "NAN_TIMEOUT",
    "NAN_MAX_RETRIES",
    "NAN_MAX_RETRY_WAIT",
)

MODEL = "local-embedding"
CHUNK = 100  # the chunk size the sequential path has always used


def vector_for(text: str):
    """The deterministic vector the fake endpoint answers with.

    Length plus a content digest, so two texts of equal length still get
    distinguishable vectors -- the same shape the sibling embedding tests use.
    """
    return [
        float(len(text)),
        float(int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 1000),
        1.0,
    ]


def fixture_texts(n: int):
    """A fixed, identifiable fixture: ``text-000`` ... ``text-249``."""
    return [f"text-{i:03d}" for i in range(n)]


class _Handler(BaseHTTPRequestHandler):
    """Records the raw body it received and answers like the real endpoint.

    ``delays`` and ``fail_codes`` are per-handler maps keyed by the first text
    of the request's ``input`` list, so a test can make one chunk slow or make
    specific chunks fail without knowing which request that is.
    """

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.loads(raw or b"{}")
        first = (body.get("input") or [""])[0]
        self.server.requests.append({"path": self.path, "raw": raw, "body": body})

        delay = self.server.delays.get(first)
        if delay:
            time.sleep(delay)
        fail = self.server.fail_codes.get(first)
        if fail:
            self.send_error(fail)
            return

        if self.path.endswith("/embeddings"):
            payload = {
                "data": [
                    {"index": i, "embedding": vector_for(text)}
                    for i, text in enumerate(body.get("input", []))
                ]
            }
        else:
            payload = {}
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # never write test noise to stderr
        pass


class _RecordingServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests = []
        self.delays = {}
        self.fail_codes = {}

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/v1"

    def embed_requests(self):
        return [r for r in self.requests if r["path"].endswith("/embeddings")]

    def embed_bodies(self):
        return [r["body"] for r in self.embed_requests()]

    def embed_inputs(self):
        """Every ``input`` list sent to ``/embeddings``, one list per request."""
        return [body.get("input", []) for body in self.embed_bodies()]


@contextmanager
def fake_endpoint():
    server = _RecordingServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture(autouse=True)
def clean_nan_env(monkeypatch):
    """The host environment must never decide what these tests send."""
    for name in NAN_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(EMBED_PARALLEL_ENV, raising=False)
    return monkeypatch


def _point_at_embedder(monkeypatch, server):
    """Point both capabilities at the fake server, with retries off.

    ``NAN_MAX_RETRIES=0`` keeps a deliberately failing chunk from sleeping
    through the retry backoff -- the failure must surface, not be retried.
    """
    monkeypatch.setenv("NAN_EMBED_BASE_URL", server.url)
    monkeypatch.setenv("NAN_EMBED_API_KEY", "embed-key")
    monkeypatch.setenv("NAN_EMBED_MODEL", MODEL)
    monkeypatch.setenv("NAN_RERANK_BASE_URL", server.url)
    monkeypatch.setenv("NAN_RERANK_API_KEY", "rerank-key")
    monkeypatch.setenv("NAN_TIMEOUT", "5")
    monkeypatch.setenv("NAN_MAX_RETRIES", "0")


def chunked(texts):
    """The chunk geometry the sequential path has always used."""
    return [texts[i : i + CHUNK] for i in range(0, len(texts), CHUNK)]


# --- (a) The default arm: byte-identical to the sequential path -------------


def test_knob_off_is_byte_identical_to_the_sequential_reference(clean_nan_env):
    """Unset knob: same chunking, same request bodies, same result order.

    250 texts are three chunks (100/100/50). The expected result is the
    declaration-order vector for every text -- exactly what the loop that
    shipped before this knob existed returns.
    """
    texts = fixture_texts(250)
    with fake_endpoint() as server:
        _point_at_embedder(clean_nan_env, server)
        result = NaNProvider().embed(list(texts))

    assert result == [vector_for(text) for text in texts]
    assert server.embed_inputs() == chunked(texts)
    expected_raw = [
        json.dumps({"model": MODEL, "input": chunk}).encode("utf-8")
        for chunk in chunked(texts)
    ]
    assert [request["raw"] for request in server.embed_requests()] == expected_raw


def test_knob_off_explicit_one_matches_unset(clean_nan_env):
    """``1`` is the shipped behaviour: the same requests, the same results."""
    texts = fixture_texts(250)
    with fake_endpoint() as server:
        _point_at_embedder(clean_nan_env, server)
        clean_nan_env.setenv(EMBED_PARALLEL_ENV, "1")
        result = NaNProvider().embed(list(texts))

    assert result == [vector_for(text) for text in texts]
    assert server.embed_inputs() == chunked(texts)


def test_a_bad_knob_value_warns_and_falls_back_to_sequential(clean_nan_env):
    """A typo must not fail the search, and must not silently look parallel."""
    texts = fixture_texts(250)
    with fake_endpoint() as server:
        _point_at_embedder(clean_nan_env, server)
        clean_nan_env.setenv(EMBED_PARALLEL_ENV, "many")
        with pytest.warns(RuntimeWarning, match=EMBED_PARALLEL_ENV):
            result = NaNProvider().embed(list(texts))

    assert result == [vector_for(text) for text in texts]
    assert server.embed_inputs() == chunked(texts)


def test_empty_texts_return_empty_without_any_request(clean_nan_env):
    """Empty is empty, in both arms."""
    for value in (None, "4"):
        with fake_endpoint() as server:
            _point_at_embedder(clean_nan_env, server)
            if value is not None:
                clean_nan_env.setenv(EMBED_PARALLEL_ENV, value)
            assert NaNProvider().embed([]) == []
        assert server.requests == []


# --- (b) The parallel arm: identical ordered results on a fixed fixture -----


def test_knob_on_returns_identical_ordered_results_to_knob_off(clean_nan_env):
    """Same fixture, knob on: the result list is element-for-element the same."""
    texts = fixture_texts(250)
    with fake_endpoint() as server:
        _point_at_embedder(clean_nan_env, server)
        clean_nan_env.setenv(EMBED_PARALLEL_ENV, "4")
        result = NaNProvider().embed(list(texts))

    assert result == [vector_for(text) for text in texts]
    # The chunking does not move: the same three request bodies go out, in any
    # order the threads happen to take.
    assert sorted(map(json.dumps, server.embed_bodies())) == sorted(
        map(json.dumps, [{"model": MODEL, "input": c} for c in chunked(texts)])
    )


def test_a_single_chunk_never_fans_out(clean_nan_env):
    """At most one chunk: nothing to fan out, so the plain loop runs."""
    texts = fixture_texts(CHUNK)
    with fake_endpoint() as server:
        _point_at_embedder(clean_nan_env, server)
        clean_nan_env.setenv(EMBED_PARALLEL_ENV, "4")
        result = NaNProvider().embed(list(texts))

    assert result == [vector_for(text) for text in texts]
    assert server.embed_inputs() == [texts]


def test_knob_on_keeps_the_query_instruction_per_text(clean_nan_env):
    """The parallel arm sends exactly what the sequential arm sends."""
    texts = fixture_texts(250)
    with fake_endpoint() as server:
        _point_at_embedder(clean_nan_env, server)
        clean_nan_env.setenv("NAN_EMBED_INSTRUCTION", "Retrieve the passage")
        clean_nan_env.setenv(EMBED_PARALLEL_ENV, "4")
        NaNProvider().embed(list(texts), role="query")

    expected = [
        [f"Instruct: Retrieve the passage\nQuery: {text}" for text in chunk]
        for chunk in chunked(texts)
    ]
    assert sorted(map(json.dumps, server.embed_bodies())) == sorted(
        map(json.dumps, [{"model": MODEL, "input": c} for c in expected])
    )


# --- (c) Ordering under a fake slow provider --------------------------------


def test_declaration_order_survives_out_of_order_completion(clean_nan_env):
    """The slowest chunk finishes last; the declaration order must not move.

    Chunk 0 is made slow (0.30s), chunk 1 fast (0.05s), chunk 2 middle
    (0.15s): completion order is 1, 2, 0 -- the opposite of declaration order.
    The result must still pair every text with its own vector, and the wall
    time must show the chunks actually ran concurrently (faster than the sum
    of the delays).
    """
    texts = fixture_texts(250)
    delays = {texts[0]: 0.30, texts[CHUNK]: 0.05, texts[2 * CHUNK]: 0.15}
    with fake_endpoint() as server:
        server.delays.update(delays)
        _point_at_embedder(clean_nan_env, server)
        clean_nan_env.setenv(EMBED_PARALLEL_ENV, "3")
        started = time.monotonic()
        result = NaNProvider().embed(list(texts))
        elapsed = time.monotonic() - started

    # Position is identity: text i got vector i, whatever order the chunks
    # finished in.
    assert result == [vector_for(text) for text in texts]
    # The fan-out is real: the three chunks overlap instead of adding up.
    assert elapsed < sum(delays.values()), (
        f"chunks ran sequentially ({elapsed:.3f}s >= {sum(delays.values()):.3f}s)"
    )


def test_a_chunk_failure_propagates_the_first_error_in_declaration_order(
    clean_nan_env,
):
    """Two chunks fail: the smallest chunk index raises, not the fastest."""
    texts = fixture_texts(250)
    with fake_endpoint() as server:
        # Chunk 1 fails with 500, chunk 2 with 418; chunk 0 is fine.
        server.fail_codes.update({texts[CHUNK]: 500, texts[2 * CHUNK]: 418})
        _point_at_embedder(clean_nan_env, server)
        clean_nan_env.setenv(EMBED_PARALLEL_ENV, "3")
        with pytest.raises(Exception) as excinfo:
            NaNProvider().embed(list(texts))

    # Declaration order decides which error propagates: chunk 1 (500), not
    # chunk 2 (418), whatever order they finished in.
    assert "500" in str(excinfo.value)
