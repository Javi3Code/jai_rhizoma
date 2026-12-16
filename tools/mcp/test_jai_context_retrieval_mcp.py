"""End-to-end check of the stdio MCP server, hermetic by construction.

Why the child environment is scrubbed -- do not undo it:
this suite used to hand the server the developer's own environment. With a real
``NAN_API_KEY`` exported, running it performed **live** rerank calls and
persisted the scores into the real state directory
(``~/.engram/smart-retrieval/rerank.json``, beside ``embeddings.json``): a test
that spends quota and writes, outside the worktree, into state that outlives it.
So the server gets a scrubbed environment instead -- every ``NAN_*``, ``JAI_CTX_*``
and ``OPENAI_*`` variable dropped (no credential, no endpoint, no cache path, no
tool switch), the
provider pinned to ``keyword`` so provider selection is deterministic, and both
caches pointed at ``-`` so not one byte reaches the disk. A test that wants a
live call must opt in explicitly with ``run_suite(harness_env(extra={...}))``.
``test_harness_is_hermetic`` is what keeps this true.
"""

import subprocess
import json
import sys
import os
import tempfile
import threading
import traceback
import unittest.mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Everything that could let the developer's shell change what this suite does:
# a credential, an endpoint, a model or cache-path override, or a tool switch left
# exported. Scrubbed by prefix, so a new knob cannot silently reintroduce the
# leak. `JAI_CTX_` is scrubbed too: it is the generic family (src/provider_config.py)
# and it *wins* over the legacy `NAN_*` value pinned below, so leaving it in the
# child environment would let `JAI_CTX_PROVIDER=nan` plus a real embed key turn
# this hermetic suite into a live one.
SCRUBBED_PREFIXES = ("NAN_", "JAI_CTX_", "OPENAI_")


def harness_env(extra=None):
    """The environment the suite gives the server: no credential, no disk.

    ``NAN_CACHE_PATH`` and ``NAN_RERANK_CACHE_PATH`` both get ``-`` on purpose.
    One is not enough: the rerank cache defaults to the embedding cache's
    directory, so leaving either unset lets the suite write into the state
    directory the user's live configuration points at.

    ``extra`` is the explicit opt-in for a test that really wants a live call.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(SCRUBBED_PREFIXES)
    }
    env.update(
        {
            "NAN_PROVIDER": "keyword",
            "NAN_CACHE_PATH": "-",
            "NAN_RERANK_CACHE_PATH": "-",
            "NAN_USE_ENGRAM_CANDIDATES": "false",
            "NAN_TELEMETRY_MODE": "test",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    env.update(extra or {})
    return env


class StdioServer:
    """One server process driven over stdio, the way a client drives it.

    Extracted from `run_suite` so a test that needs a different environment (a
    disabled tool, say) drives the same transport instead of a copy of it.
    """

    def __init__(self, env=None):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        server_script = os.path.join(current_dir, "jai_context_retrieval_mcp.py")
        env = harness_env() if env is None else env
        env["NAN_TELEMETRY_MODE"] = "test"
        self.process = subprocess.Popen(
            [sys.executable, server_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1, # line buffered
            env=env,
        )

    def send(self, request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()

        # Read response
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise EOFError("Server closed stdout")
            try:
                resp = json.loads(line)
            except json.JSONDecodeError:
                continue # Skip non-JSON lines if any
            if resp.get("id") == request.get("id"):
                return resp

    def stop(self):
        self.process.stdin.close()
        self.process.terminate()
        self.process.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
        return False


def run_suite(env=None):
    try:
        with StdioServer(env) as server:
            send_request = server.send

            # 1. Initialize
            init_req = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
            init_resp = send_request(init_req)
            assert init_resp["id"] == 1
            assert "result" in init_resp
            print("PASSED: initialize")

            # 2. List tools
            list_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
            list_resp = send_request(list_req)
            assert list_resp["id"] == 2
            assert len(list_resp["result"]["tools"]) == 3
            print("PASSED: tools/list")

            # 3. Call smart_search (with keyword_results to avoid Engram dependencies in test)
            search_req = {
                "jsonrpc": "2.0", 
                "id": 3, 
                "method": "tools/call", 
                "params": {
                    "name": "smart_search",
                    "arguments": {
                        "query": "test query",
                        "top_k": 1,
                        "keyword_results": [{"id": 1, "content": "test content", "keyword_score": 0.5}]
                    }
                }
            }
            search_resp = send_request(search_req)
            assert search_resp["id"] == 3
            # The harness pins NAN_PROVIDER=keyword and carries no credential, so the
            # keyword provider answers and no semantic call is attempted.
            assert "result" in search_resp
            assert "content" in search_resp["result"]
            print("PASSED: smart_search (keyword fallback)")

            # 4. Call find_related
            rel_req = {
                "jsonrpc": "2.0", 
                "id": 4, 
                "method": "tools/call", 
                "params": {
                    "name": "find_related",
                    "arguments": {
                        "obs_id": 1,
                        "content": "test content",
                        "corpus": [{"id": 1, "content": "test content"}, {"id": 2, "content": "other content"}],
                        "top_k": 1
                    }
                }
            }
            # Note: the harness gives the server no credential, so the keyword
            # provider answers and the call must not fail; that is what is asserted.
            rel_resp = send_request(rel_req)
            assert rel_resp["id"] == 4
            assert "result" in rel_resp
            print("PASSED: find_related")

            # 5. Call build_context (T15 / S6). The hermetic env carries no
            # candidate pool and the keyword provider, so the honest answer is
            # an empty bundle -- the serialization shape is what this pins.
            ctx_req = {
                "jsonrpc": "2.0", 
                "id": 5, 
                "method": "tools/call", 
                "params": {
                    "name": "build_context",
                    "arguments": {"query": "test query", "max_tokens": 100}
                }
            }
            ctx_resp = send_request(ctx_req)
            assert ctx_resp["id"] == 5
            assert "result" in ctx_resp
            bundle = json.loads(ctx_resp["result"]["content"][0]["text"])
            assert set(bundle) == {"text", "items", "dropped", "tokens_used", "max_tokens"}
            assert bundle["items"] == []
            assert bundle["tokens_used"] == 0
            assert bundle["max_tokens"] == 100
            print("PASSED: build_context")

            # 6. Test error handling (missing parameter)
            err_req = {
                "jsonrpc": "2.0", 
                "id": 6, 
                "method": "tools/call", 
                "params": {
                    "name": "smart_search",
                    "arguments": {} # missing query
                }
            }
            err_resp = send_request(err_req)
            assert err_resp["id"] == 6
            assert "error" in err_resp
            print("PASSED: error handling (missing param)")

    except Exception as e:
        print(f"FAILED: {e}")
        traceback.print_exc()
        raise


def test_mcp():
    run_suite()


def test_a_disabled_tool_is_neither_listed_nor_callable():
    """The other half of the same transport: a tool switched off is not published,
    and calling it anyway is refused with a message naming the switch."""
    env = harness_env(extra={"JAI_CTX_ENABLE_SMART_SEARCH": "false"})
    with StdioServer(env) as server:
        server.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        listing = server.send(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        )
        # ``build_context`` (T15) has no switch, so disabling smart_search leaves
        # find_related and build_context published.
        assert [tool["name"] for tool in listing["result"]["tools"]] == ["find_related", "build_context"]
        refusal = server.send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "smart_search", "arguments": {"query": "test query"}},
            }
        )
    assert "result" not in refusal
    assert refusal["error"]["code"] == -32603
    assert "JAI_CTX_ENABLE_SMART_SEARCH" in refusal["error"]["message"]
    assert "disabled" in refusal["error"]["message"]


class _RecordingEndpoint:
    """A local OpenAI-compatible endpoint that records what reaches it.

    It answers both ``/v1/embeddings`` and ``/v1/rerank`` so that a run which
    *does* reach it finishes instead of failing: the point is to observe the
    request, not to dress a leak up as a network error. Loopback only and
    closed on exit, so no test here touches the network.
    """

    def __init__(self):
        self.requests = []
        recorded = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw or b"{}")
                recorded.append({"path": self.path, "body": body})
                if self.path.endswith("/embeddings"):
                    payload = {
                        "data": [
                            {"index": i, "embedding": [float(len(text)), 1.0]}
                            for i, text in enumerate(body.get("input", []))
                        ]
                    }
                elif self.path.endswith("/rerank"):
                    payload = {
                        "results": [
                            {"index": i, "relevance_score": 1.0 / (i + 1)}
                            for i in range(len(body.get("documents", [])))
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

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=10)
        return False


def files_under(root):
    return [
        os.path.join(dirpath, name)
        for dirpath, _dirnames, filenames in os.walk(root)
        for name in filenames
    ]


def test_harness_is_hermetic():
    """The suite makes no request and writes nothing into the state directory.

    The shell is hostile on purpose: a credential plus a local endpoint that
    answers like a real one, and a temporary ``HOME`` so a leak is visible here
    instead of landing in the developer's real ``~/.engram/smart-retrieval/``.

    Before the harness scrubbed the child environment, exactly this run
    selected the semantic provider, spent four live requests and left
    ``embeddings.json`` and ``rerank.json`` in that state directory. Both
    assertions below are what the scrub is for, so a failure here means the
    leak is back.
    """
    with _RecordingEndpoint() as endpoint, tempfile.TemporaryDirectory() as home:
        hostile = {
            "HOME": home,
            "NAN_API_KEY": "sk-not-a-real-key",
            "NAN_BASE_URL": endpoint.base_url,
            "NAN_TIMEOUT": "5",
            "NAN_MAX_RETRIES": "0",
        }
        with unittest.mock.patch.dict(os.environ, hostile):
            run_suite()

        assert endpoint.requests == [], (
            "the harness made live request(s): "
            f"{[record['path'] for record in endpoint.requests]}"
        )
        assert files_under(home) == [], (
            "the harness wrote into the state directory: " f"{files_under(home)}"
        )


# ---------------------------------------------------------------------------
# T2 (audit S3): the optional `scope` filter parameter. Published as an
# optional object in both input schemas, forwarded through handle_call, and an
# unknown kind/visibility is rejected through the same JSON-RPC error path the
# handlers already use for a missing parameter.
# ---------------------------------------------------------------------------


def test_scope_is_published_as_an_optional_object_and_filters_results():
    """tools/list carries the optional scope object, and a call with one only
    returns the candidates the scope keeps."""
    with StdioServer() as server:
        server.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        listing = server.send(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        )
        by_name = {tool["name"]: tool for tool in listing["result"]["tools"]}
        for name in ("smart_search", "find_related"):
            schema = by_name[name]["inputSchema"]
            assert schema["properties"]["scope"] == {"type": "object"}
            assert "scope" not in schema["required"]

        resp = server.send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "smart_search",
                    "arguments": {
                        "query": "test query",
                        "top_k": 10,
                        "keyword_results": [
                            {"id": 1, "content": "coder note",
                             "keyword_score": 0.5,
                             "scope": {"agent": "coder"}},
                            {"id": 2, "content": "research note",
                             "keyword_score": 0.5,
                             "scope": {"agent": "researcher"}},
                        ],
                        "scope": {"agent": "coder"},
                    },
                },
            }
        )
    assert resp["id"] == 3
    results = json.loads(resp["result"]["content"][0]["text"])
    assert [r["id"] for r in results] == [1]


def test_an_unknown_scope_value_is_rejected_through_the_error_path():
    """A scope with an unknown kind never reaches a read: the call fails with
    the same JSON-RPC error shape a missing parameter already produces."""
    with StdioServer() as server:
        server.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        resp = server.send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "smart_search",
                    "arguments": {
                        "query": "test query",
                        "keyword_results": [
                            {"id": 1, "content": "note", "keyword_score": 0.5}
                        ],
                        "scope": {"kind": "banana"},
                    },
                },
            }
        )
    assert resp["id"] == 2
    assert "result" not in resp
    assert resp["error"]["code"] == -32603
    assert "unknown scope kind" in resp["error"]["message"]
    assert "banana" in resp["error"]["message"]


def test_build_context_rejects_invalid_inputs_through_the_error_path():
    """The T15 contract: a missing, non-positive or non-integer ``max_tokens``
    and an unknown scope kind are refused through the same JSON-RPC error path
    the existing handlers use, before any read."""
    cases = [
        {"query": "q"},  # missing max_tokens
        {"query": "q", "max_tokens": 0},
        {"query": "q", "max_tokens": "abc"},
        {"query": "q", "max_tokens": True},
    ]
    with StdioServer() as server:
        server.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        for next_id, arguments in enumerate(cases, start=2):
            resp = server.send(
                {
                    "jsonrpc": "2.0",
                    "id": next_id,
                    "method": "tools/call",
                    "params": {"name": "build_context", "arguments": arguments},
                }
            )
            assert resp["id"] == next_id
            assert "result" not in resp
            assert resp["error"]["code"] == -32603
            assert "max_tokens" in resp["error"]["message"]
            assert "positive integer" in resp["error"]["message"]
        scope_resp = server.send(
            {
                "jsonrpc": "2.0",
                "id": len(cases) + 2,
                "method": "tools/call",
                "params": {
                    "name": "build_context",
                    "arguments": {
                        "query": "q",
                        "max_tokens": 10,
                        "scope": {"kind": "banana"},
                    },
                },
            }
        )
    assert "result" not in scope_resp
    assert scope_resp["error"]["code"] == -32603
    assert "unknown scope kind" in scope_resp["error"]["message"]
    assert "banana" in scope_resp["error"]["message"]


if __name__ == "__main__":
    test_mcp()
