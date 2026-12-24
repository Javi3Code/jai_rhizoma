"""Keyless local inference: loopback endpoints need no API key, remote ones still do.

Motivation (odd/tasks/local-inference-integration.md, S1-S3): the local omlx
server ("Jai inference") at ``http://127.0.0.1:8082/v1`` serves embeddings and
reranking with **no API key**, but ``NaNProvider._request`` raised
``missing_credential_message`` whenever the capability's key was falsy -- so a
local installation could not use its own loopback server without inventing a
credential. Installations must be able to choose local or remote **per
capability**: local (loopback) works keyless, remote (NaN) still requires the
key exactly as before.

The rules pinned here:

* a keyless call whose ``base_url`` is a loopback endpoint (``is_local_endpoint``:
  ``localhost`` / ``127.0.0.1`` / ``::1`` only) sends the request with **no**
  ``Authorization`` header at all -- never an empty or placeholder one;
* a keyless call to a **remote** base_url still raises the exact
  ``missing_credential_message`` it always raised, for both capabilities;
* ``is_available()`` is True for a loopback embed endpoint with no key and
  False for a remote embed endpoint with no key;
* a stated key still sends ``Authorization: Bearer <key>`` -- the key path is
  untouched by the keyless one.

Every test talks to an in-process stand-in for the HTTP endpoint
(``monkeypatch`` over ``urllib.request.urlopen``, the pattern the existing
provider tests use): no network, and the recorded request headers are the
evidence for the header rules.
"""

import io
import json
import os
import sys

import pytest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"),
)

from _offline_env import OFFLINE_RETRIEVER_ENV  # noqa: E402
from provider_config import missing_credential_message  # noqa: E402
from providers import NaNProvider  # noqa: E402

LOOPBACK = "http://127.0.0.1:8082/v1"
REMOTE = "https://embed.remote.example/v1"
REMOTE_RERANK = "https://rerank.remote.example/v1"
KEY = "sk-test-key-must-appear-in-the-header"

# Extra knobs beyond the shared scrub tuple: the per-capability base URLs and
# models this suite sets, and the local-only guard (off by default, but a host
# environment that turns it on must not decide what these tests resolve).
_EXTRA_ENV = (
    "NAN_EMBED_BASE_URL",
    "NAN_EMBED_MODEL",
    "NAN_EMBED_API_KEY",
    "NAN_RERANK_BASE_URL",
    "NAN_RERANK_MODEL",
    "NAN_RERANK_API_KEY",
    "NAN_BASE_URL",
    "NAN_API_KEY",
    "JAI_CTX_EMBED_BASE_URL",
    "JAI_CTX_RERANK_BASE_URL",
    "RHIZOMA_EMBED_BASE_URL",
    "RHIZOMA_RERANK_BASE_URL",
    "RHIZOMA_LOCAL_ONLY",
    "JAI_CTX_LOCAL_ONLY",
)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _RecordingServer:
    """Stand-in for the endpoint: records each request, answers per path."""

    def __init__(self):
        self.requests = []  # one dict per call: url, headers, body

    def __call__(self, req, timeout=None):
        self.requests.append(
            {
                "url": req.full_url,
                "headers": dict(req.headers),
                "body": json.loads(req.data.decode("utf-8")),
            }
        )
        if req.full_url.endswith("/embeddings"):
            payload = {
                "data": [
                    {"index": i, "embedding": [float(i), 1.0]}
                    for i in range(len(json.loads(req.data.decode("utf-8"))["input"]))
                ]
            }
        elif req.full_url.endswith("/rerank"):
            payload = {
                "results": [
                    {"index": i, "relevance_score": 1.0 / (i + 1)}
                    for i in range(len(json.loads(req.data.decode("utf-8"))["documents"]))
                ]
            }
        else:
            raise AssertionError(f"unexpected endpoint: {req.full_url}")
        return _FakeResponse(json.dumps(payload).encode("utf-8"))


@pytest.fixture
def server(monkeypatch):
    """A recording endpoint plus a scrubbed environment for one test."""
    for name in OFFLINE_RETRIEVER_ENV + _EXTRA_ENV:
        monkeypatch.delenv(name, raising=False)
    fake = _RecordingServer()
    monkeypatch.setattr("urllib.request.urlopen", fake)
    return fake


def _provider(monkeypatch, *, embed_url=None, rerank_url=None,
              embed_key=None, rerank_key=None):
    if embed_url is not None:
        monkeypatch.setenv("NAN_EMBED_BASE_URL", embed_url)
    if rerank_url is not None:
        monkeypatch.setenv("NAN_RERANK_BASE_URL", rerank_url)
    if embed_key is not None:
        monkeypatch.setenv("NAN_EMBED_API_KEY", embed_key)
    if rerank_key is not None:
        monkeypatch.setenv("NAN_RERANK_API_KEY", rerank_key)
    monkeypatch.setenv("NAN_EMBED_MODEL", "Qwen3-Embedding-0.6B-4bit-DWQ")
    monkeypatch.setenv("NAN_RERANK_MODEL", "Qwen3-Reranker-0.6B")
    return NaNProvider()


# --- (a) keyless loopback embed ---------------------------------------------


def test_keyless_loopback_embed_sends_no_authorization_header(server, monkeypatch):
    provider = _provider(monkeypatch, embed_url=LOOPBACK)
    vectors = provider.embed(["deployment guide"])
    assert vectors == [[0.0, 1.0]]
    assert len(server.requests) == 1
    request = server.requests[0]
    assert request["url"] == f"{LOOPBACK}/embeddings"
    assert "Authorization" not in request["headers"]
    assert request["body"]["model"] == "Qwen3-Embedding-0.6B-4bit-DWQ"


# --- (b) keyless loopback rerank ---------------------------------------------


def test_keyless_loopback_rerank_sends_no_authorization_header(server, monkeypatch):
    provider = _provider(monkeypatch, rerank_url=LOOPBACK)
    results = provider.rerank("how does it work", ["doc one", "doc two"])
    assert results == [
        {"index": 0, "score": 1.0},
        {"index": 1, "score": 0.5},
    ]
    assert len(server.requests) == 1
    request = server.requests[0]
    assert request["url"] == f"{LOOPBACK}/rerank"
    assert "Authorization" not in request["headers"]
    assert request["body"]["model"] == "Qwen3-Reranker-0.6B"


# --- (c) remote without a key still raises -----------------------------------


def test_remote_embed_without_key_still_raises_missing_credential(server, monkeypatch):
    provider = _provider(monkeypatch, embed_url=REMOTE)
    with pytest.raises(ValueError) as excinfo:
        provider.embed(["deployment guide"])
    assert str(excinfo.value) == missing_credential_message("embed")
    assert server.requests == []


def test_remote_rerank_without_key_still_raises_missing_credential(server, monkeypatch):
    provider = _provider(monkeypatch, rerank_url=REMOTE_RERANK)
    with pytest.raises(ValueError) as excinfo:
        provider.rerank("how does it work", ["doc one"])
    assert str(excinfo.value) == missing_credential_message("rerank")
    assert server.requests == []


# --- (d)/(e) is_available() --------------------------------------------------


def test_is_available_true_for_loopback_embed_without_key(server, monkeypatch):
    provider = _provider(monkeypatch, embed_url=LOOPBACK)
    assert provider.is_available() is True


def test_is_available_false_for_remote_embed_without_key(server, monkeypatch):
    provider = _provider(monkeypatch, embed_url=REMOTE)
    assert provider.is_available() is False


# --- (f) the key path is unchanged -------------------------------------------


def test_stated_key_still_sends_authorization_header(server, monkeypatch):
    provider = _provider(monkeypatch, embed_url=LOOPBACK, embed_key=KEY)
    provider.embed(["deployment guide"])
    assert len(server.requests) == 1
    assert server.requests[0]["headers"]["Authorization"] == f"Bearer {KEY}"


def test_stated_key_still_sends_authorization_header_for_rerank(server, monkeypatch):
    provider = _provider(monkeypatch, rerank_url=LOOPBACK, rerank_key=KEY)
    provider.rerank("how does it work", ["doc one"])
    assert len(server.requests) == 1
    assert server.requests[0]["headers"]["Authorization"] == f"Bearer {KEY}"
