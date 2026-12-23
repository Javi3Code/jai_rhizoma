"""Contract probes for keyless local inference (Risk item 3, independent verification).

Pins what the writer's suite leaves open (odd/tasks/local-inference-integration.md,
S2-S3, T2): SmartRetrieval auto-selection for loopback vs remote keyless embed
endpoints, and the validity/credentials-freeness of the local settings example.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT / "src", REPO_ROOT / "tools" / "settings"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from _offline_env import OFFLINE_RETRIEVER_ENV  # noqa: E402

import providers  # noqa: E402
import rhizoma_core as sr  # noqa: E402
import settings_bridge  # noqa: E402
from stores import EmbeddingStore  # noqa: E402

LOOPBACK = "http://127.0.0.1:8082/v1"
REMOTE = "https://embed.remote.example/v1"
EXAMPLE_PATH = REPO_ROOT / "pi" / "rhizoma" / "settings.local.example.json"
BRIDGE = REPO_ROOT / "tools" / "settings" / "settings_bridge.py"

_EXTRA_ENV = (
    "NAN_EMBED_BASE_URL", "NAN_EMBED_MODEL", "NAN_EMBED_API_KEY",
    "NAN_RERANK_BASE_URL", "NAN_RERANK_MODEL", "NAN_RERANK_API_KEY",
    "NAN_BASE_URL", "NAN_API_KEY",
    "JAI_CTX_EMBED_BASE_URL", "JAI_CTX_RERANK_BASE_URL",
    "RHIZOMA_EMBED_BASE_URL", "RHIZOMA_RERANK_BASE_URL",
    "RHIZOMA_LOCAL_ONLY", "JAI_CTX_LOCAL_ONLY",
)


@pytest.fixture(autouse=True)
def clean_provider_env(monkeypatch):
    for name in OFFLINE_RETRIEVER_ENV + _EXTRA_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_loopback_embed_without_key_selects_the_semantic_provider(clean_provider_env):
    """S3: a local installation pointed at the loopback server selects the
    semantic provider even with no credential -- the re-pinned test in
    tests/test_local_only.py documents this half as pinned here."""
    clean_provider_env.setenv("NAN_EMBED_BASE_URL", LOOPBACK)
    retriever = sr.SmartRetrieval(store=EmbeddingStore(cache_path=None))
    assert not isinstance(retriever.provider, providers.KeywordProvider)
    assert retriever._auto_fallback_reason is None


def test_remote_embed_without_key_still_degrades_to_keyword(clean_provider_env):
    """S2: the remote guarantee is unchanged by the keyless-loopback rule."""
    clean_provider_env.setenv("NAN_EMBED_BASE_URL", REMOTE)
    retriever = sr.SmartRetrieval(store=EmbeddingStore(cache_path=None))
    assert isinstance(retriever.provider, providers.KeywordProvider)
    assert retriever._auto_fallback_reason == "no_semantic_provider"


def test_local_example_is_a_valid_credentials_free_profile():
    """T2: the shipped local profile validates against the bridge schema and
    carries no credential; the bridge CLI accepts it and emits no key line."""
    document = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
    assert set(document) <= set(settings_bridge.SCHEMA)
    for key, value in document.items():
        settings_bridge.validate_setting(key, value)
    assert not [key for key in document if settings_bridge.is_forbidden_key(key)]
    result = subprocess.run(
        [sys.executable, str(BRIDGE), str(EXAMPLE_PATH)],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr
    assert not [line for line in result.stdout.splitlines() if "API_KEY" in line]