"""The provider layer is not tied to one vendor (T1, S3/S4/S5).

S3: nothing about this module assumes NAN. S4: the embedding and rerank models
come from wherever they are configured -- any OpenAI-compatible endpoint, any
model id, any credential -- resolved per capability. S5: every value that
already existed keeps its name, its default and its fingerprint, so what Gentle
Shell runs today resolves byte-identically through the new layer.

The resolution contract is one chain per field, first match wins:

    explicit constructor argument  >  ``RHIZOMA_*``  >  ``JAI_CTX_*``  >  legacy ``NAN_*``  >  default

The legacy half is not a compatibility shim to be removed later: it is what
keeps an existing install's environment working after the rename, and these
tests pin it field by field.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (REPO_ROOT / "src", REPO_ROOT / "tools" / "mcp"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import provider_config  # noqa: E402
import providers  # noqa: E402
import rhizoma_core as sr  # noqa: E402
import rhizoma.surfaces.telemetry as telemetry  # noqa: E402

SETTINGS_DIR = REPO_ROOT / "tools" / "settings"
SETTINGS_BRIDGE = SETTINGS_DIR / "settings_bridge.py"

# Every variable either family may read. The host environment must never decide
# what these tests resolve, and a stale value in a developer's shell would
# otherwise hide a broken chain.
PROVIDER_VARS = (
    "RHIZOMA_PROVIDER",
    "RHIZOMA_STRICT",
    "RHIZOMA_EMBED_BASE_URL",
    "RHIZOMA_EMBED_API_KEY",
    "RHIZOMA_EMBED_MODEL",
    "RHIZOMA_RERANK_BASE_URL",
    "RHIZOMA_RERANK_API_KEY",
    "RHIZOMA_RERANK_MODEL",
    "RHIZOMA_TIMEOUT",
    "RHIZOMA_MAX_RETRIES",
    "RHIZOMA_MAX_RETRY_WAIT",
    "JAI_CTX_PROVIDER",
    "JAI_CTX_STRICT",
    "JAI_CTX_EMBED_BASE_URL",
    "JAI_CTX_EMBED_API_KEY",
    "JAI_CTX_EMBED_MODEL",
    "JAI_CTX_RERANK_BASE_URL",
    "JAI_CTX_RERANK_API_KEY",
    "JAI_CTX_RERANK_MODEL",
    "JAI_CTX_TIMEOUT",
    "JAI_CTX_MAX_RETRIES",
    "JAI_CTX_MAX_RETRY_WAIT",
    "NAN_PROVIDER",
    "NAN_STRICT",
    "NAN_BASE_URL",
    "NAN_API_KEY",
    "NAN_EMBED_BASE_URL",
    "NAN_EMBED_API_KEY",
    "NAN_EMBED_MODEL",
    "NAN_RERANK_BASE_URL",
    "NAN_RERANK_API_KEY",
    "NAN_RERANK_MODEL",
    "NAN_TIMEOUT",
    "NAN_MAX_RETRIES",
    "NAN_MAX_RETRY_WAIT",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)

CANDIDATES = [
    {"id": 1, "keyword_score": 3.0, "content": "worktree cleanup notes"},
    {"id": 2, "keyword_score": 1.0, "content": "release checklist"},
]


@pytest.fixture(autouse=True)
def clean_provider_env(monkeypatch):
    """Nothing from the host, from either naming family, reaches these tests."""
    for name in PROVIDER_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# --- resolution chains -----------------------------------------------------


def test_legacy_env_resolves_both_capabilities(clean_provider_env):
    """The configuration an install has today still means the same thing."""
    clean_provider_env.setenv("NAN_BASE_URL", "http://127.0.0.1:8000/v1")
    clean_provider_env.setenv("NAN_API_KEY", "sk-legacy")

    config = provider_config.resolve_provider_config()

    assert config.embed_base_url == "http://127.0.0.1:8000/v1"
    assert config.rerank_base_url == "http://127.0.0.1:8000/v1"
    assert config.embed_api_key == "sk-legacy"
    assert config.rerank_api_key == "sk-legacy"
    assert config.embed_model == "qwen3-embedding"
    assert config.rerank_model == "rerank"
    assert (config.timeout, config.max_retries, config.max_retry_wait) == (30, 2, 5)


def test_legacy_split_capabilities_resolve_independently(clean_provider_env):
    """Per-capability legacy variables win over the shared legacy pair."""
    clean_provider_env.setenv("NAN_BASE_URL", "http://127.0.0.1:1/v1")
    clean_provider_env.setenv("NAN_API_KEY", "sk-shared")
    clean_provider_env.setenv("NAN_EMBED_BASE_URL", "http://127.0.0.1:8000/v1")
    clean_provider_env.setenv("NAN_EMBED_API_KEY", "embed-key")
    clean_provider_env.setenv("NAN_EMBED_MODEL", "local-embedding")
    clean_provider_env.setenv("NAN_RERANK_BASE_URL", "https://rerank.example/v1")
    clean_provider_env.setenv("NAN_RERANK_API_KEY", "rerank-key")
    clean_provider_env.setenv("NAN_RERANK_MODEL", "nan-reranker")
    clean_provider_env.setenv("NAN_TIMEOUT", "7")
    clean_provider_env.setenv("NAN_MAX_RETRIES", "0")
    clean_provider_env.setenv("NAN_MAX_RETRY_WAIT", "1.5")

    config = provider_config.resolve_provider_config()

    assert config.embed_base_url == "http://127.0.0.1:8000/v1"
    assert config.embed_api_key == "embed-key"
    assert config.embed_model == "local-embedding"
    assert config.rerank_base_url == "https://rerank.example/v1"
    assert config.rerank_api_key == "rerank-key"
    assert config.rerank_model == "nan-reranker"
    assert (config.timeout, config.max_retries, config.max_retry_wait) == (7, 0, 1.5)


def test_generic_keys_override_legacy(clean_provider_env):
    """``JAI_CTX_*`` wins, field by field, with the legacy value still present."""
    clean_provider_env.setenv("NAN_BASE_URL", "http://127.0.0.1:1/v1")
    clean_provider_env.setenv("NAN_API_KEY", "sk-legacy")
    clean_provider_env.setenv("NAN_EMBED_MODEL", "legacy-embed")
    clean_provider_env.setenv("NAN_TIMEOUT", "60")

    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "https://embed.example/v1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-generic-embed")
    clean_provider_env.setenv("JAI_CTX_EMBED_MODEL", "any-embedding-model")
    clean_provider_env.setenv("JAI_CTX_RERANK_BASE_URL", "https://rerank.example/v1")
    clean_provider_env.setenv("JAI_CTX_RERANK_API_KEY", "sk-generic-rerank")
    clean_provider_env.setenv("JAI_CTX_RERANK_MODEL", "any-rerank-model")
    clean_provider_env.setenv("JAI_CTX_TIMEOUT", "9")
    clean_provider_env.setenv("JAI_CTX_MAX_RETRIES", "4")
    clean_provider_env.setenv("JAI_CTX_MAX_RETRY_WAIT", "0.5")

    config = provider_config.resolve_provider_config()

    assert config.embed_base_url == "https://embed.example/v1"
    assert config.embed_api_key == "sk-generic-embed"
    assert config.embed_model == "any-embedding-model"
    assert config.rerank_base_url == "https://rerank.example/v1"
    assert config.rerank_api_key == "sk-generic-rerank"
    assert config.rerank_model == "any-rerank-model"
    assert (config.timeout, config.max_retries, config.max_retry_wait) == (9, 4, 0.5)


def test_rhizoma_keys_win_over_generic_and_legacy(clean_provider_env):
    """``RHIZOMA_*`` is the head of the chain, field by field (T1, S1).

    With all three families present the Rhizoma value resolves; with only the
    generic family present the generic one still does (the next test), so the
    new head adds a link and breaks no existing install.
    """
    clean_provider_env.setenv("NAN_BASE_URL", "http://127.0.0.1:1/v1")
    clean_provider_env.setenv("NAN_API_KEY", "sk-legacy")
    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "https://generic.example/v1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-generic")
    clean_provider_env.setenv("JAI_CTX_TIMEOUT", "9")

    clean_provider_env.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8000/v1")
    clean_provider_env.setenv("RHIZOMA_EMBED_API_KEY", "sk-rhizoma-embed")
    clean_provider_env.setenv("RHIZOMA_TIMEOUT", "7")

    config = provider_config.resolve_provider_config()

    assert config.embed_base_url == "http://127.0.0.1:8000/v1"
    assert config.embed_api_key == "sk-rhizoma-embed"
    assert config.timeout == 7.0


def test_jai_ctx_family_still_wins_over_legacy_when_rhizoma_is_absent(
    clean_provider_env,
):
    """S4: an existing ``JAI_CTX_*`` install keeps resolving unchanged when no
    ``RHIZOMA_*`` variable is set."""
    clean_provider_env.setenv("NAN_EMBED_BASE_URL", "http://127.0.0.1:1/v1")
    clean_provider_env.setenv("NAN_API_KEY", "sk-legacy")
    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "https://generic.example/v1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-generic")

    config = provider_config.resolve_provider_config()

    assert config.embed_base_url == "https://generic.example/v1"
    assert config.embed_api_key == "sk-generic"


def test_rerank_falls_back_to_the_shared_legacy_url_not_the_generic_one(
    clean_provider_env,
):
    """The chains are per field: a generic embed URL does not move rerank."""
    clean_provider_env.setenv("NAN_BASE_URL", "http://127.0.0.1:8000/v1")
    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "https://embed.example/v1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-embed")

    config = provider_config.resolve_provider_config()

    assert config.embed_base_url == "https://embed.example/v1"
    assert config.rerank_base_url == "http://127.0.0.1:8000/v1"
    # A generic embed credential does not become the rerank credential.
    assert config.rerank_api_key is None


def test_explicit_arguments_override_every_family(clean_provider_env):
    """Constructor arguments are the last word, exactly as they are documented."""
    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "https://embed.example/v1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-generic")
    clean_provider_env.setenv("NAN_BASE_URL", "http://127.0.0.1:1/v1")
    clean_provider_env.setenv("JAI_CTX_TIMEOUT", "9")

    config = provider_config.resolve_provider_config(
        explicit={
            "embed_base_url": "https://explicit.example/v1",
            "embed_api_key": "sk-explicit",
            "embed_model": "explicit-embed",
            "rerank_api_key": "sk-explicit-rerank",
            "timeout": 3,
        }
    )

    assert config.embed_base_url == "https://explicit.example/v1"
    assert config.embed_api_key == "sk-explicit"
    assert config.embed_model == "explicit-embed"
    assert config.rerank_api_key == "sk-explicit-rerank"
    assert config.timeout == 3
    # An explicit ``None`` is "not stated", never "override with nothing".
    assert config.rerank_base_url == "http://127.0.0.1:1/v1"


def test_an_explicit_shared_key_feeds_both_capabilities(clean_provider_env):
    """``NaNProvider(api_key=...)`` is one credential for both halves, as before.

    The capability split must not turn the shared constructor argument into an
    embed-only credential: an embed-only instance is selected, then fails on the
    first rerank with "no credential for rerank", which is a regression against
    every existing caller that passes one key.
    """
    config = provider_config.resolve_provider_config(
        explicit={"api_key": "sk-shared-explicit"}
    )
    assert config.embed_api_key == "sk-shared-explicit"
    assert config.rerank_api_key == "sk-shared-explicit"

    provider = providers.NaNProvider(api_key="sk-shared-explicit")
    assert provider.embed_api_key == "sk-shared-explicit"
    assert provider.rerank_api_key == "sk-shared-explicit"
    assert provider.is_available() is True
    # Still no secret in the cache identity.
    assert "sk-shared-explicit" not in provider.fingerprint()
    assert "sk-shared-explicit" not in provider.rerank_fingerprint()


def test_an_explicit_per_capability_key_wins_over_the_shared_one(
    clean_provider_env,
):
    """One key for both by default, two keys when the caller states two."""
    config = provider_config.resolve_provider_config(
        explicit={
            "api_key": "sk-shared-explicit",
            "embed_api_key": "sk-embed-explicit",
            "rerank_api_key": "sk-rerank-explicit",
        }
    )

    assert config.embed_api_key == "sk-embed-explicit"
    assert config.rerank_api_key == "sk-rerank-explicit"


def test_a_blank_explicit_key_falls_back_to_the_environment(clean_provider_env):
    """An empty or whitespace-only argument is not a credential, it is no argument.

    Callers build ``NaNProvider(api_key=os.environ.get(...))`` in one line, so a
    blank value has always meant "use the environment". Treating it as a stated
    key would make the provider unavailable and drop the whole semantic layer to
    the keyword fallback without a word.
    """
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-env-embed")
    clean_provider_env.setenv("NAN_RERANK_API_KEY", "sk-env-rerank")

    for blank in ("", "   "):
        provider = providers.NaNProvider(api_key=blank)
        assert provider.embed_api_key == "sk-env-embed", repr(blank)
        assert provider.rerank_api_key == "sk-env-rerank", repr(blank)
        assert provider.is_available() is True

        config = provider_config.resolve_provider_config(
            explicit={"embed_api_key": blank, "rerank_api_key": blank}
        )
        assert config.embed_api_key == "sk-env-embed", repr(blank)
        assert config.rerank_api_key == "sk-env-rerank", repr(blank)


def test_a_blank_shared_explicit_key_does_not_block_the_shared_env_key(
    clean_provider_env,
):
    """The historical one-key configuration still works with a blank argument."""
    clean_provider_env.setenv("NAN_API_KEY", "sk-env-shared")

    provider = providers.NaNProvider(api_key="")

    assert provider.embed_api_key == "sk-env-shared"
    assert provider.rerank_api_key == "sk-env-shared"
    assert provider.is_available() is True


def test_a_blank_environment_value_is_still_unset(clean_provider_env):
    """The counterpart rule, unchanged: blank in the environment means not set."""
    config = provider_config.resolve_provider_config(
        environ={
            "JAI_CTX_EMBED_API_KEY": "",
            "NAN_EMBED_API_KEY": "   ",
            "NAN_API_KEY": "",
            "JAI_CTX_RERANK_API_KEY": " ",
            "NAN_RERANK_API_KEY": "",
        }
    )

    assert config.embed_api_key is None
    assert config.rerank_api_key is None
    assert providers.NaNProvider().is_available() is False


def test_unset_environment_is_todays_default(clean_provider_env):
    """No variable at all is the configuration shipped today, value for value."""
    config = provider_config.resolve_provider_config()

    assert config.embed_base_url == "https://api.nan.builders/v1"
    assert config.rerank_base_url == "https://api.nan.builders/v1"
    assert config.embed_api_key is None
    assert config.rerank_api_key is None
    assert config.embed_model == "qwen3-embedding"
    assert config.rerank_model == "rerank"
    assert (config.timeout, config.max_retries, config.max_retry_wait) == (30, 2, 5)


def test_a_trailing_slash_never_reaches_the_request(clean_provider_env):
    """The endpoint is normalised once, so the fingerprint cannot grow a slash."""
    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "https://embed.example/v1/")
    clean_provider_env.setenv("JAI_CTX_RERANK_BASE_URL", "https://rerank.example/v1//")

    config = provider_config.resolve_provider_config()

    assert config.embed_base_url == "https://embed.example/v1"
    assert config.rerank_base_url == "https://rerank.example/v1"


def test_a_non_numeric_policy_value_names_the_variable_it_read(clean_provider_env):
    """A typo in a number is a configuration error, and it says which one."""
    clean_provider_env.setenv("JAI_CTX_MAX_RETRIES", "two")

    with pytest.raises(ValueError) as excinfo:
        provider_config.resolve_provider_config()

    assert "JAI_CTX_MAX_RETRIES" in str(excinfo.value)


# --- secrets never travel in a log line ------------------------------------


def test_repr_and_redacted_form_mask_every_credential(clean_provider_env):
    """A logged config must name its shape without quoting a key."""
    config = provider_config.ProviderConfig(
        embed_base_url="https://embed.example/v1",
        embed_api_key="sk-embed-secret-value",
        embed_model="any-embedding-model",
        rerank_base_url="https://rerank.example/v1",
        rerank_api_key="sk-rerank-secret-value",
        rerank_model="any-rerank-model",
    )

    for rendered in (repr(config), str(config), json.dumps(config.redacted())):
        assert "sk-embed-secret-value" not in rendered
        assert "sk-rerank-secret-value" not in rendered
        assert rendered.count(provider_config.MASKED_VALUE) == 2
        # The non-secret half is still readable: this is a log line, not a wall.
        assert "https://embed.example/v1" in rendered
        assert "any-embedding-model" in rendered


def test_an_unset_credential_is_reported_as_unset_not_masked(clean_provider_env):
    """``None`` and ``***`` are different facts and must not be conflated."""
    config = provider_config.resolve_provider_config()

    assert config.redacted()["embed_api_key"] is None
    assert provider_config.MASKED_VALUE not in repr(config)


# --- fingerprints ---------------------------------------------------------


def test_fingerprints_exclude_credentials(clean_provider_env):
    """The cache identity is the vector space, never the secret that paid for it."""
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-first")
    clean_provider_env.setenv("JAI_CTX_RERANK_API_KEY", "sk-first-rerank")
    first = providers.NaNProvider()

    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-second")
    clean_provider_env.setenv("JAI_CTX_RERANK_API_KEY", "sk-second-rerank")
    second = providers.NaNProvider()

    assert first.fingerprint() == second.fingerprint()
    assert first.rerank_fingerprint() == second.rerank_fingerprint()
    assert "sk-first" not in first.fingerprint()
    assert "sk-first" not in first.rerank_fingerprint()


def test_fingerprints_move_only_with_endpoint_or_model(clean_provider_env):
    """Embed identity follows embed settings; rerank identity follows rerank."""
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-embed")
    base = providers.NaNProvider()

    clean_provider_env.setenv("JAI_CTX_RERANK_BASE_URL", "https://elsewhere.example/v1")
    moved_rerank = providers.NaNProvider()

    assert moved_rerank.fingerprint() == base.fingerprint()
    assert moved_rerank.rerank_fingerprint() != base.rerank_fingerprint()

    clean_provider_env.setenv("JAI_CTX_EMBED_MODEL", "another-embedding-model")
    moved_embed = providers.NaNProvider()

    assert moved_embed.fingerprint() != base.fingerprint()
    assert (
        moved_embed.rerank_fingerprint() == moved_rerank.rerank_fingerprint()
    ), "an embedding knob reached the rerank identity"


def test_the_legacy_default_fingerprint_is_byte_identical(clean_provider_env):
    """The exact string the shipped cache is keyed by today."""
    clean_provider_env.setenv("NAN_API_KEY", "sk-legacy")

    provider = providers.NaNProvider()

    assert provider.fingerprint() == "nan:qwen3-embedding:https://api.nan.builders/v1"
    assert provider.rerank_fingerprint() == "nan:rerank:https://api.nan.builders/v1"
    assert provider.name() == "nan"


# --- provider name and registry -------------------------------------------


def test_the_three_shipped_providers_are_registered_under_their_own_names():
    """Registration must not rename what callers already ask for."""
    assert {"nan", "keyword", "openai"} <= set(provider_config.PROVIDER_REGISTRY)
    assert provider_config.PROVIDER_REGISTRY["nan"] is providers.NaNProvider
    assert provider_config.PROVIDER_REGISTRY["keyword"] is providers.KeywordProvider
    assert provider_config.PROVIDER_REGISTRY["openai"] is providers.OpenAIProvider


def test_provider_name_prefers_the_generic_key(clean_provider_env):
    """``JAI_CTX_PROVIDER`` replaces ``NAN_PROVIDER``; both keep working."""
    assert provider_config.resolve_provider_name() == "auto"

    clean_provider_env.setenv("NAN_PROVIDER", "keyword")
    assert provider_config.resolve_provider_name() == "keyword"

    clean_provider_env.setenv("JAI_CTX_PROVIDER", "nan")
    assert provider_config.resolve_provider_name() == "nan"


def test_an_unknown_provider_name_raises(clean_provider_env):
    """A typo is a configuration error, never a silent fall back to auto."""
    clean_provider_env.setenv("JAI_CTX_PROVIDER", "not-a-provider")

    with pytest.raises(ValueError) as excinfo:
        provider_config.resolve_provider_name()

    assert "not-a-provider" in str(excinfo.value)


def test_a_registered_provider_name_appears_in_telemetry(clean_provider_env):
    """A provider added through the registry is a first-class name in the log."""
    class NamedProvider(providers.KeywordProvider):
        """A provider whose registered name is also what telemetry records."""

        def name(self) -> str:
            return "custom-echo"

    provider_config.register_provider("custom-echo", NamedProvider, replace=True)
    try:
        assert provider_config.resolve_provider_name({"JAI_CTX_PROVIDER": "custom-echo"}) == (
            "custom-echo"
        )
        retriever = sr.SmartRetrieval(
            provider=provider_config.PROVIDER_REGISTRY["custom-echo"]()
        )
        assert isinstance(retriever.provider, NamedProvider)
        results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))
    finally:
        provider_config.PROVIDER_REGISTRY.pop("custom-echo", None)

    assert {result["provider"] for result in results} == {"custom-echo"}
    event = telemetry.event_fields(
        "smart_search",
        results,
        provider=results[0]["provider"],
        latency_ms=1.0,
    )
    assert event["provider"] == "custom-echo"


def test_registering_the_same_name_twice_raises_unless_replaced(clean_provider_env):
    """One name, one factory: a silent second registration hides a real conflict."""
    provider_config.register_provider("custom-once", providers.KeywordProvider, replace=True)
    try:
        with pytest.raises(ValueError):
            provider_config.register_provider("custom-once", providers.KeywordProvider)
        provider_config.register_provider(
            "custom-once", providers.NaNProvider, replace=True
        )
        assert provider_config.PROVIDER_REGISTRY["custom-once"] is providers.NaNProvider
    finally:
        provider_config.PROVIDER_REGISTRY.pop("custom-once", None)


# --- no credential: the keyword fallback, with its reason ------------------


def test_no_credential_falls_back_to_keyword_with_a_reason(clean_provider_env):
    """S5: losing the semantic provider stays visible, and nothing raises."""
    retriever = sr.SmartRetrieval()

    assert isinstance(retriever.provider, providers.KeywordProvider)
    assert retriever._auto_fallback_reason == "no_semantic_provider"

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["tier"] for result in results] == ["keyword", "keyword"]
    assert {result["degraded_reason"] for result in results} == {
        "no_semantic_provider"
    }
    assert [result["id"] for result in results] == [1, 2], "keyword order is untouched"


def test_a_generic_credential_alone_is_enough_to_select_the_provider(
    clean_provider_env,
):
    """The generic key enables the semantic path with no legacy variable set."""
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-generic")

    retriever = sr.SmartRetrieval()

    assert isinstance(retriever.provider, providers.NaNProvider)
    assert retriever._auto_fallback_reason is None
    assert retriever.provider.fingerprint() == (
        "nan:qwen3-embedding:https://api.nan.builders/v1"
    )


# --- the transport's probe is derived from the same config -----------------


def test_the_provider_probe_is_derived_from_the_resolved_config(clean_provider_env):
    """Detection cannot drift from selection: both read one resolution."""
    import rhizoma_mcp as mcp

    assert mcp.semantic_provider_available() is False

    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-generic")
    assert mcp.semantic_provider_available() is True
    assert mcp.semantic_provider_available(
        {"JAI_CTX_EMBED_API_KEY": "sk-generic"}
    ) is True

    clean_provider_env.setenv("NAN_PROVIDER", "keyword")
    assert mcp.semantic_provider_available() is False, "a chosen keyword path is not a probe hit"


def test_the_provider_probe_sees_the_generic_endpoint_without_a_legacy_key(
    clean_provider_env,
):
    """The probe's answer is the config's answer, whatever named the key."""
    import rhizoma_mcp as mcp

    env = {
        "JAI_CTX_EMBED_BASE_URL": "https://embed.example/v1",
        "JAI_CTX_EMBED_API_KEY": "sk-generic",
    }

    assert mcp.semantic_provider_available(env) is True
    assert providers.NaNProvider().is_available() is False, "the host env is clean"
    assert provider_config.resolve_provider_config(environ=env).embed_api_key == (
        "sk-generic"
    )


# --- settings bridge ------------------------------------------------------


def run_bridge(settings: dict) -> subprocess.CompletedProcess:
    """Run the bridge over *settings* exactly as the plugin does."""
    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as handle:
        json.dump(settings, handle)
        path = handle.name
    try:
        return subprocess.run(
            [sys.executable, str(SETTINGS_BRIDGE), path],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
    finally:
        os.unlink(path)


def load_sibling_golden():
    """The existing golden, read from its own class rather than copied here."""
    spec = importlib.util.spec_from_file_location(
        "_plugin_settings_golden", SETTINGS_DIR / "test_plugin_settings.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TestValidFileOutputIsUnchanged


def test_the_settings_golden_output_is_unchanged_byte_for_byte():
    """The bridge's output for a legacy settings file did not move at all."""
    golden = load_sibling_golden()

    result = run_bridge(golden.SETTINGS)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == golden.EXPECTED_STDOUT
    # And that golden is still the exact text this task found (sha256 recorded in
    # .scratch/evidence/jcr/T1/REPORT.md): a deliberate change carries its own
    # diff, and adding the generic keys at the end must not have moved it.
    assert result.stdout.count("JAI_CTX_") == 0


def test_the_generic_settings_keys_are_appended_and_silent_when_absent():
    """New keys at the END of the mapping: an untouched file emits nothing new."""
    if str(SETTINGS_DIR) not in sys.path:
        sys.path.insert(0, str(SETTINGS_DIR))
    import settings_bridge

    mapping = settings_bridge.MAPPING
    generic_keys = [key for key, env in mapping.items() if env.startswith("RHIZOMA_")]
    assert generic_keys, "no RHIZOMA_* key was added to the mapping"
    # Appended, not interleaved: every existing line keeps its position.
    assert list(mapping)[-len(generic_keys) :] == generic_keys

    legacy_only = {"provider": "nan", "embedModel": "qwen3-embedding"}
    result = run_bridge(legacy_only)

    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        "NAN_PROVIDER=nan\n"
        "NAN_EMBED_MODEL=qwen3-embedding\n"
    ), "a legacy-only settings file gained a line"


def test_every_generic_key_names_the_environment_variable_it_sets():
    """The mapping is the one place a settings key becomes a variable name."""
    if str(SETTINGS_DIR) not in sys.path:
        sys.path.insert(0, str(SETTINGS_DIR))
    import settings_bridge

    expected = {
        "jaiProvider": "RHIZOMA_PROVIDER",
        "jaiEmbedBaseUrl": "RHIZOMA_EMBED_BASE_URL",
        "jaiEmbedModel": "RHIZOMA_EMBED_MODEL",
        "jaiRerankBaseUrl": "RHIZOMA_RERANK_BASE_URL",
        "jaiRerankModel": "RHIZOMA_RERANK_MODEL",
        "jaiTimeoutSeconds": "RHIZOMA_TIMEOUT",
        "jaiMaxRetries": "RHIZOMA_MAX_RETRIES",
        "jaiMaxRetryWaitSeconds": "RHIZOMA_MAX_RETRY_WAIT",
        "jaiStrict": "RHIZOMA_STRICT",
    }
    assert {key: settings_bridge.MAPPING[key] for key in expected} == expected
    for key in expected:
        assert key in settings_bridge.SCHEMA, f"{key} has no schema entry"


def test_the_strict_switch_reaches_the_environment_as_the_one_literal_it_honours():
    """`jaiStrict: true` must emit `1`, the only value strict mode reads."""
    result = run_bridge({"jaiStrict": True})

    assert result.returncode == 0, result.stderr
    assert result.stdout == "RHIZOMA_STRICT=1\n", (
        "the resolver reads only the literal 1; a boolean spelling would be a "
        "silent no-op"
    )

    off = run_bridge({"jaiStrict": False})
    assert off.stdout == "RHIZOMA_STRICT=0\n", "an explicit off must stay explicable"
