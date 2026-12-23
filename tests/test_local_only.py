"""Explicit, opt-in local-only mode (S9, T6).

S9: for a fully local suite the endpoints must be configured explicitly, so
that "las consultas o documentos" never end up sent to an external service.
``JAI_CTX_LOCAL_ONLY`` turns the guard on; with it on, resolving the provider
configuration validates every configured embed/rerank base URL before any
network call, and a non-loopback URL raises instead of being used.

Three boundaries the tests pin:

* the helper classifies a URL as local only for the loopback hosts ``localhost``,
  ``127.0.0.1`` and ``::1`` (bracketed IPv6 included), and nothing else;
* the guard is opt-in: off by default, so every existing configuration resolves
  byte-identically, and the keyword fallback stays available with no credential
  and an unconfigured remote default URL;
* the settings bridge passes a ``localOnly`` boolean through as
  ``JAI_CTX_LOCAL_ONLY=true`` / ``=false``, emitting nothing when null or
  absent, exactly like the other boolean switches.

The residual path this guard deliberately closes is the one a URL-only check
would miss: a credential with no configured endpoint resolves to the shipped
remote default, so with local-only on and a credential set, resolution raises
instead of letting the semantic provider send data off-machine.

T12 closes the three slip paths the URL-on-resolution guard leaves open, each
enforced before any client exists and therefore before any network call:

* a directly built ``ProviderConfig`` injected into ``NaNProvider`` skips
  ``resolve_provider_config`` entirely, so the construction boundary runs the
  same rule through ``provider_config.enforce_local_only``;
* ``OpenAIProvider`` reads ``OPENAI_BASE_URL`` (default remote) outside the
  resolution, so its constructor refuses any non-loopback base URL under the
  guard -- the loopback override stays allowed, and the keyword fallback is
  untouched;
* the probe's behaviour when the guard rejects is pinned: it keeps raising the
  named error (the MCP stdio loop turns a raise inside a tool call into a
  JSON-RPC error response, so the server survives and no query reaches a
  remote endpoint), while an unconfigured run with no credential still answers
  ``False`` and degrades to keyword.

T16 closes the two rough edges T12 flagged, and neither fix ever allows a
remote call:

* under a violating configuration (a configured non-loopback URL, or a
  credential on the unconfigured remote default) ``SmartRetrieval``
  auto-selection degrades to the keyword pool with a recorded reason instead
  of raising -- the same graceful degradation as a missing key -- while
  explicit provider construction keeps raising the named error, so the T6/T12
  construction guards are untouched;
* the MCP openai probe answers ``False`` for a configuration the guard would
  reject instead of ``True`` for a build that can never exist, and it answers
  offline: a URL classification, never a network probe.

T20 pins the verifier's durable regression test (D2's one gap): under the guard,
a configuration error that is not the guard's own -- a malformed ``JAI_CTX_TIMEOUT``
-- still raises from ``SmartRetrieval`` auto-selection instead of degrading to
keyword; only the guard's named error (``JAI_CTX_LOCAL_ONLY`` in the message)
takes the degradation path.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (REPO_ROOT / "src", REPO_ROOT / "tools" / "settings", REPO_ROOT / "tools" / "mcp"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import provider_config  # noqa: E402
import providers  # noqa: E402
import rhizoma_core as sr  # noqa: E402
from stores import EmbeddingStore  # noqa: E402

SETTINGS_BRIDGE = REPO_ROOT / "tools" / "settings" / "settings_bridge.py"

# Every variable the guard and the resolution read. The host environment must
# never decide what these tests resolve.
PROVIDER_VARS = (
    "RHIZOMA_LOCAL_ONLY",
    "RHIZOMA_PROVIDER",
    "RHIZOMA_STRICT",
    "RHIZOMA_EMBED_BASE_URL",
    "RHIZOMA_EMBED_API_KEY",
    "RHIZOMA_EMBED_MODEL",
    "RHIZOMA_TIMEOUT",
    "RHIZOMA_RERANK_BASE_URL",
    "RHIZOMA_RERANK_API_KEY",
    "RHIZOMA_RERANK_MODEL",
    "JAI_CTX_LOCAL_ONLY",
    "JAI_CTX_PROVIDER",
    "JAI_CTX_STRICT",
    "JAI_CTX_EMBED_BASE_URL",
    "JAI_CTX_EMBED_API_KEY",
    "JAI_CTX_EMBED_MODEL",
    "JAI_CTX_TIMEOUT",
    "JAI_CTX_RERANK_BASE_URL",
    "JAI_CTX_RERANK_API_KEY",
    "JAI_CTX_RERANK_MODEL",
    "NAN_PROVIDER",
    "NAN_BASE_URL",
    "NAN_API_KEY",
    "NAN_EMBED_BASE_URL",
    "NAN_EMBED_API_KEY",
    "NAN_RERANK_BASE_URL",
    "NAN_RERANK_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)

CANDIDATES = [
    {"id": 1, "keyword_score": 3.0, "content": "worktree cleanup notes"},
    {"id": 2, "keyword_score": 1.0, "content": "release checklist"},
]


@pytest.fixture(autouse=True)
def clean_provider_env(monkeypatch):
    """Nothing from the host reaches these tests, guard included."""
    for name in PROVIDER_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# --- the helper ------------------------------------------------------------

LOCAL_URLS = (
    "http://localhost:8000/v1",
    "http://localhost/v1",
    "http://127.0.0.1:8000/v1",
    "http://127.0.0.1/v1",
    "http://[::1]:8000/v1",
    "http://[::1]/v1",
    "https://127.0.0.1:8000/v1",
    "http://LOCALHOST:8000/v1",
)

NON_LOCAL_URLS = (
    "",
    "https://api.nan.builders/v1",
    "http://192.168.1.10:8000/v1",
    "http://0.0.0.0:8000/v1",
    "http://127.0.0.2:8000/v1",
    "http://localhost.evil.example/v1",
    "http://127.0.0.1.evil.example/v1",
    "http://evil.example/v1",
    "http://[::2]:8000/v1",
    "/v1",
    "localhost",
    "127.0.0.1:8000/v1",
    "http://[::1",
)


def test_is_local_endpoint_accepts_only_the_three_loopback_hosts():
    for url in LOCAL_URLS:
        assert provider_config.is_local_endpoint(url) is True, url


def test_is_local_endpoint_rejects_empty_relative_and_other_hosts():
    for url in NON_LOCAL_URLS:
        assert provider_config.is_local_endpoint(url) is False, url


# --- the setting ------------------------------------------------------------


def test_local_only_reads_the_four_truthy_spellings(clean_provider_env):
    for value in ("1", "true", "TRUE", "True", "yes", "YES", "on", "ON", " 1 "):
        clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", value)
        assert provider_config.resolve_local_only() is True, value


def test_local_only_is_off_for_every_other_value(clean_provider_env):
    assert provider_config.resolve_local_only() is False, "unset must stay off"
    for value in ("0", "false", "FALSE", "no", "off", "", "   ", "maybe", "2"):
        clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", value)
        assert provider_config.resolve_local_only() is False, value


def test_local_only_accepts_a_caller_supplied_environment():
    assert provider_config.resolve_local_only({"JAI_CTX_LOCAL_ONLY": "yes"}) is True
    assert provider_config.resolve_local_only({"JAI_CTX_LOCAL_ONLY": "no"}) is False


# --- enabled: the guard -----------------------------------------------------


def test_enabled_rejects_a_remote_configured_embed_url(clean_provider_env):
    """A configured non-loopback URL raises, naming setting, URL and rule."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "https://embed.example/v1")

    with pytest.raises(ValueError) as excinfo:
        provider_config.resolve_provider_config()

    message = str(excinfo.value)
    assert "RHIZOMA_LOCAL_ONLY" in message
    assert "embed" in message
    assert "https://embed.example/v1" in message
    assert "JAI_CTX_EMBED_BASE_URL" in message
    assert "loopback" in message


def test_enabled_rejects_a_remote_shared_legacy_url(clean_provider_env):
    """The legacy shared URL feeds both capabilities; the guard sees it too."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "true")
    clean_provider_env.setenv("NAN_BASE_URL", "https://api.nan.builders/v1")

    with pytest.raises(ValueError) as excinfo:
        provider_config.resolve_provider_config()

    message = str(excinfo.value)
    assert "NAN_BASE_URL" in message
    assert "https://api.nan.builders/v1" in message
    assert "loopback" in message


def test_enabled_rejects_an_explicit_remote_url(clean_provider_env):
    """An explicit constructor argument is validated like any other URL."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "yes")

    with pytest.raises(ValueError) as excinfo:
        provider_config.resolve_provider_config(
            explicit={"embed_base_url": "https://explicit.example/v1"}
        )

    message = str(excinfo.value)
    assert "https://explicit.example/v1" in message
    assert "embed_base_url" in message
    assert "loopback" in message


def test_enabled_rejects_a_remote_rerank_url_while_embed_is_local(clean_provider_env):
    """Each capability is validated on its own: a local embed does not pardon one."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "on")
    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "http://127.0.0.1:8000/v1")
    clean_provider_env.setenv("JAI_CTX_RERANK_BASE_URL", "https://rerank.example/v1")

    with pytest.raises(ValueError) as excinfo:
        provider_config.resolve_provider_config()

    message = str(excinfo.value)
    assert "rerank" in message
    assert "https://rerank.example/v1" in message
    assert "JAI_CTX_RERANK_BASE_URL" in message
    assert "loopback" in message


def test_enabled_accepts_loopback_endpoints_and_builds_the_client(clean_provider_env):
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "http://127.0.0.1:8000/v1")
    clean_provider_env.setenv("JAI_CTX_RERANK_BASE_URL", "http://[::1]:8001/v1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-local")
    clean_provider_env.setenv("JAI_CTX_RERANK_API_KEY", "sk-local-rerank")

    config = provider_config.resolve_provider_config()
    assert config.embed_base_url == "http://127.0.0.1:8000/v1"
    assert config.rerank_base_url == "http://[::1]:8001/v1"

    provider = providers.NaNProvider()
    assert provider.is_available() is True


def test_enabled_with_a_credential_and_the_unconfigured_default_url_raises(
    clean_provider_env,
):
    """The residual a URL-only check would miss: a credential on the remote default.

    With no endpoint configured the resolution falls through to the shipped
    remote default, so a credential set under local-only mode would send queries
    off-machine. The guard refuses that configuration instead.
    """
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-test")

    with pytest.raises(ValueError) as excinfo:
        provider_config.resolve_provider_config()

    message = str(excinfo.value)
    assert "RHIZOMA_LOCAL_ONLY" in message
    assert "embed" in message
    assert provider_config.DEFAULT_BASE_URL in message
    assert "loopback" in message


# --- disabled and fallback: unchanged ---------------------------------------


def test_disabled_keeps_remote_endpoints_working(clean_provider_env):
    """Off by default: the exact configuration shipped today resolves as before."""
    clean_provider_env.setenv("NAN_BASE_URL", "https://api.nan.builders/v1")
    clean_provider_env.setenv("NAN_API_KEY", "sk-legacy")

    config = provider_config.resolve_provider_config()

    assert config.embed_base_url == "https://api.nan.builders/v1"
    assert config.rerank_base_url == "https://api.nan.builders/v1"
    assert config.embed_api_key == "sk-legacy"


def test_enabled_without_a_credential_resolves_on_the_default(clean_provider_env):
    """No credential and no configured URL is not a violation: nothing would send."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")

    config = provider_config.resolve_provider_config()

    assert config.embed_base_url == provider_config.DEFAULT_BASE_URL
    assert config.embed_api_key is None


def test_enabled_keyword_fallback_stays_available_without_a_key(clean_provider_env):
    """The keyword path is never blocked by the unconfigured remote default."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")

    retriever = sr.SmartRetrieval(store=EmbeddingStore(cache_path=None))

    assert isinstance(retriever.provider, providers.KeywordProvider)
    assert retriever._auto_fallback_reason == "no_semantic_provider"

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["id"] for result in results] == [1, 2], "keyword order is untouched"
    assert {result["tier"] for result in results} == {"keyword"}
    assert {result["degraded_reason"] for result in results} == {
        "no_semantic_provider"
    }


# --- the settings bridge passthrough ----------------------------------------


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


def test_local_only_setting_converts_to_its_variable():
    result = run_bridge({"localOnly": True})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "RHIZOMA_LOCAL_ONLY=true\n"

    off = run_bridge({"localOnly": False})
    assert off.returncode == 0, off.stderr
    assert off.stdout == "RHIZOMA_LOCAL_ONLY=false\n", "an explicit off stays explicable"

    null = run_bridge({"localOnly": None})
    assert null.returncode == 0, null.stderr
    assert null.stdout == "", "null emits nothing, like every other nullable switch"


def test_local_only_setting_refuses_a_non_boolean():
    for value in ("yes", "on", 1, 0, []):
        result = run_bridge({"localOnly": value})
        assert result.returncode == 1, (value, result.stdout)
        assert "Validation Error" in result.stderr
        assert "localOnly" in result.stderr
        assert "must be a boolean" in result.stderr
        assert result.stdout == ""


def test_local_only_is_a_mapped_nullable_boolean_and_not_a_credential():
    sys.path.insert(0, str(REPO_ROOT / "tools" / "settings"))
    import settings_bridge

    assert settings_bridge.MAPPING["localOnly"] == "RHIZOMA_LOCAL_ONLY"
    assert settings_bridge.SCHEMA["localOnly"] == {"type": "boolean", "nullable": True}
    assert not settings_bridge.is_forbidden_key("localOnly")


def test_the_rhizoma_head_and_the_legacy_fallback_both_turn_the_guard_on():
    """``RHIZOMA_LOCAL_ONLY`` is the head of the chain (T1, S1); the legacy
    ``JAI_CTX_LOCAL_ONLY`` keeps working when the new head is absent (S4)."""
    assert (
        provider_config.resolve_local_only(
            {"RHIZOMA_LOCAL_ONLY": "1", "JAI_CTX_LOCAL_ONLY": "0"}
        )
        is True
    ), "the Rhizoma head must win over the legacy variable"
    assert provider_config.resolve_local_only({"JAI_CTX_LOCAL_ONLY": "1"}) is True


def test_the_emitted_value_round_trips_into_the_resolver():
    """The bridge's text is the resolver's input: ``true`` turns the guard on."""
    on = run_bridge({"localOnly": True}).stdout.strip().partition("=")[2]
    off = run_bridge({"localOnly": False}).stdout.strip().partition("=")[2]

    assert provider_config.resolve_local_only({"JAI_CTX_LOCAL_ONLY": on}) is True
    assert provider_config.resolve_local_only({"JAI_CTX_LOCAL_ONLY": off}) is False


# --- T12: the slip paths the resolution guard leaves open -------------------


def test_enabled_rejects_a_directly_built_config_with_a_remote_url(clean_provider_env):
    """The construction boundary: an injected config never went through resolve.

    ``NaNProvider(config=ProviderConfig(...))`` skips
    ``resolve_provider_config``'s guard entirely, so a remote endpoint stated
    there would bypass local-only mode. Enforcing at construction raises the
    same named error instead of letting the client reach the endpoint.
    """
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    config = provider_config.ProviderConfig(
        embed_base_url="https://embed.example/v1",
        embed_api_key="sk-test",
    )

    with pytest.raises(ValueError) as excinfo:
        providers.NaNProvider(config=config)

    message = str(excinfo.value)
    assert "RHIZOMA_LOCAL_ONLY" in message
    assert "embed_base_url" in message
    assert "https://embed.example/v1" in message
    assert "loopback" in message


def test_enabled_rejects_a_directly_built_config_with_a_credential_on_the_default(
    clean_provider_env,
):
    """Credential + shipped remote default: the residual T6 closes, at construction."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "true")
    config = provider_config.ProviderConfig(embed_api_key="sk-test")

    with pytest.raises(ValueError) as excinfo:
        providers.NaNProvider(config=config)

    message = str(excinfo.value)
    assert "RHIZOMA_LOCAL_ONLY" in message
    assert "embed" in message
    assert provider_config.DEFAULT_BASE_URL in message
    assert "loopback" in message


def test_enabled_accepts_an_injected_loopback_config(clean_provider_env):
    """A loopback override is exactly what the guard asks for."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    config = provider_config.ProviderConfig(
        embed_base_url="http://127.0.0.1:8000/v1",
        embed_api_key="sk-local",
        rerank_base_url="http://localhost:8001/v1",
        rerank_api_key="sk-local-rerank",
    )

    provider = providers.NaNProvider(config=config)

    assert provider.is_available() is True
    assert provider.embed_base_url == "http://127.0.0.1:8000/v1"


def test_enabled_accepts_an_injected_unconfigured_default_without_a_credential(
    clean_provider_env,
):
    """S5: nothing would send anywhere, so the harmless config stays constructible."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")

    provider = providers.NaNProvider(config=provider_config.ProviderConfig())

    assert provider.is_available() is False


def test_enforce_local_only_helper_refuses_a_remote_config_and_is_silent_when_disabled(
    clean_provider_env,
):
    """The public construction-boundary guard, checked in both states."""
    remote = provider_config.ProviderConfig(
        embed_base_url="https://embed.example/v1",
        rerank_base_url="https://rerank.example/v1",
    )

    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    with pytest.raises(ValueError) as excinfo:
        provider_config.enforce_local_only(remote)

    message = str(excinfo.value)
    assert "embed" in message
    assert "rerank" in message
    assert "https://embed.example/v1" in message
    assert "https://rerank.example/v1" in message
    assert "loopback" in message

    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "0")
    provider_config.enforce_local_only(remote)  # off: no raise, no normalisation


# --- T12: the generic OpenAI client -----------------------------------------


def test_enabled_rejects_a_remote_openai_base_url_from_the_environment(
    clean_provider_env,
):
    """``OPENAI_BASE_URL`` sits outside the resolution, so the constructor guards it."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("OPENAI_BASE_URL", "https://openai.example/v1")

    with pytest.raises(ValueError) as excinfo:
        providers.OpenAIProvider()

    message = str(excinfo.value)
    assert "RHIZOMA_LOCAL_ONLY" in message
    assert "OPENAI_BASE_URL" in message
    assert "https://openai.example/v1" in message
    assert "loopback" in message


def test_enabled_rejects_the_openai_default_base_url(clean_provider_env):
    """The shipped default is remote: with the guard on even an unkeyed client is refused.

    A rerank model set would otherwise POST to the default URL without a key,
    so the strict rule (refuse any non-loopback URL) applies here rather than
    the resolution guard's "no credential, nothing would send" exemption.
    """
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")

    with pytest.raises(ValueError) as excinfo:
        providers.OpenAIProvider()

    message = str(excinfo.value)
    assert "RHIZOMA_LOCAL_ONLY" in message
    assert "https://api.openai.com/v1" in message
    assert "OPENAI_BASE_URL" in message
    assert "loopback" in message


def test_enabled_rejects_an_explicit_remote_openai_base_url(clean_provider_env):
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "on")

    with pytest.raises(ValueError) as excinfo:
        providers.OpenAIProvider(api_key="sk-test", base_url="https://one.example/v1")

    message = str(excinfo.value)
    assert "base_url" in message
    assert "https://one.example/v1" in message
    assert "loopback" in message


def test_enabled_accepts_a_loopback_openai_override(clean_provider_env):
    """The override the guard asks for: explicit argument and environment alike."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")

    explicit = providers.OpenAIProvider(
        api_key="sk-test", base_url="http://127.0.0.1:8000/v1"
    )
    assert explicit.base_url == "http://127.0.0.1:8000/v1"

    clean_provider_env.setenv("OPENAI_BASE_URL", "http://localhost:8001/v1")
    from_env = providers.OpenAIProvider(api_key="sk-test")
    assert from_env.base_url == "http://localhost:8001/v1"


def test_disabled_keeps_the_openai_provider_working(clean_provider_env):
    """Off by default: the generic client resolves exactly as it always has."""
    clean_provider_env.setenv("OPENAI_BASE_URL", "https://openai.example/v1")

    provider = providers.OpenAIProvider(api_key="sk-test")

    assert provider.base_url == "https://openai.example/v1"
    assert provider.is_available() is True


# --- T12: the probe's behaviour when the guard rejects ----------------------


def test_the_probe_raises_the_named_error_when_the_guard_rejects(clean_provider_env):
    """The chosen probe behaviour (T12): a rejected configuration is an error.

    ``semantic_provider_available`` resolves the configuration, so with the
    guard on and a violating configuration the probe raises the same named
    ``ValueError`` instead of answering a fact the guard has refused. The MCP
    stdio loop turns a raise inside a tool call into a JSON-RPC error response
    carrying the message, so the server survives and no query reaches a remote
    endpoint. An unconfigured run with no credential still answers ``False``
    and degrades to keyword (the test below), which is why returning ``False``
    here instead would hide an explicit misconfiguration the guard exists to
    surface.
    """
    import rhizoma_mcp as mcp

    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-test")

    with pytest.raises(ValueError) as excinfo:
        mcp.semantic_provider_available()

    message = str(excinfo.value)
    assert "RHIZOMA_LOCAL_ONLY" in message
    assert provider_config.DEFAULT_BASE_URL in message
    assert "loopback" in message


def test_the_probe_stays_false_with_the_guard_on_and_nothing_configured(
    clean_provider_env,
):
    """No credential and no configured URL is not a violation: the probe answers."""
    import rhizoma_mcp as mcp

    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")

    assert mcp.semantic_provider_available() is False


def test_the_probe_answers_true_for_a_loopback_configuration_under_the_guard(
    clean_provider_env,
):
    import rhizoma_mcp as mcp

    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "http://127.0.0.1:8000/v1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-local")

    assert mcp.semantic_provider_available() is True


def test_enabled_keyword_fallback_is_unaffected_by_the_openai_guard(clean_provider_env):
    """No credential anywhere: auto-selection degrades to keyword, not to a guard error."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")

    retriever = sr.SmartRetrieval(store=EmbeddingStore(cache_path=None))

    assert isinstance(retriever.provider, providers.KeywordProvider)

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["id"] for result in results] == [1, 2]
    assert {result["tier"] for result in results} == {"keyword"}


# --- T16: the two remaining rough edges --------------------------------------


@pytest.fixture
def no_network(monkeypatch):
    """Any attempt to open a connection fails the test.

    Both T16 fixes answer offline: the guard classifies URLs and the probe
    reads configuration. A network attempt on either path is a bug, not a
    slow answer, so the spy turns one into a test failure instead of a
    hang against a real endpoint.
    """
    import urllib.request

    def _boom(*args, **kwargs):
        raise AssertionError("a network call was attempted")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)


def test_enabled_violating_config_degrades_smart_retrieval_to_keyword(
    clean_provider_env, no_network
):
    """A credential on the unconfigured remote default: the guard refuses, auto degrades.

    ``SmartRetrieval`` auto-selection builds ``NaNProvider()``, whose
    resolution raises under the guard. Breaking keyword retrieval with that
    raise would punish every query for one misconfiguration, so the semantic
    arm degrades exactly like a missing key: the keyword pool is returned,
    in order, and the reason is recorded on the instance and on every
    result. The spy pins that nothing was sent anywhere.
    """
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-test")

    retriever = sr.SmartRetrieval(store=EmbeddingStore(cache_path=None))

    assert isinstance(retriever.provider, providers.KeywordProvider)
    assert retriever._auto_fallback_reason == "local_only_rejected"

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["id"] for result in results] == [1, 2], "keyword order is untouched"
    assert {result["tier"] for result in results} == {"keyword"}
    assert {result["degraded_reason"] for result in results} == {
        "local_only_rejected"
    }


def test_enabled_remote_configured_url_also_degrades_smart_retrieval(
    clean_provider_env, no_network
):
    """The other violating shape: a configured non-loopback URL with a credential."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("JAI_CTX_EMBED_BASE_URL", "https://embed.example/v1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-test")

    retriever = sr.SmartRetrieval(store=EmbeddingStore(cache_path=None))

    assert isinstance(retriever.provider, providers.KeywordProvider)
    assert retriever._auto_fallback_reason == "local_only_rejected"

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["id"] for result in results] == [1, 2]
    assert {result["tier"] for result in results} == {"keyword"}
    assert {result["degraded_reason"] for result in results} == {
        "local_only_rejected"
    }


def test_enabled_violating_config_still_raises_under_strict(
    clean_provider_env, no_network
):
    """Strict mode: the keyword pool is poison for a measurement, so the refusal stays loud."""
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-test")

    with pytest.raises(ValueError) as excinfo:
        sr.SmartRetrieval(strict=True, store=EmbeddingStore(cache_path=None))

    assert "RHIZOMA_LOCAL_ONLY" in str(excinfo.value)


def test_enabled_explicit_construction_still_raises_under_the_guard(clean_provider_env):
    """T6/T12 unchanged: the guard is a refusal at construction, not a whisper.

    The degradation is the auto-selection path's, never the boundary's: an
    explicit ``NaNProvider()`` or ``OpenAIProvider()`` build under a violating
    configuration keeps raising the named error.
    """
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("JAI_CTX_EMBED_API_KEY", "sk-test")

    with pytest.raises(ValueError) as excinfo:
        providers.NaNProvider()

    assert "RHIZOMA_LOCAL_ONLY" in str(excinfo.value)

    clean_provider_env.setenv("NAN_PROVIDER", "openai")
    clean_provider_env.setenv("OPENAI_API_KEY", "sk-openai")

    with pytest.raises(ValueError) as excinfo:
        providers.OpenAIProvider()

    assert "RHIZOMA_LOCAL_ONLY" in str(excinfo.value)


def test_the_probe_answers_false_for_the_rejected_openai_config_under_the_guard(
    clean_provider_env, no_network
):
    """``NAN_PROVIDER=openai`` + a credential + a remote base URL: the build is refused.

    The credential-only answer would be ``True`` for a configuration the
    construction boundary rejects, so the probe answers the fact the guard
    enforces -- ``False`` -- without ever attempting a network call.
    """
    import rhizoma_mcp as mcp

    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("NAN_PROVIDER", "openai")
    clean_provider_env.setenv("OPENAI_API_KEY", "sk-openai")
    clean_provider_env.setenv("OPENAI_BASE_URL", "https://openai.example/v1")

    assert mcp.semantic_provider_available() is False


def test_the_probe_answers_false_for_the_openai_default_base_url_under_the_guard(
    clean_provider_env, no_network
):
    """The shipped default is remote, so the guard refuses it: the probe must not say True.

    With the guard on the constructor refuses even an unkeyed client on the
    default URL, so a credential on it can never produce a usable provider.
    """
    import rhizoma_mcp as mcp

    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("NAN_PROVIDER", "openai")
    clean_provider_env.setenv("OPENAI_API_KEY", "sk-openai")

    assert mcp.semantic_provider_available() is False


def test_the_probe_answers_true_for_a_loopback_openai_config_under_the_guard(
    clean_provider_env, no_network
):
    """Accuracy runs both ways: a loopback override builds, so it is available."""
    import rhizoma_mcp as mcp

    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("NAN_PROVIDER", "openai")
    clean_provider_env.setenv("OPENAI_API_KEY", "sk-openai")
    clean_provider_env.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")

    assert mcp.semantic_provider_available() is True


def test_disabled_keeps_the_openai_probe_credential_only(clean_provider_env):
    """Guard off: the probe answers exactly what it always answered (PRESERVE)."""
    import rhizoma_mcp as mcp

    clean_provider_env.setenv("NAN_PROVIDER", "openai")
    clean_provider_env.setenv("OPENAI_API_KEY", "sk-openai")
    clean_provider_env.setenv("OPENAI_BASE_URL", "https://openai.example/v1")

    assert mcp.semantic_provider_available() is True


# --- T20: the verifier's durable regression test ------------------------------


def test_enabled_non_guard_config_error_still_raises_under_auto(
    clean_provider_env, no_network
):
    """Only the guard's own named error degrades; a config typo elsewhere raises.

    D2's gap: under ``JAI_CTX_LOCAL_ONLY=1``, a malformed ``JAI_CTX_TIMEOUT``
    is a configuration error that names its own variable, never
    ``JAI_CTX_LOCAL_ONLY``, so auto-selection must keep raising it instead of
    settling for the keyword pool. The degradation check is
    ``LOCAL_ONLY_ENV in str(exc)``; degrading every ``ValueError`` would let
    an unrelated misconfiguration pass silently through the guard's escape
    hatch. The spy pins that no network call was attempted on the way.
    """
    clean_provider_env.setenv("JAI_CTX_LOCAL_ONLY", "1")
    clean_provider_env.setenv("JAI_CTX_TIMEOUT", "abc")

    with pytest.raises(ValueError) as excinfo:
        sr.SmartRetrieval(store=EmbeddingStore(cache_path=None))

    message = str(excinfo.value)
    assert "JAI_CTX_TIMEOUT" in message
    assert "JAI_CTX_LOCAL_ONLY" not in message, "the guard error must not be the one raised"


# --- audit-2026-12 T2 (S2): the shipped surface is Local-First, proven ---------
#
# The audit requirement: "Si el usuario selecciona modo Local-Only, ninguna
# operación semántica puede abandonar su máquina" -- proven by integration
# tests, not documentation. The shipped example must not mix a local embedding
# endpoint with a remote rerank fallback, and the guard must block both
# capabilities across provider auto and injected configs with no outbound
# request, while the keyword fallback stays intact.

EXAMPLE_PATH = REPO_ROOT / "pi" / "rhizoma" / "settings.example.json"


def test_the_shipped_example_passes_bridge_validation(clean_provider_env):
    """The preset the installer ships is a valid settings file: the bridge
    validates it and emits one env line per key it sets."""
    result = subprocess.run(
        [sys.executable, str(SETTINGS_BRIDGE), str(EXAMPLE_PATH)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr
    assert "Validation Error" not in result.stderr
    assert result.stdout.strip() != ""


def test_the_shipped_example_resolves_both_capabilities_on_loopback_under_the_guard(
    clean_provider_env,
):
    """S2: the shipped preset must not mix a local embedding endpoint with a
    remote rerank fallback. Both endpoints it names are loopback, the preset
    sets the guard itself (`localOnly: true`), and the guard accepts the
    shipped configuration unchanged -- the same preset `rhiz init` writes."""
    document = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
    embed_url, rerank_url = document["embedBaseUrl"], document["rerankBaseUrl"]
    assert embed_url is not None, "the example must name a loopback embed endpoint"
    assert rerank_url is not None, (
        "the example must name a loopback rerank endpoint, not the remote fallback"
    )
    assert document["localOnly"] is True, (
        "the shipped preset must set the Local-First guard itself"
    )
    clean_provider_env.setenv("RHIZOMA_EMBED_BASE_URL", embed_url)
    clean_provider_env.setenv("RHIZOMA_RERANK_BASE_URL", rerank_url)
    clean_provider_env.setenv("RHIZOMA_LOCAL_ONLY", "true")

    config = provider_config.resolve_provider_config()

    assert provider_config.is_local_endpoint(config.embed_base_url)
    assert provider_config.is_local_endpoint(config.rerank_base_url)
    assert config.embed_base_url == embed_url.rstrip("/")
    assert config.rerank_base_url == rerank_url.rstrip("/")


def test_the_shipped_example_emits_the_local_only_guard_the_resolver_honours():
    """S2: the shipped preset's guard is not just in the file -- the bridge
    emits it at its own MAPPING position, and the emitted text is exactly the
    spelling ``resolve_local_only`` honours, so every process reading the
    settings chain gets the guard."""
    document = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
    assert document["localOnly"] is True

    result = subprocess.run(
        [sys.executable, str(SETTINGS_BRIDGE), str(EXAMPLE_PATH)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr
    emitted = [
        line
        for line in result.stdout.splitlines()
        if line.startswith("RHIZOMA_LOCAL_ONLY=")
    ]
    assert emitted == ["RHIZOMA_LOCAL_ONLY=true"]
    assert provider_config.resolve_local_only({"RHIZOMA_LOCAL_ONLY": "true"}) is True
    assert provider_config.resolve_local_only({"RHIZOMA_LOCAL_ONLY": "false"}) is False


def test_a_remote_configuration_without_a_credential_degrades_to_keyword(
    clean_provider_env, no_network
):
    """S2/S3: a configuration WITHOUT a credential degrades to the keyword
    provider -- the fallback that must keep working without credentials, and
    nothing leaves the machine. The guarantee holds for a REMOTE endpoint:
    a loopback endpoint needs no credential and selects the semantic provider
    (pinned solely in tests/test_local_inference.py, one source of truth).
    The local-only guard is deliberately off here: guard-on plus a remote URL
    is a different guarantee (``local_only_rejected``), pinned by the tests
    above."""
    clean_provider_env.setenv("RHIZOMA_EMBED_BASE_URL", "https://api.nan.builders/v1")
    clean_provider_env.setenv("RHIZOMA_RERANK_BASE_URL", "https://api.nan.builders/v1")

    retriever = sr.SmartRetrieval(store=EmbeddingStore(cache_path=None))

    assert isinstance(retriever.provider, providers.KeywordProvider)
    assert retriever._auto_fallback_reason == "no_semantic_provider"

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["id"] for result in results] == [1, 2], "keyword order is untouched"
    assert {result["tier"] for result in results} == {"keyword"}


def test_local_only_blocks_a_remote_rerank_endpoint_under_provider_auto_with_no_outbound(
    clean_provider_env, no_network
):
    """S2 integration: a local embed plus a remote rerank is still a violating
    configuration -- the rerank arm would send queries off-machine -- so
    provider auto selection degrades to the keyword pool with a recorded
    reason, and the spy pins that no request was attempted."""
    clean_provider_env.setenv("RHIZOMA_LOCAL_ONLY", "true")
    clean_provider_env.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8082/v1")
    clean_provider_env.setenv("RHIZOMA_EMBED_API_KEY", "sk-local")
    clean_provider_env.setenv("RHIZOMA_RERANK_BASE_URL", "https://api.nan.builders/v1")
    clean_provider_env.setenv("RHIZOMA_RERANK_API_KEY", "sk-remote")

    retriever = sr.SmartRetrieval(store=EmbeddingStore(cache_path=None))

    assert isinstance(retriever.provider, providers.KeywordProvider)
    assert retriever._auto_fallback_reason == "local_only_rejected"

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["id"] for result in results] == [1, 2], "keyword order is untouched"
    assert {result["tier"] for result in results} == {"keyword"}
    assert {result["degraded_reason"] for result in results} == {
        "local_only_rejected"
    }


def test_local_only_blocks_remote_embed_and_rerank_in_one_injected_config(
    clean_provider_env, no_network
):
    """S2 integration: an injected ProviderConfig that states remote endpoints
    for both capabilities is refused at the construction boundary, naming
    both, and no client -- therefore no request -- is ever built."""
    clean_provider_env.setenv("RHIZOMA_LOCAL_ONLY", "true")
    config = provider_config.ProviderConfig(
        embed_base_url="https://embed.example/v1",
        embed_api_key="sk-test",
        rerank_base_url="https://rerank.example/v1",
        rerank_api_key="sk-test-rerank",
    )

    with pytest.raises(ValueError) as excinfo:
        providers.NaNProvider(config=config)

    message = str(excinfo.value)
    assert "embed" in message
    assert "rerank" in message
    assert "https://embed.example/v1" in message
    assert "https://rerank.example/v1" in message
    assert "loopback" in message


def test_local_only_blocks_the_shared_legacy_url_for_both_capabilities_in_one_error(
    clean_provider_env, no_network
):
    """S2 integration: ``NAN_BASE_URL`` feeds both capabilities, so one remote
    shared URL under the guard is refused naming *both* endpoints in the one
    error -- the fail-closed answer for provider auto is one rejection that
    covers embeddings and rerank alike, never a partial pass."""
    clean_provider_env.setenv("RHIZOMA_LOCAL_ONLY", "true")
    clean_provider_env.setenv("NAN_BASE_URL", "https://api.nan.builders/v1")
    clean_provider_env.setenv("NAN_API_KEY", "sk-legacy")

    with pytest.raises(ValueError) as excinfo:
        provider_config.resolve_provider_config()

    message = str(excinfo.value)
    assert "embed" in message
    assert "rerank" in message
    assert "NAN_BASE_URL" in message
    assert "https://api.nan.builders/v1" in message
    assert "loopback" in message

    # Provider auto degrades instead of raising, like every guard path, and
    # the keyword answer stays available with nothing sent anywhere.
    retriever = sr.SmartRetrieval(store=EmbeddingStore(cache_path=None))
    assert isinstance(retriever.provider, providers.KeywordProvider)
    assert retriever._auto_fallback_reason == "local_only_rejected"

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["id"] for result in results] == [1, 2]
    assert {result["degraded_reason"] for result in results} == {
        "local_only_rejected"
    }

