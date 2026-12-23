"""T15 (consolidation-guarantees wave 3): non-secret provider settings keys.

The skill gap this closes: "CLI provider resolution stays env-only (no
settings provider keys)". The CLI's provider resolution now reads the settings
chain's non-secret provider keys -- the ones ``tools/settings/settings_bridge.py``
maps (``provider``, ``embedBaseUrl``, ``embedModel``, ``rerankBaseUrl``,
``rerankModel``, ``timeoutSeconds``, ``maxRetries`` and the ``jai*`` family) --
and feeds them into the same resolution the environment chain feeds
(``provider_config.resolve_provider_config`` / ``resolve_provider_name``).

The resolution order is preserved: constructor argument > env > settings >
default. A settings key feeds the resolution only where the environment is
silent for the variable's chain -- any non-blank entry of the chain already
set in the environment means the environment spoke, and the settings key stays
out (env beats settings, chain by chain).

The hard rule: credentials live only in the environment, never in a settings
file. The CLI's provider-key mapping is a whitelist of non-secret keys, so a
credential-shaped settings key (``apiKey``, ``api_key``, ``token``, ...) is
never read -- it is not in the mapping, so it cannot reach the resolution, and
the API-key chains stay environment-only. A URL value carrying userinfo (a
credential in the URL) is refused loudly, exactly as the bridge's ``validate_url``
refuses it.

Every behavioral test runs through ``main(argv)`` -- the CLI's public
interface -- and observes the ``rhiz doctor`` report, the CLI's provider-
resolution surface. The two unit pins at the end pin the mapping's shape
(bridge consistency, non-secret whitelist) and the bridge's own credential
refusal (a PRESERVE pin of existing behavior).
"""

import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import rhizoma_cli  # noqa: E402

from provider_config import resolve_provider_config  # noqa: E402

# The provider-chain variables the doctor surface reads, the credential chains
# (the hard rule: they stay environment-only), and the settings overrides:
# every test starts with none of them set.
PROVIDER_ENV_KEYS = (
    "RHIZOMA_PROVIDER", "JAI_CTX_PROVIDER", "NAN_PROVIDER",
    "RHIZOMA_EMBED_BASE_URL", "JAI_CTX_EMBED_BASE_URL", "NAN_EMBED_BASE_URL",
    "NAN_BASE_URL",
    "RHIZOMA_EMBED_MODEL", "JAI_CTX_EMBED_MODEL", "NAN_EMBED_MODEL",
    "RHIZOMA_RERANK_BASE_URL", "JAI_CTX_RERANK_BASE_URL", "NAN_RERANK_BASE_URL",
    "RHIZOMA_RERANK_MODEL", "JAI_CTX_RERANK_MODEL", "NAN_RERANK_MODEL",
    "RHIZOMA_TIMEOUT", "JAI_CTX_TIMEOUT", "NAN_TIMEOUT",
    "RHIZOMA_MAX_RETRIES", "JAI_CTX_MAX_RETRIES", "NAN_MAX_RETRIES",
    "RHIZOMA_MAX_RETRY_WAIT", "JAI_CTX_MAX_RETRY_WAIT", "NAN_MAX_RETRY_WAIT",
    "RHIZOMA_EMBED_API_KEY", "JAI_CTX_EMBED_API_KEY", "NAN_EMBED_API_KEY",
    "NAN_API_KEY",
    "RHIZOMA_RERANK_API_KEY", "JAI_CTX_RERANK_API_KEY", "NAN_RERANK_API_KEY",
    "RHIZOMA_SETTINGS", "SMART_RETRIEVAL_SETTINGS",
)

DEFAULT_EMBED_URL = "https://api.nan.builders/v1"
DEFAULT_EMBED_MODEL = "qwen3-embedding"
DEFAULT_RERANK_MODEL = "rerank"


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """A clean environment over a temporary HOME: the settings chain finds
    nothing unless the test points it at a file, and no provider variable the
    host environment carries decides what these tests resolve."""
    for key in PROVIDER_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "cli-home"))
    monkeypatch.setenv("NAN_MEMORY_GRAPH_PATH", "off")
    return tmp_path


def _run(argv):
    """``main(argv)`` with the captured streams, as ``(code, out, err)``."""
    import contextlib
    import io

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def _write_settings(tmp_path, document, name="rhizoma.json"):
    path = tmp_path / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return str(path)


# --- settings-only resolution (no environment) --------------------------------


def test_settings_only_provider_resolution_works_without_env(isolated_env, monkeypatch):
    # The gap this task closes: with no provider variable in the environment,
    # the settings chain's non-secret provider keys feed the resolution --
    # the doctor report quotes them, and the report says where they came from.
    settings = _write_settings(
        isolated_env,
        {
            "provider": "keyword",
            "embedBaseUrl": "http://127.0.0.1:9000/v1",
            "embedModel": "settings-embed-model",
            "rerankBaseUrl": "http://127.0.0.1:9001/v1",
            "rerankModel": "settings-rerank-model",
        },
    )
    monkeypatch.setenv("RHIZOMA_SETTINGS", settings)

    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    assert report["provider"] == "keyword"
    assert report["embed"]["base_url"] == "http://127.0.0.1:9000/v1"
    assert report["embed"]["model"] == "settings-embed-model"
    assert report["rerank"]["base_url"] == "http://127.0.0.1:9001/v1"
    assert report["rerank"]["model"] == "settings-rerank-model"
    assert report["settings_source"] == "settings"


# --- env beats settings, chain by chain ---------------------------------------


def test_env_beats_settings_per_chain(isolated_env, monkeypatch):
    # The environment spoke for the embed chain (RHIZOMA_EMBED_BASE_URL set):
    # the settings embedBaseUrl stays out. The environment was silent for the
    # rerank chain: the settings rerankBaseUrl feeds it. Env beats settings,
    # and the report names both sources honestly.
    monkeypatch.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8000/v1")
    settings = _write_settings(
        isolated_env,
        {
            "embedBaseUrl": "http://127.0.0.1:9000/v1",
            "rerankBaseUrl": "http://127.0.0.1:9001/v1",
        },
    )
    monkeypatch.setenv("RHIZOMA_SETTINGS", settings)

    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    assert report["embed"]["base_url"] == "http://127.0.0.1:8000/v1"
    assert report["rerank"]["base_url"] == "http://127.0.0.1:9001/v1"
    assert report["settings_source"] == "env+settings"


def test_env_shared_fallback_beats_the_settings_key(isolated_env, monkeypatch):
    # The legacy shared fallback NAN_BASE_URL sits at the tail of both endpoint
    # chains: with it set in the environment, the environment spoke for the
    # embed chain, and the settings embedBaseUrl must not overtake it (env
    # beats settings -- the chain check is per variable's chain, not per
    # capability).
    monkeypatch.setenv("NAN_BASE_URL", "http://127.0.0.1:8000/v1")
    settings = _write_settings(
        isolated_env, {"embedBaseUrl": "http://127.0.0.1:9000/v1"}
    )
    monkeypatch.setenv("RHIZOMA_SETTINGS", settings)

    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    assert report["embed"]["base_url"] == "http://127.0.0.1:8000/v1"


# --- the hard rule: credentials stay environment-only --------------------------


def test_credential_shaped_settings_keys_are_never_read(isolated_env, monkeypatch):
    # A settings file carrying credential-shaped keys must not change the
    # resolution at all: the CLI's provider-key mapping is a whitelist of
    # non-secret keys, so the credential keys are never read. The report with
    # the credential keys is byte-identical to the report without them, and no
    # credential value reaches the process environment.
    clean = _write_settings(
        isolated_env,
        {"embedBaseUrl": "http://127.0.0.1:9000/v1"},
        name="clean.json",
    )
    dirty = _write_settings(
        isolated_env,
        {
            "embedBaseUrl": "http://127.0.0.1:9000/v1",
            "apiKey": "sk-settings-secret-1",
            "api_key": "sk-settings-secret-2",
            "token": "tok-settings-secret-3",
            "embedApiKey": "sk-settings-secret-4",
        },
        name="dirty.json",
    )

    monkeypatch.setenv("RHIZOMA_SETTINGS", clean)
    code_a, out_a, err_a = _run(["doctor", "--no-probe"])
    monkeypatch.setenv("RHIZOMA_SETTINGS", dirty)
    code_b, out_b, err_b = _run(["doctor", "--no-probe"])

    assert (code_a, out_a, err_a) == (code_b, out_b, err_b)
    assert code_a == 0
    report = json.loads(out_a)
    assert report["embed"]["base_url"] == "http://127.0.0.1:9000/v1"
    # The credential never reached the process environment: the CLI reads the
    # settings file, it never writes one.
    for value in os.environ.values():
        assert "sk-settings-secret" not in value
        assert "tok-settings-secret" not in value


def test_a_url_carrying_userinfo_is_refused_as_a_credential(isolated_env, monkeypatch):
    # A URL with a userinfo section is a credential in the settings file --
    # the one thing this chain refuses to hold (the bridge's ``validate_url``
    # refuses it the same way). The CLI refuses it loudly, names the key, and
    # the credential never reaches the resolution environment.
    settings = _write_settings(
        isolated_env,
        {"embedBaseUrl": "http://user:pass@127.0.0.1:9000/v1"},
        name="userinfo.json",
    )
    monkeypatch.setenv("RHIZOMA_SETTINGS", settings)

    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 1
    assert out == ""
    assert "embedBaseUrl" in err
    for value in os.environ.values():
        assert "user:pass" not in value


def test_a_wrong_shaped_provider_settings_value_is_refused_loudly(isolated_env, monkeypatch):
    # A non-string value on a string key is a loud refusal naming the key --
    # the same shape rule the CLI already applies to ``localStorePath`` --
    # never a silent fall back to the default.
    settings = _write_settings(isolated_env, {"embedBaseUrl": 42}, name="bad.json")
    monkeypatch.setenv("RHIZOMA_SETTINGS", settings)

    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 1
    assert out == ""
    assert "embedBaseUrl" in err


# --- absent keys = byte-identical default ---------------------------------------


def test_absent_provider_keys_are_byte_identical_defaults(isolated_env, monkeypatch):
    # No settings file, a file that carries none of the provider keys, and a
    # file that carries them all as null: all three resolve byte-identically
    # to the shipped default -- today's behavior, unchanged.
    code_a, out_a, err_a = _run(["doctor", "--no-probe"])

    other = _write_settings(isolated_env, {"topK": 5}, name="other.json")
    monkeypatch.setenv("RHIZOMA_SETTINGS", other)
    code_b, out_b, err_b = _run(["doctor", "--no-probe"])

    nulls = _write_settings(
        isolated_env,
        {
            "provider": None,
            "embedBaseUrl": None,
            "embedModel": None,
            "rerankBaseUrl": None,
            "rerankModel": None,
            "timeoutSeconds": None,
            "maxRetries": None,
        },
        name="nulls.json",
    )
    monkeypatch.setenv("RHIZOMA_SETTINGS", nulls)
    code_c, out_c, err_c = _run(["doctor", "--no-probe"])

    assert (code_a, out_a, err_a) == (code_b, out_b, err_b)
    assert (code_a, out_a, err_a) == (code_c, out_c, err_c)
    report = json.loads(out_a)
    assert report["embed"]["base_url"] == DEFAULT_EMBED_URL
    assert report["embed"]["model"] == DEFAULT_EMBED_MODEL
    assert report["rerank"]["base_url"] == DEFAULT_EMBED_URL
    assert report["rerank"]["model"] == DEFAULT_RERANK_MODEL
    assert report["settings_source"] == "env"


# --- the numeric keys feed the same resolution the env chain feeds --------------


def test_timeout_and_retries_settings_keys_feed_the_resolution(isolated_env, monkeypatch):
    # ``timeoutSeconds`` / ``maxRetries`` are the shipped example's integer
    # keys: they feed the same resolver the environment chain feeds, and the
    # environment still wins where it speaks.
    document = {"timeoutSeconds": 7, "maxRetries": 1}
    merged, injected = rhizoma_cli._provider_settings_env(document)
    assert merged["NAN_TIMEOUT"] == "7"
    assert merged["NAN_MAX_RETRIES"] == "1"
    assert injected == {"NAN_TIMEOUT": "timeoutSeconds", "NAN_MAX_RETRIES": "maxRetries"}
    config = resolve_provider_config(merged)
    assert config.timeout == 7.0
    assert config.max_retries == 1

    monkeypatch.setenv("NAN_TIMEOUT", "3")
    merged, injected = rhizoma_cli._provider_settings_env(document)
    assert merged["NAN_TIMEOUT"] == "3"
    assert "NAN_TIMEOUT" not in injected
    assert resolve_provider_config(merged).timeout == 3.0


# --- the mapping's shape: bridge-consistent and non-secret ----------------------


def test_the_provider_key_mapping_is_bridge_consistent_and_non_secret():
    # Every key the CLI reads is a key the bridge maps, to the same variable
    # (the bridge is the single source of truth for the mapping), and no key
    # the CLI reads is credential-shaped.
    sys.path.insert(0, str(REPO / "tools" / "settings"))
    import settings_bridge

    assert rhizoma_cli.PROVIDER_SETTINGS_ENV, "the mapping must not be empty"
    for key, env_var in rhizoma_cli.PROVIDER_SETTINGS_ENV.items():
        assert settings_bridge.MAPPING.get(key) == env_var, key
        assert not settings_bridge.is_forbidden_key(key), key


def test_the_bridge_refuses_credential_shaped_keys():
    # PRESERVE pin: the bridge's own credential refusal is unchanged -- a
    # credential-shaped key fails validation at the bridge boundary too, so
    # the two surfaces agree on what a settings file may hold.
    sys.path.insert(0, str(REPO / "tools" / "settings"))
    import settings_bridge

    for key in ("apiKey", "api_key", "token", "embedApiKey", "NAN_API_KEY"):
        with pytest.raises(ValueError):
            settings_bridge.validate_setting(key, "x")