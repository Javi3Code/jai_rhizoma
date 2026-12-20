"""The settings bridge: the local-first/standalone key mapping consistency.

The bridge is the single mapping between the settings file and the environment
the Python surfaces read (audit-v020 S4: "so Pi and CLI resolve the same
config"). These tests pin that every local-first/standalone key the surfaces
resolve maps to the exact variable those surfaces read -- compared against the
readers' own constants, never a second copy of the string, so a key that drifts
from what a surface reads is a test failure and not a silent misconfiguration:

* ``localStorePath``      -> ``RHIZOMA_LOCAL_STORE_PATH``
  (``sources.LOCAL_STORE_PATH_ENV``, read by ``sources.resolve_local_store_path``
  -- the MCP standalone candidate route and the CLI standalone resolution);
* ``localOnly``           -> ``RHIZOMA_LOCAL_ONLY``
  (``provider_config.LOCAL_ONLY_ENV``, the head of ``LOCAL_ONLY_CHAIN``, read
  by ``provider_config.resolve_local_only``);
* ``engramDb``            -> ``NAN_ENGRAM_DB`` (``sources.EngramSource``);
* ``useEngramCandidates`` -> ``NAN_USE_ENGRAM_CANDIDATES`` (the MCP candidate
  path's own ``os.environ.get`` spelling).

The emitted text is pinned against the guard's own interpretation too: the
bridge prints ``true``/``false`` and ``resolve_local_only`` must read exactly
those spellings. These are contract pins over the shipped mapping -- no bridge
behaviour changed with them (audit-v020 S4 found the mapping already
consistent; the gap was the CLI not reading the same chain, pinned in
``tests/test_standalone_mode.py`` section (e)).
"""

import json
import os
import subprocess
import sys
import tempfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BRIDGE = os.path.join(REPO, "tools", "settings", "settings_bridge.py")
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "tools", "settings")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import provider_config  # noqa: E402
import sources  # noqa: E402
import settings_bridge  # noqa: E402


def _run_bridge(settings: dict) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as scratch:
        path = os.path.join(scratch, "settings.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(settings, handle)
        return subprocess.run(
            [sys.executable, BRIDGE, path],
            capture_output=True,
            text=True,
            cwd=REPO,
        )


# --- the mapping points at the variables the surfaces actually read ----------


def test_local_store_path_maps_to_the_variable_the_standalone_surfaces_read():
    # The bridge target must be the reader's own constant: the MCP standalone
    # route (tools/mcp/rhizoma_mcp.py) and the CLI both resolve through
    # sources.resolve_local_store_path, which reads sources.LOCAL_STORE_PATH_ENV.
    assert settings_bridge.MAPPING["localStorePath"] == sources.LOCAL_STORE_PATH_ENV
    assert sources.LOCAL_STORE_PATH_ENV == "RHIZOMA_LOCAL_STORE_PATH"
    # And the reader resolves exactly what the bridge prints for the key.
    emitted = settings_bridge.env_value("localStorePath", "~/.local/share/rhizoma/store.sqlite3")
    assert sources.resolve_local_store_path(
        {sources.LOCAL_STORE_PATH_ENV: emitted}
    ) == os.path.expanduser("~/.local/share/rhizoma/store.sqlite3")


def test_local_only_maps_to_the_variable_the_guard_reads():
    # provider_config.resolve_local_only reads LOCAL_ONLY_CHAIN, whose head is
    # LOCAL_ONLY_ENV; the bridge must map localOnly to exactly that variable.
    assert settings_bridge.MAPPING["localOnly"] == provider_config.LOCAL_ONLY_ENV
    assert provider_config.LOCAL_ONLY_ENV == "RHIZOMA_LOCAL_ONLY"
    assert provider_config.LOCAL_ONLY_CHAIN[0] == provider_config.LOCAL_ONLY_ENV


def test_the_engram_candidate_keys_map_to_what_the_mcp_path_reads():
    # The default (non-standalone) candidate path reads these two environment
    # spellings; the bridge maps the settings keys to exactly them.
    assert settings_bridge.MAPPING["engramDb"] == "NAN_ENGRAM_DB"
    assert settings_bridge.MAPPING["useEngramCandidates"] == "NAN_USE_ENGRAM_CANDIDATES"


# --- the schema shapes the standalone surfaces accept -------------------------


def test_the_standalone_key_shapes_are_paths_and_guards_not_credentials():
    assert settings_bridge.SCHEMA["localStorePath"] == {
        "type": "string",
        "nullable": True,
    }
    assert settings_bridge.SCHEMA["localOnly"] == {
        "type": "boolean",
        "nullable": True,
    }
    assert not settings_bridge.is_forbidden_key("localStorePath")
    assert not settings_bridge.is_forbidden_key("localOnly")


# --- the emitted text is what the readers interpret ---------------------------


def test_local_only_emits_the_spellings_the_guard_accepts():
    # The bridge prints true/false; resolve_local_only must read exactly those.
    assert settings_bridge.env_value("localOnly", True) == "true"
    assert settings_bridge.env_value("localOnly", False) == "false"
    assert provider_config.resolve_local_only(
        {provider_config.LOCAL_ONLY_ENV: "true"}
    ) is True
    assert provider_config.resolve_local_only(
        {provider_config.LOCAL_ONLY_ENV: "false"}
    ) is False


def test_a_null_or_absent_standalone_key_emits_nothing():
    result = _run_bridge({"localStorePath": None, "localOnly": None})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_the_standalone_keys_emit_their_lines_when_set():
    result = _run_bridge(
        {"localStorePath": "~/.local/share/rhizoma/store.sqlite3", "localOnly": True}
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert "RHIZOMA_LOCAL_STORE_PATH=~/.local/share/rhizoma/store.sqlite3" in lines
    assert "RHIZOMA_LOCAL_ONLY=true" in lines


def test_a_wrong_shape_is_refused_loudly_naming_the_key():
    for settings, key in (
        ({"localStorePath": 42}, "localStorePath"),
        ({"localOnly": "yes"}, "localOnly"),
    ):
        result = _run_bridge(settings)
        assert result.returncode == 1
        assert "Validation Error" in result.stderr
        assert key in result.stderr
        assert result.stdout == ""
