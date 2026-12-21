"""Focused contract tests for the Gaia CLI surface ``rhiz gaia ...`` (G2).

Spec: ``odd/tasks/gaia.md`` G2 -- S1 (the provisionable, opt-in agent:
provisioning writes the settings keys the bridge accepts, never a credential,
and the deterministic path needs no key and no network), S2 (manual launch and
a scheduler-friendly cron/kron line, stable exit codes, the single-flight lock
refusing overlapping runs without corruption).

Every pin here goes through ``rhizoma_cli.main(argv)`` or the settings bridge
subprocess -- the CLI wrapper's contract, not the engine's (``tests/test_gaia.py``
pins the engine). No test touches the real ``~/.pi/agent`` or
``~/.local/share/rhizoma``: every settings file, store and state dir is a
``tmp_path``, and the outbound network is pinned refused wherever the test
names it.

Exit codes follow the documented CLI contract: 0 success (one JSON document on
stdout), 1 runtime or validation error (``rhiz: ...`` on stderr, empty stdout),
2 usage.
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
TOOLS = REPO / "tools"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import rhizoma_cli  # noqa: E402

from local_store import LocalStore  # noqa: E402
from memory_stack import Observation  # noqa: E402

SETTINGS_BRIDGE = TOOLS / "settings" / "settings_bridge.py"

# The environment knobs this repository reads; the gaia CLI must behave the
# same with none of them set, so every test starts from a clean slate. The
# gaia family itself (``RHIZOMA_GAIA_*``) and the standalone store path are
# included: a test that needs one sets it explicitly.
CLEAN_ENV_KEYS = (
    "NAN_API_KEY", "OPENAI_API_KEY", "NAN_BASE_URL", "OPENAI_BASE_URL",
    "NAN_PROVIDER", "RHIZOMA_PROVIDER", "RHIZOMA_LOCAL_ONLY",
    "JAI_CTX_LOCAL_ONLY", "RHIZOMA_STRICT", "NAN_STRICT",
    "RHIZOMA_SETTINGS", "SMART_RETRIEVAL_SETTINGS",
    "RHIZOMA_EMBED_BASE_URL", "NAN_EMBED_BASE_URL", "RHIZOMA_EMBED_API_KEY",
    "NAN_EMBED_API_KEY", "RHIZOMA_EMBED_MODEL", "NAN_EMBED_MODEL",
    "RHIZOMA_RERANK_BASE_URL", "NAN_RERANK_BASE_URL",
    "RHIZOMA_RERANK_API_KEY", "NAN_RERANK_API_KEY", "RHIZOMA_RERANK_MODEL",
    "NAN_RERANK_MODEL", "NAN_ENGRAM_DB",
    "RHIZOMA_LOCAL_STORE_PATH",
    "RHIZOMA_GAIA_ENABLED", "RHIZOMA_GAIA_STORE_PATH",
    "RHIZOMA_GAIA_STATE_DIR", "RHIZOMA_GAIA_BATCH_SIZE",
    "RHIZOMA_GAIA_MAX_STATE_BYTES", "RHIZOMA_GAIA_AGENT_MODEL",
    "RHIZOMA_GAIA_AGENT_BASE_URL", "RHIZOMA_GAIA_AGENT_API_KEY",
)

NOW = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
DAY = timedelta(days=1)

DUP_CONTENT = (
    "El usuario configura el proyecto rhizoma en el servidor local de la "
    "empresa cada lunes por la manana"
)


def _iso(days_ago=0.0):
    return (NOW - days_ago * DAY).isoformat()


def _seed_observations():
    """Five deterministic observations: a duplicate pair, one stale low-retention
    item and two fresh ones."""
    return [
        Observation(
            id="dup-a", title="dup-a", content=DUP_CONTENT,
            source="seed", tags=(), valid_from=_iso(days_ago=10),
        ),
        Observation(
            id="dup-b", title="dup-b", content=DUP_CONTENT,
            source="seed", tags=(), valid_from=_iso(days_ago=10),
        ),
        Observation(
            id="stale-old", title="stale-old",
            content="El usuario usaba el servidor antiguo antes de la migracion",
            source="seed", tags=(), valid_from=_iso(days_ago=400), salience=0.1,
        ),
        Observation(
            id="fresh-fact", title="fresh-fact",
            content="El usuario accede al repositorio principal cada manana",
            source="seed", tags=(), valid_from=_iso(days_ago=1), salience=0.9,
        ),
        Observation(
            id="fresh-note", title="fresh-note",
            content="El informe mensual se revisa en el equipo",
            source="seed", tags=(), valid_from=_iso(days_ago=2),
        ),
    ]


def _seed_store(path):
    store = LocalStore(path)
    store.write(_seed_observations())
    return store


def _run(argv, env=None):
    """``main(argv)`` with the captured streams, as ``(code, out, err)``."""
    import contextlib
    import io

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def gaia_env(tmp_path, monkeypatch):
    """A clean environment with the settings file pointed at ``tmp_path``."""
    for key in CLEAN_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    settings = tmp_path / "rhizoma.json"
    monkeypatch.setenv("RHIZOMA_SETTINGS", str(settings))
    return tmp_path


def _write_settings(path, document):
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


# --- provision: the opt-in approval written into the settings chain -----------


def test_provision_writes_the_gaia_keys_and_preserves_existing(gaia_env):
    settings = gaia_env / "rhizoma.json"
    _write_settings(
        settings,
        {
            "enabled": True,
            "transport": "native",
            "localOnly": True,
            "topK": 5,
        },
    )
    store = str(gaia_env / "store.sqlite3")
    state = str(gaia_env / "gaia-state")
    code, out, err = _run(
        [
            "gaia", "provision",
            "--path", str(settings),
            "--store-path", store,
            "--state-dir", state,
            "--agent-model", "qwen-local",
            "--agent-base-url", "http://127.0.0.1:8082/v1",
            "--batch-size", "7",
            "--max-state-bytes", "1048576",
        ]
    )
    assert code == 0, err
    assert err == ""
    document = json.loads(settings.read_text(encoding="utf-8"))
    # The opt-in approval and every stated key land in the file.
    assert document["gaiaEnabled"] is True
    assert document["gaiaStorePath"] == store
    assert document["gaiaStateDir"] == state
    assert document["gaiaAgentModel"] == "qwen-local"
    assert document["gaiaAgentBaseUrl"] == "http://127.0.0.1:8082/v1"
    assert document["gaiaBatchSize"] == 7
    assert document["gaiaMaxStateBytes"] == 1048576
    # The pre-existing keys survive the non-destructive merge untouched.
    assert document["enabled"] is True
    assert document["transport"] == "native"
    assert document["localOnly"] is True
    assert document["topK"] == 5
    # The report names the path and the written keys, and is not a dry run.
    report = json.loads(out)
    assert report["path"] == str(settings)
    assert report["dry_run"] is False
    assert report["written"]["gaiaEnabled"] is True


def test_provision_dry_run_writes_nothing(gaia_env):
    settings = gaia_env / "rhizoma.json"
    _write_settings(settings, {"localOnly": True})
    before = settings.read_bytes()
    code, out, err = _run(
        [
            "gaia", "provision",
            "--path", str(settings),
            "--store-path", str(gaia_env / "store.sqlite3"),
            "--batch-size", "7",
            "--dry-run",
        ]
    )
    assert code == 0, err
    report = json.loads(out)
    assert report["dry_run"] is True
    assert report["written"]["gaiaBatchSize"] == 7
    assert settings.read_bytes() == before, "dry-run must not write"


def test_provision_is_atomic_and_leaves_no_temp_file(gaia_env):
    settings = gaia_env / "rhizoma.json"
    _write_settings(settings, {"localOnly": True})
    code, out, err = _run(
        ["gaia", "provision", "--path", str(settings), "--state-dir",
         str(gaia_env / "gaia-state")]
    )
    assert code == 0, err
    assert sorted(p.name for p in gaia_env.iterdir() if p.name.startswith(".")) == []
    assert settings.is_file()
    assert json.loads(settings.read_text())["gaiaEnabled"] is True


def test_provision_refuses_a_credential_shaped_value(gaia_env):
    settings = gaia_env / "rhizoma.json"
    _write_settings(settings, {"localOnly": True})
    before = settings.read_bytes()
    code, out, err = _run(
        [
            "gaia", "provision",
            "--path", str(settings),
            "--agent-base-url", "http://user:secret@127.0.0.1:8082/v1",
        ]
    )
    assert code == 1
    assert out == ""
    assert "rhiz:" in err
    assert settings.read_bytes() == before, "a refused provision writes nothing"


def test_provision_never_writes_a_credential(gaia_env):
    settings = gaia_env / "rhizoma.json"
    _write_settings(settings, {"localOnly": True})
    code, out, err = _run(
        [
            "gaia", "provision",
            "--path", str(settings),
            "--agent-model", "qwen-local",
            "--agent-base-url", "http://127.0.0.1:8082/v1",
        ]
    )
    assert code == 0, err
    document = json.loads(settings.read_text(encoding="utf-8"))
    credential_words = ("apikey", "token", "secret", "password", "passwd")
    for key in document:
        squashed = "".join(ch for ch in key.lower() if ch.isalnum())
        assert "apikey" not in squashed
        assert not key.endswith(tuple(w.capitalize() for w in credential_words))
    # The CLI offers no flag that could carry a credential.
    help_code, help_out, _ = _run(["gaia", "provision", "--help"])
    assert help_code == 0
    assert "api-key" not in help_out
    assert "apikey" not in help_out.lower()


def test_provision_refuses_an_existing_document_the_bridge_rejects(gaia_env):
    # PRESERVE: the merged document must pass the bridge, so a file that
    # already carries a credential-shaped key is refused loudly instead of
    # being written over.
    settings = gaia_env / "rhizoma.json"
    _write_settings(settings, {"apiKey": "not-a-real-key", "localOnly": True})
    before = settings.read_bytes()
    code, out, err = _run(["gaia", "provision", "--path", str(settings)])
    assert code == 1
    assert out == ""
    assert "apiKey" in err
    assert settings.read_bytes() == before


# --- run: bounded incremental cycles over a seeded LocalStore ------------------


def _gaia_run_args(gaia_env, extra=()):
    return [
        "gaia", "run",
        "--store", str(gaia_env / "store.sqlite3"),
        "--state-dir", str(gaia_env / "gaia-state"),
        *extra,
    ]


def test_run_is_bounded_and_resumes_from_the_cursor(gaia_env, monkeypatch):
    monkeypatch.setenv("RHIZOMA_GAIA_ENABLED", "1")
    _seed_store(gaia_env / "store.sqlite3")
    first_code, first_out, first_err = _run(
        _gaia_run_args(gaia_env, ["--batch-size", "2"])
    )
    assert first_code == 0, first_err
    first = json.loads(first_out)
    assert first["op"] == "run"
    assert first["window"]["count"] == 2, "the run is bounded by batch_size"
    assert first["cursor_after"] is not None, "the cursor advanced"
    assert first["footprint_bytes"] > 0, "the observed footprint is reported"

    second_code, second_out, second_err = _run(
        _gaia_run_args(gaia_env, ["--batch-size", "2"])
    )
    assert second_code == 0, second_err
    second = json.loads(second_out)
    assert second["cursor_before"] == first["cursor_after"]
    assert second["window"]["count"] == 2
    assert second["run_id"] != first["run_id"]

    third_code, third_out, third_err = _run(
        _gaia_run_args(gaia_env, ["--batch-size", "2"])
    )
    assert third_code == 0, third_err
    third = json.loads(third_out)
    assert third["window"]["count"] == 1
    assert third["window"]["exhausted"] is True
    assert third["cursor_after"] is None, "an exhausted window resets the cursor"


def test_run_requires_the_opt_in(gaia_env):
    _seed_store(gaia_env / "store.sqlite3")
    code, out, err = _run(_gaia_run_args(gaia_env))
    assert code == 1
    assert out == ""
    assert "provision" in err, "the refusal names the remedy"


def test_run_accepts_the_env_opt_in_and_the_once_flag(gaia_env):
    os.environ["RHIZOMA_GAIA_ENABLED"] = "1"
    try:
        _seed_store(gaia_env / "store.sqlite3")
        code, out, err = _run(_gaia_run_args(gaia_env, ["--once"]))
        assert code == 0, err
        report = json.loads(out)
        assert report["op"] == "run"
        assert report["window"]["count"] == 5, "the default batch covers all five"
    finally:
        os.environ.pop("RHIZOMA_GAIA_ENABLED", None)


def test_run_deterministic_never_touches_the_network(gaia_env, monkeypatch):
    def _refuse(*args, **kwargs):
        raise AssertionError("the deterministic gaia path made an outbound call")

    monkeypatch.setattr("urllib.request.urlopen", _refuse)
    monkeypatch.setenv("RHIZOMA_GAIA_ENABLED", "1")
    _seed_store(gaia_env / "store.sqlite3")
    code, out, err = _run(_gaia_run_args(gaia_env))
    assert code == 0, err
    report = json.loads(out)
    reorder = report["ops"]["reorder"]
    assert reorder["planner"] == "deterministic"
    assert reorder["model_calls"] == 0


def test_status_and_trace_are_readouts(gaia_env, monkeypatch):
    monkeypatch.setenv("RHIZOMA_GAIA_ENABLED", "1")
    _seed_store(gaia_env / "store.sqlite3")
    run_code, run_out, run_err = _run(_gaia_run_args(gaia_env))
    assert run_code == 0, run_err
    run_report = json.loads(run_out)
    purged = run_report["ops"]["purge"]["counts"]["quarantined"]
    assert purged >= 1, "the run's purge has candidates in the seed"

    status_code, status_out, status_err = _run(
        [
            "gaia", "status",
            "--store", str(gaia_env / "store.sqlite3"),
            "--state-dir", str(gaia_env / "gaia-state"),
        ]
    )
    assert status_code == 0, status_err
    status = json.loads(status_out)
    assert status["op"] == "status"
    assert status["exists"] is True
    assert status["cursor"] == {"last_key": None}
    assert status["counters"]["runs"] >= 1
    assert status["footprint"]["total_bytes"] > 0
    assert status["caps"]["max_state_bytes"] > 0
    # LocalStore offers delete: the run's purge physically removes the
    # quarantined rows, so the store lost exactly that many.
    assert status["store_rows"] == 5 - purged

    trace_code, trace_out, trace_err = _run(
        [
            "gaia", "trace",
            "--store", str(gaia_env / "store.sqlite3"),
            "--state-dir", str(gaia_env / "gaia-state"),
            "--limit", "5",
        ]
    )
    assert trace_code == 0, trace_err
    trace = json.loads(trace_out)
    assert trace["op"] == "trace"
    assert trace["entry_count"] == 5
    assert trace["footprint_bytes"] > 0


def test_status_works_before_any_provisioning(gaia_env):
    # Read-only readouts need no opt-in: they write nothing.
    code, out, err = _run(
        [
            "gaia", "status",
            "--store", str(gaia_env / "missing.sqlite3"),
            "--state-dir", str(gaia_env / "fresh-state"),
        ]
    )
    assert code == 0, err
    status = json.loads(out)
    assert status["exists"] is False
    assert status["counters"]["runs"] == 0


def test_purge_then_restore_round_trip(gaia_env, monkeypatch):
    monkeypatch.setenv("RHIZOMA_GAIA_ENABLED", "1")
    _seed_store(gaia_env / "store.sqlite3")
    common = [
        "--store", str(gaia_env / "store.sqlite3"),
        "--state-dir", str(gaia_env / "gaia-state"),
    ]
    purge_code, purge_out, purge_err = _run(["gaia", "purge", *common])
    assert purge_code == 0, purge_err
    purge = json.loads(purge_out)
    quarantined = {row["key"] for row in purge["quarantined"]}
    assert "stale-old" in quarantined, "the stale low-retention item is quarantined"

    restore_code, restore_out, restore_err = _run(
        ["gaia", "restore", *common, "--key", "stale-old"]
    )
    assert restore_code == 0, restore_err
    restore = json.loads(restore_out)
    assert restore["restored"] == ["stale-old"]

    store = LocalStore(gaia_env / "store.sqlite3")
    assert store.read("stale-old"), "the restored memory is back in the store"


def test_store_resolves_from_the_env_chain(gaia_env, monkeypatch):
    # No --store flag: the chain's env link names the seeded store.
    monkeypatch.setenv("RHIZOMA_GAIA_ENABLED", "1")
    monkeypatch.setenv(
        "RHIZOMA_GAIA_STORE_PATH", str(gaia_env / "env-store.sqlite3")
    )
    _seed_store(gaia_env / "env-store.sqlite3")
    code, out, err = _run(
        [
            "gaia", "status",
            "--state-dir", str(gaia_env / "gaia-state"),
        ]
    )
    assert code == 0, err
    assert json.loads(out)["store_rows"] == 5


# --- the single-flight lock ----------------------------------------------------


def test_lock_conflict_exits_1_without_corruption(gaia_env, monkeypatch):
    monkeypatch.setenv("RHIZOMA_GAIA_ENABLED", "1")
    _seed_store(gaia_env / "store.sqlite3")
    state_dir = gaia_env / "gaia-state"
    state_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    (state_dir / "run.lock").write_text(
        json.dumps(
            {"pid": os.getpid(), "started_at": started, "ttl": 300},
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    store_before = LocalStore(gaia_env / "store.sqlite3").observations()
    code, out, err = _run(_gaia_run_args(gaia_env))
    assert code == 1
    assert out == ""
    assert err.startswith("rhiz: ")
    assert "lock" in err
    assert not (state_dir / "state.json").exists(), "no state was written"
    store_after = LocalStore(gaia_env / "store.sqlite3").observations()
    assert [(row.id, row.content) for row in store_after] == [
        (row.id, row.content) for row in store_before
    ], "the store was not touched"


# --- usage errors ----------------------------------------------------------------


def test_bad_usage_exits_2(gaia_env):
    code, out, err = _run(["gaia"])
    assert code == 2
    assert out == ""
    assert "usage" in err.lower()

    code, out, err = _run(["gaia", "not-an-operation"])
    assert code == 2
    assert out == ""

    code, out, err = _run(
        [
            "gaia", "trace",
            "--store", str(gaia_env / "store.sqlite3"),
            "--state-dir", str(gaia_env / "gaia-state"),
            "--limit", "0",
        ]
    )
    assert code == 2
    assert out == ""


# --- the scheduler-friendly line (S2) --------------------------------------------


def test_cron_print_emits_a_scheduler_line(gaia_env):
    store = str(gaia_env / "store.sqlite3")
    state = str(gaia_env / "gaia-state")
    code, out, err = _run(
        [
            "gaia", "cron", "--print",
            "--store", store,
            "--state-dir", state,
            "--schedule", "*/30 * * * *",
        ]
    )
    assert code == 0, err
    report = json.loads(out)
    line = report["cron_line"]
    assert line.startswith("*/30 * * * * ")
    assert "gaia run" in line
    assert "--json" in line
    assert "--store" in line and store in line
    assert "--state-dir" in line and state in line
    # The launcher is an absolute path (or the python -m form), and the line
    # is one line: a crontab entry, never a multi-line blob. The first five
    # whitespace-separated fields are the schedule.
    tokens = line.split()
    launcher = tokens[5]
    assert launcher.startswith("/") or " -m rhizoma_cli" in line
    assert "\n" not in line
    # The user's crontab is never touched: the command only prints, and it
    # writes nothing at all.
    assert list(gaia_env.iterdir()) == []


def test_cron_defaults_to_the_half_hour_schedule(gaia_env):
    code, out, err = _run(["gaia", "cron", "--print"])
    assert code == 0, err
    report = json.loads(out)
    assert report["cron_line"].startswith("*/30 * * * * ")
    assert report["schedule"] == "*/30 * * * *"


def test_provision_can_print_the_suggested_schedule(gaia_env):
    settings = gaia_env / "rhizoma.json"
    code, out, err = _run(
        [
            "gaia", "provision",
            "--path", str(settings),
            "--store-path", str(gaia_env / "store.sqlite3"),
            "--state-dir", str(gaia_env / "gaia-state"),
            "--schedule", "0 * * * *",
        ]
    )
    assert code == 0, err
    report = json.loads(out)
    assert report["schedule"] == "0 * * * *"
    assert "gaia run" in report["cron_line"]


# --- localOnly on the optional agent endpoint (S1 guard) -------------------------


def test_local_only_refuses_a_non_loopback_agent_without_outbound(
    gaia_env, monkeypatch
):
    def _refuse(*args, **kwargs):
        raise AssertionError("local-only gaia reached the network")

    monkeypatch.setattr("urllib.request.urlopen", _refuse)
    monkeypatch.setenv("RHIZOMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("RHIZOMA_GAIA_ENABLED", "1")
    monkeypatch.setenv(
        "RHIZOMA_GAIA_AGENT_BASE_URL", "https://api.nan.builders/v1"
    )
    monkeypatch.setenv("RHIZOMA_GAIA_AGENT_MODEL", "qwen-local")
    _seed_store(gaia_env / "store.sqlite3")
    code, out, err = _run(
        [
            "gaia", "reorder",
            "--store", str(gaia_env / "store.sqlite3"),
            "--state-dir", str(gaia_env / "gaia-state"),
        ]
    )
    assert code == 0, err
    report = json.loads(out)
    assert report["planner"] == "deterministic", "the model path was refused"
    agent = report["agent"]
    assert agent["configured"] is True
    assert agent["used"] is False
    assert "local-only" in agent["refusal"]


def test_loopback_agent_config_is_accepted(gaia_env, monkeypatch):
    monkeypatch.setenv("RHIZOMA_GAIA_ENABLED", "1")
    monkeypatch.setenv(
        "RHIZOMA_GAIA_AGENT_BASE_URL", "http://127.0.0.1:8082/v1"
    )
    monkeypatch.setenv("RHIZOMA_GAIA_AGENT_MODEL", "qwen-local")
    _seed_store(gaia_env / "store.sqlite3")
    code, out, err = _run(
        [
            "gaia", "reorder",
            "--store", str(gaia_env / "store.sqlite3"),
            "--state-dir", str(gaia_env / "gaia-state"),
        ]
    )
    assert code == 0, err
    report = json.loads(out)
    agent = report["agent"]
    assert agent["configured"] is True
    assert agent["used"] is True
    assert agent["refusal"] is None
    # The loopback endpoint had no server behind it: the engine's own hook
    # failure mapping falls back to the deterministic planner, and the report
    # says so -- never a crash, never a credential.
    assert report["planner"] in ("model", "deterministic")
    assert "secret" not in out


# --- the settings bridge: the new keys round-trip, unknown keys stay refused -----


def _tmp_settings(document, tmp_path):
    """One settings document under ``tmp_path``, as the bridge's input.

    The file lives in the test's own temp directory, so the suite's teardown
    removes it -- no scratch outlives the test.
    """
    path = tmp_path / "bridge-settings.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return str(path)


def test_bridge_round_trips_the_gaia_keys(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SETTINGS_BRIDGE),
         _tmp_settings({
             "gaiaEnabled": True,
             "gaiaStorePath": "~/.local/share/rhizoma/store.sqlite3",
             "gaiaStateDir": "~/.local/share/rhizoma/gaia",
             "gaiaBatchSize": 25,
             "gaiaMaxStateBytes": 1048576,
             "gaiaAgentModel": "qwen-local",
             "gaiaAgentBaseUrl": "http://127.0.0.1:8082/v1",
         }, tmp_path)],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().split("\n")
    assert "RHIZOMA_GAIA_ENABLED=true" in lines
    assert "RHIZOMA_GAIA_STORE_PATH=~/.local/share/rhizoma/store.sqlite3" in lines
    assert "RHIZOMA_GAIA_STATE_DIR=~/.local/share/rhizoma/gaia" in lines
    assert "RHIZOMA_GAIA_BATCH_SIZE=25" in lines
    assert "RHIZOMA_GAIA_MAX_STATE_BYTES=1048576" in lines
    assert "RHIZOMA_GAIA_AGENT_MODEL=qwen-local" in lines
    assert "RHIZOMA_GAIA_AGENT_BASE_URL=http://127.0.0.1:8082/v1" in lines


def test_bridge_null_gaia_keys_emit_nothing(tmp_path):
    path = _tmp_settings(
        {
            "gaiaEnabled": None,
            "gaiaStorePath": None,
            "gaiaStateDir": None,
            "gaiaBatchSize": None,
            "gaiaMaxStateBytes": None,
            "gaiaAgentModel": None,
            "gaiaAgentBaseUrl": None,
        },
        tmp_path,
    )
    result = subprocess.run(
        [sys.executable, str(SETTINGS_BRIDGE), path],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_bridge_refuses_bad_gaia_values(tmp_path):
    for index, (document, needle) in enumerate((
        ({"gaiaBatchSize": "25"}, "must be an integer"),
        ({"gaiaEnabled": "yes"}, "must be a boolean"),
        ({"gaiaMaxStateBytes": 0}, "must be at least"),
        (
            {"gaiaAgentBaseUrl": "http://user:pass@127.0.0.1:8082/v1"},
            "credential",
        ),
    )):
        case_dir = tmp_path / f"case{index}"
        case_dir.mkdir(exist_ok=True)
        path = _tmp_settings(document, case_dir)
        result = subprocess.run(
            [sys.executable, str(SETTINGS_BRIDGE), path],
            capture_output=True,
            text=True,
            cwd=str(REPO),
        )
        assert result.returncode == 1
        assert needle in result.stderr
        assert result.stdout == ""


def test_bridge_still_rejects_unknown_gaia_shaped_keys(tmp_path):
    # PRESERVE: adding the gaia family does not open the schema -- a key that
    # is not declared still fails bridge validation by name.
    path = _tmp_settings({"gaiaEnabledExtra": True}, tmp_path)
    result = subprocess.run(
        [sys.executable, str(SETTINGS_BRIDGE), path],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert result.returncode == 1
    assert "Unknown setting" in result.stderr
    assert "gaiaEnabledExtra" in result.stderr
    assert result.stdout == ""


def test_gaia_keys_are_not_credential_shaped():
    sys.path.insert(0, str(TOOLS / "settings"))
    try:
        import settings_bridge
    finally:
        sys.path.remove(str(TOOLS / "settings"))
    for key in (
        "gaiaEnabled", "gaiaStorePath", "gaiaStateDir", "gaiaBatchSize",
        "gaiaMaxStateBytes", "gaiaAgentModel", "gaiaAgentBaseUrl",
    ):
        assert key in settings_bridge.SCHEMA
        assert not settings_bridge.is_forbidden_key(key)
    assert settings_bridge.MAPPING["gaiaEnabled"] == "RHIZOMA_GAIA_ENABLED"
    assert settings_bridge.SCHEMA["gaiaEnabled"] == {
        "type": "boolean", "nullable": True,
    }
    assert settings_bridge.SCHEMA["gaiaBatchSize"] == {
        "type": "integer", "min": 1, "nullable": True,
    }
    assert settings_bridge.SCHEMA["gaiaAgentBaseUrl"] == {
        "type": "string", "format": "url", "nullable": True,
    }
