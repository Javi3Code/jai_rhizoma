#!/usr/bin/env python3
"""Pin the installed-extension sync contract: host copies == repo source.

Spec: odd/tasks/jai-context-retrieval.md, T0 (S1, S5).

Gentle Shell and Pi load the extension from installed copies under `$HOME`,
not from this repository, so a repo change that is not synced is invisible to
the user and the tool they already run quietly rots. A missing or stale *file*
inside an existing directory is drift and must fail, never skip; a missing
*directory* is drift under `--check` (reported with the migration route, never
created) and is created by a sync, so a host that still has only the pre-rename
copy — or no copy at all — receives the renamed extension through the
documented sync path and never runs a version the tree does not have.

The behavior half of the file drives `tools/settings/sync_installed_extension.py`
against a fake `$HOME` in a temp directory: `--check` reports drift without
writing, a sync copies exactly the three source files, creates a missing host
extension directory, never touches the live `settings.json` and never touches
`scripts/`.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "pi" / "jai-context-retrieval"
SYNC_SCRIPT = REPO_ROOT / "tools" / "settings" / "sync_installed_extension.py"

# The exact surface the extension loads; the script must sync nothing else.
SOURCE_FILES = ("index.ts", "settings.example.json", "README.md")

# Host -> installed extension directory, relative to `$HOME`.
INSTALLED_RELATIVE = {
    "gentle-shell": Path(".gentle-shell/agent/extensions/jai-context-retrieval"),
    "pi": Path(".pi/agent/extensions/jai-context-retrieval"),
}
HOSTS = tuple(sorted(INSTALLED_RELATIVE))

LIVE_SETTINGS = b'{"sentinel": "live settings a user edits"}\n'
LOCAL_SCRIPT = b"#!/bin/sh\necho local material of the installed copy\n"


def installed_dir(host: str, home: Path | None = None) -> Path:
    base = Path.home() if home is None else home
    return base / INSTALLED_RELATIVE[host]


def make_fake_home(tmp_path: Path, hosts, stale=()) -> Path:
    """A fake `$HOME` with installed copies for `hosts`.

    Every host carries the live `settings.json` and `scripts/` material that the
    script must not touch, plus the three source files — stale when named in
    `stale`, byte-identical to the repo otherwise.
    """
    home = tmp_path / "home"
    for host in hosts:
        target = installed_dir(host, home)
        target.mkdir(parents=True)
        for name in SOURCE_FILES:
            if name in stale:
                (target / name).write_bytes(b"stale copy of " + name.encode())
            else:
                (target / name).write_bytes((SOURCE_DIR / name).read_bytes())
        (target / "settings.json").write_bytes(LIVE_SETTINGS)
        (target / "scripts").mkdir()
        (target / "scripts" / "local.sh").write_bytes(LOCAL_SCRIPT)
    return home


def snapshot(root: Path):
    """Every file's relative path and bytes, plus every directory, under `root`."""
    files = {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    dirs = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_dir())
    return files, dirs


def run_sync(args, home: Path) -> subprocess.CompletedProcess:
    """Run the sync script with `$HOME` pointed at `home`."""
    env = dict(os.environ, HOME=str(home))
    return subprocess.run(
        [sys.executable, str(SYNC_SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
    )


def load_sync_script():
    """The sync script as a module, to read the surface it declares."""
    spec = importlib.util.spec_from_file_location("sync_installed_extension", SYNC_SCRIPT)
    assert spec and spec.loader, f"cannot load {SYNC_SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def status_lines(stdout: str):
    """(status, path) per output line; the contract allows only OK and DRIFT."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    parsed = []
    for line in lines:
        status, _, path = line.partition(" ")
        assert status in ("OK", "DRIFT"), f"unexpected output line: {line!r}"
        assert path, f"output line carries no path: {line!r}"
        parsed.append((status, Path(path)))
    return parsed


def test_repo_extension_sources_exist():
    """The comparison targets must exist, or the drift checks prove nothing."""
    for name in SOURCE_FILES:
        source = SOURCE_DIR / name
        assert source.is_file(), f"missing repo source of truth: {source}"


@pytest.mark.parametrize("host", HOSTS)
@pytest.mark.parametrize("name", SOURCE_FILES)
def test_installed_copy_matches_repo_source(host, name):
    """Each installed host copy must be byte-identical to the repo source.

    Skips only when the whole installed directory is absent (a clean clone or a
    machine that never installed that host). A missing or stale file inside an
    existing directory is drift and fails here.
    """
    target_dir = installed_dir(host)
    if not target_dir.is_dir():
        pytest.skip(f"{target_dir} is not installed on this machine")
    source = SOURCE_DIR / name
    target = target_dir / name
    assert target.is_file(), (
        f"{target} is missing from the installed {host} copy; "
        "run python3 tools/settings/sync_installed_extension.py"
    )
    assert target.read_bytes() == source.read_bytes(), (
        f"{target} drifted from {source}; "
        "run python3 tools/settings/sync_installed_extension.py"
    )


def test_check_mode_passes_on_matching_copies(tmp_path):
    """`--check` on identical copies exits 0, reports OK, and writes nothing."""
    home = make_fake_home(tmp_path, HOSTS)
    before = snapshot(home)
    result = run_sync(["--check"], home)
    assert result.returncode == 0, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES)
    assert {status for status, _ in statuses} == {"OK"}
    reported = {path for _, path in statuses}
    for host in HOSTS:
        for name in SOURCE_FILES:
            assert installed_dir(host, home) / name in reported
    assert snapshot(home) == before


def test_check_mode_reports_drift_and_exits_nonzero_without_writing(tmp_path):
    """A stale file makes `--check` exit 1 naming it, and nothing is rewritten."""
    home = make_fake_home(tmp_path, HOSTS, stale={"index.ts"})
    before = snapshot(home)
    result = run_sync(["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [
        installed_dir("gentle-shell", home) / "index.ts",
        installed_dir("pi", home) / "index.ts",
    ]
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES)
    assert snapshot(home) == before


def test_check_mode_reports_a_missing_file_as_drift(tmp_path):
    """A file deleted from an existing installed copy is drift, not a skip."""
    home = make_fake_home(tmp_path, HOSTS)
    (installed_dir("pi", home) / "README.md").unlink()
    before = snapshot(home)
    result = run_sync(["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [
        installed_dir("pi", home) / "README.md"
    ]
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES)
    assert snapshot(home) == before


def test_check_reports_missing_hosts_as_drift_and_creates_nothing(tmp_path):
    """No installed directory means drift for every host, each reported with
    the migration route — and still nothing is created."""
    home = tmp_path / "empty-home"
    home.mkdir()
    result = run_sync(["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [
        installed_dir("gentle-shell", home),
        installed_dir("pi", home),
    ]
    assert "install.sh" in result.stderr, result.stderr
    assert not (home / ".gentle-shell").exists()
    assert not (home / ".pi").exists()


def test_sync_copies_the_three_files_per_installed_host(tmp_path):
    """A sync brings every installed copy up to date, byte for byte."""
    home = make_fake_home(tmp_path, HOSTS, stale=set(SOURCE_FILES))
    result = run_sync([], home)
    assert result.returncode == 0, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES)
    assert {status for status, _ in statuses} == {"OK"}
    for host in HOSTS:
        for name in SOURCE_FILES:
            target = installed_dir(host, home) / name
            assert target.read_bytes() == (SOURCE_DIR / name).read_bytes()
    # A sync must leave the copies provably in sync.
    recheck = run_sync(["--check"], home)
    assert recheck.returncode == 0, recheck.stdout + recheck.stderr


def test_sync_touches_neither_live_settings_nor_local_scripts(tmp_path):
    """`settings.json` and `scripts/` of an installed copy are out of bounds."""
    home = make_fake_home(tmp_path, HOSTS, stale={"settings.example.json"})
    result = run_sync([], home)
    assert result.returncode == 0, result.stdout + result.stderr
    for host in HOSTS:
        target_dir = installed_dir(host, home)
        assert (target_dir / "settings.json").read_bytes() == LIVE_SETTINGS
        assert (target_dir / "scripts" / "local.sh").read_bytes() == LOCAL_SCRIPT
        assert sorted(path.name for path in target_dir.iterdir()) == [
            "README.md",
            "index.ts",
            "scripts",
            "settings.example.json",
            "settings.json",
        ]


def test_sync_creates_a_missing_installed_directory(tmp_path):
    """A host whose extension directory is missing gets it created and synced.

    A host that still has only the pre-rename installed copy — or no copy at
    all — must receive the renamed extension through the documented sync path,
    so the host never runs a version the tree does not have. The creation is
    reported on stderr and names `install.sh` as the full migration route.
    """
    home = make_fake_home(tmp_path, ("gentle-shell",), stale=set(SOURCE_FILES))
    missing = installed_dir("pi", home)
    assert not missing.exists()
    result = run_sync([], home)
    assert result.returncode == 0, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES)
    assert {status for status, _ in statuses} == {"OK"}
    for host in HOSTS:
        for name in SOURCE_FILES:
            target = installed_dir(host, home) / name
            assert target.read_bytes() == (SOURCE_DIR / name).read_bytes()
    assert f"CREATED {missing}" in result.stderr, result.stderr
    assert "install.sh" in result.stderr, result.stderr


def test_sync_mkdir_failure_reports_drift_on_stdout_and_exits_2(tmp_path):
    """A sync that cannot create an installed directory reports DRIFT on stdout
    and exits 2, writing nothing.

    RDD review-ad8d6cf82e67799e (#3, #8): DRIFT is a status token and lives on
    stdout like every other one — the failure path must not put it on the stderr
    stream the module docstring reserves for CREATED notes. Making the parent of
    gentle-shell's installed directory a regular file forces
    `installed.mkdir(parents=True)` to raise OSError; the sync reports DRIFT for
    that host on stdout, exits 2, and leaves the filesystem untouched.
    """
    home = make_fake_home(tmp_path, ("pi",))
    blocker = home / ".gentle-shell" / "agent" / "extensions"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("not a directory")
    before = snapshot(home)
    result = run_sync([], home)
    gentle_dir = installed_dir("gentle-shell", home)
    assert result.returncode == 2, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert ("DRIFT", gentle_dir) in statuses, (
        f"DRIFT {gentle_dir} must be reported on stdout, got "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    # Nothing was partially written: the blocked directory was not created and
    # the installed host is byte-for-byte untouched.
    assert not gentle_dir.exists()
    assert snapshot(home) == before


def test_check_reports_a_missing_installed_directory_as_drift(tmp_path):
    """Under `--check` a missing directory is drift, reported with the
    migration route; nothing is created."""
    home = make_fake_home(tmp_path, ("gentle-shell",))
    missing = installed_dir("pi", home)
    before = snapshot(home)
    result = run_sync(["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [missing]
    assert len(statuses) == len(SOURCE_FILES) + 1
    assert "install.sh" in result.stderr, result.stderr
    assert snapshot(home) == before


def test_sync_script_declares_only_the_three_source_files_and_two_hosts():
    """The synced surface is exactly the three files, and never live settings."""
    module = load_sync_script()
    assert tuple(module.SOURCE_FILES) == SOURCE_FILES
    assert "settings.json" not in module.SOURCE_FILES
    assert {host: Path(rel) for host, rel in module.INSTALLED_RELATIVE.items()} == (
        INSTALLED_RELATIVE
    )
