#!/usr/bin/env python3
"""Pin the clean-reinstall contract of install.sh against a fake HOME/PI_HOME.

Spec: odd/tasks/installer-skills.md, I2 (S2, S3).

Every test drives `bash install.sh` in a subprocess with `HOME` and `PI_HOME`
pointed at temp directories, so the real user home is never touched:

- fresh install copies the extension files, every repo skill
  (`.agents/skills/*/` containing `SKILL.md`) into `~/.agents/skills/`, writes
  `rhizoma.json` with the repo root, validates it and passes the smoke call
  (the offline keyword path — no network, no API key);
- the `scripts/nan_api_key.sh` key helper is local-only material (`scripts/` is
  git-ignored, like `.agents/`): a copy that carries one gets it installed
  executable (the test materialises its own inside the temp repo copy, so the
  pin never depends on the tracked file), and a copy without one still
  installs, exits 0 and reports the helper skipped;
- reinstall over a previous install removes stale files of the old extension
  copy while `settings.json`, `scripts/` local material and the existing
  settings file survive byte-identical;
- legacy pre-rename extension directories are reported and left intact;
- `--dry-run` (alone and with `--uninstall`) touches nothing;
- `--uninstall` removes only the extension dir and the installed skill copies
  the installer owns, keeping the settings file and unrelated skills;
- unknown options exit 2, `--help` exits 0 and describes the new behavior.

The suite profile (odd/tasks/product-evolution.md, E8, S16) adds, pinned below:

- the CLI launchers `~/.local/bin/rhiz` and the legacy alias `~/.local/bin/jai-ctx`,
  POSIX sh shims carrying the ownership marker `# rhizoma-launcher: <name>`,
  created/updated/unchanged and never clobbering a foreign file (conflict, exit 1);
- the local-first bootstrap: the settings path resolved from the shipped chain
  (RHIZOMA_SETTINGS > SMART_RETRIEVAL_SETTINGS > rhizoma.json > legacy files) is
  kept byte-identical when it exists, written by the shipped `rhiz init` when it
  does not, refused loudly (exit 1) when malformed, and `rhiz doctor --no-probe`
  always reports into the installer output;
- idempotency: a second run reports everything unchanged with byte-identical files;
- `--uninstall` removes the launchers the installer owns (marker-detected) and
  keeps foreign ones; `--dry-run` leaves the whole fake home tree byte-identical.

The repository skills are local-only material (`.agents/` is git-ignored), so
a published clone has none: the zero-skills clean-clone case is pinned
explicitly by the fresh-install test — the installer exits 0, installs no skill
and creates nothing under `~/.agents/skills/` — and the pins that need a skill
source skip there instead of failing.

External audit v0.2.0 S5 (`odd/tasks/audit-v020.md`) pins the honest
skills-install contract below: a copy of the repo without the git-ignored
`.agents/` material installs nothing, exits 0 and never claims skills were
installed; a copy with a local skill source installs it; and the README wording
(both spots) plus `install.sh --help` agree with that behavior — the README
never claims the distributed install ships the agent skills.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = REPO_ROOT / "install.sh"

# Manifest of the installed extension dir (the files the installer owns there).
EXT_MANIFEST = ("index.ts", "settings.example.json", "README.md")
KEY_HELPER = "scripts/nan_api_key.sh"

LIVE_SETTINGS = b'{"sentinel": "live settings inside the extension dir"}\n'
LOCAL_SCRIPT = b"#!/bin/sh\necho local material of the installed copy\n"

# A self-contained stand-in for the local-only key helper: `scripts/` is
# git-ignored material, so the tests that pin the copy contract materialise
# their own inside the temp repo copy instead of reading the working tree.
FIXTURE_KEY_HELPER = b"#!/bin/sh\necho fixture key helper\n"

# What the installer reports when a copy ships no local scripts/ helper.
KEY_HELPER_SKIPPED = (
    "skipped scripts/nan_api_key.sh (local-only material, not present in this copy)"
)


def repo_skill_names() -> list[str]:
    """The repo skill dirs the installer must copy (those carrying SKILL.md).

    `.agents/` is git-ignored local material: a published clone carries none,
    and the zero-skills clean-clone case is then pinned explicitly by the
    fresh-install test instead of raising here.
    """
    base = REPO_ROOT / ".agents" / "skills"
    if not base.is_dir():
        return []
    return sorted(
        p.name
        for p in base.iterdir()
        if p.is_dir() and (p / "SKILL.md").is_file()
    )


def run_install(
    home: Path,
    pi_home: Path,
    *args: str,
    extra_env: dict | None = None,
    install_sh: Path = INSTALL_SH,
) -> subprocess.CompletedProcess:
    """Run install.sh against a fake home; never the real one.

    cwd is the fake home, not the repository: kept there for isolation. The
    smoke call persists the embedding cache under the fake HOME -- rhizoma_mcp's
    resolve_cache_path expands a leading `~` now (pinned by
    tests/test_cache_path_expansion.py), so a cwd inside the repository no
    longer risks a literal `~/.engram/` directory in the worktree either way.

    `extra_env` layers additional variables (e.g. RHIZOMA_SETTINGS for the
    suite-profile bootstrap pins) over the scrubbed environment; the credential
    scrub still applies to the base environment only.
    """
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["PI_HOME"] = str(pi_home)
    env["PYTHON"] = sys.executable
    # Deterministic offline run: no credential in the environment, ever.
    for key in list(env):
        if "API_KEY" in key.upper():
            env.pop(key)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(install_sh), *args],
        cwd=str(home),
        env=env,
        capture_output=True,
        text=True,
    )


def repo_copy(
    tmp_path: Path, *, with_skill: bool, with_key_helper: bool = False
) -> Path:
    """A minimal runnable copy of the repository for the clone-contract tests.

    Mirrors what a clone from GitHub carries: no `.agents/` and no `scripts/`
    (both are git-ignored local material), so the installer has no skill source
    unless `with_skill` materialises one inside the copy, and no key helper
    unless `with_key_helper` materialises one. Only the pieces install.sh reads
    and executes are copied (src, tools, pi, install.sh).
    """
    dst = tmp_path / "repo-copy"
    dst.mkdir()
    ignore = shutil.ignore_patterns("__pycache__")
    for part in ("src", "tools", "pi"):
        shutil.copytree(REPO_ROOT / part, dst / part, ignore=ignore)
    shutil.copy2(INSTALL_SH, dst / "install.sh")
    if with_key_helper:
        helper = dst / "scripts" / "nan_api_key.sh"
        helper.parent.mkdir(parents=True)
        helper.write_bytes(FIXTURE_KEY_HELPER)
    if with_skill:
        skill = dst / ".agents" / "skills" / "demo-skill"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("# demo skill\n", encoding="utf-8")
    return dst


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    return h


@pytest.fixture
def pi_home(home: Path) -> Path:
    return home / ".pi" / "agent"


def ext_dir(pi_home: Path) -> Path:
    return pi_home / "extensions" / "rhizoma"


def skills_dir(home: Path) -> Path:
    return home / ".agents" / "skills"


def launcher_path(home: Path, name: str) -> Path:
    return home / ".local" / "bin" / name


def home_snapshot(root: Path):
    """Every file's relative path and bytes, plus every directory, under `root`."""
    files = {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    dirs = sorted(
        str(path.relative_to(root)) for path in root.rglob("*") if path.is_dir()
    )
    return files, dirs


# --- suite profile (product-evolution E8, S16): launchers -------------------


def test_full_run_creates_launchers_skills_extension_and_settings(home, pi_home):
    result = run_install(home, pi_home)
    assert result.returncode == 0, result.stderr

    for name in ("rhiz", "jai-ctx"):
        launch = launcher_path(home, name)
        assert launch.is_file(), f"the {name} launcher was not created"
        assert os.access(launch, os.X_OK), f"the {name} launcher is not executable"
        text = launch.read_text(encoding="utf-8")
        # The ownership marker and the resolution rules the shim carries.
        assert f"# rhizoma-launcher: {name}" in text, (
            f"the {name} launcher does not carry its ownership marker"
        )
        assert f'PYTHONPATH="{REPO_ROOT}/src"' in text, (
            f"the {name} launcher does not point PYTHONPATH at the repo src"
        )
        assert '"${RHIZOMA_PYTHON:-python3}" -m rhizoma_cli' in text, (
            f"the {name} launcher does not resolve RHIZOMA_PYTHON before python3"
        )

    # The existing surfaces are still installed beside the launchers.
    for name in EXT_MANIFEST:
        assert (ext_dir(pi_home) / name).is_file(), f"missing {name}"
    assert (pi_home / "rhizoma.json").is_file(), "rhizoma.json was not written"
    # The bootstrap ran the shipped doctor into the report.
    assert "doctor:" in result.stdout, "the doctor report is missing"


def test_launcher_runs_and_answers_help(home, pi_home):
    """The installed shim works through PATH with RHIZOMA_PYTHON set."""
    result = run_install(home, pi_home)
    assert result.returncode == 0, result.stderr

    env = dict(os.environ)
    env["HOME"] = str(home)
    env["RHIZOMA_PYTHON"] = sys.executable
    env["PATH"] = f"{home / '.local' / 'bin'}:{env['PATH']}"
    for key in list(env):
        if "API_KEY" in key.upper():
            env.pop(key)
    for name in ("rhiz", "jai-ctx"):
        proc = subprocess.run(
            [name, "--help"],
            capture_output=True,
            text=True,
            env=env,
            cwd=str(home),
        )
        assert proc.returncode == 0, f"{name} --help failed: {proc.stderr}"
        assert "rhiz" in proc.stdout, f"{name} --help does not answer: {proc.stdout}"
        assert "search" in proc.stdout, (
            f"{name} --help does not list the subcommands: {proc.stdout}"
        )


def test_foreign_launcher_is_a_conflict_and_left_untouched(home, pi_home):
    """A foreign file at a launcher path is never overwritten: conflict, exit 1."""
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    foreign = bin_dir / "rhiz"
    blob = b"#!/bin/sh\necho foreign rhiz of someone else\n"
    foreign.write_bytes(blob)

    result = run_install(home, pi_home)
    assert result.returncode != 0, "a foreign launcher did not fail the install"
    assert "conflict" in result.stdout, "the conflict was not reported"
    assert foreign.read_bytes() == blob, "a foreign launcher was overwritten"
    # The other launcher is still installed: one conflict never blocks the rest.
    assert launcher_path(home, "jai-ctx").is_file(), (
        "the alias launcher was not installed beside the conflict"
    )


def test_second_run_reports_all_unchanged_with_byte_identical_files(home, pi_home):
    first = run_install(home, pi_home)
    assert first.returncode == 0, first.stderr

    launchers = {
        name: launcher_path(home, name).read_bytes()
        for name in ("rhiz", "jai-ctx")
    }
    settings_before = (pi_home / "rhizoma.json").read_bytes()
    skills_before = (
        {
            str(p.relative_to(skills_dir(home))): p.read_bytes()
            for p in sorted(skills_dir(home).rglob("*"))
            if p.is_file()
        }
        if skills_dir(home).is_dir()
        else {}
    )

    second = run_install(home, pi_home)
    assert second.returncode == 0, second.stderr
    # Every item is unchanged/kept: nothing was created, updated or conflicted.
    assert "summary:" in second.stdout, "the summary line is missing"
    assert not re.search(r"created=[1-9]", second.stdout), second.stdout
    assert not re.search(r"updated=[1-9]", second.stdout), second.stdout
    assert not re.search(r"conflicts=[1-9]", second.stdout), second.stdout
    assert "unchanged" in second.stdout, "the second run did not report unchanged"
    # Byte-identical files across the two runs.
    for name, blob in launchers.items():
        assert launcher_path(home, name).read_bytes() == blob, (
            f"the {name} launcher changed between runs"
        )
    assert (pi_home / "rhizoma.json").read_bytes() == settings_before, (
        "rhizoma.json changed between runs"
    )
    skills_after = (
        {
            str(p.relative_to(skills_dir(home))): p.read_bytes()
            for p in sorted(skills_dir(home).rglob("*"))
            if p.is_file()
        }
        if skills_dir(home).is_dir()
        else {}
    )
    assert skills_before == skills_after, "the installed skills changed between runs"


# --- suite profile (product-evolution E8, S16): local-first bootstrap -------


def test_dry_run_touches_nothing_anywhere_in_the_fake_home(home, pi_home):
    """--dry-run leaves the whole fake home tree byte-identical: no skills copy,
    no extension copy, no launcher, no settings, not even a new directory."""
    before = home_snapshot(home)
    result = run_install(home, pi_home, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "would" in result.stdout, "dry run did not describe its actions"
    after = home_snapshot(home)
    assert before == after, "dry run changed the fake home tree"
    assert not (home / ".local").exists(), "dry run created the launcher dir"
    assert not skills_dir(home).exists(), "dry run created the skills dir"


def test_existing_settings_is_kept_and_reported(home, pi_home):
    pi_home.mkdir(parents=True)
    sentinel = _valid_settings(topK=7, repoRoot="/somewhere/else")
    (pi_home / "rhizoma.json").write_bytes(sentinel)

    result = run_install(home, pi_home)
    assert result.returncode == 0, result.stderr
    assert f"settings: kept {pi_home / 'rhizoma.json'}" in result.stdout, (
        "the kept-settings report is missing"
    )
    assert (pi_home / "rhizoma.json").read_bytes() == sentinel, (
        "the existing settings file was touched"
    )


def test_missing_settings_file_is_bootstrapped_by_rhiz_init(home, pi_home):
    """The resolved chain path is missing -> the shipped `rhiz init` writes the
    local-first settings file there; nothing existing is touched."""
    custom = home / "custom-settings.json"
    result = run_install(home, pi_home, extra_env={"RHIZOMA_SETTINGS": str(custom)})
    assert result.returncode == 0, result.stderr
    assert custom.is_file(), "rhiz init did not write the resolved settings path"
    data = json.loads(custom.read_text(encoding="utf-8"))
    # Local-first: both endpoints on loopback, as the shipped init writes them.
    assert str(data["embedBaseUrl"]).startswith("http://127.0.0.1"), data
    assert str(data["rerankBaseUrl"]).startswith("http://127.0.0.1"), data
    assert f"settings: created {custom}" in result.stdout, result.stdout


def test_malformed_settings_is_reported_loudly_and_left_untouched(home, pi_home):
    custom = home / "custom-settings.json"
    blob = b"{ this is not valid json\n"
    custom.write_bytes(blob)

    result = run_install(home, pi_home, extra_env={"RHIZOMA_SETTINGS": str(custom)})
    assert result.returncode == 1, "a malformed settings file did not fail the install"
    assert "malformed" in (result.stdout + result.stderr).lower(), (
        "the malformed settings file was not reported loudly"
    )
    assert custom.read_bytes() == blob, "the malformed settings file was modified"


# --- suite profile (product-evolution E8, S16): uninstall owns the launchers


def test_uninstall_removes_owned_launchers_and_keeps_foreign_ones(home, pi_home):
    first = run_install(home, pi_home)
    assert first.returncode == 0, first.stderr
    assert launcher_path(home, "jai-ctx").is_file(), (
        "the alias launcher was not installed by the full run"
    )

    # Replace the owned rhiz launcher with a foreign file (the marker is gone).
    foreign = b"#!/bin/sh\necho foreign rhiz of someone else\n"
    launcher_path(home, "rhiz").write_bytes(foreign)

    result = run_install(home, pi_home, "--uninstall")
    assert result.returncode == 0, result.stderr
    assert launcher_path(home, "rhiz").read_bytes() == foreign, (
        "uninstall deleted a foreign launcher file"
    )
    assert not launcher_path(home, "jai-ctx").exists(), (
        "uninstall kept the launcher it owns"
    )


# --- fresh install ---------------------------------------------------------


def test_fresh_install_copies_extension_skills_and_settings(home, pi_home):
    names = repo_skill_names()

    result = run_install(home, pi_home)
    assert result.returncode == 0, result.stderr

    ext = ext_dir(pi_home)
    for name in EXT_MANIFEST:
        assert (ext / name).is_file(), f"missing installed extension file {name}"
    # The scripts/ key helper is local-only material (`scripts/` is git-ignored,
    # so a published clone ships none): its copy + executable-bit contract is
    # pinned by the dedicated tests below against a self-made helper.

    if names:
        # Skills: every repo skill dir lands in ~/.agents/skills/<name>/,
        # recursively.
        for name in names:
            assert (skills_dir(home) / name / "SKILL.md").is_file(), (
                f"skill {name} was not installed into ~/.agents/skills/"
            )
        # Recursive copy proven by the nested material of telemetry-review.
        ref = REPO_ROOT / ".agents" / "skills" / "telemetry-review" / "references"
        if ref.is_dir():
            assert (skills_dir(home) / "telemetry-review" / "references").is_dir(), (
                "skill references/ material was not copied recursively"
            )
        # The installer reports what it installed.
        for name in names:
            assert name in result.stdout, f"install output does not mention skill {name}"
    else:
        # Zero-skills clean-clone contract: `.agents/skills/` is local-only
        # material, so a published clone installs no skill and creates nothing
        # under ~/.agents/skills/ — the installer still exits 0.
        assert "skills installed: 0" in result.stdout, result.stdout
        assert not skills_dir(home).exists(), (
            "a clone without repo skills created ~/.agents/skills/"
        )

    # Settings written with the repo root, validated, smoke call passed.
    settings = pi_home / "rhizoma.json"
    assert settings.is_file(), "rhizoma.json was not written"
    assert str(REPO_ROOT) in settings.read_text(encoding="utf-8"), (
        "rhizoma.json does not carry the repository root"
    )
    assert "valid" in result.stdout, "validation step did not report"
    assert "smoke" in result.stdout.lower() or "ok:" in result.stdout, (
        "smoke test did not report ok"
    )


def _valid_settings(**overrides) -> bytes:
    """A schema-valid settings payload (the bridge rejects unknown keys)."""
    data = json.loads(
        (REPO_ROOT / "pi" / "rhizoma" / "settings.example.json").read_text(
            encoding="utf-8"
        )
    )
    data.update(overrides)
    return (json.dumps(data, indent=2) + "\n").encode("utf-8")


def test_existing_settings_is_never_overwritten(home, pi_home):
    pi_home.mkdir(parents=True)
    sentinel = _valid_settings(topK=7, repoRoot="/somewhere/else")
    (pi_home / "rhizoma.json").write_bytes(sentinel)

    result = run_install(home, pi_home)
    assert result.returncode == 0, result.stderr
    assert (pi_home / "rhizoma.json").read_bytes() == sentinel, (
        "an existing rhizoma.json was overwritten"
    )


def test_legacy_settings_chain_is_migrated(home, pi_home):
    pi_home.mkdir(parents=True)
    legacy = pi_home / "smart-retrieval.json"
    legacy.write_bytes(_valid_settings(topK=5, repoRoot=None))

    result = run_install(home, pi_home)
    assert result.returncode == 0, result.stderr
    settings = pi_home / "rhizoma.json"
    assert settings.is_file(), "legacy settings were not migrated to rhizoma.json"
    data = json.loads(settings.read_text(encoding="utf-8"))
    assert data["topK"] == 5, "migration dropped the legacy config"
    assert data["repoRoot"] == str(REPO_ROOT), "migration did not refresh repoRoot"
    assert legacy.is_file(), "migration deleted the legacy settings file"


# --- clean reinstall over a previous install --------------------------------


def test_reinstall_removes_stale_files_but_never_live_material(
    home, pi_home, tmp_path
):
    # The copy carries its own local-only helper, so the manifest + helper
    # contract after a clean reinstall is pinned without reading the worktree.
    repo = repo_copy(tmp_path, with_skill=False, with_key_helper=True)
    first = run_install(home, pi_home, install_sh=repo / "install.sh")
    assert first.returncode == 0, first.stderr
    ext = ext_dir(pi_home)

    # Stale material of a previous extension copy.
    (ext / "stale_old_file.ts").write_text("// stale\n", encoding="utf-8")
    stale_dir = ext / "stale_dir"
    stale_dir.mkdir()
    (stale_dir / "nested.txt").write_text("stale\n", encoding="utf-8")
    # Live user material the installer must never touch.
    (ext / "settings.json").write_bytes(LIVE_SETTINGS)
    (ext / "scripts" / "local_helper.sh").write_bytes(LOCAL_SCRIPT)

    settings_before = (pi_home / "rhizoma.json").read_bytes()

    second = run_install(home, pi_home, install_sh=repo / "install.sh")
    assert second.returncode == 0, second.stderr

    # Stale files of the previous copy are gone.
    assert not (ext / "stale_old_file.ts").exists(), "stale file survived reinstall"
    assert not stale_dir.exists(), "stale directory survived reinstall"
    # Live material survives byte-identical.
    assert (ext / "settings.json").read_bytes() == LIVE_SETTINGS, (
        "settings.json inside the extension dir was touched"
    )
    assert (ext / "scripts" / "local_helper.sh").read_bytes() == LOCAL_SCRIPT, (
        "scripts/ local material was touched"
    )
    # The manifest is present and current.
    for name in EXT_MANIFEST:
        assert (ext / name).is_file(), f"manifest file {name} missing after reinstall"
    assert (ext / KEY_HELPER).is_file(), "key helper missing after reinstall"
    # The settings file was left alone.
    assert (pi_home / "rhizoma.json").read_bytes() == settings_before, (
        "rhizoma.json changed on reinstall"
    )


def test_reinstall_replaces_a_stale_skill_copy_cleanly(home, pi_home):
    names = repo_skill_names()
    if not names:
        pytest.skip(
            "no repo skills source (.agents/skills is local-only material and "
            "absent in a published clone); the stale-skill replace pin needs one"
        )
    assert "rhizoma-master" in names
    first = run_install(home, pi_home)
    assert first.returncode == 0, first.stderr

    dst = skills_dir(home) / "rhizoma-master"
    # Stale file inside the installed skill dir that the repo copy no longer has.
    (dst / "stale_inside_skill.txt").write_text("stale\n", encoding="utf-8")

    second = run_install(home, pi_home)
    assert second.returncode == 0, second.stderr
    assert (dst / "SKILL.md").is_file(), "skill was not reinstalled"
    assert not (dst / "stale_inside_skill.txt").exists(), (
        "stale file inside the installed skill dir survived the replace"
    )


def test_legacy_pre_rename_extension_dir_is_reported_and_left_intact(home, pi_home):
    first = run_install(home, pi_home)
    assert first.returncode == 0, first.stderr

    legacy = pi_home / "extensions" / "jai-context-retrieval"
    legacy.mkdir(parents=True)
    (legacy / "index.ts").write_text("// legacy pre-rename copy\n", encoding="utf-8")

    second = run_install(home, pi_home)
    assert second.returncode == 0, second.stderr
    assert "jai-context-retrieval" in second.stdout, (
        "legacy pre-rename directory was not reported"
    )
    assert (legacy / "index.ts").is_file(), (
        "legacy pre-rename directory was deleted instead of left intact"
    )


# --- dry run ----------------------------------------------------------------


def test_dry_run_fresh_touches_nothing(home, pi_home):
    result = run_install(home, pi_home, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "would" in result.stdout, "dry run did not describe its actions"
    assert not ext_dir(pi_home).exists(), "dry run created the extension dir"
    assert not (pi_home / "rhizoma.json").exists(), "dry run wrote settings"
    for name in repo_skill_names():
        assert not (skills_dir(home) / name).exists(), (
            f"dry run installed skill {name}"
        )


def test_dry_run_over_existing_install_touches_nothing(home, pi_home):
    first = run_install(home, pi_home)
    assert first.returncode == 0, first.stderr
    ext = ext_dir(pi_home)
    (ext / "stale_old_file.ts").write_text("// stale\n", encoding="utf-8")
    before = {p: p.read_bytes() for p in sorted(pi_home.rglob("*")) if p.is_file()}

    result = run_install(home, pi_home, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert (ext / "stale_old_file.ts").exists(), "dry run removed a stale file"
    after = {p: p.read_bytes() for p in sorted(pi_home.rglob("*")) if p.is_file()}
    assert before == after, "dry run changed files under PI_HOME"


def test_dry_run_with_uninstall_touches_nothing(home, pi_home):
    first = run_install(home, pi_home)
    assert first.returncode == 0, first.stderr
    before = {p: p.read_bytes() for p in sorted(pi_home.rglob("*")) if p.is_file()}
    skills_before = sorted(skills_dir(home).iterdir()) if skills_dir(home).is_dir() else []

    result = run_install(home, pi_home, "--uninstall", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "would" in result.stdout, "dry-run uninstall did not describe its actions"
    assert ext_dir(pi_home).is_dir(), "dry-run uninstall removed the extension dir"
    for name in repo_skill_names():
        assert (skills_dir(home) / name).is_dir(), (
            f"dry-run uninstall removed skill {name}"
        )
    after = {p: p.read_bytes() for p in sorted(pi_home.rglob("*")) if p.is_file()}
    assert before == after, "dry-run uninstall changed files under PI_HOME"
    assert skills_before == (sorted(skills_dir(home).iterdir()) if skills_dir(home).is_dir() else []), (
        "dry-run uninstall changed the skills dir"
    )


# --- uninstall ---------------------------------------------------------------


def test_uninstall_removes_owned_copies_and_keeps_the_rest(home, pi_home):
    names = repo_skill_names()
    first = run_install(home, pi_home)
    assert first.returncode == 0, first.stderr

    # An unrelated skill the installer does not own.
    unrelated = skills_dir(home) / "unrelated-skill"
    unrelated.mkdir(parents=True)
    (unrelated / "SKILL.md").write_text("# unrelated\n", encoding="utf-8")

    settings_bytes = (pi_home / "rhizoma.json").read_bytes()

    result = run_install(home, pi_home, "--uninstall")
    assert result.returncode == 0, result.stderr

    assert not ext_dir(pi_home).exists(), "uninstall kept the extension dir"
    for name in names:
        assert not (skills_dir(home) / name).exists(), (
            f"uninstall kept the installed skill {name}"
        )
    assert (unrelated / "SKILL.md").is_file(), (
        "uninstall deleted an unrelated skill"
    )
    assert (pi_home / "rhizoma.json").read_bytes() == settings_bytes, (
        "uninstall deleted or changed the settings file"
    )
    # The repository skill source is never touched.
    for name in names:
        assert (REPO_ROOT / ".agents" / "skills" / name / "SKILL.md").is_file(), (
            f"the repository source of skill {name} is gone"
        )


# --- audit v0.2.0 S5: the honest skills-install contract ----------------------


def test_clone_without_repo_skills_installs_nothing_and_claims_no_skills(
    home, pi_home, tmp_path
):
    """A clone from GitHub carries no `.agents/` (git-ignored local material):
    the install still exits 0, installs no skill, and never claims skills were
    installed — it reports honestly that there are none."""
    repo = repo_copy(tmp_path, with_skill=False)
    result = run_install(home, pi_home, install_sh=repo / "install.sh")
    assert result.returncode == 0, result.stderr
    assert "skills installed: 0" in result.stdout, result.stdout
    assert not skills_dir(home).exists(), (
        "a clone without repo skills created ~/.agents/skills/"
    )
    assert "no agent skills were installed" in result.stdout, (
        "the installer did not report honestly that no skills were installed"
    )
    assert "the skills are installed" not in result.stdout, (
        "the installer claims skills were installed when there are none"
    )


def test_copy_with_repo_skills_installs_them(home, pi_home, tmp_path):
    """When a skill source is present locally, the installer copies it."""
    repo = repo_copy(tmp_path, with_skill=True)
    result = run_install(home, pi_home, install_sh=repo / "install.sh")
    assert result.returncode == 0, result.stderr
    assert (skills_dir(home) / "demo-skill" / "SKILL.md").is_file(), (
        "the locally present skill was not installed"
    )
    assert "skills installed: 1" in result.stdout, result.stdout
    assert "demo-skill" in result.stdout, result.stdout


# --- local-only key helper: scripts/ is git-ignored material ---------------


def test_install_copies_the_key_helper_when_present_locally(home, pi_home, tmp_path):
    """A copy that carries the local-only helper installs it into the extension
    dir, executable and byte-identical to its source."""
    repo = repo_copy(tmp_path, with_skill=False, with_key_helper=True)
    result = run_install(home, pi_home, install_sh=repo / "install.sh")
    assert result.returncode == 0, result.stderr

    installed = ext_dir(pi_home) / KEY_HELPER
    assert installed.is_file(), "missing installed scripts/nan_api_key.sh"
    assert os.access(installed, os.X_OK), "nan_api_key.sh is not executable"
    assert installed.read_bytes() == FIXTURE_KEY_HELPER, (
        "the installed key helper is not the local helper's bytes"
    )
    assert "created scripts/nan_api_key.sh" in result.stdout, result.stdout


def test_clone_without_key_helper_installs_and_reports_it_skipped(
    home, pi_home, tmp_path
):
    """A clone from GitHub ships no `scripts/` (git-ignored local material):
    the install still exits 0, copies the whole manifest, creates no helper and
    reports the helper skipped — never as created or as a failure."""
    repo = repo_copy(tmp_path, with_skill=False, with_key_helper=False)
    assert not (repo / "scripts").exists()
    result = run_install(home, pi_home, install_sh=repo / "install.sh")
    assert result.returncode == 0, result.stderr

    ext = ext_dir(pi_home)
    for name in EXT_MANIFEST:
        assert (ext / name).is_file(), f"missing installed extension file {name}"
    assert not (ext / KEY_HELPER).exists(), (
        "the installer created a key helper from a copy that ships none"
    )
    assert KEY_HELPER_SKIPPED in result.stdout, result.stdout
    assert "skipped=1" in result.stdout, result.stdout
    assert "created scripts/nan_api_key.sh" not in result.stdout, result.stdout
    assert "updated scripts/nan_api_key.sh" not in result.stdout, result.stdout
    assert not re.search(r"conflicts=[1-9]", result.stdout), result.stdout

    # Idempotent: a second run reports the same skip and creates nothing new.
    second = run_install(home, pi_home, install_sh=repo / "install.sh")
    assert second.returncode == 0, second.stderr
    assert KEY_HELPER_SKIPPED in second.stdout, second.stdout
    assert "skipped=1" in second.stdout, second.stdout
    assert not re.search(r"created=[1-9]", second.stdout), second.stdout


def test_readme_and_installer_skills_wording_agree(home, pi_home):
    """The README never claims the distributed install ships the agent skills.
    The simplified README makes no skills claim at all: its Install section
    lists only the CLI, the extension and the local-first bootstrap. The
    installer help carries the honest conditional wording, so the two agree:
    neither promises skills in a published clone."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    # The README's Install section describes the installer without any skills
    # claim: it lists exactly what the installer ships.
    assert (
        "installs the `rhiz` CLI (legacy alias `jai-ctx`), the Pi / Gentle "
        "Shell extension and the local-first bootstrap"
    ) in readme, (
        "the README Install section must describe the installer's real scope"
    )
    # The old unconditional quick-start claim is gone.
    assert "extension copies, the agent skills," not in readme, (
        "the README quick start still claims the installer installs the agent "
        "skills unconditionally"
    )
    # The README carries no skills wording at all; if skills wording is ever
    # added it must agree with the installer's honest conditional contract.
    assert "skill" not in readme.lower(), (
        "the README carries no skills wording; any added wording must agree "
        "with the installer's honest conditional contract"
    )
    # The installer help agrees: skills are installed only when present.
    result = run_install(home, pi_home, "--help")
    assert result.returncode == 0, result.stderr
    assert (
        "installs skill copies only when they are present locally"
        in result.stdout
    ), "install.sh --help does not carry the honest skills wording"


# --- options and help ----------------------------------------------------------


def test_unknown_option_exits_2(home, pi_home):
    result = run_install(home, pi_home, "--bogus-option")
    assert result.returncode == 2
    assert "unknown option" in result.stderr


def test_help_describes_the_installer_contract(home, pi_home):
    result = run_install(home, pi_home, "--help")
    assert result.returncode == 0, result.stderr
    for needle in ("--dry-run", "--uninstall", "skill"):
        assert needle in result.stdout, f"--help does not mention {needle}"