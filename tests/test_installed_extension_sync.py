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

Both halves of the contract drive `tools/settings/sync_installed_extension.py`
against a hermetic fake world in a temp directory, so the pins hold identically
in the working tree and in a published clone: `--check` reports drift without
writing, a sync copies exactly the three source files, creates a missing host
extension directory, never touches the live `settings.json` and never touches
`scripts/`.

The skills half (odd/tasks/installer-skills.md, I1/S2) drives the same script
against a hermetic fake repo — the real script copied into a temp directory
with fake `pi/rhizoma` sources and controlled `.agents/skills` content: skill
trees are compared/synced recursively into `<home>/.agents/skills/<skill-name>/`
with the same OK/DRIFT/CREATED semantics, junk entries (`__pycache__`,
`.DS_Store`) are never copied, and a directory without a `SKILL.md` is not a
skill. The skills source is optional local material: an absent
`.agents/skills/` — the published-clone case — is zero skills, exit 0, and
nothing is created under `<home>/.agents/skills/`. Everything stays hermetic on
temp dirs; nothing here writes to the real `$HOME`.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "pi" / "rhizoma"
SYNC_SCRIPT = REPO_ROOT / "tools" / "settings" / "sync_installed_extension.py"

# The exact surface the extension loads; the script must sync nothing else.
SOURCE_FILES = ("index.ts", "settings.example.json", "README.md")

# Host -> installed extension directory, relative to `$HOME`.
INSTALLED_RELATIVE = {
    "gentle-shell": Path(".gentle-shell/agent/extensions/rhizoma"),
    "pi": Path(".pi/agent/extensions/rhizoma"),
}
HOSTS = tuple(sorted(INSTALLED_RELATIVE))

LIVE_SETTINGS = b'{"sentinel": "live settings a user edits"}\n'
LOCAL_SCRIPT = b"#!/bin/sh\necho local material of the installed copy\n"

# The skills source of truth: every directory under the repo `.agents/skills/`
# that holds a SKILL.md. Local material, git-ignored — the same on-disk surface
# `tests/test_canonical_skills.py` pins.
SKILLS_SOURCE_DIR = REPO_ROOT / ".agents" / "skills"

# Junk names that are never copied out of a skill source tree, at any depth.
SKILLS_JUNK = frozenset({"__pycache__", ".DS_Store"})


def repo_skill_files():
    """Every file the repo skills carry, keyed by the path the sync must place
    under `<home>/.agents/skills/` (skill name + relative path), junk skipped.

    Returns `{}` when the skills source is absent, so callers see the real
    surface instead of raising at import time.
    """
    files = {}
    if not SKILLS_SOURCE_DIR.is_dir():
        return files
    for skill in sorted(SKILLS_SOURCE_DIR.iterdir()):
        if not skill.is_dir() or not (skill / "SKILL.md").is_file():
            continue
        for path in sorted(skill.rglob("*")):
            if not path.is_file():
                continue
            if any(part in SKILLS_JUNK for part in path.relative_to(skill).parts):
                continue
            files[str(path.relative_to(SKILLS_SOURCE_DIR))] = path.read_bytes()
    return files


def installed_dir(host: str, home: Path | None = None) -> Path:
    base = Path.home() if home is None else home
    return base / INSTALLED_RELATIVE[host]


# A hermetic fake world for the behavior contract: the real sync script copied
# into a fake repo with fake extension sources and controlled `.agents/skills`
# content, plus a fake `$HOME` with synced installed copies.
FAKE_EXTENSION_FILES = {
    "index.ts": b"// fake extension entrypoint\n",
    "settings.example.json": b'{"preset": "fake"}\n',
    "README.md": b"# fake extension readme\n",
}

# Two controlled fake skills: one SKILL.md-only, one with nested references.
FAKE_SKILLS = {
    "alpha": {"SKILL.md": b"---\nname: alpha\n---\nalpha skill\n"},
    "beta": {
        "SKILL.md": b"---\nname: beta\n---\nbeta skill\n",
        "references/guide.md": b"# guide\n",
        "references/deep/nested.md": b"# nested\n",
    },
}


def make_fake_world(tmp_path: Path, skills=None, installed_skills=None):
    """Build a hermetic fake world and return `(repo, home)`.

    `repo` holds a copy of the real sync script, fake `pi/rhizoma` sources and
    `.agents/skills` with the given content (`skills`: skill name ->
    {relative path: bytes}; junk entries are allowed in the *source*). `home`
    is a fake `$HOME` with synced installed extension copies for both hosts
    and synced, junk-free skill copies for `installed_skills` (None = every
    skill in `skills` that holds a SKILL.md). Only dirs that hold a SKILL.md
    count as skills, on either side.
    """
    skills = FAKE_SKILLS if skills is None else skills
    repo = tmp_path / "repo"
    settings_dir = repo / "tools" / "settings"
    settings_dir.mkdir(parents=True)
    shutil.copyfile(SYNC_SCRIPT, settings_dir / "sync_installed_extension.py")
    ext_source = repo / "pi" / "rhizoma"
    ext_source.mkdir(parents=True)
    for name, content in FAKE_EXTENSION_FILES.items():
        (ext_source / name).write_bytes(content)
    discovered = {
        name: files for name, files in skills.items() if "SKILL.md" in files
    }
    for skill_name, files in skills.items():
        for rel, content in files.items():
            dest = repo / ".agents" / "skills" / skill_name / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
    home = tmp_path / "home"
    for rel in INSTALLED_RELATIVE.values():
        host_dir = home / rel
        host_dir.mkdir(parents=True)
        for name, content in FAKE_EXTENSION_FILES.items():
            (host_dir / name).write_bytes(content)
        (host_dir / "settings.json").write_bytes(LIVE_SETTINGS)
        (host_dir / "scripts").mkdir()
        (host_dir / "scripts" / "local.sh").write_bytes(LOCAL_SCRIPT)
    if installed_skills is None:
        installed_skills = tuple(discovered)
    for skill_name in installed_skills:
        for rel, content in discovered[skill_name].items():
            if any(part in SKILLS_JUNK for part in Path(rel).parts):
                continue
            dest = home / ".agents" / "skills" / skill_name / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
    return repo, home


def run_fake_sync(repo: Path, args, home: Path) -> subprocess.CompletedProcess:
    """Run the copied sync script against the fake repo and fake `$HOME`."""
    env = dict(os.environ, HOME=str(home))
    return subprocess.run(
        [
            sys.executable,
            str(repo / "tools" / "settings" / "sync_installed_extension.py"),
            *args,
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(repo),
    )


def snapshot(root: Path):
    """Every file's relative path and bytes, plus every directory, under `root`."""
    files = {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    dirs = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_dir())
    return files, dirs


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


def test_repo_skills_sources_exist():
    """The repo skills must exist on disk, or the skills drift checks prove
    nothing (`.agents/` is git-ignored local material, as the skill pins).

    A published clone carries no `.agents/skills/` at all: the pin applies to
    the working tree only and skips there — the hermetic fake world pins the
    skills contract in every environment.
    """
    if not SKILLS_SOURCE_DIR.is_dir():
        pytest.skip(
            f"{SKILLS_SOURCE_DIR} is local-only material (git-ignored) and "
            "absent in a published clone"
        )
    assert repo_skill_files(), f"missing repo skills source of truth: {SKILLS_SOURCE_DIR}"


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
    repo, home = make_fake_world(tmp_path)
    skill_file_count = sum(len(files) for files in FAKE_SKILLS.values())
    before = snapshot(home)
    result = run_fake_sync(repo, ["--check"], home)
    assert result.returncode == 0, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES) + skill_file_count
    assert {status for status, _ in statuses} == {"OK"}
    reported = {path for _, path in statuses}
    for host in HOSTS:
        for name in SOURCE_FILES:
            assert installed_dir(host, home) / name in reported
    for skill_name, files in FAKE_SKILLS.items():
        for rel in files:
            assert home / ".agents" / "skills" / skill_name / rel in reported
    assert snapshot(home) == before


def test_check_mode_reports_drift_and_exits_nonzero_without_writing(tmp_path):
    """A stale file makes `--check` exit 1 naming it, and nothing is rewritten."""
    repo, home = make_fake_world(tmp_path)
    skill_file_count = sum(len(files) for files in FAKE_SKILLS.values())
    for host in HOSTS:
        (installed_dir(host, home) / "index.ts").write_bytes(
            b"stale copy of index.ts"
        )
    before = snapshot(home)
    result = run_fake_sync(repo, ["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [
        installed_dir("gentle-shell", home) / "index.ts",
        installed_dir("pi", home) / "index.ts",
    ]
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES) + skill_file_count
    assert snapshot(home) == before


def test_check_mode_reports_a_missing_file_as_drift(tmp_path):
    """A file deleted from an existing installed copy is drift, not a skip."""
    repo, home = make_fake_world(tmp_path)
    skill_file_count = sum(len(files) for files in FAKE_SKILLS.values())
    (installed_dir("pi", home) / "README.md").unlink()
    before = snapshot(home)
    result = run_fake_sync(repo, ["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [
        installed_dir("pi", home) / "README.md"
    ]
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES) + skill_file_count
    assert snapshot(home) == before


def test_check_reports_missing_hosts_as_drift_and_creates_nothing(tmp_path):
    """No installed directory means drift for every host and every skill, each
    reported with the migration route — and still nothing is created."""
    repo, _ = make_fake_world(tmp_path)
    home = tmp_path / "empty-home"
    home.mkdir()
    result = run_fake_sync(repo, ["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [
        installed_dir("gentle-shell", home),
        installed_dir("pi", home),
        *[home / ".agents" / "skills" / name for name in sorted(FAKE_SKILLS)],
    ]
    assert "install.sh" in result.stderr, result.stderr
    assert not (home / ".gentle-shell").exists()
    assert not (home / ".pi").exists()
    assert not (home / ".agents").exists()


def test_sync_copies_the_three_files_per_installed_host(tmp_path):
    """A sync brings every installed copy up to date, byte for byte."""
    repo, home = make_fake_world(tmp_path)
    skill_file_count = sum(len(files) for files in FAKE_SKILLS.values())
    for host in HOSTS:
        for name in SOURCE_FILES:
            (installed_dir(host, home) / name).write_bytes(
                b"stale copy of " + name.encode()
            )
    result = run_fake_sync(repo, [], home)
    assert result.returncode == 0, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES) + skill_file_count
    assert {status for status, _ in statuses} == {"OK"}
    for host in HOSTS:
        for name in SOURCE_FILES:
            target = installed_dir(host, home) / name
            assert target.read_bytes() == (repo / "pi" / "rhizoma" / name).read_bytes()
    for skill_name, files in FAKE_SKILLS.items():
        for rel, content in files.items():
            assert (home / ".agents" / "skills" / skill_name / rel).read_bytes() == content
    # A sync must leave the copies provably in sync.
    recheck = run_fake_sync(repo, ["--check"], home)
    assert recheck.returncode == 0, recheck.stdout + recheck.stderr


def test_sync_touches_neither_live_settings_nor_local_scripts(tmp_path):
    """`settings.json` and `scripts/` of an installed copy are out of bounds."""
    repo, home = make_fake_world(tmp_path)
    for host in HOSTS:
        (installed_dir(host, home) / "settings.example.json").write_bytes(
            b"stale copy of settings.example.json"
        )
    result = run_fake_sync(repo, [], home)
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
    repo, home = make_fake_world(tmp_path)
    skill_file_count = sum(len(files) for files in FAKE_SKILLS.values())
    missing = installed_dir("pi", home)
    shutil.rmtree(missing)
    result = run_fake_sync(repo, [], home)
    assert result.returncode == 0, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES) + skill_file_count
    assert {status for status, _ in statuses} == {"OK"}
    for host in HOSTS:
        for name in SOURCE_FILES:
            target = installed_dir(host, home) / name
            assert target.read_bytes() == (repo / "pi" / "rhizoma" / name).read_bytes()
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
    repo, home = make_fake_world(tmp_path)
    shutil.rmtree(home / ".gentle-shell")
    blocker = home / ".gentle-shell" / "agent" / "extensions"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("not a directory")
    before = snapshot(home)
    result = run_fake_sync(repo, [], home)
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
    repo, home = make_fake_world(tmp_path)
    skill_file_count = sum(len(files) for files in FAKE_SKILLS.values())
    missing = installed_dir("pi", home)
    shutil.rmtree(missing)
    before = snapshot(home)
    result = run_fake_sync(repo, ["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [missing]
    assert len(statuses) == len(SOURCE_FILES) + skill_file_count + 1
    assert "install.sh" in result.stderr, result.stderr
    assert snapshot(home) == before


def test_skills_check_all_ok_when_in_sync(tmp_path):
    """`--check` over synced skill copies exits 0, reports OK per file and
    writes nothing."""
    repo, home = make_fake_world(tmp_path)
    before = snapshot(home)
    result = run_fake_sync(repo, ["--check"], home)
    assert result.returncode == 0, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert {status for status, _ in statuses} == {"OK"}
    reported = {path for _, path in statuses}
    for skill_name, files in FAKE_SKILLS.items():
        for rel in files:
            assert home / ".agents" / "skills" / skill_name / rel in reported
    assert snapshot(home) == before


def test_skills_check_reports_drift_for_a_differing_skill_file(tmp_path):
    """A stale skill file is per-file drift under `--check`; nothing is
    rewritten."""
    repo, home = make_fake_world(tmp_path)
    stale = home / ".agents" / "skills" / "beta" / "references" / "guide.md"
    stale.write_bytes(b"stale skill file")
    before = snapshot(home)
    result = run_fake_sync(repo, ["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [stale]
    assert snapshot(home) == before


def test_skills_check_reports_missing_skill_dirs_and_creates_nothing(tmp_path):
    """A missing destination skill directory is drift under `--check`, reported
    with the migration route — and never created."""
    repo, home = make_fake_world(tmp_path, installed_skills=("alpha",))
    missing = home / ".agents" / "skills" / "beta"
    before = snapshot(home)
    result = run_fake_sync(repo, ["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [missing]
    assert "install.sh" in result.stderr, result.stderr
    assert not missing.exists()
    assert snapshot(home) == before


def test_skills_check_reports_every_skill_when_the_root_is_missing(tmp_path):
    """A host that never ran the sync has no `~/.agents/skills` at all: every
    skill directory is drift and nothing is created."""
    repo, home = make_fake_world(tmp_path, installed_skills=())
    before = snapshot(home)
    result = run_fake_sync(repo, ["--check"], home)
    assert result.returncode == 1, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert [path for status, path in statuses if status == "DRIFT"] == [
        home / ".agents" / "skills" / "alpha",
        home / ".agents" / "skills" / "beta",
    ]
    assert not (home / ".agents").exists()
    assert snapshot(home) == before


def test_sync_creates_missing_skill_dirs_and_copies_the_whole_tree(tmp_path):
    """A sync creates the user skills root, every missing skill directory and
    the nested reference directories, copies the trees byte for byte, and a
    repeat check is all OK."""
    repo, home = make_fake_world(tmp_path, installed_skills=())
    result = run_fake_sync(repo, [], home)
    assert result.returncode == 0, result.stdout + result.stderr
    statuses = status_lines(result.stdout)
    assert {status for status, _ in statuses} == {"OK"}
    assert len(statuses) == len(HOSTS) * len(SOURCE_FILES) + sum(
        len(files) for files in FAKE_SKILLS.values()
    )
    root = home / ".agents" / "skills"
    for created in (
        root,
        root / "alpha",
        root / "beta",
        root / "beta" / "references",
        root / "beta" / "references" / "deep",
    ):
        assert f"CREATED {created}" in result.stderr, result.stderr
    for skill_name, files in FAKE_SKILLS.items():
        for rel, content in files.items():
            assert (root / skill_name / rel).read_bytes() == content
    recheck = run_fake_sync(repo, ["--check"], home)
    assert recheck.returncode == 0, recheck.stdout + recheck.stderr
    assert {status for status, _ in status_lines(recheck.stdout)} == {"OK"}


def test_sync_skips_junk_entries_at_any_depth(tmp_path):
    """`__pycache__` and `.DS_Store` entries in a skill source are never
    copied and never appear in the output, at any depth."""
    skills = {
        "gamma": {
            "SKILL.md": b"---\nname: gamma\n---\ngamma skill\n",
            "__pycache__/cached.pyc": b"junk",
            ".DS_Store": b"junk",
            "references/.DS_Store": b"junk",
        }
    }
    repo, home = make_fake_world(tmp_path, skills=skills)
    check = run_fake_sync(repo, ["--check"], home)
    assert check.returncode == 0, check.stdout + check.stderr
    result = run_fake_sync(repo, [], home)
    assert result.returncode == 0, result.stdout + result.stderr
    dest = home / ".agents" / "skills" / "gamma"
    assert (dest / "SKILL.md").read_bytes() == skills["gamma"]["SKILL.md"]
    assert not (dest / "__pycache__").exists()
    assert not (dest / ".DS_Store").exists()
    assert not (dest / "references").exists()
    for output in (check.stdout, result.stdout, check.stderr, result.stderr):
        assert "__pycache__" not in output
        assert ".DS_Store" not in output


def test_sync_without_a_skills_source_treats_it_as_zero_skills(tmp_path):
    """A published clone has no repo `.agents/skills/`: zero skills, never an
    error. The extension half still syncs or checks — exit 0 in both modes,
    only the extension files reported, no MISSING — and nothing is created
    under `<home>/.agents/skills/`."""
    repo, home = make_fake_world(tmp_path, skills={})
    assert not (repo / ".agents").exists()
    before = snapshot(home)
    for args in (["--check"], []):
        result = run_fake_sync(repo, args, home)
        assert result.returncode == 0, (args, result.stdout + result.stderr)
        assert "MISSING" not in result.stderr, result.stderr
        statuses = status_lines(result.stdout)
        assert len(statuses) == len(HOSTS) * len(SOURCE_FILES)
        assert {status for status, _ in statuses} == {"OK"}
        assert not (home / ".agents").exists()
        assert snapshot(home) == before


def test_a_directory_without_skill_md_is_not_a_skill(tmp_path):
    """Only directories that hold a SKILL.md are skills; other directories
    under `.agents/skills/` are never synced."""
    skills = dict(FAKE_SKILLS)
    skills["notes"] = {"readme.txt": b"not a skill"}
    repo, home = make_fake_world(tmp_path, skills=skills)
    result = run_fake_sync(repo, [], home)
    assert result.returncode == 0, result.stdout + result.stderr
    reported = {path for _, path in status_lines(result.stdout)}
    assert home / ".agents" / "skills" / "notes" not in reported
    assert not (home / ".agents" / "skills" / "notes").exists()


def test_sync_script_declares_the_skills_surface():
    """The skills surface is the repo `.agents/skills/` source, the shared
    user-level destination `<home>/.agents/skills/`, and the junk rule."""
    module = load_sync_script()
    assert module.SKILLS_SOURCE_DIR == REPO_ROOT / ".agents" / "skills"
    assert module.skills_root(Path("/fake-home")) == Path("/fake-home/.agents/skills")
    assert module.skills_root() == Path.home() / ".agents" / "skills"
    assert {"__pycache__", ".DS_Store"} <= set(module.SKILLS_JUNK)


def test_sync_script_declares_only_the_three_source_files_and_two_hosts():
    """The synced surface is exactly the three files, and never live settings."""
    module = load_sync_script()
    assert tuple(module.SOURCE_FILES) == SOURCE_FILES
    assert "settings.json" not in module.SOURCE_FILES
    assert {host: Path(rel) for host, rel in module.INSTALLED_RELATIVE.items()} == (
        INSTALLED_RELATIVE
    )
