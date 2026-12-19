"""Tests for bench/defect_bank.py: the seeded-defect regression bank.

The bank's own contract, proven here: every seeded fault is injected into the
real library component and the same invariant check passes on the healthy
implementation and fails on the faulted one; the detection-rate arithmetic is
plain arithmetic over the per-fault records; the report is deterministic; the
CLI prints JSON and exits 0 only when every seeded fault is detected; and the
whole bank never writes to the repository tree (every component it drives is
in-memory -- no adapter path, no temp directory, no artifact).

No test touches the network: every check runs through the offline keyword
retrieval path, the stdlib context builder and the in-memory memory adapters.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.append(str(BENCH_DIR))

import defect_bank  # noqa: E402  (the module under test; bench/ is on sys.path)

# The endpoint knobs the providers read: the bank is offline by construction
# (keyword path, no provider), and a leftover variable must not decide a test.
_ENDPOINT_ENV_VARS = (
    "NAN_API_KEY",
    "NAN_BASE_URL",
    "NAN_EMBED_BASE_URL",
    "NAN_EMBED_API_KEY",
    "NAN_RERANK_BASE_URL",
    "NAN_RERANK_API_KEY",
    "NAN_INVALIDATIONS_PATH",
    "NAN_MEMORY_GRAPH_PATH",
)

HARVESTED_KEYS = (
    "name",
    "fault",
    "invariant",
    "healthy_check_passed",
    "healthy_error",
    "fault_check_failed",
    "fault_error",
    "detected",
)


def _clean_env() -> dict:
    env = dict(os.environ)
    for name in _ENDPOINT_ENV_VARS:
        env.pop(name, None)
    return env


def _repo_tree() -> set:
    """Every tracked-or-not path in the repository, excluding cache noise.

    The bank must leave the tree byte-for-byte alone: this snapshot is the
    evidence. ``.git`` and ``__pycache__`` are excluded because they churn
    independently of the tool under test.
    """
    paths = set()
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for name in files:
            paths.add(str(Path(root, name).relative_to(REPO_ROOT)))
    return paths


# --- the bank's own per-entry contract -----------------------------------------


def test_bank_is_non_empty():
    import defect_bank

    assert len(defect_bank.DEFECT_BANK) >= 10
    names = [entry.name for entry in defect_bank.DEFECT_BANK]
    assert len(set(names)) == len(names), "defect names must be unique"


@pytest.mark.parametrize("entry_name", [entry.name for entry in defect_bank.DEFECT_BANK])
def test_every_entry_healthy_passes_and_faulted_fails(entry_name):
    entry = next(e for e in defect_bank.DEFECT_BANK if e.name == entry_name)
    # The same check callable, twice: healthy must pass, faulted must fail.
    entry.check(False)  # must not raise
    with pytest.raises(Exception):
        entry.check(True)


# --- the report and its arithmetic ------------------------------------------------


def test_detection_rate_arithmetic():
    import defect_bank

    report = defect_bank.run_bank()
    seeded = report["seeded"]
    assert seeded == len(defect_bank.DEFECT_BANK)
    assert seeded >= 10
    rows = report["defects"]
    assert len(rows) == seeded
    detected = sum(1 for row in rows if row["detected"])
    assert report["detected"] == detected
    assert report["undetected"] == seeded - detected
    assert report["detection_rate"] == detected / seeded
    for row in rows:
        for key in HARVESTED_KEYS:
            assert key in row
        # A detected fault is exactly: healthy passed AND faulted failed.
        assert row["detected"] == (row["healthy_check_passed"] and row["fault_check_failed"])


def test_report_is_deterministic():
    import defect_bank

    first = defect_bank.run_bank()
    second = defect_bank.run_bank()
    # The report is a pure function of the code: only the generation stamp may
    # differ, and every measured field must be byte-identical.
    assert {k: v for k, v in first.items() if k != "generated_at"} == {
        k: v for k, v in second.items() if k != "generated_at"
    }


# --- the CLI contract ---------------------------------------------------------------


def test_cli_exit_zero_and_json_on_stdout():
    proc = subprocess.run(
        [sys.executable, str(BENCH_DIR / "defect_bank.py")],
        capture_output=True,
        text=True,
        env=_clean_env(),
        cwd=str(REPO_ROOT),
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["seeded"] == len(defect_bank.DEFECT_BANK)
    assert report["detected"] == report["seeded"]
    assert report["detection_rate"] == 1.0


def test_cli_exit_nonzero_when_a_fault_goes_undetected(monkeypatch, capsys):
    import defect_bank

    # An entry whose healthy check itself fails can never be detected: the
    # bank must report it and exit nonzero rather than claim a clean run.
    def broken_check(inject_fault: bool) -> None:
        raise AssertionError("the healthy implementation already violates this")

    broken = defect_bank.DefectEntry(
        name="test-undetected-entry",
        fault="a fault that cannot be detected because the healthy check fails",
        invariant="never holds",
        check=broken_check,
    )
    monkeypatch.setattr(defect_bank, "DEFECT_BANK", (broken,))
    exit_code = defect_bank.main([])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert exit_code == 1
    assert report["seeded"] == 1
    assert report["detected"] == 0
    assert report["detection_rate"] == 0.0
    assert report["defects"][0]["name"] == "test-undetected-entry"
    assert report["defects"][0]["healthy_check_passed"] is False


# --- the no-write contract -----------------------------------------------------------


def test_bank_never_writes_to_the_repository():
    import defect_bank

    before = _repo_tree()
    defect_bank.run_bank()
    after = _repo_tree()
    assert before == after, (
        "the defect bank must not write to the repository tree; "
        f"added: {sorted(after - before)}, removed: {sorted(before - after)}"
    )


def test_bank_uses_no_temp_files():
    # Every component the bank drives is in-memory (the keyword retrieval path,
    # the stdlib context builder, the working/episodic adapters): the module
    # must not reach for the filesystem at all.
    import defect_bank

    source = (BENCH_DIR / "defect_bank.py").read_text(encoding="utf-8")
    for forbidden in ("tempfile", "mkdtemp", "TemporaryDirectory", "write_text", "open("):
        assert forbidden not in source, f"the bank must not touch the filesystem ({forbidden!r})"