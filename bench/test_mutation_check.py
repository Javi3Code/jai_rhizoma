"""Tests for the seeded stdlib AST mutation-check harness (T25 / audit S19).

These tests pin the harness contract, not retrieval quality:

* generation is deterministic for a fixed seed (same seed -> same mutant ids
  and the same selected mutants);
* every generated mutant source is valid Python (``ast.parse`` + ``compile``);
* mutant ids encode module, line and operator and are stable;
* the Wilson 95% interval arithmetic matches the textbook formula;
* on a synthetic tiny target, one known mutant is killed by a real assertion
  and others survive, proving the classification end to end;
* a timeout is reported as not-run, never silently as killed or survived;
* invalid (non-compiling) mutants are excluded from the score denominator;
* the run cleans up its temp directories;
* the CLI emits the documented JSON shape and refuses modules outside ``src/``.

The synthetic runs execute real pytest subprocesses against a temp copy of the
sources; nothing here touches the repository tree.
"""

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))

import mutation_check as mc  # noqa: E402  (path setup must run first)


# --- synthetic tiny target ---------------------------------------------------

# ``pick`` has one ``==`` site that the tests exercise at the boundary, so the
# ``==`` -> ``!=`` flip is killed. ``clamp`` has ``<`` and ``>`` sites that the
# tests never exercise at the boundary, so those flips survive.
TINY_SRC = '''\
def pick(x):
    if x == 1:
        return "one"
    return "other"


def clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v
'''

TINY_TEST = '''\
import os
import sys

sys.path.append(os.path.abspath("src"))

from tiny_mod import clamp, pick


def test_pick():
    assert pick(1) == "one"
    assert pick(2) == "other"


def test_clamp_stays_strictly_inside():
    assert clamp(2, 1, 3) == 2
    assert clamp(9, 1, 3) == 3
'''


def _make_tiny_repo(root: Path) -> None:
    (root / "src").mkdir()
    (root / "tests").mkdir()
    (root / "src" / "tiny_mod.py").write_text(TINY_SRC)
    (root / "tests" / "test_tiny.py").write_text(TINY_TEST)


# --- generation determinism and shape ---------------------------------------

def test_operator_set_is_small_and_clear():
    assert 5 <= len(mc.OPERATORS) <= 7
    assert len(set(mc.OPERATORS)) == len(mc.OPERATORS)


def test_generation_is_deterministic_for_a_fixed_seed():
    source = (REPO_ROOT / "src" / "context_builder.py").read_text()
    a = mc.generate_mutants(source, "src/context_builder.py", seed=7, max_mutants=40)
    b = mc.generate_mutants(source, "src/context_builder.py", seed=7, max_mutants=40)
    assert len(a) > 0
    assert [m.id for m in a] == [m.id for m in b]
    assert [m.source for m in b] == [m.source for m in a]


def test_mutant_ids_encode_module_line_operator():
    source = (REPO_ROOT / "src" / "context_builder.py").read_text()
    mutants = mc.generate_mutants(source, "src/context_builder.py", seed=3, max_mutants=100)
    assert mutants
    pattern = re.compile(
        r"^context_builder:(\d+):(\d+):(" + "|".join(mc.OPERATORS) + r")(#[0-9]+)?$"
    )
    lines = source.splitlines()
    for m in mutants:
        match = pattern.match(m.id)
        assert match, m.id
        line_no = int(match.group(1))
        assert 1 <= line_no <= len(lines)
        assert m.operator in mc.OPERATORS


def test_every_generated_mutant_compiles():
    for rel in ("src/context_builder.py", "src/candidate_store.py", "src/smart_retrieval.py"):
        source = (REPO_ROOT / rel).read_text()
        mutants = mc.generate_mutants(source, rel, seed=11, max_mutants=200)
        assert mutants, rel
        for m in mutants:
            assert mc.mutant_compiles(m.source), m.id
            ast.parse(m.source)


# --- arithmetic ---------------------------------------------------------------

def test_wilson_interval_arithmetic():
    lo, hi = mc.wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)
    lo0, hi0 = mc.wilson_interval(0, 10)
    assert lo0 == 0.0
    assert hi0 == pytest.approx(0.2775, abs=1e-3)
    lo1, hi1 = mc.wilson_interval(10, 10)
    assert lo1 == pytest.approx(0.7225, abs=1e-3)
    assert hi1 == 1.0
    assert mc.wilson_interval(0, 0) is None


def test_summarize_excludes_invalid_and_timeout_from_the_denominator():
    def result(status):
        mutant = mc.Mutant(
            id="x:1:0:cmp_flip", module="src/x.py", line=1, col=0,
            operator="cmp_flip", source="",
        )
        return mc.MutantResult(mutant=mutant, status=status)

    results = [
        result("killed"), result("killed"), result("survived"),
        result("invalid"), result("timeout"),
    ]
    summary = mc.summarize(results)
    assert summary["killed"] == 2
    assert summary["survived"] == 1
    assert summary["timeout"] == 1
    assert summary["invalid"] == 1
    assert summary["scored"] == 3
    assert summary["mutation_score"] == pytest.approx(2 / 3)
    lower, upper = summary["wilson_95"]["lower"], summary["wilson_95"]["upper"]
    assert lower <= 2 / 3 <= upper
    empty = mc.summarize([])
    assert empty["mutation_score"] is None
    assert empty["wilson_95"] is None


# --- end-to-end classification on the synthetic target -----------------------

def test_synthetic_target_classification(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_tiny_repo(repo)
    report, results = mc.run_module(
        "src/tiny_mod.py", "tests/test_tiny.py", seed=0, max_mutants=10,
        timeout=60, repo_root=repo,
    )
    # Four mutation sites: pick's ``==`` (killed by test_pick), pick's int
    # literal ``1`` (tweaked to 2, also killed), and clamp's ``<`` / ``>``
    # (survive: the boundary values are never exercised).
    assert report["generated"] == 4
    assert report["sampled"] == 4
    assert report["killed"] == 2
    assert report["survived"] == 2
    assert report["timeout"] == 0
    assert report["invalid"] == 0
    assert report["mutation_score"] == pytest.approx(0.5)
    survivor_ids = {s["id"] for s in report["survivors"]}
    assert len(survivor_ids) == 2
    assert all("cmp_flip" in mid for mid in survivor_ids)
    # The two killed mutants are the ``==`` flip and the int-const tweak,
    # both inside ``pick`` (line 2).
    killed = [r for r in results if r.status == "killed"]
    assert len(killed) == 2
    assert {r.mutant.operator for r in killed} == {"cmp_flip", "const_int_tweak"}
    assert all(r.mutant.line == 2 for r in killed)


def test_timeout_is_reported_as_not_run(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "slow_mod.py").write_text("def spin():\n    return 1\n")
    (repo / "tests" / "test_slow.py").write_text(
        "import time\n\n\ndef test_slow():\n    time.sleep(30)\n"
    )
    (repo / "tests" / "test_fast.py").write_text("def test_ok():\n    assert True\n")
    code = mc.run_pytest_target("tests/test_slow.py", repo, repo / "src", timeout=1.5)
    assert code is None
    code2 = mc.run_pytest_target("tests/test_fast.py", repo, repo / "src", timeout=30)
    assert code2 == 0


def test_run_leaves_no_temp_dirs(tmp_path):
    tmp_root = Path(tempfile.gettempdir())
    before = {p.name for p in tmp_root.iterdir()}
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_tiny_repo(repo)
    mc.run_module(
        "src/tiny_mod.py", "tests/test_tiny.py", seed=0, max_mutants=10,
        timeout=60, repo_root=repo,
    )
    after = {p.name for p in tmp_root.iterdir()}
    assert not (after - before), f"leftover temp entries: {after - before}"


def test_cli_json_shape(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_tiny_repo(repo)
    proc = subprocess.run(
        [
            sys.executable, str(BENCH_DIR / "mutation_check.py"),
            "--repo-root", str(repo),
            "--module", "src/tiny_mod.py",
            "--test-target", "tests/test_tiny.py",
            "--max-mutants", "10", "--seed", "5", "--timeout", "60",
        ],
        capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["seed"] == 5
    assert report["test_target"] == "tests/test_tiny.py"
    assert report["timeout_seconds"] == 60.0
    module = report["modules"][0]
    for key in (
        "module", "generated", "sampled", "killed", "survived", "timeout",
        "invalid", "scored", "mutation_score", "wilson_95", "survivors",
        "mutants",
    ):
        assert key in module, key
    assert module["killed"] == 2
    assert module["survived"] == 2
    assert report["totals"]["killed"] == 2
    assert report["totals"]["survived"] == 2


def test_cli_out_writes_file(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_tiny_repo(repo)
    out = tmp_path / "report.json"
    proc = subprocess.run(
        [
            sys.executable, str(BENCH_DIR / "mutation_check.py"),
            "--repo-root", str(repo),
            "--module", "src/tiny_mod.py",
            "--test-target", "tests/test_tiny.py",
            "--max-mutants", "10", "--timeout", "60",
            "--out", str(out),
        ],
        capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    report = json.loads(out.read_text())
    assert report["totals"]["killed"] == 2


def test_cli_refuses_module_outside_src(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_tiny_repo(repo)
    proc = subprocess.run(
        [
            sys.executable, str(BENCH_DIR / "mutation_check.py"),
            "--repo-root", str(repo),
            "--module", "README.md",
            "--test-target", "tests/test_tiny.py",
            "--timeout", "60",
        ],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 2
    assert "src/" in proc.stderr


# --- preservation: the harness never writes to the repository ----------------

def test_harness_never_writes_to_the_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_tiny_repo(repo)
    before = {p: p.read_bytes() for p in sorted(repo.rglob("*")) if p.is_file()}
    mc.run_module(
        "src/tiny_mod.py", "tests/test_tiny.py", seed=0, max_mutants=10,
        timeout=60, repo_root=repo,
    )
    after = {p: p.read_bytes() for p in sorted(repo.rglob("*")) if p.is_file()}
    assert before == after