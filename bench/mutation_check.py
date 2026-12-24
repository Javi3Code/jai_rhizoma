"""Seeded, stdlib-only AST mutation-check harness (T25, audit S19/S21).

The harness answers one question the test suite cannot: *do the existing tests
actually detect small defects in the core modules, or do they only confirm the
happy path?* It seeds tiny, deterministic mutants into a module's AST, runs the
focused pytest target once per mutant in a subprocess against a temporary copy
of the sources, and reports the mutation score with a Wilson 95% interval.

Design rules:

* **Stdlib only.** No external dependency, no network, no production-code
  edit. The repository tree is read-only for this tool: every mutant runs from
  a fresh ``tempfile`` directory that holds a copy of ``src/`` with the mutant
  written over the target module, and that directory is always removed.
* **Seven clear operators** (:data:`OPERATORS`):

  ================  =========================================================
  ``arith_swap``    ``BinOp`` ``+`` <-> ``-``
  ``cmp_flip``      ``Compare`` ``<`` <-> ``<=``, ``>`` <-> ``>=``,
                    ``==`` <-> ``!=``
  ``bool_swap``     ``BoolOp`` ``and`` <-> ``or``
  ``const_int_tweak`` integer constant ``n`` -> ``n + 1`` (bools excluded)
  ``const_bool_flip`` ``True`` <-> ``False``
  ``unary_negate``  ``-x`` -> ``x`` (unary minus dropped)
  ``membership_flip`` ``in`` <-> ``not in``
  ================  =========================================================

  Each mutant applies exactly one operator at exactly one site. Mutant sources
  are re-rendered with ``ast.unparse`` (comments are dropped; semantics are
  preserved), then validated with ``ast.parse`` + ``compile`` before any run.
* **Determinism.** Candidate sites are produced in a fixed AST-walk order per
  operator; sampling uses ``random.Random(seed).sample`` over that fixed order,
  so the same seed on the same Python yields the same mutant ids and the same
  selected mutants. Ids encode ``module_stem:line:col:operator`` (a ``#n``
  suffix disambiguates collisions, which the walk order makes rare).
* **Classification rules** (documented, deterministic):

  - mutant source fails ``ast.parse``/``compile`` -> ``invalid``, excluded from
    the score denominator and reported separately;
  - pytest exit code ``0`` within the timeout -> ``survived``;
  - pytest exit code non-zero within the timeout -> ``killed`` (an assertion
    failure *or* a test error both mean the tests noticed the mutant);
  - pytest exceeds the timeout -> ``timeout``, counted as not-run and excluded
    from the denominator.

  Score = ``killed / (killed + survived)``; ``None`` when nothing was scored.
* **Documented-equivalent allowlist** (:data:`ALLOWED_EQUIVALENTS`): a module
  stem -> set of exact mutant site keys ``"line:col:operator"`` for mutants
  proven semantically equivalent to the original (each entry cites its
  adjudication in ``docs/benchmark.md``). When such a mutant *survives*, the
  report splits survivors into ``documented_equivalent_survivors`` and
  ``true_survivors`` and reports the score both ways: the raw
  ``mutation_score`` (``killed / scored``) and the ``adjusted_mutation_score``
  (``killed / (scored - allowlisted survivors)``). The allowlist only
  re-labels documented equivalents: it never hides a survivor (the full
  ``survivors`` list is unchanged), never counts an allowlisted survivor as
  killed, and never covers a site it does not name exactly. With no
  allowlisted survivor present the report shape is unchanged apart from the
  new fields.
* **Baseline guard.** Before any mutant runs, the focused target is run once
  against the *unmutated* temp copy. If the baseline itself fails, the run
  aborts (exit 2) instead of scoring mutants against a broken harness.

Usage (from the repository root, with the dev venv so ``sys.executable`` has
pytest):

    .venv/bin/python bench/mutation_check.py \
        --module src/rhizoma/context/context_builder.py \
        --test-target tests/test_context_builder.py

JSON goes to stdout or to ``--out``. A low mutation score is a finding, not a
failure of the tool: the survivors are the improvement backlog.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = BENCH_DIR.parent
DEFAULT_MODULES: Tuple[str, ...] = (
    "src/rhizoma/context/context_builder.py",
    "src/rhizoma/core/candidate_store.py",
)
DEFAULT_MAX_MUTANTS = 12
DEFAULT_SEED = 42
DEFAULT_TIMEOUT = 60.0

Z_95 = NormalDist().inv_cdf(0.975)

OPERATORS: Tuple[str, ...] = (
    "arith_swap",
    "cmp_flip",
    "bool_swap",
    "const_int_tweak",
    "const_bool_flip",
    "unary_negate",
    "membership_flip",
)

STATUS_KILLED = "killed"
STATUS_SURVIVED = "survived"
STATUS_TIMEOUT = "timeout"
STATUS_INVALID = "invalid"

# Documented genuine equivalent mutants: module stem -> exact mutant site keys
# ``"line:col:operator"`` (the id suffix after the module stem). An entry here
# is a survivor the harness re-labels as documented-equivalent; it is never
# hidden and never counted as killed. Keying is exact: a different line, col
# or operator at the same site is NOT covered. Each entry cites its
# adjudication in docs/benchmark.md.
ALLOWED_EQUIVALENTS: Dict[str, frozenset] = {
    # ``top_k <= 0`` -> ``<`` in ``_search_list``: both forms return ``[]``
    # for 0, negative and ``None`` (docs/benchmark.md §28.2).
    # ``len(scored) > top_k`` -> ``>=`` in ``_indexed_selection``: the
    # ``nsmallest`` ``n >= size`` shortcut is the same stable sort, so the
    # mutant is semantically identical (docs/benchmark.md §45; same-site
    # precedent 993de1a at then-line 434).
    "candidate_store": frozenset({"251:41:cmp_flip", "440:7:cmp_flip"}),
}


class MutationCheckError(RuntimeError):
    """Fatal harness problem (bad module path, failing baseline, ...)."""


# --- data shapes ---------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """One single-site mutation opportunity, before sampling."""

    operator: str
    line: int
    col: int
    source: str  # full mutated module source (this site only)


@dataclass(frozen=True)
class Mutant:
    id: str
    module: str  # repo-relative path, e.g. ``src/rhizoma/context/context_builder.py``
    line: int
    col: int
    operator: str
    source: str


@dataclass(frozen=True)
class MutantResult:
    mutant: Mutant
    status: str  # killed | survived | timeout | invalid
    detail: str = ""


# --- operators ------------------------------------------------------------------


class _OperatorTransformer(ast.NodeTransformer):
    """Base transformer: one operator, one site per mutant.

    ``only_index`` selects which mutation opportunity to apply (``None`` =
    apply all, used for the discovery pass that records sites). Opportunities
    are counted in visit order, and only a node the operator would actually
    change consumes an index -- so a single-site pass reproduces exactly the
    site recorded at that index in the discovery pass, even when two nodes
    share a line/col (e.g. nested ``a + b - c``) or when a visit encounters
    nodes the operator cannot flip (e.g. ``is``/``in`` for ``cmp_flip``).
    """

    operator: str = ""

    def __init__(self) -> None:
        self.sites: List[Tuple[int, int]] = []
        self.only_index: Optional[int] = None
        self._seen = 0

    def _next_index(self) -> int:
        index = self._seen
        self._seen += 1
        return index

    def _selected(self, index: int) -> bool:
        return self.only_index is None or index == self.only_index

    def _record(self, node: ast.AST) -> None:
        self.sites.append((node.lineno, node.col_offset))


class _ArithSwap(_OperatorTransformer):
    operator = "arith_swap"
    swaps = {ast.Add: ast.Sub, ast.Sub: ast.Add}

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in self.swaps:
            index = self._next_index()
            if self._selected(index):
                node.op = self.swaps[type(node.op)]()
                self._record(node)
        return node


class _CmpFlip(_OperatorTransformer):
    operator = "cmp_flip"
    flips = {
        ast.Lt: ast.LtE, ast.LtE: ast.Lt,
        ast.Gt: ast.GtE, ast.GtE: ast.Gt,
        ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
    }

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        new_ops: List[ast.cmpop] = []
        for op in node.ops:
            if type(op) in self.flips:
                # Only flippable ops consume an index: counting every op would
                # desynchronize the apply pass from the discovery list.
                index = self._next_index()
                if self._selected(index):
                    new_ops.append(self.flips[type(op)]())
                    self._record(node)
                    continue
            new_ops.append(op)
        node.ops = new_ops
        return node


class _BoolSwap(_OperatorTransformer):
    operator = "bool_swap"
    flips = {ast.And: ast.Or, ast.Or: ast.And}

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in self.flips:
            index = self._next_index()
            if self._selected(index):
                node.op = self.flips[type(node.op)]()
                self._record(node)
        return node


class _ConstIntTweak(_OperatorTransformer):
    operator = "const_int_tweak"

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            index = self._next_index()
            if self._selected(index):
                node.value = node.value + 1
                self._record(node)
        return node


class _ConstBoolFlip(_OperatorTransformer):
    operator = "const_bool_flip"

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.value, bool):
            index = self._next_index()
            if self._selected(index):
                node.value = not node.value
                self._record(node)
        return node


class _UnaryNegate(_OperatorTransformer):
    operator = "unary_negate"

    def visit_Unop(self, node: ast.Unop) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.USub):
            index = self._next_index()
            if self._selected(index):
                self._record(node)
                return node.operand  # -x becomes x
        return node


class _MembershipFlip(_OperatorTransformer):
    operator = "membership_flip"
    flips = {ast.In: ast.NotIn, ast.NotIn: ast.In}

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        new_ops: List[ast.cmpop] = []
        for op in node.ops:
            if type(op) in self.flips:
                # Only flippable ops consume an index: counting every op would
                # desynchronize the apply pass from the discovery list.
                index = self._next_index()
                if self._selected(index):
                    new_ops.append(self.flips[type(op)]())
                    self._record(node)
                    continue
            new_ops.append(op)
        node.ops = new_ops
        return node


_TRANSFORMERS = {
    cls.operator: cls
    for cls in (_ArithSwap, _CmpFlip, _BoolSwap, _ConstIntTweak,
                _ConstBoolFlip, _UnaryNegate, _MembershipFlip)
}


# --- generation ------------------------------------------------------------------


def _apply_operator(source: str, operator: str, only_index: Optional[int]) -> ast.Module:
    tree = ast.parse(source)
    transformer = _TRANSFORMERS[operator]()
    transformer.only_index = only_index
    new_tree = transformer.visit(tree)
    ast.fix_missing_locations(new_tree)
    return new_tree  # type: ignore[return-value]


def generate_candidates(source: str, module_rel: str) -> List[Candidate]:
    """Every single-site mutation opportunity, in deterministic order.

    Order: operators in :data:`OPERATORS` order, then sites in AST-walk order
    within each operator. Each candidate carries the full mutated module source
    with exactly that one site changed.
    """
    candidates: List[Candidate] = []
    original = ast.unparse(ast.parse(source))
    for operator in OPERATORS:
        discovery = _TRANSFORMERS[operator]()
        discovery.visit(ast.parse(source))
        for index, (line, col) in enumerate(discovery.sites):
            mutated = _apply_operator(source, operator, only_index=index)
            mutated_source = ast.unparse(mutated)
            if mutated_source == original:
                # Defensive invariant: every operator changes its site, so an
                # identical "mutant" is a no-op and must never be emitted (a
                # site-indexing regression guard, pinned by the bench tests).
                continue
            candidates.append(
                Candidate(
                    operator=operator,
                    line=line,
                    col=col,
                    source=mutated_source,
                )
            )
    return candidates


def mutant_compiles(source: str) -> bool:
    """True when the mutated source parses *and* compiles (not just parses)."""
    try:
        compile(ast.parse(source), "<mutant>", "exec")
        return True
    except SyntaxError:
        return False


def _mutant_id(stem: str, line: int, col: int, operator: str, used: set) -> str:
    base = f"{stem}:{line}:{col}:{operator}"
    candidate = base
    suffix = 0
    while candidate in used:
        suffix += 1
        candidate = f"{base}#{suffix}"
    used.add(candidate)
    return candidate


def sample_mutants(
    source: str, module_rel: str, seed: int, max_mutants: int
) -> Tuple[int, List[Mutant]]:
    """Deterministic seeded sampling. Returns ``(total_generated, mutants)``.

    Same ``(source, module_rel, seed, max_mutants)`` on the same Python yields
    the same mutant ids and the same selected mutants.
    """
    candidates = generate_candidates(source, module_rel)
    rng = random.Random(seed)
    count = min(max_mutants, len(candidates))
    selected = rng.sample(candidates, count) if candidates else []
    selected.sort(key=lambda c: (c.line, c.col, c.operator))
    stem = Path(module_rel).stem
    used: set = set()
    mutants = [
        Mutant(
            id=_mutant_id(stem, c.line, c.col, c.operator, used),
            module=module_rel,
            line=c.line,
            col=c.col,
            operator=c.operator,
            source=c.source,
        )
        for c in selected
    ]
    return len(candidates), mutants


def generate_mutants(source: str, module_rel: str, seed: int, max_mutants: int) -> List[Mutant]:
    """Convenience wrapper: the sampled mutants only."""
    return sample_mutants(source, module_rel, seed, max_mutants)[1]


# --- metrics -----------------------------------------------------------------------


def wilson_interval(killed: int, n: int, z: float = Z_95) -> Optional[Tuple[float, float]]:
    """Wilson score interval for ``killed / n`` at confidence ``2*Phi(z)-1``.

    Returns ``None`` for ``n == 0`` (nothing scored -> no interval).
    """
    if n <= 0:
        return None
    p = killed / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    margin = z * ((p * (1.0 - p) / n + z2 / (4.0 * n * n)) ** 0.5) / denominator
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return lower, upper


def mutant_site_key(mutant: Mutant) -> str:
    """Exact site key for the allowlist: ``"line:col:operator"``."""
    return f"{mutant.line}:{mutant.col}:{mutant.operator}"


def is_documented_equivalent(module_rel: str, mutant: Mutant) -> bool:
    """True when ``(module stem, site key)`` is in :data:`ALLOWED_EQUIVALENTS`.

    Keying is exact: a different line, col or operator is not covered.
    """
    stem = Path(module_rel).stem
    return mutant_site_key(mutant) in ALLOWED_EQUIVALENTS.get(stem, frozenset())


def _survivor_entry(result: MutantResult) -> Dict[str, object]:
    return {
        "id": result.mutant.id,
        "line": result.mutant.line,
        "col": result.mutant.col,
        "operator": result.mutant.operator,
    }


def summarize(results: Sequence[MutantResult],
              allowlist: Optional[Dict[str, frozenset]] = None) -> Dict[str, object]:
    """Counts + score + Wilson interval. ``invalid`` and ``timeout`` mutants
    are reported but excluded from the score denominator.

    When ``allowlist`` (module stem -> exact site keys) is given, surviving
    mutants whose site it names are split out as documented equivalents and
    the score is additionally reported adjusted: ``killed / (scored -
    allowlisted survivors)``. The raw score, the full survivor count and the
    ``survived`` count are never altered by the allowlist."""
    counts = {STATUS_KILLED: 0, STATUS_SURVIVED: 0, STATUS_TIMEOUT: 0, STATUS_INVALID: 0}
    for result in results:
        counts[result.status] += 1
    scored = counts[STATUS_KILLED] + counts[STATUS_SURVIVED]
    score = (counts[STATUS_KILLED] / scored) if scored else None
    interval = wilson_interval(counts[STATUS_KILLED], scored)
    summary: Dict[str, object] = {
        "killed": counts[STATUS_KILLED],
        "survived": counts[STATUS_SURVIVED],
        "timeout": counts[STATUS_TIMEOUT],
        "invalid": counts[STATUS_INVALID],
        "scored": scored,
        "mutation_score": round(score, 6) if score is not None else None,
        "wilson_95": (
            {"lower": round(interval[0], 6), "upper": round(interval[1], 6)}
            if interval is not None
            else None
        ),
    }
    if allowlist is not None:
        documented = [
            r for r in results
            if r.status == STATUS_SURVIVED
            and mutant_site_key(r.mutant)
            in allowlist.get(Path(r.mutant.module).stem, frozenset())
        ]
        adjusted_scored = scored - len(documented)
        adjusted = (counts[STATUS_KILLED] / adjusted_scored) if adjusted_scored else None
        summary["adjusted_scored"] = adjusted_scored
        summary["adjusted_mutation_score"] = (
            round(adjusted, 6) if adjusted is not None else None
        )
    return summary


# --- execution ---------------------------------------------------------------------


def run_pytest_target(
    test_target: str, repo_root: Path, src_dir: Path, timeout: float
) -> Optional[int]:
    """Run one pytest target in a subprocess; ``None`` means timeout.

    ``PYTHONPATH`` points at ``src_dir`` (the temp copy), so the mutant wins
    over the repository's own ``src`` that test files append to ``sys.path``.
    The child is killed on timeout; pytest's cache provider is disabled so no
    ``.pytest_cache`` lands in the repo.
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", test_target],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode
    except subprocess.TimeoutExpired:
        return None


def run_module(
    module_rel: str,
    test_target: str,
    seed: int,
    max_mutants: int,
    timeout: float,
    repo_root: Path,
) -> Tuple[Dict[str, object], List[MutantResult]]:
    """Mutate one module and run ``test_target`` once per sampled mutant.

    Returns ``(report, results)``. The module copy lives in a temp directory
    that is always removed; the repository tree is never written.
    """
    repo_root = Path(repo_root)
    module_path = repo_root / module_rel
    if not module_rel.startswith("src/") or not module_path.is_file():
        raise MutationCheckError(
            f"module must be a repo-relative path under src/: {module_rel}"
        )
    if not (repo_root / test_target).is_file():
        raise MutationCheckError(f"test target not found: {test_target}")

    source = module_path.read_text()
    generated, mutants = sample_mutants(source, module_rel, seed, max_mutants)

    tmp_root = Path(tempfile.mkdtemp(prefix="mutation_check_"))
    try:
        tmp_src = tmp_root / "src"
        shutil.copytree(
            repo_root / "src", tmp_src, ignore=shutil.ignore_patterns("__pycache__")
        )
        baseline = run_pytest_target(test_target, repo_root, tmp_src, timeout)
        if baseline != 0:
            raise MutationCheckError(
                f"baseline run of {test_target} failed (exit {baseline}); "
                "the focused target must pass before mutants are scored"
            )

        module_file = Path(module_rel).name
        results: List[MutantResult] = []
        for mutant in mutants:
            if not mutant_compiles(mutant.source):
                results.append(MutantResult(mutant=mutant, status=STATUS_INVALID))
                continue
            (tmp_src / module_file).write_text(mutant.source)
            code = run_pytest_target(test_target, repo_root, tmp_src, timeout)
            if code is None:
                status = STATUS_TIMEOUT
            elif code == 0:
                status = STATUS_SURVIVED
            else:
                status = STATUS_KILLED
            results.append(MutantResult(mutant=mutant, status=status))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    summary = summarize(results, allowlist=ALLOWED_EQUIVALENTS)
    survivors = [r for r in results if r.status == STATUS_SURVIVED]
    documented = [
        r for r in survivors if is_documented_equivalent(module_rel, r.mutant)
    ]
    documented_ids = {r.mutant.id for r in documented}
    report: Dict[str, object] = {
        "module": module_rel,
        "generated": generated,
        "sampled": len(mutants),
        **summary,
        "survivors": [_survivor_entry(r) for r in survivors],
        "mutants": [
            {
                "id": r.mutant.id,
                "operator": r.mutant.operator,
                "line": r.mutant.line,
                "col": r.mutant.col,
                "status": r.status,
            }
            for r in results
        ],
        # The split re-labels documented equivalents; it never hides them:
        # ``survivors`` above stays the full list.
        "documented_equivalent_survivors": [
            _survivor_entry(r) for r in documented
        ],
        "true_survivors": [
            _survivor_entry(r) for r in survivors
            if r.mutant.id not in documented_ids
        ],
    }
    return report, results


# --- CLI ------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mutation_check.py",
        description=(
            "Seeded stdlib AST mutation-check harness: seed single-site "
            "mutants into src modules, run a focused pytest target per mutant, "
            "report the mutation score with a Wilson 95% interval and the "
            "surviving mutants as the improvement backlog."
        ),
    )
    parser.add_argument(
        "--module",
        action="append",
        dest="modules",
        metavar="SRC_PATH",
        help=(
            "repo-relative path under src/, repeatable "
            f"(default: {', '.join(DEFAULT_MODULES)})"
        ),
    )
    parser.add_argument(
        "--max-mutants",
        type=int,
        default=DEFAULT_MAX_MUTANTS,
        help=f"per-module cap on sampled mutants (default {DEFAULT_MAX_MUTANTS})",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"sampling seed; same seed => same mutants (default {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--test-target",
        required=True,
        help="focused pytest target (repo-relative), run once per mutant",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"per-mutant subprocess timeout in seconds (default {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="repository root (default: the repository containing this bench script)",
    )
    parser.add_argument(
        "--out", default=None, help="write the JSON report to this file instead of stdout"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root) if args.repo_root else DEFAULT_REPO_ROOT
    modules = args.modules if args.modules else list(DEFAULT_MODULES)
    for module in modules:
        if not module.startswith("src/"):
            print(f"error: module must be a repo-relative path under src/: {module}",
                  file=sys.stderr)
            return 2
        if not (repo_root / module).is_file():
            print(f"error: module not found: {module}", file=sys.stderr)
            return 2

    reports: List[Dict[str, object]] = []
    all_results: List[MutantResult] = []
    try:
        for module in modules:
            report, results = run_module(
                module, args.test_target, args.seed, args.max_mutants,
                args.timeout, repo_root,
            )
            reports.append(report)
            all_results.extend(results)
    except MutationCheckError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = {
        "seed": args.seed,
        "timeout_seconds": args.timeout,
        "max_mutants_per_module": args.max_mutants,
        "test_target": args.test_target,
        "modules": reports,
        "totals": summarize(all_results, allowlist=ALLOWED_EQUIVALENTS),
    }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())