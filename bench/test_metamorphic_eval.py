"""Tests for bench/metamorphic_eval.py: the metamorphic relation (MR) suite.

Every relation is checked twice: once on a healthy fixture (it must pass —
the library satisfies the relation) and once on a deliberately violating
input or implementation (it must fail — the check is proven to detect, not
to pass vacuously). The CLI tests run the tool with every endpoint variable
stripped: the suite is offline by construction (keyword retrieval path only,
no provider, no API key, stdlib only), and these tests prove it stays that
way. No test touches the network.
"""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.append(str(BENCH_DIR))

# Every endpoint knob the providers or the bench read: the metamorphic suite
# must not depend on any of them, and a leftover variable must not decide a test.
_ENDPOINT_ENV_VARS = (
    "NAN_API_KEY",
    "NAN_BASE_URL",
    "NAN_EMBED_BASE_URL",
    "NAN_EMBED_API_KEY",
    "NAN_RERANK_BASE_URL",
    "NAN_RERANK_API_KEY",
    "NAN_INVALIDATIONS_PATH",
    "NAN_MEMORY_GRAPH_PATH",
    "JAI_CTX_PROVIDER",
    "JAI_CTX_EMBED_API_KEY",
)


def _clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if k not in _ENDPOINT_ENV_VARS}
    env.update(extra or {})
    return env


def _cli(args=()):
    return subprocess.run(
        [sys.executable, "bench/metamorphic_eval.py", *args],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )


# --- MR-1: irrelevant-document invariance ----------------------------------


def test_mr1_passes_on_healthy_fixture():
    from metamorphic_eval import build_mr1_fixture, check_mr1

    result = check_mr1(build_mr1_fixture())
    assert result["name"] == "MR-1"
    assert result["passed"] is True, result
    assert result["counterexample"] is None
    assert result["detail"]["relevant_rank_before"] == 0
    assert result["detail"]["relevant_rank_after"] == 0


def test_mr1_detects_a_demoting_irrelevant_document():
    """An 'irrelevant' document that actually out-scores the relevant one is
    the scoring defect the relation exists to catch."""
    from metamorphic_eval import build_mr1_fixture, check_mr1

    fixture = build_mr1_fixture()
    fixture["extra_docs"].append(
        {
            "id": 99,
            "title": "loud noise",
            "content": "The atlas project uses the database to use the atlas database",
            "created_at": "2026-02-01T09:00:00+00:00",
        }
    )
    result = check_mr1(fixture)
    assert result["passed"] is False, result
    assert result["counterexample"], "a failure must carry a counterexample"


# --- MR-2: scope-filter monotonicity ---------------------------------------


def test_mr2_passes_on_healthy_fixture():
    from metamorphic_eval import build_mr2_fixture, check_mr2

    result = check_mr2(build_mr2_fixture())
    assert result["name"] == "MR-2"
    assert result["passed"] is True, result
    assert result["counterexample"] is None


def test_mr2_detects_a_non_monotonic_widening_pair():
    """A 'widened' pair that is actually narrowed must fail the superset check."""
    from metamorphic_eval import build_mr2_fixture, check_mr2

    fixture = build_mr2_fixture()
    narrow, wide = fixture["widening_pairs"][0]
    fixture["widening_pairs"][0] = (wide, narrow)  # swapped: the "wide" is narrower
    result = check_mr2(fixture)
    assert result["passed"] is False, result
    kinds = {v["kind"] for v in result["counterexample"]["violations"]}
    assert "widening_not_superset" in kinds


def test_mr2_detects_an_idle_item_leak():
    """A filter that returns an item outside its declared eligible set leaks."""
    from metamorphic_eval import build_mr2_fixture, check_mr2

    fixture = build_mr2_fixture()
    for entry in fixture["eligible"]:
        if entry["scope"] == {"project": "atlas"}:
            entry["ids"] = [1]  # the retrieval returns 1 and 6: 6 would leak
    result = check_mr2(fixture)
    assert result["passed"] is False, result
    kinds = {v["kind"] for v in result["counterexample"]["violations"]}
    assert "idle_item_leak" in kinds


# --- MR-3: token-budget monotonicity (Option A) ------------------------------


def test_mr3_passes_on_healthy_fixture():
    from metamorphic_eval import build_mr3_fixture, check_mr3

    result = check_mr3(build_mr3_fixture())
    assert result["name"] == "MR-3"
    assert result["passed"] is True, result
    # tokens_used must be non-decreasing over the budget ladder
    tokens = [row["tokens_used"] for row in result["detail"]["budgets"]]
    assert tokens == sorted(tokens), tokens


def test_mr3_detects_a_non_monotonic_token_report():
    """A builder that reports fewer tokens for a larger budget must fail."""
    from rhizoma.context.context_builder import build_context
    from metamorphic_eval import build_mr3_fixture, check_mr3

    def broken(results, *, max_tokens, token_counter=None, include_ids=True):
        bundle = build_context(
            results,
            max_tokens=max_tokens,
            token_counter=token_counter,
            include_ids=include_ids,
        )
        # Deliberate violation: past a budget of 20, report zero tokens used.
        if max_tokens > 20:
            bundle.tokens_used = 0
        return bundle

    result = check_mr3(build_mr3_fixture(), build_fn=broken)
    assert result["passed"] is False, result
    kinds = {v["kind"] for v in result["counterexample"]["violations"]}
    assert "tokens_used_decreased" in kinds


def test_mr3_records_the_skip_continue_boundary_counterexample():
    """The detail records the measured included-set counterexample of the
    skip-continue design (decision: Option A, 2026-12-16): costs 16/7,
    budget 15 -> [C], budget 16 -> [A]."""
    from metamorphic_eval import build_mr3_fixture, check_mr3

    result = check_mr3(build_mr3_fixture())
    boundary = result["detail"]["skip_continue_boundary"]
    assert boundary["reproduced"] is True, boundary
    assert boundary["budget_15"]["included_ids"] == ["C"]
    assert boundary["budget_15"]["tokens_used"] == 7
    assert boundary["budget_16"]["included_ids"] == ["A"]
    assert boundary["budget_16"]["tokens_used"] == 16
    assert "random-search" in boundary["random_search_instance"]


# --- MR-4: corpus-order invariance (distinct scores) -------------------------


def test_mr4_passes_on_healthy_fixture():
    from metamorphic_eval import build_mr4_fixture, check_mr4

    fixture = build_mr4_fixture()
    result = check_mr4(fixture)
    assert result["name"] == "MR-4"
    assert result["passed"] is True, result
    assert result["detail"]["scores_distinct"] is True


def test_mr4_detects_arrival_order_dependence():
    """Tied scores with no instants: the order is arrival order, so a shuffle
    changes it and the invariance fails."""
    from metamorphic_eval import build_mr4_fixture, check_mr4

    fixture = build_mr4_fixture()
    fixture["docs"] = [
        {"id": i, "title": "", "content": "alpha beta gamma delta epsilon zeta"}
        for i in range(1, 5)
    ]
    result = check_mr4(fixture)
    assert result["passed"] is False, result
    assert result["counterexample"]["differing_orders"], result


# --- MR-5: supersession -------------------------------------------------------


def test_mr5_passes_on_healthy_fixture():
    from metamorphic_eval import build_mr5_fixture, check_mr5

    result = check_mr5(build_mr5_fixture())
    assert result["name"] == "MR-5"
    assert result["passed"] is True, result
    variants = {v["name"]: v for v in result["detail"]["variants"]}
    assert variants["invalidation_stage"]["passed"] is True
    assert variants["recency_tie_break"]["passed"] is True


def test_mr5_detects_invalidation_targeting_the_current_record():
    """An entry that closes the CURRENT record's window must sink it below the
    obsolete one — the relation catches the inverted supersession."""
    from metamorphic_eval import build_mr5_fixture, check_mr5

    fixture = build_mr5_fixture()
    epoch_old = datetime.fromisoformat(fixture["obsolete"]["created_at"]).timestamp()
    fixture["entries"] = [
        {
            "id": fixture["current"]["id"],
            "kind": "temporal_change",
            "relation": "supersedes",
            "superseded_by": fixture["obsolete"]["id"],
            "weight": 1.0,
            "valid_at": epoch_old,
            "invalid_at": epoch_old,
            "expired_at": fixture["now"],
        }
    ]
    result = check_mr5(fixture)
    assert result["passed"] is False, result
    failed = {v["name"] for v in result["counterexample"]["failed_variants"]}
    assert "invalidation_stage" in failed


def test_mr5_detects_a_recency_data_defect():
    """The obsolete record carrying the newer created_at must not lead."""
    from metamorphic_eval import build_mr5_fixture, check_mr5

    fixture = build_mr5_fixture()
    fixture["obsolete"]["created_at"] = "2026-03-10T09:00:00+00:00"
    fixture["obsolete"]["_temporal"] = {
        "created_at": "2026-03-10T09:00:00+00:00",
        "updated_at": "2026-03-10T09:00:00+00:00",
    }
    fixture["current"]["created_at"] = "2026-01-10T09:00:00+00:00"
    fixture["current"]["_temporal"] = {
        "created_at": "2026-01-10T09:00:00+00:00",
        "updated_at": "2026-01-10T09:00:00+00:00",
    }
    result = check_mr5(fixture)
    assert result["passed"] is False, result
    assert result["counterexample"]["failed_variants"], result


# --- MR-6: duplicate-insertion invariance -------------------------------------


def test_mr6_passes_on_healthy_fixture():
    from metamorphic_eval import build_mr6_fixture, check_mr6

    result = check_mr6(build_mr6_fixture())
    assert result["name"] == "MR-6"
    assert result["passed"] is True, result
    assert result["detail"]["retrieval_subcheck"]["passed"] is True
    assert result["detail"]["context_builder_subcheck"]["passed"] is True


def test_mr6_detects_a_duplicate_that_demotes_the_original():
    """A duplicate carrying a later timestamp wins the tie-break and takes
    rank 1 away from the original — the defensible invariant fails."""
    from metamorphic_eval import build_mr6_fixture, check_mr6

    fixture = build_mr6_fixture()
    fixture["duplicate"]["created_at"] = "2026-01-11T09:00:00+00:00"
    fixture["duplicate"]["_temporal"] = {
        "created_at": "2026-01-11T09:00:00+00:00",
        "updated_at": "2026-01-11T09:00:00+00:00",
    }
    result = check_mr6(fixture)
    assert result["passed"] is False, result
    assert result["detail"]["retrieval_subcheck"]["passed"] is False


def test_mr6_detects_a_non_duplicate_content():
    """A row claimed as an exact duplicate whose content differs changes the
    included set of the context builder — the collapse invariant fails."""
    from metamorphic_eval import build_mr6_fixture, check_mr6

    fixture = build_mr6_fixture()
    fixture["duplicate"]["content"] = "The beacon project uses mysql as its database."
    result = check_mr6(fixture)
    assert result["passed"] is False, result
    assert result["detail"]["context_builder_subcheck"]["passed"] is False


# --- CLI: determinism, offline, exit codes ------------------------------------


def test_cli_runs_offline_deterministically_and_exits_zero():
    first = _cli()
    assert first.returncode == 0, f"the offline metamorphic suite failed:\n{first.stderr}"
    report = json.loads(first.stdout)

    assert report["suite"] == "metamorphic-relations"
    assert report["seed"] == 42
    assert [r["name"] for r in report["relations"]] == [
        "MR-1", "MR-2", "MR-3", "MR-4", "MR-5", "MR-6",
    ]
    for relation in report["relations"]:
        assert relation["passed"] is True, relation
        assert "detail" in relation
    totals = report["totals"]
    assert totals == {
        "relations": 6,
        "passed": 6,
        "failed": 0,
        "all_passed": True,
    }

    # Byte-identical across runs: the report carries no clock at all.
    second = _cli()
    assert second.returncode == 0, second.stderr
    assert second.stdout == first.stdout, "the report is not deterministic"


def test_cli_passes_for_other_seeds():
    from metamorphic_eval import run_suite

    for seed in (7, 1234):
        report = run_suite(seed)
        assert report["totals"]["all_passed"] is True, (seed, report["relations"])


def test_cli_exits_nonzero_when_a_relation_fails():
    """The exit code follows the relations: one failed relation -> 1."""
    import metamorphic_eval

    original = metamorphic_eval.check_mr1
    try:
        metamorphic_eval.check_mr1 = lambda fixture: {
            "name": "MR-1",
            "passed": False,
            "detail": {},
            "counterexample": {"forced": "test-injected violation"},
        }
        code = metamorphic_eval.main([])
        assert code == 1
    finally:
        metamorphic_eval.check_mr1 = original


def test_cli_writes_the_out_file():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "metamorphic_eval.json"
        proc = _cli(["--out", str(out)])
        assert proc.returncode == 0, proc.stderr
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["totals"]["all_passed"] is True
        assert len(report["relations"]) == 6


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("All metamorphic eval tests passed.")
