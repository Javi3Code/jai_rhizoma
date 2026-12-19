"""E1 diagnosis: where the ``engram+pipeline`` arm loses recall, at the pool
width the arm actually uses -- on the published 79-query corpus.

Read-only instrument (feature ``odd/tasks/product-evolution.md``, task E1,
specs S2/S7/S8). It changes no ranking and no shipped behaviour: it loads the
published corpus and queries through the shipped bench loaders, rebuilds the
three arms exactly as ``run_benchmark.build_arm_configs`` builds them, and runs
them on the offline deterministic path only -- the semantic provider's embed
and rerank calls are replaced by the marker stub the offline bench tests use
(``_offline`` in ``bench/test_bench.py``), so no network call and no credential
is ever needed (run it as ``env -u NAN_API_KEY .venv/bin/python
bench/pipeline_loss_diag.py``).

What is measured, per arm and overall, over all queries and per query class:

* the first-stage ceiling at both pool widths, ``engine.search(query, k=40)``
  and ``engine.search(query, k=100)``: reachability (share of queries with at
  least one relevant document in the pool) and pool recall (mean share of the
  relevant documents in the pool). The k=40 figure is the published
  ``engram_first_stage_reachability@40`` recipe; k=100 is the width the
  ``engram+vectors`` / ``engram+pipeline`` arms actually pool from, and the one
  the published record never measured. These numbers are provider-independent:
  they are the decision input.
* the recall of the relevant documents that ARE in the pool after the semantic
  stage only (the pool ranked by the stubbed embedding cosine, ties kept in
  pool order, top 10) and after the arm's full fusion/rerank stage (the arm's
  own ``smart_search`` at final top_k=10), restricted to relevant ids. These
  numbers are STUB-LEVEL: with the marker stub every cosine is 1.0 and every
  rerank score is 0.0, so the semantic and rerank stages move no score -- they
  are labelled as such and are not quality claims.
* the decomposition at the arm's real pool width (k=100 for the engram arms,
  the full corpus for the ``semantic`` arm): ``ceiling_loss`` (relevant
  documents never in the pool), ``stage_loss`` (in the pool, lost by ranking,
  ``pool_recall - final_recall``) and ``final_recall``.

Conventions:

* A query with no relevant ids (the published ``abstention`` scenario) keeps a
  zero in every rate and counts as unreachable, matching the published bench
  recipe (reachability over all 79 queries, recall averages over 79).
* Rates are means of per-query fractions over the group's query count, exactly
  as ``run_benchmark`` averages them. ``counts`` carries the exact integer
  totals behind the rates, so the count identity
  ``ceiling_loss_total == relevant_total - in_pool`` is exact, and the rate
  identity ``final_recall@10 == pool_recall - stage_loss`` holds by
  construction.

Output contract: one JSON document on stdout, stable key order (dict insertion
order, serialised with ``indent=2``), no timestamps -- two consecutive runs on
the same corpus produce byte-identical stdout. A short deterministic human
summary goes to stderr, or to stdout after the JSON document with ``--summary``.

JSON schema (key order is part of the contract, pinned by
``bench/test_pipeline_loss_diag.py``):

    {
      "query_count": int,
      "corpus_size": int,
      "pool_widths": [40, 100],
      "arms": {
        "<arm>": {"pool": str, "final_top_k": int, "fusion": str,
                  "rerank_depth": int, "provider": str}   # arms in fixed order:
        ...                                                 # engram+vectors,
      },                                                    # engram+pipeline,
                                                            # semantic
      "decomposition": {
        "<arm>": {
          "40": {"reachability": float, "pool_recall": float,
                 "counts": {"queries": int, "relevant_total": int,
                            "in_pool": int, "reachable_queries": int,
                            "ceiling_loss_total": int}},
          "100": {"reachability": float, "pool_recall": float,
                  "semantic_stage_recall@10": float, "final_recall@10": float,
                  "stage_loss": float, "ceiling_loss": float,
                  "counts": {"queries": int, "relevant_total": int,
                             "in_pool": int, "reachable_queries": int,
                             "ceiling_loss_total": int,
                             "semantic_stage_hits": int, "final_hits": int}},
        },
        "semantic": {"corpus": {<same full shape as "100">}},
      },
      "per_class": {
        "<class>": {"query_count": int,
                    "arms": {"<arm>": {<width key: same stats shapes>}}},
      }
    }

The engram arms carry widths "40" and "100" (the ceiling at the published
width, and the full decomposition at the arm's real width); the ``semantic``
arm carries "corpus" (its pool is the whole corpus, so its ceiling is the full
relevant set by construction). Usage:

    env -u NAN_API_KEY .venv/bin/python bench/pipeline_loss_diag.py
    env -u NAN_API_KEY .venv/bin/python bench/pipeline_loss_diag.py --summary
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The bench lab lives flat in bench/; importing run_benchmark puts src/ on the
# path with it (run_benchmark's own module body does that).
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import run_benchmark as rb  # noqa: E402  (path set up above)
from engram_engine import EngramEngine  # noqa: E402
from fusion import WeightedFusion  # noqa: E402
from providers import NaNProvider  # noqa: E402

# The pool widths the diagnosis exposes: 40 is the published ceiling recipe,
# 100 is the width the engram arms actually pool from (the unmeasured ceiling).
POOL_WIDTHS = (40, 100)
FINAL_TOP_K = 10

ENGRAM_ARMS = ("engram+vectors", "engram+pipeline")
SEMANTIC_ARM = rb.SEMANTIC_ARM
ARM_ORDER = ("engram+vectors", "engram+pipeline", SEMANTIC_ARM)
WIDTH_KEYS_ENGRAM = ("40", "100")
WIDTH_KEY_CORPUS = "corpus"

OFFLINE_PROVIDER_LABEL = (
    "offline marker stub (embed/rerank replaced, deterministic, no network)"
)
DEFAULT_FUSION_LABEL = "WeightedFusion default (0.2 keyword + 0.5 semantic + 0.3 rerank)"
VECTORS_FUSION_LABEL = "WeightedFusion(w_keyword=0.0, w_semantic=1.0, w_rerank=0.0)"


def offline_provider(marker: float = 1.0) -> NaNProvider:
    """A ``NaNProvider`` whose two network calls are replaced by markers.

    The established offline pattern (``_offline`` in ``bench/test_bench.py``):
    ``embed`` returns one constant marker vector per text and ``rerank``
    returns nothing, so the semantic stage scores every candidate identically
    and the rerank stage scores everything 0.0. The provider is never probed
    and no request is ever issued -- the stubs are installed before any use.
    """
    provider = NaNProvider()
    provider.embed = lambda texts: [[float(marker), 0.0] for _ in texts]
    provider.rerank = lambda query, docs: []
    return provider


def build_arms(engine: EngramEngine, provider: NaNProvider) -> Dict[str, Any]:
    """The three arms under diagnosis, built exactly as the bench builds them.

    Same retrievers as ``run_benchmark.build_arm_configs`` (minus the request
    budget, which is transport pacing and never runs offline): the two engram
    arms pool ``engine.search(query, k=100)`` and rank it with
    ``SmartRetrieval``; the semantic arm is the published semantic recipe over
    the full-corpus candidate pool.
    """
    arms: Dict[str, Any] = {
        "engram+vectors": rb.LegoRetriever(
            engine,
            mode="engram+vectors",
            provider=provider,
            fusion=WeightedFusion(w_keyword=0.0, w_semantic=1.0, w_rerank=0.0),
            rerank_depth=rb.DEFAULT_RERANK_DEPTH,
        ),
        "engram+pipeline": rb.LegoRetriever(
            engine,
            mode="engram+pipeline",
            provider=provider,
            rerank_depth=rb.DEFAULT_RERANK_DEPTH,
        ),
    }
    arms[SEMANTIC_ARM] = rb.build_semantic_retriever(
        provider, None, rb.DEFAULT_RERANK_DEPTH
    )
    return arms


def _fraction(relevant: set, ids) -> float:
    """Share of *relevant* covered by *ids*; 0.0 when there is nothing to cover."""
    if not relevant:
        return 0.0
    return len(relevant & set(ids)) / len(relevant)


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


def _semantic_stage_hits(
    provider: NaNProvider, query_vec: List[float], pool: List[Dict[str, Any]]
) -> set:
    """Ids the semantic stage alone would return: the pool ranked by cosine.

    Ties keep pool order (stable), which is the order the shipped fusion's
    stable sort keeps too -- with the marker stub every cosine is 1.0, so the
    stage is a no-op over the pool order, and that is exactly what the stub
    measures.
    """
    contents = [row.get("content", "") for row in pool]
    if not contents:
        return set()
    doc_vecs = provider.embed(contents)
    order = sorted(
        range(len(pool)), key=lambda i: (-_cosine(query_vec, doc_vecs[i]), i)
    )
    return {pool[i]["id"] for i in order[:FINAL_TOP_K]}


def measure_query(
    query_spec: dict,
    candidates: List[Dict[str, Any]],
    engine: EngramEngine,
    arms: Dict[str, Any],
    provider: NaNProvider,
    corpus_ids: set,
) -> dict:
    """The raw per-query counts behind every cell of the report.

    Ceilings at both published widths, then the semantic-stage and final-stage
    recalls at each arm's real pool: k=100 for the engram arms (the pool the
    arm actually builds), the full corpus for the semantic arm.
    """
    query = query_spec["query"]
    relevant = set(query_spec["relevant_ids"])
    query_vec = provider.embed([query])[0]

    record: Dict[str, Any] = {
        "query": query,
        "class": query_spec.get("class"),
        "relevant_total": len(relevant),
        "ceilings": {},
        "arms": {},
    }

    pools: Dict[int, List[Dict[str, Any]]] = {}
    for width in POOL_WIDTHS:
        pool = engine.search(query, k=width)
        pool_ids = [row["id"] for row in pool]
        hits = len(relevant & set(pool_ids))
        record["ceilings"][width] = {
            "in_pool": hits,
            "reachable": 1 if hits else 0,
            "pool_fraction": _fraction(relevant, pool_ids),
        }
        pools[width] = pool

    real_width = POOL_WIDTHS[-1]  # 100: the width the engram arms pool from.
    for arm in ENGRAM_ARMS:
        pool = pools[real_width]
        stage_hits = _semantic_stage_hits(provider, query_vec, pool)
        final_ids = [
            row["id"] for row in arms[arm].smart_search(query, top_k=FINAL_TOP_K)
        ]
        record["arms"][arm] = {
            "semantic_stage_hits": len(relevant & stage_hits),
            "semantic_stage_fraction": _fraction(relevant, stage_hits),
            "final_hits": len(relevant & set(final_ids)),
            "final_fraction": _fraction(relevant, final_ids),
        }

    # The semantic arm's pool is the whole corpus: its ceiling is the relevant
    # set itself, and its stages run over the shipped candidate pool.
    stage_hits = _semantic_stage_hits(provider, query_vec, candidates)
    final_ids = [
        row["id"]
        for row in arms[SEMANTIC_ARM].smart_search(
            query, keyword_results=candidates, top_k=FINAL_TOP_K
        )
    ]
    record["arms"][SEMANTIC_ARM] = {
        "pool_hits": len(relevant & corpus_ids),
        "pool_fraction": _fraction(relevant, corpus_ids),
        "semantic_stage_hits": len(relevant & stage_hits),
        "semantic_stage_fraction": _fraction(relevant, stage_hits),
        "final_hits": len(relevant & set(final_ids)),
        "final_fraction": _fraction(relevant, final_ids),
    }
    return record


def _ceiling_stats(records: List[dict], width: int) -> dict:
    """Reachability and pool recall at one counterfactual width (ceiling only)."""
    total = len(records)
    ceilings = [record["ceilings"][width] for record in records]
    reachable = sum(cell["reachable"] for cell in ceilings)
    return {
        "reachability": reachable / total,
        "pool_recall": sum(cell["pool_fraction"] for cell in ceilings) / total,
        "counts": {
            "queries": total,
            "relevant_total": sum(record["relevant_total"] for record in records),
            "in_pool": sum(cell["in_pool"] for cell in ceilings),
            "reachable_queries": reachable,
            "ceiling_loss_total": sum(
                record["relevant_total"] - cell["in_pool"]
                for record, cell in zip(records, ceilings)
            ),
        },
    }


def _full_stats(records: List[dict], arm: str) -> dict:
    """The decomposition at the arm's real pool width (k=100 or the corpus)."""
    total = len(records)
    if arm in ENGRAM_ARMS:
        pool_hits = [record["ceilings"][POOL_WIDTHS[-1]]["in_pool"] for record in records]
        pool_fractions = [
            record["ceilings"][POOL_WIDTHS[-1]]["pool_fraction"] for record in records
        ]
        reachable = sum(
            record["ceilings"][POOL_WIDTHS[-1]]["reachable"] for record in records
        )
    else:
        pool_hits = [record["arms"][arm]["pool_hits"] for record in records]
        pool_fractions = [record["arms"][arm]["pool_fraction"] for record in records]
        reachable = sum(1 for hits in pool_hits if hits)

    stage_fractions = [record["arms"][arm]["semantic_stage_fraction"] for record in records]
    final_fractions = [record["arms"][arm]["final_fraction"] for record in records]

    pool_recall = sum(pool_fractions) / total
    final_recall = sum(final_fractions) / total
    # Rate identity by construction: final_recall = pool_recall - stage_loss.
    stage_loss = pool_recall - final_recall
    # A query with no relevant ids has nothing to lose: ceiling loss 0 there.
    ceiling_loss = sum(
        (1.0 - pool_fraction) if record["relevant_total"] else 0.0
        for record, pool_fraction in zip(records, pool_fractions)
    ) / total

    return {
        "reachability": reachable / total,
        "pool_recall": pool_recall,
        "semantic_stage_recall@10": sum(stage_fractions) / total,
        "final_recall@10": final_recall,
        "stage_loss": stage_loss,
        "ceiling_loss": ceiling_loss,
        "counts": {
            "queries": total,
            "relevant_total": sum(record["relevant_total"] for record in records),
            "in_pool": sum(pool_hits),
            "reachable_queries": reachable,
            "ceiling_loss_total": sum(
                record["relevant_total"] - hits
                for record, hits in zip(records, pool_hits)
            ),
            "semantic_stage_hits": sum(
                record["arms"][arm]["semantic_stage_hits"] for record in records
            ),
            "final_hits": sum(record["arms"][arm]["final_hits"] for record in records),
        },
    }


def _arm_configs() -> Dict[str, dict]:
    return {
        "engram+vectors": {
            "pool": "engram first stage, engine.search(query, k=100)",
            "final_top_k": FINAL_TOP_K,
            "fusion": VECTORS_FUSION_LABEL,
            "rerank_depth": rb.DEFAULT_RERANK_DEPTH,
            "provider": OFFLINE_PROVIDER_LABEL,
        },
        "engram+pipeline": {
            "pool": "engram first stage, engine.search(query, k=100)",
            "final_top_k": FINAL_TOP_K,
            "fusion": DEFAULT_FUSION_LABEL,
            "rerank_depth": rb.DEFAULT_RERANK_DEPTH,
            "provider": OFFLINE_PROVIDER_LABEL,
        },
        SEMANTIC_ARM: {
            "pool": "full corpus (run_benchmark.build_candidates)",
            "final_top_k": FINAL_TOP_K,
            "fusion": DEFAULT_FUSION_LABEL,
            "rerank_depth": rb.DEFAULT_RERANK_DEPTH,
            "provider": OFFLINE_PROVIDER_LABEL,
        },
    }


def _decomposition_for(records: List[dict]) -> Dict[str, dict]:
    decomposition: Dict[str, dict] = {}
    for arm in ARM_ORDER:
        if arm in ENGRAM_ARMS:
            decomposition[arm] = {
                "40": _ceiling_stats(records, POOL_WIDTHS[0]),
                "100": _full_stats(records, arm),
            }
        else:
            decomposition[arm] = {WIDTH_KEY_CORPUS: _full_stats(records, arm)}
    return decomposition


def build_report(
    corpus: List[dict],
    queries: List[dict],
    engine: EngramEngine,
    provider: Optional[NaNProvider] = None,
) -> dict:
    """The whole diagnosis document: every query, every arm, every class.

    Deterministic: the only inputs are the two files' contents and the engine
    replica, and every loop iterates in file order.
    """
    if provider is None:
        provider = offline_provider()
    arms = build_arms(engine, provider)
    corpus_ids = {item["id"] for item in corpus}

    records = [
        measure_query(
            query_spec,
            rb.build_candidates(corpus, query_spec["query"]),
            engine,
            arms,
            provider,
            corpus_ids,
        )
        for query_spec in queries
    ]

    per_class: Dict[str, dict] = {}
    for cls in rb.query_classes(queries):
        group = [record for record in records if record["class"] == cls]
        per_class[cls] = {
            "query_count": len(group),
            "arms": _decomposition_for(group),
        }

    return {
        "query_count": len(queries),
        "corpus_size": len(corpus),
        "pool_widths": list(POOL_WIDTHS),
        "arms": _arm_configs(),
        "decomposition": _decomposition_for(records),
        "per_class": per_class,
    }


def render_summary(report: dict) -> List[str]:
    """The short human summary: deterministic, never on stdout by default."""
    lines = [
        "pipeline_loss_diag: "
        f"{report['query_count']} queries / {report['corpus_size']} documents, "
        "offline stub provider (semantic-stage numbers are stub-level; "
        "ceiling numbers are provider-independent)"
    ]
    for arm in ENGRAM_ARMS:
        at40 = report["decomposition"][arm]["40"]
        at100 = report["decomposition"][arm]["100"]
        lines.append(
            f"{arm}: ceiling reachability@40 {at40['reachability']:.4f} "
            f"pool_recall@40 {at40['pool_recall']:.4f} | "
            f"reachability@100 {at100['reachability']:.4f} "
            f"pool_recall@100 {at100['pool_recall']:.4f}"
        )
    for arm in ARM_ORDER:
        width = "100" if arm in ENGRAM_ARMS else WIDTH_KEY_CORPUS
        stats = report["decomposition"][arm][width]
        lines.append(
            f"{arm}: final_recall@10 {stats['final_recall@10']:.4f} "
            f"semantic_stage_recall@10 {stats['semantic_stage_recall@10']:.4f} "
            f"ceiling_loss {stats['ceiling_loss']:.4f} "
            f"stage_loss {stats['stage_loss']:.4f}"
        )
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "E1 diagnosis: decompose where the engram+pipeline arm loses "
            "recall on the published corpus (offline, no network, read-only)"
        )
    )
    parser.add_argument("--corpus", default=str(BENCH_DIR / "corpus.jsonl"))
    parser.add_argument("--queries", default=str(BENCH_DIR / "queries.jsonl"))
    parser.add_argument(
        "--db-path",
        default=None,
        help="SQLite database for the Engram replica; default: a fresh temp file",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="print the human summary to stdout after the JSON document "
        "(default: to stderr, so stdout stays pure JSON)",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    corpus = rb.load_jsonl(Path(args.corpus))
    queries = rb.load_jsonl(Path(args.queries))
    engine = EngramEngine(
        Path(args.corpus), db_path=Path(args.db_path) if args.db_path else None
    )
    report = build_report(corpus, queries, engine)
    sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    summary = "\n".join(render_summary(report))
    if args.summary:
        sys.stdout.write(summary + "\n")
    else:
        sys.stderr.write(summary + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
