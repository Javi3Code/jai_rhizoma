"""E3 paired evaluation: semantic candidate expansion vs baseline, on the
published corpus, against the LOCAL omlx embeddings server.

Read-only instrument (feature ``odd/tasks/product-evolution.md``, task E3,
specs S13/S14). It changes no ranking and no shipped behaviour: it loads the
published corpus and queries through the shipped bench loaders, builds the
``engram+pipeline`` recipe at the first-stage pool width the published
reachability recipe uses (``engine.search(query, k=40)``), and runs it three
times per query -- the baseline arm, and the same arm with
``expansion_corpus=<the 70 corpus documents>`` at ``expansion_limit`` 20 and
40, the opt-in expansion of ``SmartRetrieval.smart_search`` (S13).

Embeddings come from the local omlx embeddings server through the shipped
``src/providers.py`` / ``src/provider_config.py`` client: base URL
``http://127.0.0.1:8082/v1``, model ``Qwen3-Embedding-8B-4bit-DWQ``, no API
key. The shipped client requires a non-empty credential to build a request, so
the configuration carries a documented local placeholder (the server accepts
any bearer; the README's local-embed recipe exports exactly such a
placeholder): ``NAN_API_KEY`` is never read and no remote host is ever
contacted -- the rerank base URL is loopback as defence in depth, and rerank
is stubbed offline anyway (E1's pattern: ``provider.rerank`` replaced with
``[]``), because no local rerank endpoint is verified.

Rerank stays offline-stubbed for the same reason the published record keeps
it: no local rerank endpoint exists, so the fusion's rerank weight sees 0.0 on
every arm and the comparison isolates the candidate expansion.

Cost bound and cache: the embedding cache lives under the git-ignored
``bench/.cache/`` (default ``bench/.cache/expansion_eval/embeddings.json``),
so reruns are cheap and identical -- every text is embedded at most once per
cache (content-hash keyed), and a warm run embeds nothing. In the worst case
the first call embeds ``len(corpus)`` corpus texts plus one query; every later
ask is a cache hit. No new endpoint is contacted: the expansion embeds through
the same provider and store the shipped semantic path uses.

If the local server is unreachable, the instrument exits 1 with a clear
message on stderr and emits no numbers -- never fabricated. The probe runs
before anything is read, ranked or written, so a failed probe leaves no cache
file behind.

Output contract: one JSON document on stdout, stable key order (dict insertion
order, serialised with ``indent=2``), no timestamps. A short deterministic
human summary goes to stderr, or to stdout after the JSON document with
``--summary``.

JSON schema (key order is part of the contract, pinned by
``bench/test_expansion_eval.py``):

    {
      "corpus_size": int,
      "query_count": int,
      "pool_width": 40,
      "final_top_k": 10,
      "expansion_limits": [20, 40],
      "provider": {"base_url": str, "model": str, "credential": str,
                    "rerank": str},
      "arms": {
        "<arm>": {"pool": str, "final_top_k": int, "fusion": str,
                  "rerank_depth": int, "expansion_limit": int|null,
                  "provider": str}
        # arms in fixed order: baseline, expansion@20, expansion@40
      },
      "overall": {
        "<arm>": {"pool_recall": float, "final_recall@10": float,
                  "counts": {"queries": int, "relevant_total": int,
                             "pool_hits": int, "final_hits": int}}
      },
      "per_class": {
        "<class>": {"query_count": int, "<arm>": {<same stats shape>}}
      },
      "paired": {
        "expansion@20": {"improved": int, "regressed": int, "unchanged": int},
        "expansion@40": {<same>}
      },
      "cost": {"texts_embedded": int, "cache_hits": int, "cache_size": int}
    }

``pool_recall`` is the mean share of each query's relevant documents in the
arm's candidate pool: for the baseline, the k=40 Engram pool; for an expansion
arm, that pool merged with the expansion survivors -- measured through the
core's own ``SmartRetrieval._expand_candidate_pool``, the shipped selection,
not a mirror that could drift. ``final_recall@10`` is the mean recall@10 of
the arm's top-10. ``paired`` counts, per query and per limit, whether the
expanded final recall improved, regressed or stayed unchanged against the
baseline. ``cost.texts_embedded`` is the number of distinct texts the run
embedded (content-hash keys: each exactly once); ``cache_hits`` the asks the
cache served. Conventions match E1: a query with no relevant ids keeps a zero
in every rate, and rates are means of per-query fractions over the group's
query count.

Usage:

    env -u NAN_API_KEY .venv/bin/python bench/expansion_eval.py
    env -u NAN_API_KEY .venv/bin/python bench/expansion_eval.py --summary
"""

from __future__ import annotations

import argparse
import json
import os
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
from providers import (  # noqa: E402
    EMBED_INSTRUCTION_ENV,
    EMBED_MAX_CHARS_ENV,
    NaNProvider,
)
from provider_config import ProviderConfig  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

# The local omlx embeddings preset the repository ships
# (pi/rhizoma/settings.example.json, README "Local embeddings, remote rerank").
LOCAL_EMBED_BASE_URL = "http://127.0.0.1:8082/v1"
LOCAL_EMBED_MODEL = "Qwen3-Embedding-8B-4bit-DWQ"

# The shipped client requires a non-empty credential to build a request, and
# the local omlx server accepts any bearer (the README's local-embed recipe
# exports exactly such a placeholder). This is a placeholder, never a secret:
# NAN_API_KEY is never read -- the configuration below is explicit.
LOCAL_EMBED_PLACEHOLDER_KEY = "omlx-local"

# The published first-stage recipe width and the final width.
POOL_WIDTH = 40
FINAL_TOP_K = 10
EXPANSION_LIMITS = (20, 40)

# Bench-local embedding cache under the git-ignored bench/.cache/: reruns are
# cheap and identical, and nothing lands in the caller's home.
DEFAULT_CACHE_PATH = BENCH_DIR / ".cache" / "expansion_eval" / "embeddings.json"

BASELINE_ARM = "baseline"
ARM_NAMES = (BASELINE_ARM, "expansion@20", "expansion@40")
DEFAULT_FUSION_LABEL = "WeightedFusion default (0.2 keyword + 0.5 semantic + 0.3 rerank)"
RERANK_STUB_LABEL = (
    "offline stub: provider.rerank replaced with [] (no local rerank endpoint verified)"
)


def expansion_arm_name(limit: int) -> str:
    return f"expansion@{limit}"


def build_local_provider(
    base_url: str = LOCAL_EMBED_BASE_URL, model: str = LOCAL_EMBED_MODEL
) -> NaNProvider:
    """The shipped client on the local omlx endpoint: real embeddings, stub rerank.

    The configuration is explicit -- endpoint, model and the local placeholder
    credential -- so no environment variable (``NAN_API_KEY`` included) feeds
    it. The rerank side stays on loopback as defence in depth even though
    ``rerank`` is stubbed below: even an un-stubbed call could not leave the
    machine.
    """
    config = ProviderConfig(
        embed_base_url=base_url,
        embed_model=model,
        embed_api_key=LOCAL_EMBED_PLACEHOLDER_KEY,
        rerank_base_url=base_url,
        rerank_model=None,
    )
    provider = NaNProvider(config=config)
    # E1's offline pattern: the rerank call is replaced, so the stub is the
    # only rerank path and no request can ever be issued.
    provider.rerank = lambda query, docs: []
    return provider


def probe_embeddings(provider: NaNProvider) -> Optional[str]:
    """Whether the endpoint can serve one embedding: ``None``, or the reason.

    The probe embeds one throwaway text through a throwaway in-memory store,
    so it never touches the evaluation cache and costs at most one request.
    """
    try:
        vectors = EmbeddingStore().vectors(
            provider, ["rhizoma expansion-eval reachability probe"], role="query"
        )
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    if not vectors or not vectors[0]:
        return "the endpoint answered but returned no embedding"
    return None


def _fraction(relevant: set, ids) -> float:
    """Share of *relevant* covered by *ids*; 0.0 when there is nothing to cover."""
    if not relevant:
        return 0.0
    return len(relevant & set(ids)) / len(relevant)


def measure_query(
    query_spec: dict,
    engine: EngramEngine,
    retriever: SmartRetrieval,
    corpus_docs: List[dict],
) -> dict:
    """The raw per-query counts behind every cell of the report.

    The baseline arm pools ``engine.search(query, k=40)`` and ranks it; each
    expansion arm is the same query, the same pool and the same retriever with
    ``expansion_corpus=corpus_docs`` at the stated limit. The expansion arm's
    measured pool is the core's own merge
    (``SmartRetrieval._expand_candidate_pool``) -- the shipped selection, so
    the instrument measures exactly what ships, not a mirror of it.
    """
    query = query_spec["query"]
    relevant = set(query_spec["relevant_ids"])
    pool = engine.search(query, k=POOL_WIDTH)
    pool_ids = [row["id"] for row in pool]

    def cell(ids, final_ids) -> dict:
        return {
            "pool_hits": len(relevant & set(ids)),
            "pool_fraction": _fraction(relevant, ids),
            "final_hits": len(relevant & set(final_ids)),
            "final_fraction": _fraction(relevant, final_ids),
        }

    baseline_results = retriever.smart_search(
        query, keyword_results=pool, top_k=FINAL_TOP_K
    )
    baseline_final = [row["id"] for row in baseline_results]

    record: Dict[str, Any] = {
        "query": query,
        "class": query_spec.get("class"),
        "relevant_total": len(relevant),
        "baseline": cell(pool_ids, baseline_final),
        "expansion": {},
    }
    for limit in EXPANSION_LIMITS:
        merged = retriever._expand_candidate_pool(
            query, pool, None, corpus_docs, limit
        )
        merged_ids = [row["id"] for row in merged]
        results = retriever.smart_search(
            query,
            keyword_results=pool,
            top_k=FINAL_TOP_K,
            expansion_corpus=corpus_docs,
            expansion_limit=limit,
        )
        final_ids = [row["id"] for row in results]
        record["expansion"][limit] = cell(merged_ids, final_ids)
    return record


def _arm_stats(records: List[dict], arm: str) -> dict:
    """Pool recall, final recall@10 and the exact counts for one arm."""
    total = len(records)
    cells = [
        record["baseline"] if arm == BASELINE_ARM else record["expansion"][int(arm.split("@")[1])]
        for record in records
    ]
    return {
        "pool_recall": sum(cell["pool_fraction"] for cell in cells) / total,
        "final_recall@10": sum(cell["final_fraction"] for cell in cells) / total,
        "counts": {
            "queries": total,
            "relevant_total": sum(record["relevant_total"] for record in records),
            "pool_hits": sum(cell["pool_hits"] for cell in cells),
            "final_hits": sum(cell["final_hits"] for cell in cells),
        },
    }


def _paired_counts(records: List[dict], limit: int) -> dict:
    """Per-query paired diff of the final recall@10, baseline vs expansion."""
    improved = regressed = unchanged = 0
    for record in records:
        before = record["baseline"]["final_fraction"]
        after = record["expansion"][limit]["final_fraction"]
        if after > before:
            improved += 1
        elif after < before:
            regressed += 1
        else:
            unchanged += 1
    return {"improved": improved, "regressed": regressed, "unchanged": unchanged}


def _arm_configs(provider_info: Dict[str, str]) -> Dict[str, dict]:
    provider_label = (
        f"{provider_info['model']} @ {provider_info['base_url']}, "
        f"rerank {RERANK_STUB_LABEL}"
    )
    configs: Dict[str, dict] = {}
    for arm in ARM_NAMES:
        limit = None if arm == BASELINE_ARM else int(arm.split("@")[1])
        configs[arm] = {
            "pool": (
                f"engram first stage, engine.search(query, k={POOL_WIDTH})"
                + ("" if limit is None else " merged with the expansion survivors")
            ),
            "final_top_k": FINAL_TOP_K,
            "fusion": DEFAULT_FUSION_LABEL,
            "rerank_depth": rb.DEFAULT_RERANK_DEPTH,
            "expansion_limit": limit,
            "provider": provider_label,
        }
    return configs


def build_report(
    corpus: List[dict],
    queries: List[dict],
    engine: EngramEngine,
    retriever: SmartRetrieval,
    provider_info: Dict[str, str],
) -> dict:
    """The whole evaluation document: every query, every arm, every class.

    Deterministic: the only inputs are the two files' contents, the engine
    replica and the retriever's caches, and every loop iterates in file order.
    """
    records = [
        measure_query(query_spec, engine, retriever, corpus)
        for query_spec in queries
    ]

    per_class: Dict[str, dict] = {}
    for cls in rb.query_classes(queries):
        group = [record for record in records if record["class"] == cls]
        entry: Dict[str, Any] = {"query_count": len(group)}
        for arm in ARM_NAMES:
            entry[arm] = _arm_stats(group, arm)
        per_class[cls] = entry

    stats = retriever.store.stats()
    return {
        "corpus_size": len(corpus),
        "query_count": len(queries),
        "pool_width": POOL_WIDTH,
        "final_top_k": FINAL_TOP_K,
        "expansion_limits": list(EXPANSION_LIMITS),
        "provider": provider_info,
        "arms": _arm_configs(provider_info),
        "overall": {arm: _arm_stats(records, arm) for arm in ARM_NAMES},
        "per_class": per_class,
        "paired": {
            expansion_arm_name(limit): _paired_counts(records, limit)
            for limit in EXPANSION_LIMITS
        },
        "cost": {
            "texts_embedded": stats["misses"],
            "cache_hits": stats["hits"],
            "cache_size": stats["size"],
        },
    }


def render_summary(report: dict) -> List[str]:
    """The short human summary: deterministic, never on stdout by default."""
    lines = [
        "expansion_eval: "
        f"{report['query_count']} queries / {report['corpus_size']} documents, "
        f"pool k={report['pool_width']}, final top_k={report['final_top_k']}, "
        f"embeddings {report['provider']['model']}"
    ]
    for arm in ARM_NAMES:
        stats = report["overall"][arm]
        line = (
            f"{arm}: pool_recall {stats['pool_recall']:.4f}  "
            f"final_recall@10 {stats['final_recall@10']:.4f}"
        )
        if arm != BASELINE_ARM:
            paired = report["paired"][arm]
            line += (
                f"  (improved {paired['improved']} / regressed "
                f"{paired['regressed']} / unchanged {paired['unchanged']})"
            )
        lines.append(line)
    for cls, entry in report["per_class"].items():
        line = f"{cls} ({entry['query_count']}): final_recall@10"
        for arm in ARM_NAMES:
            line += f" {arm} {entry[arm]['final_recall@10']:.4f}"
        lines.append(line)
    cost = report["cost"]
    lines.append(
        f"cost: texts_embedded {cost['texts_embedded']}, "
        f"cache_hits {cost['cache_hits']}, cache_size {cost['cache_size']}"
    )
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "E3 paired evaluation: the engram+pipeline arm at pool k=40, "
            "baseline vs semantic candidate expansion (local omlx embeddings, "
            "offline-stubbed rerank, read-only)"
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
        "--embed-base-url",
        default=LOCAL_EMBED_BASE_URL,
        help="the local OpenAI-compatible embeddings endpoint (default: the shipped local omlx preset)",
    )
    parser.add_argument(
        "--embed-model",
        default=LOCAL_EMBED_MODEL,
        help="the embeddings model the local endpoint serves",
    )
    parser.add_argument(
        "--cache-path",
        default=str(DEFAULT_CACHE_PATH),
        help="bench-local embedding cache (default: under the git-ignored bench/.cache/)",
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

    # Hermetic measurement: the query instruction and the text cap are read by
    # the provider from the environment on every call, and both move vectors
    # and cache keys. Clearing them keeps the run independent of the host
    # shell; the endpoint, model and credential are explicit below and never
    # read from the environment (NAN_API_KEY included).
    os.environ.pop(EMBED_INSTRUCTION_ENV, None)
    os.environ.pop(EMBED_MAX_CHARS_ENV, None)

    provider = build_local_provider(args.embed_base_url, args.embed_model)
    unreachable = probe_embeddings(provider)
    if unreachable is not None:
        # No numbers, ever fabricated: the reason goes to stderr, stdout stays
        # empty, and nothing has been read, ranked or written yet.
        sys.stderr.write(
            f"expansion_eval: the local embeddings server at {args.embed_base_url} "
            f"is unreachable ({unreachable}). No numbers are emitted. Start the "
            "local omlx embeddings server on loopback (port 8082) or pass "
            "--embed-base-url.\n"
        )
        return 1

    corpus = rb.load_jsonl(Path(args.corpus))
    queries = rb.load_jsonl(Path(args.queries))
    engine = EngramEngine(
        Path(args.corpus), db_path=Path(args.db_path) if args.db_path else None
    )
    store = EmbeddingStore(cache_path=str(args.cache_path))
    retriever = SmartRetrieval(
        provider=provider,
        store=store,
        # In-memory: rerank is stubbed, so there is no score worth persisting,
        # and nothing lands beside the embedding cache unasked.
        rerank_store=RerankStore(),
        rerank_depth=rb.DEFAULT_RERANK_DEPTH,
        strict=True,
        explain=False,
        reranker="provider",
    )
    provider_info = {
        "base_url": args.embed_base_url,
        "model": args.embed_model,
        "credential": (
            "local placeholder: the omlx server accepts any bearer; "
            "NAN_API_KEY is never read"
        ),
        "rerank": RERANK_STUB_LABEL,
    }
    report = build_report(corpus, queries, engine, retriever, provider_info)
    sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    summary = "\n".join(render_summary(report))
    if args.summary:
        sys.stdout.write(summary + "\n")
    else:
        sys.stderr.write(summary + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())