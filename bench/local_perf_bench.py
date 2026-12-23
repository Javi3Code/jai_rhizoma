"""Local-first performance benchmark instrument (audit v0.2.0 S1/S8).

Why this exists (audit P0 / S8): the published semantic latency came from
remote-provider runs, and nobody had measured what the *local-first* path
actually costs. This tool measures the shipped retrieval path offline -- no
network, no API key, stdlib only -- at the audit's corpus sizes (10 000 and
100 000 memories) with cold and warm caches, reporting p50/p95 retrieval
latency, peak RSS, CPU time and the Gaia consolidation time. The goal is the
audit's own: demonstrate that Rhizoma offers an interactive experience without
depending on external APIs.

What is measured, all through the existing shipped components -- nothing
re-implemented:

* retrieval: two arms, named in the report -- ``offline_keyword`` (the default:
  ``SmartRetrieval`` + ``KeywordProvider``, the offline fallback that works
  with no API key) and ``local_semantic`` (with ``--embed-url``:
  ``SmartRetrieval`` + ``NaNProvider`` over the declared loopback endpoint,
  strict). Both time the full-corpus keyword scan plus ranking per query --
  the same timed quantity ``scaling_bench`` measures, so the two are
  comparable; the semantic arm adds the endpoint embed/rerank calls the cache
  does not serve;
* the corpus lives in ``LocalStore`` (the shipped sqlite persistence adapter):
  every query's candidate pool is read back from the store, so the measurement
  covers the store read path too;
* Gaia consolidation: ``Gaia.run()`` -- the deterministic review/cure/reorder/
  purge cycle -- over a second ``LocalStore`` seeded with the same corpus. The
  optional ``complete`` model hook is never injected, so Gaia's deterministic
  fallback is what runs (``deterministic_fallback: true`` in the report). Each
  cycle's pre-purge backup is a copy of the whole store, so the bench's
  isolated ``GaiaConfig`` carries a store-scaled state cap (the larger of the
  shipped 64 MiB default and 4x the seeded store, disclosed in the report):
  the shipped guard is never weakened or bypassed, and a ``GaiaBudgetError``
  fails the run loudly -- it is never caught and labelled a success;
* resources: peak RSS from ``resource.getrusage`` (stdlib) and CPU user+system
  seconds from ``time.process_time``-family counters, read per cache state.

Cache states. Cold: a fresh process state -- the embedding cache is empty, so
the semantic arm's vectors come from the endpoint and the timed pass runs
first. Warm: the same queries over the same store and the same retriever, so
the shipped ``EmbeddingStore`` serves every vector from cache and the warm pass
makes no endpoint calls. The two states are recorded separately and never
merged, and each state carries the cache's own hit/miss counters as evidence.
The RSS figure per state is the growth of the process-wide ``ru_maxrss`` peak
across that state's work (the peak itself is monotonic, so a delta is the
honest per-state figure).

Arms. The default arm is ``offline_keyword``: ``SmartRetrieval`` +
``KeywordProvider`` -- the shipped fallback that works with no API key -- over
the full-corpus keyword scan plus ranking, with a deterministic stdlib hash
embedder available but unused (no network, no key). With ``--embed-url`` the
arm is ``local_semantic``: the shipped ``NaNProvider`` embeds and reranks
through the declared loopback OpenAI-compatible endpoint, ``strict=True`` (a
failed stage raises, never degrades to keyword), and the endpoint is probed
before any measurement -- a dead endpoint is a loud refusal (exit 1, no
numbers), never a keyword run labelled as semantic. Without ``--rerank-url``
the rerank call is stubbed to ``[]`` (the expansion_eval pattern) and the
report discloses ``rerank_mode: "stubbed"``; with it, rerank is really
measured. The report names the arm it ran (``arm``), the endpoint and model it
used, and never the credential (a local placeholder, never read from the
environment).

Endpoints. ``--embed-url`` / ``--rerank-url`` may point at an existing
LOOPBACK OpenAI-compatible server (``localhost``, ``127.0.0.1`` or ``::1`` --
classified by the shipped ``provider_config.is_local_endpoint``); the tool
never starts a server and refuses any non-loopback URL with exit code 2, and
honors the shipped local-only guard (``RHIZOMA_LOCAL_ONLY``): with the guard
on, a non-loopback endpoint is refused even before any client exists.

Remote rerank opt-in (S9/T8). ``--allow-remote-rerank`` (default off) is the
explicit opt-in to measure rerank through the NaN provider on the declared
``--rerank-url``: only under the flag may that URL be non-loopback (e.g.
``https://api.nan.builders/v1``, model ``rerank``), and the rerank credential
is read from ``NAN_API_KEY`` in the environment only -- never from files,
never hardcoded, never printed, serialized or returned (missing key: exit 2
naming the variable, never its value). The embeddings side stays loopback-only
regardless: the flag never authorizes a non-loopback ``--embed-url``. In this
mode rerank is never stubbed -- a real rerank request is issued through the
shipped provider -- and a rerank failure (HTTP error / timeout / 429) fails
the run loudly (exit 1, sanitized output), never degrading to the stub and
labelling it as if rerank succeeded. The report makes the remote dependency
explicit: ``rerank_mode: "remote_nan"``, ``rerank_transport: "remote"``,
``explicit_remote: ["rerank"]`` and a top-level ``hybrid_note`` (loopback
embeddings + remote NaN rerank). The offline/loopback modes keep their labels
(``stubbed``, ``endpoint``, ``offline_keyword``).

Determinism. The synthetic corpus and the query set are generated from
``--seed`` (default 42), so two runs with the same seed build the same inputs.
The latency, RSS, CPU and Gaia figures are machine measurements and vary run to
run; the seed makes the *inputs* repeatable, not the clock.

Evidence arms (T1, additive -- the arms above are untouched). Three further
measurement arms travel in the report's ``evidence_arms`` section, all offline
and deterministic over the bench's own seeded scenario:

* ``rerank_isolation``: the rerank call timed ALONE (one request per query over
  a fixed deterministic window of the shipped rerank depth), separate from the
  exact scan, so the hybrid-vs-scan latency delta decomposes into its parts.
  The rerank path is whichever the run configured: the declared endpoint (a
  real POST through the shipped provider), the disclosed stub, or the bench's
  deterministic offline hash stub. A rerank server that cannot be reached is
  recorded as ``measured: false`` with the reason -- the number is never
  fabricated;
* ``rerank_depth_curve``: recall@1 (top-1 agreement with the shipped default
  depth 20, the reference row is 1.0 by construction and disclosed) and warm
  p50/p95 latency at rerank_depth 5/10/20, over the bench's own scenario with
  the deterministic offline HashEmbedder as the semantic provider, printed as
  a small table;
* ``find_related_ann``: ``find_related`` warm latency with the opt-in IVF ANN
  off (exact scan) vs on (nprobe=8), at the bench's pool sizes, reusing the
  ann_onoff_bench approach (latency paired with recall@1 against the exact
  scan). The pure-Python IVF build is O(k*n*d), so pools above
  ``FIND_RELATED_POOL_CAP`` are measured on the first cap rows -- disclosed as
  ``pool_capped``, never passed off as the full pool.

Output: a machine-readable JSON summary on stdout (or ``--json-out``), with the
scenario description (own-scenario, no comparative claim), the arm that ran,
the sizes, the per-size per-cache-state metrics and the config used.

Usage:
    python3 bench/local_perf_bench.py                        # 10 000 + 100 000
    python3 bench/local_perf_bench.py --quick                # tiny sizes for tests
    python3 bench/local_perf_bench.py --sizes 10000 --queries 20 \
        --json-out /tmp/local_perf.json
    python3 bench/local_perf_bench.py --embed-url http://127.0.0.1:8000/v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/; the bench helpers live in bench/.
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from gaia import Gaia, GaiaConfig  # noqa: E402
from local_store import LocalStore  # noqa: E402
from memory_stack import Observation  # noqa: E402
from provider_config import ProviderConfig, is_local_endpoint  # noqa: E402
from providers import (  # noqa: E402
    EMBED_INSTRUCTION_ENV,
    EMBED_MAX_CHARS_ENV,
    KeywordProvider,
    NaNProvider,
)
from rhizoma_core import SmartRetrieval  # noqa: E402
from run_benchmark import keyword_score  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

# A fixed vocabulary so the synthetic corpora are built from known words and
# the seeded queries can actually match them: a performance measurement with no
# hits would measure a scan that returns nothing, which is not the path in use.
VOCAB = (
    "token", "bucket", "rate", "limit", "memory", "vector", "index", "query",
    "rerank", "fusion", "embedding", "provider", "cache", "store", "graph",
    "agent", "context", "retrieval", "keyword", "semantic", "threshold",
    "window", "budget", "throttle", "latency", "corpus", "document", "score",
    "rank", "recall", "precision", "session", "project", "user", "permission",
    "visibility", "trust", "consolidation", "episode", "relational", "episodic",
    "working", "short", "long", "knowledge", "base", "stack", "layer", "wiki",
    "link", "dedup", "duplicate", "invalidated", "superseded", "current",
    "obsolete", "contradiction", "temporal", "decay", "half", "life",
)

DEFAULT_SIZES: Tuple[int, ...] = (10_000, 100_000)
QUICK_SIZES: Tuple[int, ...] = (500, 2_000)
DEFAULT_QUERIES = 20
DEFAULT_SEED = 42
DEFAULT_TOP_K = 10
DEFAULT_EMBED_DIM = 64

# The T1 evidence arms' knobs. The rerank window matches SmartRetrieval's
# shipped default ``rerank_depth`` (20): the isolation arm times the rerank
# call over the same window the shipped path sends. The depth ladder is the
# curve's measured points; 20 is the shipped default and the recall reference.
# The find_related ANN arm probes 8 cells (the task's nprobe) and caps the
# corpus it scans: the pure-Python IVF build is O(k*n*d), so the cap keeps the
# arm feasible at the bench's larger sizes (ann_onoff_bench's own ladder tops
# out at 8k); above the cap the arm measures the first cap rows and discloses
# it.
RERANK_WINDOW_DOCS = 20
RERANK_DEPTH_LADDER: Tuple[int, ...] = (5, 10, 20)
FIND_RELATED_NPROBE = 8
FIND_RELATED_POOL_CAP = 8_192

# The two arms this instrument measures, and says which one ran. The offline
# default is the keyword fallback (no network, no key); with --embed-url the
# semantic arm runs through the shipped NaNProvider against the loopback
# endpoint -- a real measured arm, never a silent fallback dressed as one.
ARM_OFFLINE_KEYWORD = "offline_keyword"
ARM_LOCAL_SEMANTIC = "local_semantic"

# The semantic arm's credential: the shipped client requires a non-empty
# credential to build a request, and a loopback OpenAI-compatible server
# accepts any bearer (the expansion_eval precedent). This is a placeholder,
# never a secret, and it is never read from the environment (NAN_API_KEY
# included) and never reported in the JSON.
LOCAL_PLACEHOLDER_KEY = "rhizoma-local-perf"


class EndpointUnreachable(RuntimeError):
    """The declared endpoint could not serve a probe embedding.

    Raised before any measurement: a dead endpoint is a loud refusal (exit 1,
    no numbers), never a silent fall back to the keyword path labelled as the
    semantic arm.
    """


# Gaia's shipped state budget (64 MiB ``max_state_bytes``) guards the user's
# state dir; the bench's state dir is ephemeral scratch, and each
# consolidation cycle's pre-purge backup is a copy of the whole store, so the
# footprint grows with the corpus. The parent's official 100k run overflowed
# on the warm cycle's second backup (observed: cold cycle 53 959 281 B, warm
# cycle's second backup grew the state to 107 918 929 B, past the shipped
# 67 108 864 B default -- the guard was right to refuse). The bench's
# isolated GaiaConfig therefore gets a cap scaled to the seeded store: the
# larger of the shipped default and 4x the store size (two cycle backups at
# 1.00x each, plus state/trace/quarantine overhead, with a 2x margin). The
# shipped guard itself is never weakened or bypassed: an over-budget state
# still raises GaiaBudgetError, and the bench never catches it.
GAIA_BENCH_CAP_HEADROOM = 4


def _bench_gaia_cap(store_bytes: int) -> int:
    """The bench-isolated Gaia state cap for a store of *store_bytes*.

    ``max(shipped default, GAIA_BENCH_CAP_HEADROOM x store size)``: small
    stores keep the shipped 64 MiB default, and larger stores get headroom
    proportional to the full-store backups each measured cycle creates. The
    cap applies to the bench's own isolated state dir only; Gaia's guard is
    unchanged and still refuses any state that grows past it.
    """
    shipped_default = GaiaConfig().max_state_bytes
    return max(shipped_default, GAIA_BENCH_CAP_HEADROOM * max(0, store_bytes))

SCENARIO_LABEL = "own-scenario"
SCENARIO_DISCLAIMER = (
    "own-scenario synthetic workload measured offline on this machine: no "
    "comparative claim against any external benchmark, no published-corpus "
    "quality claim; latency, RSS, CPU and Gaia figures are machine "
    "measurements that vary run to run. Cold = the first retrieval pass over a "
    "fresh process state (the embedding cache empty, so the semantic arm's "
    "vectors come from the endpoint); warm = the same queries over the same "
    "store and retriever (the shipped embedding cache serves every vector, so "
    "the warm pass makes no endpoint calls). The RSS figure per state is the "
    "growth of the process-wide ru_maxrss peak across that state's work."
)


# --- the deterministic offline embedder --------------------------------------------------


class HashEmbedder:
    """A deterministic stdlib-only embedder: a hashing trick over term counts.

    The offline default of this instrument: no network, no API key, and the
    same text always yields the same vector. Each text becomes a bag of
    lowercased word tokens; every token hashes (sha256, stdlib) into one of
    ``dim`` buckets with a sign from a second hash; the resulting sparse vector
    is L2-normalized, so cosine similarity is meaningful. The rerank hook scores
    a query against documents by the same cosine -- deterministic, cheap, and
    never a network call.
    """

    def __init__(self, dim: int = DEFAULT_EMBED_DIM) -> None:
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"hash embedder dim must be a positive integer, got {dim!r}")
        self.dim = dim
        self._token_re = re.compile(r"\w+")

    def _vector(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for token in self._token_re.findall(text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vec))
        if norm > 0.0:
            vec = [value / norm for value in vec]
        return vec

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def embed(self, texts: Sequence[str], *, role: str = "document") -> List[List[float]]:
        """One deterministic vector per text; the role is accepted and ignored."""
        return [self._vector(text) for text in texts]

    def rerank(self, query: str, docs: Sequence[str]) -> List[Dict[str, Any]]:
        """Cosine relevance of *query* against *docs*, in input order.

        The deterministic fallback for an endpoint rerank: same inputs, same
        scores, byte for byte, with no network.
        """
        query_vec = self._vector(query)
        scored: List[Dict[str, Any]] = []
        for index, doc in enumerate(docs):
            doc_vec = self._vector(doc)
            score = sum(q * d for q, d in zip(query_vec, doc_vec))
            scored.append({"index": index, "relevance_score": score})
        return scored

    def name(self) -> str:
        return "hash-embedder"


def build_hash_embedder(dim: int = DEFAULT_EMBED_DIM) -> HashEmbedder:
    """The deterministic offline embedder this instrument ships by default."""
    return HashEmbedder(dim=dim)


class HashSemanticProvider:
    """The bench's deterministic embedder behind the shipped provider contract.

    ``HashEmbedder`` is the bench's offline embedder; its ``rerank`` hook
    answers with ``relevance_score`` (the hook's own shape), while the shipped
    ``RerankStore`` reads ``score``. This adapter presents the same embedder --
    same vectors, same scores, byte for byte -- through the provider contract
    the shipped caches expect, so the T1 evidence arms can run the shipped
    retrieval path (``smart_search`` / ``find_related``) over the bench's
    offline embedder with no network and no key. It adds no scoring of its
    own: every vector and every score is the embedder's.
    """

    def __init__(self, embedder: HashEmbedder) -> None:
        self._embedder = embedder

    def embed(
        self, texts: Sequence[str], *, role: str = "document"
    ) -> List[List[float]]:
        return self._embedder.embed(texts, role=role)

    def rerank(self, query: str, docs: Sequence[str]) -> List[Dict[str, Any]]:
        return [
            {"index": row["index"], "score": row["relevance_score"]}
            for row in self._embedder.rerank(query, docs)
        ]

    def name(self) -> str:
        return self._embedder.name()


# --- endpoint validation: loopback only, never a server -----------------------------------


def resolve_endpoint(url: str, env: Optional[Dict[str, str]] = None) -> str:
    """Validate an optional embeddings/rerank endpoint: loopback only.

    The accepted hosts are exactly the shipped local-only classifier's:
    ``localhost``, ``127.0.0.1`` and ``::1`` (the bracketed IPv6 form included).
    Anything else -- a remote API, ``0.0.0.0``, a host that merely looks like
    loopback, a malformed URL -- is refused with a ``ValueError`` naming the
    offending URL. The shipped local-only guard (``RHIZOMA_LOCAL_ONLY`` /
    ``JAI_CTX_LOCAL_ONLY``, resolved by ``provider_config.resolve_local_only``)
    is honored: with the guard on, a non-loopback endpoint is refused here too,
    before any client exists. This function never starts a server and never
    opens a connection; it only classifies.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("endpoint URL must be a non-empty string")
    url = url.strip()
    if not is_local_endpoint(url):
        raise ValueError(
            f"endpoint {url!r} is not a loopback endpoint: this instrument "
            "accepts only localhost, 127.0.0.1 or ::1 (the shipped "
            "local-only classifier). It never starts a server; point the flag "
            "at an existing loopback OpenAI-compatible endpoint."
        )
    # Honor the shipped local-only guard explicitly as well: with the guard on
    # the classifier above already refuses non-loopback URLs, but the guard's
    # own resolution is the authoritative statement and is checked here so the
    # refusal message names the environment variable.
    from provider_config import resolve_local_only

    if resolve_local_only(env) and not is_local_endpoint(url):
        raise ValueError(
            f"local-only mode requires a loopback endpoint; {url!r} is refused"
        )
    return url


def build_semantic_provider(
    embed_url: str,
    rerank_url: Optional[str],
    embed_model: str,
    rerank_model: Optional[str],
    rerank_api_key: Optional[str] = None,
) -> NaNProvider:
    """The shipped semantic provider on the declared endpoint(s).

    Mirrors how ``bench/run_benchmark.py`` and ``bench/expansion_eval.py``
    build their semantic arms: a ``NaNProvider`` over an explicit
    ``ProviderConfig`` -- endpoint, model and credential -- so no environment
    variable feeds it implicitly. With no ``--rerank-url`` the rerank call is
    replaced with ``[]`` (the expansion_eval stub pattern: the stub is the only
    rerank path and no request can be issued), which the report discloses as
    ``rerank_mode: "stubbed"``; with a loopback rerank endpoint declared,
    rerank is really measured through it under the local placeholder
    credential.

    With *rerank_api_key* stated (the explicit ``--allow-remote-rerank``
    opt-in, S9/T8) the rerank side runs on the declared endpoint -- typically
    the remote NaN provider -- with that credential and is never stubbed: a
    real rerank request is issued through the shipped provider. The key is
    caller-supplied (read from ``NAN_API_KEY`` in the environment by the CLI
    and nowhere else), is never serialized into the report, and the embed side
    stays on the loopback endpoint with the placeholder credential either way.

    Hermetic measurement: the query instruction and the text cap are read by
    the provider from the environment on every call, and both move vectors and
    cache keys. Clearing them keeps the run independent of the host shell.
    """
    os.environ.pop(EMBED_INSTRUCTION_ENV, None)
    os.environ.pop(EMBED_MAX_CHARS_ENV, None)
    config = ProviderConfig(
        embed_base_url=embed_url,
        embed_model=embed_model,
        embed_api_key=LOCAL_PLACEHOLDER_KEY,
        rerank_base_url=rerank_url or embed_url,
        rerank_model=rerank_model,
        # The rerank side: the caller-supplied key under the explicit remote
        # opt-in, otherwise the loopback placeholder as defence in depth (the
        # expansion_eval pattern): even an un-stubbed call could not leave the
        # machine, and the shipped client requires a non-empty credential to
        # build a rerank request either.
        rerank_api_key=rerank_api_key if rerank_api_key is not None else LOCAL_PLACEHOLDER_KEY,
    )
    provider = NaNProvider(config=config)
    if rerank_url is None:
        provider.rerank = lambda query, docs: []
    return provider


def probe_endpoint(provider: NaNProvider) -> Optional[str]:
    """Whether the endpoint can serve one embedding: ``None``, or the reason.

    The probe embeds one throwaway text through a throwaway in-memory store,
    so it never touches the measurement cache and costs at most one request.
    """
    try:
        vectors = EmbeddingStore().vectors(
            provider, ["rhizoma local-perf-bench reachability probe"], role="query"
        )
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    if not vectors or not vectors[0]:
        return "the endpoint answered but returned no embedding"
    return None


# --- the synthetic scenario ----------------------------------------------------------------


def build_synthetic_corpus(size: int, seed: int) -> List[Dict[str, Any]]:
    """A deterministic synthetic corpus of *size* documents.

    Same seed, same corpus: the measurement's inputs are repeatable even though
    the clock is not. Documents carry ``id``, ``title`` and ``content`` -- the
    shape the keyword scorer and ``LocalStore`` consume.
    """
    rng = random.Random(seed)
    docs: List[Dict[str, Any]] = []
    for doc_id in range(1, size + 1):
        words = [rng.choice(VOCAB) for _ in range(rng.randint(20, 60))]
        docs.append(
            {"id": doc_id, "title": f"note {doc_id}", "content": " ".join(words)}
        )
    return docs


def build_queries(count: int, seed: int) -> List[str]:
    """A deterministic query set, identical across every corpus size."""
    rng = random.Random(seed)
    return [" ".join(rng.choice(VOCAB) for _ in range(3)) for _ in range(count)]


def build_store_observations(docs: Sequence[Dict[str, Any]]) -> List[Observation]:
    """The corpus as ``Observation`` records for ``LocalStore``.

    The store's own validation owns the shape (all-or-nothing batch, unique
    keys, non-empty content); this only maps the corpus onto it.
    """
    return [
        Observation(
            id=f"mem-{doc['id']:06d}",
            title=doc["title"],
            content=doc["content"],
            source="local-perf-bench",
            valid_from="2026-01-01T00:00:00+00:00",
        )
        for doc in docs
    ]


# --- measurement ----------------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """The p*q percentile of *values*: the middle for p50, ``int(n*q)`` for p95.

    The formula matches ``run_benchmark.py``'s and ``scaling_bench.py``'s own
    aggregates, so the numbers are comparable across the bench lab. An empty
    sequence is ``None``.
    """
    if not values:
        return None
    ordered = sorted(values)
    if q <= 0.5:
        # p50 (and anything below): the middle of the sorted latencies, the
        # formula run_benchmark.py and scaling_bench.py use.
        return ordered[len(ordered) // 2]
    index = int(len(ordered) * q)
    return ordered[min(index, len(ordered) - 1)]


def _peak_rss_bytes() -> int:
    """Peak resident set size in bytes, from the stdlib ``resource`` module.

    ``ru_maxrss`` is the process-wide lifetime peak (monotonically
    non-decreasing), so this is the *process* peak at the moment of reading,
    not the growth of one state; the per-state RSS figure is the delta between
    two such reads, reported as ``rss_growth_bytes``. The unit is platform-
    dependent: macOS reports bytes, Linux reports kilobytes (verified on
    darwin: a 50 MiB allocation moves ``ru_maxrss`` by ~52.5 MiB, i.e. the
    raw value is bytes).
    """
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return int(usage.ru_maxrss)
    return int(usage.ru_maxrss) * 1024


def _cpu_seconds() -> Tuple[float, float]:
    """(user, system) CPU seconds of this process, from ``resource``."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime), float(usage.ru_stime)


def _measure_retrieval(
    store: LocalStore,
    queries: Sequence[str],
    retriever: SmartRetrieval,
    top_k: int,
) -> Dict[str, Any]:
    """The timed per-query retrieval over the full-corpus candidate build.

    The timed region is the whole per-query retrieval: reading the corpus back
    from ``LocalStore``, scoring every candidate against the query (the
    full-corpus keyword scan -- the linear part whose cost grows with corpus
    size) and the ranking over that pool. The scan is per query because the
    score is query-dependent; the cold/warm distinction is the retrieval cache,
    not the scan: for the semantic arm the shipped ``EmbeddingStore`` serves
    cold misses from the endpoint and warm hits from cache, so the warm pass
    makes no endpoint calls.
    """
    corpus = store.observations()
    latencies_ms: List[float] = []
    for query in queries:
        started = time.perf_counter()
        candidates = [
            {
                "id": item.id,
                "title": item.title,
                "content": item.content,
            }
            for item in corpus
        ]
        for row in candidates:
            row["keyword_score"] = keyword_score(query, row)
        retriever.smart_search(query, keyword_results=candidates, top_k=top_k)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    ordered = sorted(latencies_ms)
    return {
        "queries": len(queries),
        "p50_latency_ms": ordered[len(ordered) // 2],
        "p95_latency_ms": ordered[int(len(ordered) * 0.95)],
        "mean_latency_ms": sum(ordered) / len(ordered),
    }


def _measure_gaia(store: LocalStore, state_dir: Path) -> Dict[str, Any]:
    """One Gaia consolidation cycle over the store, timed.

    The existing deterministic path: ``Gaia.run()`` (review -> cure -> reorder
    -> purge) over a bounded window from the durable cursor. The optional
    ``complete`` model hook is never injected, so Gaia's deterministic fallback
    is what runs -- no network, no key. The state dir is scratch: the caller
    owns its lifetime. The isolated ``GaiaConfig`` carries the bench's
    store-scaled state cap (``_bench_gaia_cap``) so both measured cycles'
    full-store backups fit; the shipped 64 MiB guard is unchanged and a
    ``GaiaBudgetError`` is never caught -- it fails the run loudly.
    """
    store_bytes = store.path.stat().st_size if store.path.is_file() else 0
    cap = _bench_gaia_cap(store_bytes)
    config = GaiaConfig(
        state_dir=str(state_dir),
        store_path=str(store.path),
        max_state_bytes=cap,
    )
    engine = Gaia(store, config=config)
    started = time.perf_counter()
    report = engine.run()
    seconds = time.perf_counter() - started
    return {
        "seconds": seconds,
        "actions": report.get("actions", 0),
        "window_count": report.get("window_count", 0),
        "run_id": report.get("run_id"),
        "deterministic_fallback": True,
        "max_state_bytes": cap,
        "state_cap_policy": (
            "bench-isolated scratch cap: max(shipped 64 MiB default, "
            "4x the seeded store size) so both measured cycles' pre-purge "
            "backups fit; the shipped guard is unchanged and an over-budget "
            "state still raises GaiaBudgetError"
        ),
    }


# --- the T1 evidence arms: rerank isolation, depth curve, find_related under ANN -------------
#
# Additive measurement arms over the bench's own seeded scenario. None of them
# changes a default retrieval behavior: they time the shipped components (the
# provider's rerank call, ``smart_search``, ``find_related``) under explicitly
# pinned bench-isolated configurations -- the deterministic offline
# HashEmbedder as the semantic provider, in-memory embedding and rerank caches,
# explicit ``strict``/``ann``/``explain``/``reranker``/``keyword_index`` -- so
# no host environment variable decides what an arm measures.


def _cap_corpus_rows(
    rows: List[Dict[str, Any]], cap: int
) -> Tuple[List[Dict[str, Any]], bool]:
    """The first *cap* rows of *rows*, and whether the pool was capped.

    The pure-Python IVF build is O(k*n*d): at the bench's larger sizes the
    find_related ANN arm would spend minutes building the index alone. Above
    the cap the arm measures the first *cap* rows -- a disclosed, deterministic
    subset -- and reports ``pool_capped: true`` rather than passing the subset
    off as the full pool.
    """
    if len(rows) > cap:
        return rows[:cap], True
    return rows, False


def measure_rerank_isolation(
    rerank: Any,
    queries: Sequence[str],
    window_docs: Sequence[str],
    *,
    rerank_source: str,
    rerank_url: Optional[str] = None,
) -> Dict[str, Any]:
    """The rerank call timed ALONE, separate from the exact scan.

    The hybrid-vs-scan latency delta is embed + rerank + fusion over the scan;
    this arm isolates the rerank part: one probe call, then one timed
    ``rerank(query, window_docs)`` per query, nothing else inside the timed
    region. *rerank* is whichever rerank path the run configured -- the shipped
    provider's real POST (``rerank_source="endpoint"``), the disclosed stub
    (``"stub"``), or the bench's deterministic offline hash stub
    (``"offline_hash_stub"``).

    Honesty contract: the probe is a real call. When the rerank server cannot
    be reached, the arm is recorded as ``measured: false`` with the reason and
    ``None`` latencies -- a number is never fabricated for an unreachable
    server. A failure inside the measured loop (after a successful probe) is a
    measurement error and propagates loudly, like the main arm's.
    """
    base: Dict[str, Any] = {
        "rerank_source": rerank_source,
        "rerank_url": rerank_url,
        "queries": len(queries),
        "window_docs": len(window_docs),
    }
    try:
        rerank(queries[0], list(window_docs))
    except Exception as exc:
        return {
            **base,
            "measured": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "p50_latency_ms": None,
            "p95_latency_ms": None,
            "mean_latency_ms": None,
            "note": (
                "the rerank call is unreachable; the arm is recorded as "
                "unmeasured and no latency is fabricated"
            ),
        }
    latencies_ms: List[float] = []
    for query in queries:
        started = time.perf_counter()
        rerank(query, list(window_docs))
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    ordered = sorted(latencies_ms)
    return {
        **base,
        "measured": True,
        "p50_latency_ms": ordered[len(ordered) // 2],
        "p95_latency_ms": ordered[int(len(ordered) * 0.95)],
        "mean_latency_ms": sum(ordered) / len(ordered),
        "note": (
            "the rerank call timed alone (one probe call plus one per query "
            "over the window), separate from the exact scan; decomposes the "
            "hybrid-vs-scan latency delta"
        ),
    }


def _timed_retrieval_pass(
    store: LocalStore,
    queries: Sequence[str],
    retriever: SmartRetrieval,
    top_k: int,
) -> Tuple[List[float], List[Any]]:
    """One retrieval pass with the existing arm's timed region, plus top-1 ids.

    The timed region is exactly ``_measure_retrieval``'s -- the candidate build
    from the store, the full-corpus keyword scan and ``smart_search`` -- so the
    curve arm's latency is comparable to the main arms'. The per-query top-1
    result id is collected alongside for the recall@1 agreement figures.
    """
    corpus = store.observations()
    latencies_ms: List[float] = []
    top1_ids: List[Any] = []
    for query in queries:
        started = time.perf_counter()
        candidates = [
            {
                "id": item.id,
                "title": item.title,
                "content": item.content,
            }
            for item in corpus
        ]
        for row in candidates:
            row["keyword_score"] = keyword_score(query, row)
        results = retriever.smart_search(query, keyword_results=candidates, top_k=top_k)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        top1_ids.append(results[0]["id"] if results else None)
    return latencies_ms, top1_ids


def _latency_stats(latencies_ms: Sequence[float]) -> Dict[str, Any]:
    """p50/p95/mean with the bench's own percentile formulas."""
    ordered = sorted(latencies_ms)
    return {
        "p50_latency_ms": ordered[len(ordered) // 2],
        "p95_latency_ms": ordered[int(len(ordered) * 0.95)],
        "mean_latency_ms": sum(ordered) / len(ordered),
        "queries": len(ordered),
    }


def _format_curve_table(rows: Sequence[Dict[str, Any]]) -> str:
    """The curve's small printed table: one header line plus one line per depth."""
    header = (
        f"{'rerank_depth':>13}  {'recall@1':>8}  {'p50_ms':>9}  "
        f"{'p95_ms':>9}  {'queries':>7}"
    )
    lines = [header]
    for row in rows:
        lines.append(
            f"{row['rerank_depth']:>13}  {row['recall_at_1']:>8.3f}  "
            f"{row['p50_latency_ms']:>9.3f}  {row['p95_latency_ms']:>9.3f}  "
            f"{row['queries']:>7}"
        )
    return "\n".join(lines)


def measure_rerank_depth_curve(
    store: LocalStore,
    queries: Sequence[str],
    top_k: int,
) -> Dict[str, Any]:
    """recall@1 and warm latency at each depth of ``RERANK_DEPTH_LADDER``.

    The bench's own scenario (the seeded store, the seeded queries) over the
    deterministic offline semantic path: the bench's ``HashEmbedder`` is the
    provider (no network, no key), one in-memory ``EmbeddingStore`` is shared
    across the depths so the corpus is embedded once, and each depth gets its
    own in-memory ``RerankStore``. Every configuration is pinned explicitly
    (``strict``, ``ann=False``, ``explain=False``, ``reranker="provider"``,
    ``keyword_index=False``), so no host variable moves the measurement.

    Per depth: one untimed warm-up pass fills the embedding and rerank caches,
    then one timed pass reports the warm p50/p95 latency (the main arms' timed
    region). recall@1 is top-1 agreement with the reference depth -- the last
    ladder entry, 20, the shipped default -- so the reference row is 1.0 by
    construction and the disclosure says so; the recall figures are repeatable
    (seeded inputs, deterministic embedder), the latencies are machine
    measurements.
    """
    provider = HashSemanticProvider(build_hash_embedder())
    shared_store = EmbeddingStore()
    passes: Dict[int, Tuple[List[float], List[Any]]] = {}
    for depth in RERANK_DEPTH_LADDER:
        retriever = SmartRetrieval(
            provider=provider,
            store=shared_store,
            rerank_store=RerankStore(),
            rerank_depth=depth,
            top_k=top_k,
            strict=True,
            explain=False,
            reranker="provider",
            keyword_index=False,
            ann=False,
        )
        # Warm-up (untimed): fills this retriever's rerank cache and the shared
        # embedding cache, so the timed pass below makes no cold calls.
        _timed_retrieval_pass(store, queries, retriever, top_k)
        passes[depth] = _timed_retrieval_pass(store, queries, retriever, top_k)

    reference_depth = RERANK_DEPTH_LADDER[-1]
    reference_top1 = passes[reference_depth][1]
    rows: List[Dict[str, Any]] = []
    for depth in RERANK_DEPTH_LADDER:
        latencies_ms, top1_ids = passes[depth]
        recall = (
            sum(1 for mine, ref in zip(top1_ids, reference_top1) if mine == ref)
            / len(queries)
        )
        row: Dict[str, Any] = {"rerank_depth": depth, "recall_at_1": recall}
        row.update(_latency_stats(latencies_ms))
        rows.append(row)
    return {
        "offline_provider": provider.name(),
        "recall_reference": (
            f"top-1 agreement with rerank_depth={reference_depth} (the shipped "
            "default); the reference row is 1.0 by construction"
        ),
        "rows": rows,
        "table": _format_curve_table(rows),
    }


def measure_find_related_ann(
    store: LocalStore,
    queries: Sequence[str],
    top_k: int = 5,
) -> Dict[str, Any]:
    """``find_related`` warm latency with the opt-in IVF ANN off vs on.

    The ann_onoff_bench approach applied to ``find_related``: the OFF arm is
    the exact hoisted scan (the shipped default), the ON arm the opt-in index
    at ``FIND_RELATED_NPROBE`` cells, both over the bench's own seeded corpus
    and the deterministic offline HashEmbedder, each with one untimed warm-up
    pass (the ON arm's warm-up is also where the IVF index is built) before the
    timed pass. The report pairs the latencies with recall@1 -- top-1 agreement
    of the ON arm against the OFF arm's exact top-1 -- and discloses whether
    the ANN actually engaged (``ann_engaged``, read from the retriever's own
    ``ann_last_diagnostics``). Pools above ``FIND_RELATED_POOL_CAP`` are
    measured on the first cap rows, disclosed as ``pool_capped``.
    """
    rows, capped = _cap_corpus_rows(
        [
            {"id": item.id, "title": item.title, "content": item.content}
            for item in store.observations()
        ],
        FIND_RELATED_POOL_CAP,
    )
    provider = HashSemanticProvider(build_hash_embedder())
    shared_store = EmbeddingStore()

    def timed_pass(ann: bool, nprobe: Optional[int] = None) -> Tuple[List[float], List[Any], SmartRetrieval]:
        retriever = SmartRetrieval(
            provider=provider,
            store=shared_store,
            rerank_store=RerankStore(),
            top_k=top_k,
            strict=True,
            explain=False,
            reranker="provider",
            keyword_index=False,
            ann=ann,
        )
        if nprobe is not None:
            # The constructor resolves nprobe from the environment; the arm
            # pins it explicitly so no host variable moves the measurement.
            retriever.ann_nprobe = nprobe
        # Warm-up (untimed): fills the embedding cache; for the ON arm this is
        # also where the IVF index is built (the index is cached on the
        # retriever, so the timed pass below reuses it).
        for query in queries:
            retriever.find_related(obs_id=-1, content=query, corpus=rows, top_k=top_k)
        latencies_ms: List[float] = []
        top1_ids: List[Any] = []
        for query in queries:
            started = time.perf_counter()
            results = retriever.find_related(
                obs_id=-1, content=query, corpus=rows, top_k=top_k
            )
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
            top1_ids.append(results[0]["id"] if results else None)
        return latencies_ms, top1_ids, retriever

    off_times, off_top1, _ = timed_pass(ann=False)
    on_times, on_top1, on_retriever = timed_pass(ann=True, nprobe=FIND_RELATED_NPROBE)

    recall = (
        sum(1 for on_id, off_id in zip(on_top1, off_top1) if on_id == off_id)
        / len(queries)
    )
    diagnostics = on_retriever.ann_last_diagnostics or {}
    engaged = (
        bool(diagnostics)
        and diagnostics.get("n_pool") == len(rows)
        and diagnostics.get("nprobe") == FIND_RELATED_NPROBE
    )
    on_stats = _latency_stats(on_times)
    on_stats["nprobe"] = FIND_RELATED_NPROBE
    return {
        "nprobe": FIND_RELATED_NPROBE,
        "pool": len(rows),
        "pool_capped": capped,
        "pool_cap": FIND_RELATED_POOL_CAP,
        "ann_engaged": engaged,
        "recall_at_1": recall,
        "recall_reference": (
            "top-1 agreement of the ANN arm against the exact-scan (ANN off) "
            "arm on the same queries"
        ),
        "ann_off": _latency_stats(off_times),
        "ann_on": on_stats,
        "note": (
            "find_related warm latency, ANN off (exact hoisted scan) vs on "
            "(IVF index, nprobe=8), at the bench's own seeded corpus; the "
            "index build is absorbed by the untimed warm-up pass. Pools above "
            "the cap are measured on the first cap rows (disclosed as "
            "pool_capped)."
        ),
    }


def run_bench(
    *,
    sizes: Sequence[int],
    queries: int = DEFAULT_QUERIES,
    seed: int = DEFAULT_SEED,
    top_k: int = DEFAULT_TOP_K,
    json_out: Optional[Path] = None,
    embed_url: Optional[str] = None,
    rerank_url: Optional[str] = None,
    embed_model: str = "qwen3-embedding",
    rerank_model: Optional[str] = None,
    allow_remote_rerank: bool = False,
    rerank_api_key: Optional[str] = None,
    quick: bool = False,
) -> Dict[str, Any]:
    """The full measurement: every size, cold and warm cache states.

    Per size: a ``LocalStore`` seeded with the deterministic corpus, a cold
    retrieval pass (fresh in-process state: the embedding cache empty), a warm
    retrieval pass (the same queries over the same store and the same
    retriever, so the shipped ``EmbeddingStore`` serves every vector from
    cache), and one Gaia consolidation cycle per state over a second store
    seeded with the same corpus. Resources: the RSS figure per state is the
    growth of the process-wide ``ru_maxrss`` peak across that state's work (the
    peak itself is monotonic, so a delta is the honest per-state figure), and
    CPU user+system seconds are the state's own.

    The arm: with no ``embed_url`` the offline keyword arm runs (``KeywordProvider``,
    no network, no key) and the report says ``arm: "offline_keyword"``; with
    ``embed_url`` the semantic arm runs through the shipped ``NaNProvider``
    against the loopback endpoint (``strict=True``: a failed stage raises,
    never degrades to keyword), the endpoint is probed before any measurement
    (``EndpointUnreachable`` on a dead endpoint), and the report says
    ``arm: "local_semantic"`` with the endpoint and model it used -- never the
    credential.
    """
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError(f"every corpus size must be a positive integer, got {sizes!r}")
    if queries <= 0 or top_k <= 0:
        raise ValueError("--queries and --top-k must be positive integers")

    semantic = embed_url is not None
    remote_rerank = semantic and rerank_url is not None and allow_remote_rerank
    if remote_rerank and not (rerank_api_key and rerank_api_key.strip()):
        # Library-level backstop: the CLI checks NAN_API_KEY before any
        # measurement (exit 2); this keeps the library honest if called directly.
        raise ValueError(
            "remote rerank (--allow-remote-rerank) requires a rerank credential "
            "from NAN_API_KEY in the environment"
        )
    provider: Optional[NaNProvider] = None
    if semantic:
        provider = build_semantic_provider(
            embed_url, rerank_url, embed_model, rerank_model,
            rerank_api_key=rerank_api_key if remote_rerank else None,
        )
        unreachable = probe_endpoint(provider)
        if unreachable is not None:
            raise EndpointUnreachable(
                f"the embeddings endpoint at {embed_url} is unreachable "
                f"({unreachable}). No numbers are emitted. Point --embed-url at "
                "a running loopback OpenAI-compatible endpoint, or drop the "
                "flag for the offline keyword default."
            )

    query_set = build_queries(queries, seed)
    runs: List[Dict[str, Any]] = []
    # The T1 evidence arms' per-size collections (additive; the runs above are
    # untouched) and the first size's corpus, whose deterministic prefix feeds
    # the size-independent rerank isolation arm's window.
    evidence_curve: Dict[str, Any] = {}
    evidence_ann: Dict[str, Any] = {}
    first_size_docs: Optional[List[Dict[str, Any]]] = None
    for size in sizes:
        import tempfile

        docs = build_synthetic_corpus(size, seed)
        if first_size_docs is None:
            first_size_docs = docs
        observations = build_store_observations(docs)
        with tempfile.TemporaryDirectory(prefix="local-perf-bench-") as scratch:
            scratch_path = Path(scratch)
            store_path = scratch_path / "store.sqlite3"
            gaia_store_path = scratch_path / "gaia-store.sqlite3"
            gaia_state_dir = scratch_path / "gaia-state"

            store = LocalStore(store_path)
            store.write(observations)

            # The Gaia store is seeded with the same corpus before any cycle:
            # the consolidation measurement runs over real stored memories.
            gaia_store = LocalStore(gaia_store_path)
            gaia_store.write(observations)

            # A fresh retriever per size: the cold state must start with an
            # empty embedding cache, not the previous size's warm one. The
            # semantic arm is strict -- a failed stage raises, never degrades
            # to keyword and is never recorded as the semantic arm.
            if semantic:
                retriever = SmartRetrieval(provider=provider, strict=True)
            else:
                retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)

            # Cold: the first pass over a fresh process state -- the embedding
            # cache is empty, so the semantic arm's vectors come from the
            # endpoint and the keyword arm scans the corpus per query.
            rss_before = _peak_rss_bytes()
            cpu_before = _cpu_seconds()
            cold_retrieval = _measure_retrieval(store, query_set, retriever, top_k)
            cpu_after = _cpu_seconds()
            rss_peak = _peak_rss_bytes()
            cold = {
                "retrieval": cold_retrieval,
                "resources": {
                    "peak_rss_bytes": rss_peak,
                    "rss_growth_bytes": rss_peak - rss_before,
                    "cpu_user_seconds": cpu_after[0] - cpu_before[0],
                    "cpu_system_seconds": cpu_after[1] - cpu_before[1],
                },
                "embedding_cache": dict(retriever.store.stats()),
                "gaia_consolidation": _measure_gaia(gaia_store, gaia_state_dir),
            }

            # Warm: the same queries over the same store and the same
            # retriever -- the shipped embedding cache serves every vector from
            # cache, so the warm pass makes no endpoint calls.
            rss_before = _peak_rss_bytes()
            cpu_before = _cpu_seconds()
            warm_retrieval = _measure_retrieval(store, query_set, retriever, top_k)
            cpu_after = _cpu_seconds()
            rss_peak = _peak_rss_bytes()
            warm = {
                "retrieval": warm_retrieval,
                "resources": {
                    "peak_rss_bytes": rss_peak,
                    "rss_growth_bytes": rss_peak - rss_before,
                    "cpu_user_seconds": cpu_after[0] - cpu_before[0],
                    "cpu_system_seconds": cpu_after[1] - cpu_before[1],
                },
                "embedding_cache": dict(retriever.store.stats()),
                "gaia_consolidation": _measure_gaia(gaia_store, gaia_state_dir),
            }

            # The T1 evidence arms (additive; the arms above are intact): the
            # rerank depth/recall-latency curve and the find_related warm
            # latency under ANN, over this size's seeded store. Both run
            # offline and deterministically on the bench's own scenario.
            evidence_curve[str(size)] = measure_rerank_depth_curve(
                store, query_set, top_k
            )
            evidence_ann[str(size)] = measure_find_related_ann(
                store, query_set, top_k=5
            )
            store.close()

        runs.append(
            {
                "size": size,
                "store": "local_store",
                "cache_states": {"cold": cold, "warm": warm},
            }
        )

    if not semantic:
        rerank_mode = None
    elif rerank_url is None:
        rerank_mode = "stubbed"
    elif allow_remote_rerank:
        rerank_mode = "remote_nan"
    else:
        rerank_mode = "endpoint"
    rerank_transport = (
        "remote" if rerank_mode == "remote_nan"
        else ("loopback" if rerank_mode == "endpoint" else None)
    )
    explicit_remote = ["rerank"] if rerank_mode == "remote_nan" else []
    hybrid_note = (
        "hybrid run: loopback embeddings + remote NaN rerank (explicit opt-in "
        "--allow-remote-rerank; the rerank credential is read from NAN_API_KEY "
        "in the environment and is never serialized)"
        if rerank_mode == "remote_nan"
        else None
    )

    # T1 evidence arm 1: the isolated rerank latency. The rerank path is
    # whichever the run configured: the declared endpoint (a real POST through
    # the shipped provider), the disclosed stub, or the bench's deterministic
    # offline hash stub. The window is the shipped rerank depth over the first
    # size's deterministic corpus prefix (identical across sizes for one seed),
    # so the arm is size-independent. An unreachable rerank server is recorded
    # as unmeasured -- the number is never fabricated.
    if semantic:
        rerank_callable: Any = provider.rerank
        rerank_source = "stub" if rerank_url is None else "endpoint"
    else:
        rerank_callable = build_hash_embedder().rerank
        rerank_source = "offline_hash_stub"
    rerank_isolation = measure_rerank_isolation(
        rerank_callable,
        query_set,
        [doc["content"] for doc in (first_size_docs or [])[:RERANK_WINDOW_DOCS]],
        rerank_source=rerank_source,
        rerank_url=rerank_url,
    )

    report = {
        "scenario": {
            "label": SCENARIO_LABEL,
            "disclaimer": SCENARIO_DISCLAIMER,
            "offline_default": not semantic,
        },
        "arm": ARM_LOCAL_SEMANTIC if semantic else ARM_OFFLINE_KEYWORD,
        "hybrid_note": hybrid_note,
        "config": {
            "sizes": list(sizes),
            "queries": queries,
            "seed": seed,
            "top_k": top_k,
            "embed_url": embed_url,
            "rerank_url": rerank_url,
            "embed_model": embed_model if semantic else None,
            "rerank_model": rerank_model if semantic else None,
            "rerank_mode": rerank_mode,
            "rerank_transport": rerank_transport,
            "explicit_remote": explicit_remote,
            "allow_remote_rerank": allow_remote_rerank,
            "gaia_state_cap_policy": (
                "bench-isolated GaiaConfig: max(shipped 64 MiB default, "
                "4x the seeded store size) per size, so both measured "
                "cycles' full-store backups fit; the shipped guard is never "
                "weakened or bypassed"
            ),
            "quick": quick,
        },
        "runs": runs,
        "evidence_arms": {
            "rerank_isolation": rerank_isolation,
            "rerank_depth_curve": {
                "depths": list(RERANK_DEPTH_LADDER),
                "per_size": evidence_curve,
            },
            "find_related_ann": {
                "nprobe": FIND_RELATED_NPROBE,
                "pool_cap": FIND_RELATED_POOL_CAP,
                "per_size": evidence_ann,
            },
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if json_out is not None:
        json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    return report


# --- CLI ----------------------------------------------------------------------------


def parse_sizes(raw: str) -> Tuple[int, ...]:
    """``--sizes`` as a tuple of positive integers, refused otherwise."""
    try:
        sizes = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError:
        raise ValueError(f"--sizes must be comma-separated integers, got {raw!r}")
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError(f"every corpus size must be a positive integer, got {raw!r}")
    return sizes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sizes",
        default=",".join(str(size) for size in DEFAULT_SIZES),
        metavar="N,N",
        help=f"comma-separated corpus sizes (default: {','.join(str(s) for s in DEFAULT_SIZES)})",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"tiny sizes for tests and smoke runs ({','.join(str(s) for s in QUICK_SIZES)})",
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=DEFAULT_QUERIES,
        metavar="N",
        help=f"queries per size (default: {DEFAULT_QUERIES})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help=f"deterministic seed for the corpus and queries (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"results per query (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--embed-url",
        default=None,
        metavar="URL",
        help="optional loopback OpenAI-compatible embeddings endpoint "
        "(localhost/127.0.0.1/::1 only; never starts a server)",
    )
    parser.add_argument(
        "--rerank-url",
        default=None,
        metavar="URL",
        help="optional loopback OpenAI-compatible rerank endpoint "
        "(localhost/127.0.0.1/::1 only; never starts a server). Without it "
        "the rerank call is stubbed to [] and the report discloses that.",
    )
    parser.add_argument(
        "--embed-model",
        default="qwen3-embedding",
        metavar="MODEL",
        help="model id sent to the embeddings endpoint (semantic arm only; "
        "default: qwen3-embedding)",
    )
    parser.add_argument(
        "--rerank-model",
        default=None,
        metavar="MODEL",
        help="model id sent to the rerank endpoint (semantic arm only; "
        "default: none)",
    )
    parser.add_argument(
        "--allow-remote-rerank",
        action="store_true",
        help="explicit opt-in (S9/T8): measure rerank through the NaN provider "
        "on the declared --rerank-url (a non-loopback URL is permitted only "
        "under this flag). The rerank credential is read from NAN_API_KEY in "
        "the environment only -- never from files, never hardcoded, never "
        "printed or serialized. Embeddings stay loopback-only regardless. "
        "Requires --embed-url (rerank is a stage inside the semantic arm).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        metavar="PATH",
        help="write the JSON summary to this path (it is also printed to stdout)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    rerank_api_key: Optional[str] = None
    try:
        sizes = parse_sizes(args.sizes)
        if args.quick:
            sizes = QUICK_SIZES
        # The embeddings side is loopback-only always: the remote-rerank opt-in
        # never relaxes it.
        if args.embed_url is not None:
            args.embed_url = resolve_endpoint(args.embed_url)
        if args.rerank_url is not None:
            if args.allow_remote_rerank:
                # The explicit remote rerank opt-in (S9/T8): the rerank URL may
                # be non-loopback (typically the NaN provider), and the
                # credential is read from NAN_API_KEY in the environment only
                # -- never from files, never hardcoded. The message names the
                # variable, never a value.
                if args.embed_url is None:
                    raise ValueError(
                        "--allow-remote-rerank requires --embed-url: rerank is "
                        "a stage inside the semantic arm, so with no embeddings "
                        "endpoint there is no arm to measure it in"
                    )
                rerank_api_key = (os.environ.get("NAN_API_KEY") or "").strip()
                if not rerank_api_key:
                    raise ValueError(
                        "--allow-remote-rerank measures rerank through the NaN "
                        "provider; set NAN_API_KEY in the environment (the "
                        "value is never printed, serialized or returned)"
                    )
                # The rerank URL stays as declared (non-loopback permitted
                # only under the flag); the provider is built with the env key.
            else:
                # No opt-in: the loopback-only refusal exactly as before.
                args.rerank_url = resolve_endpoint(args.rerank_url)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        report = run_bench(
            sizes=sizes,
            queries=args.queries,
            seed=args.seed,
            top_k=args.top_k,
            json_out=Path(args.json_out) if args.json_out else None,
            embed_url=args.embed_url,
            rerank_url=args.rerank_url,
            embed_model=args.embed_model,
            rerank_model=args.rerank_model,
            allow_remote_rerank=args.allow_remote_rerank,
            rerank_api_key=rerank_api_key,
            quick=args.quick,
        )
    except Exception as exc:
        # A dead endpoint, a failed semantic stage or any measurement error is
        # a loud refusal: the reason goes to stderr, stdout stays empty, and
        # nothing is labelled as a measured arm it was not. The rerank
        # credential is sanitized out of the message so no key can appear.
        message = f"{type(exc).__name__}: {exc}"
        if rerank_api_key:
            message = message.replace(rerank_api_key, "[redacted]")
        print(f"error: {message}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())