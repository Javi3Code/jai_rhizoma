import sys
import heapq
import json
import os
import time
import traceback
from collections import OrderedDict
from typing import Any, Dict, List, Mapping, Optional, Tuple

# Make src/ importable from this module regardless of the caller's cwd.
_SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import telemetry
import gating
import capabilities
from context_builder import build_context

# Embeddings live next to telemetry, in the one state directory this project
# owns. Without a disk cache every new MCP process re-embeds the whole corpus:
# measured find_related latencies of 6.6 s / 7.4 s / 16 s / 18.9 s for a
# 20-document corpus against 1.8-3.2 s for a 10-candidate smart_search.
DEFAULT_CACHE_PATH = "~/.engram/smart-retrieval/embeddings.json"

# NAN_CACHE_PATH is authoritative when set. These two values (case-insensitive,
# surrounding whitespace ignored) mean "in-memory only, write no file at all".
# Use them to get a cold, uncached run on purpose.
CACHE_DISABLE_VALUES = ("-", "off")


def resolve_cache_path(env_value: Optional[str]) -> Optional[str]:
    """Turn the NAN_CACHE_PATH value into the store's cache_path argument.

    unset or blank  -> the default on-disk cache under ~/.engram/smart-retrieval/
    a path          -> that path, with a leading ``~``/``~user`` expanded
    "-" or "off"   -> None: in-memory only, no file is created or read

    The expansion is the I3b fix (installer-skills S3): the shipped default and
    the settings example's ``cachePath`` carry a literal ``~``, and handed to
    ``Path(...)``/``open`` unexpanded it is a directory *name* -- every run from
    any cwd would create a ``./~/`` tree there instead of writing under $HOME.
    Relative and absolute paths without a leading ``~`` pass through verbatim.
    """
    value = (env_value or "").strip()
    if not value:
        return os.path.expanduser(DEFAULT_CACHE_PATH)
    if value.lower() in CACHE_DISABLE_VALUES:
        return None
    return os.path.expanduser(value)


SMART_SEARCH_DESCRIPTION = "Re-rank memory results by meaning (embeddings, rerank, calibrated fusion). Use it after mem_search on a broad or ambiguous topic, or when mem_search returned too many plausible hits and you need the best few. Its first stage is keyword LIKE over terms of 3+ chars, max 8 terms, no stemming or synonyms: pass 3-8 distinctive terms, not a sentence. Omit keyword_results to let it read Engram's candidate pool read-only, unless that is disabled in settings."
FIND_RELATED_DESCRIPTION = "Find memories semantically related to one observation. With a semantic provider available, give it obs_id and it resolves the observation and its candidate pool from Engram itself; pass content or corpus to supply your own instead. It returns an empty list when it has nothing to compare against — no semantic provider, an unknown observation, no candidates, or a failed Engram read or provider call — so an empty result is not proof that nothing related exists."
BUILD_CONTEXT_DESCRIPTION = "Assemble the definitive token-budgeted context for one prompt from ranked memories. It runs the same retrieval as smart_search — embeddings, rerank, calibrated fusion, optional scope filter — and packs the results into a strict max_tokens budget, ordered by relevance, trust and recency, deduplicated by id and content. It returns the bundle text, the included items, the dropped ones and the token counts. Use it when a prompt needs one packed context instead of a ranked list."
PROSPECTIVE_DUE_DESCRIPTION = "Read-only query over prospective intentions, the memory-OS time and event surfaces. Pass intentions as JSON objects in the shipped Intention shape (id, content, trigger_kind 'at' or 'event', due_at for 'at' triggers, event for 'event' triggers, optional status, scope, created_at, completed_at) and now as a timezone-aware ISO-8601 instant: the clock is injected, never read from the system. It returns the ids due at now (inclusive boundary), the ids triggered by event when one is given, and the pending and upcoming sets, in the module's documented total order. Pure and deterministic: no writes, no network, no environment; a validation problem comes back as an error field, never a crash."
TRANSACTIVE_WHO_KNOWS_DESCRIPTION = "Read-only who-knows-what query over memory records the caller already curated. Pass records in the shipped KnowsRecord shape (id, owner, scope_kind 'agent', 'project' or 'user', topics, tags, title, content, optional salience) and a query; it builds the transactive index and ranks owners by the documented evidence — topic exact match, tag exact match, overlapping keyword tokens — with an optional scope_kind narrow and limit. The index is a function of the data, never of the insertion order: pure, deterministic, stdlib-only. It never authorises anything across scopes — authorisation stays the caller's own scope filter."
SCHEMA_DERIVE_DESCRIPTION = "Deterministic episode-to-schema gist extraction from the memory-OS schema surface. Pass episodes as JSON objects with id, title, content and optional tags; episodes are grouped by tag slug, groups below min_support (default 2) are skipped, and each surviving group yields one gist record (id, topic, gist, source_ids, tags, token_count, gist_coverage). Pure curation over explicit structured fields — no model, no network, no writes — and the result order is a documented total order, so two runs cannot disagree."

# ---------------------------------------------------------------------------
# Loadable tools (T2, S1/S2/S5; generalised to all six published tools by
# product-evolution E7, S15/S17).
#
# Every tool can be loaded or not: the switch decides whether the tool is
# *published* (``tools/list``, and what the extension registers) AND whether a
# call to it is refused — one decision, so the list and the dispatch cannot
# disagree about what is loaded. All default to enabled, so an install that
# never mentions a switch gets exactly the tools it got before, with the same
# names, descriptions and result envelope.
#
# The switch tables are declared once, in the resolver (``src/capabilities.py``),
# and derived here so there are no duplicated literal entries:
# ``enableBuildContext`` (settings) -> ``RHIZOMA_ENABLE_BUILD_CONTEXT``
# (environment), and the two shipped tools keep their legacy
# ``JAI_CTX_ENABLE_SMART_SEARCH`` / ``JAI_CTX_ENABLE_FIND_RELATED`` spellings
# as the chain's second link (T1, S4). The four newer tools never had a
# pre-rename spelling, so none is invented.
#
# Resolution is global settings -> workspace settings (inherited up the tree)
# -> environment, environment beating workspace beating global; a typo never
# hides a tool (it is named on stderr and the tool stays); and
# ``RHIZOMA_TOOL_DENY`` narrows this process only, never editing a stored rule.
# ---------------------------------------------------------------------------

# Declaration order, which is also the order a client sees.
TOOL_ORDER: Tuple[str, ...] = (
    "smart_search",
    "find_related",
    "build_context",
    "prospective_due",
    "transactive_who_knows",
    "schema_derive",
)

# Derived from the resolver's single declaration (``src/capabilities.py``):
# one variable per tool, the two shipped legacy spellings unchanged, one
# settings key per tool. No literal entry is duplicated here.
TOOL_SWITCHES: Dict[str, str] = dict(capabilities.TOOL_SWITCHES)

# The legacy spellings of the two shipped switches, consulted when the Rhizoma
# head is absent or blank (T1, S4): an install that already works keeps its
# tool list. Exactly the two shipped entries.
TOOL_SWITCHES_LEGACY: Dict[str, str] = dict(capabilities.TOOL_SWITCHES_LEGACY)

# The plugin settings key behind each variable, so one error can name the
# surface the reader actually has in front of them.
TOOL_SETTINGS_KEYS: Dict[str, str] = dict(capabilities.TOOL_SETTINGS_KEYS)

# What a switch accepts. `true`/`false` is the text the settings bridge prints for
# a boolean; the rest are the spellings a shell profile tends to carry.
SWITCH_ON = frozenset({"1", "true", "yes", "on"})
SWITCH_OFF = frozenset({"0", "false", "no", "off"})


def tool_enabled(name: str, env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether the tool *name* is loadable in *env* (default: this process).

    Resolved by the single capability resolver (``src/capabilities.py``) for
    the workspace this process serves — ``RHIZOMA_WORKSPACE``, else the
    process working directory, where the host spawns the server in the project
    directory — across the global settings chain, the workspace file and the
    environment (environment beating workspace beating global).

    Unset, blank or unrecognised means **enabled**: every tool loaded is the
    shipped behaviour, so only an explicit off removes one. An unrecognised
    value is a typo, not a decision -- it is named on stderr and the tool
    stays, the way ``NAN_PARALLEL_SOURCES`` reports a bad count. A typo that
    silently hid a tool would be the one failure the user cannot see in
    ``tools/list``.
    """
    return capabilities.is_tool_enabled(name, env=env)


def enabled_tool_names(env: Optional[Mapping[str, str]] = None) -> List[str]:
    """The tools this process publishes, in declaration order.

    The resolver's decision for the workspace this process serves, with the
    per-session narrowing (``RHIZOMA_TOOL_DENY``) applied: a disabled tool is
    both hidden here and refused on call, one decision for both.
    """
    return capabilities.enabled_tool_names(env=env)


def disabled_tool_error(
    name: str,
    workspace: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    """The rejection for a tool the configuration switched off.

    It names both surfaces -- the variable and the settings key -- because the
    caller may have either in hand, and it says what loads the tool again. A
    refusal that only said "not found" would be a lie: the tool exists and is one
    setting away.

    The shipped text is byte-identical. The one additive extension (product-
    evolution E7, S17) names the workspace settings file when the workspace
    file is what decided, because that is the surface the caller may not have
    in hand.
    """
    text = (
        f"Tool '{name}' is disabled. Set {TOOL_SWITCHES[name]}=true in the "
        f"environment, or \"{TOOL_SETTINGS_KEYS[name]}\": true in the plugin "
        "settings file, to load it."
    )
    _enabled, source, source_path = capabilities.resolve_tool(
        name, workspace=workspace, env=env
    )
    if source == "workspace" and source_path:
        text += f" Disabled by the workspace settings file {source_path}."
    return text


def session_denied_tool_error(name: str) -> str:
    """The rejection for a tool the per-session narrowing removed.

    ``RHIZOMA_TOOL_DENY`` narrows this process only and never edits the stored
    rule, so the message names the session variable and says how to restore —
    not the switch: setting the switch would not bring the tool back.
    """
    return (
        f"Tool '{name}' is not served in this session: "
        f"{capabilities.TOOL_DENY_ENV} denies it for this process only and "
        f"never edits the stored rule. Remove '{name}' from "
        f"{capabilities.TOOL_DENY_ENV} (or unset it) to serve it again."
    )


# The published descriptors, one per tool, in declaration order. `tools/list`
# returns only the enabled ones; a disabled tool is absent, and an enabled one is
# this exact object, so a client cannot tell a filtered server from an unfiltered
# one when both tools are on.
TOOLS: Dict[str, Dict[str, Any]] = {
    "smart_search": {
        "name": "smart_search",
        "description": SMART_SEARCH_DESCRIPTION,
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 10},
                "keyword_results": {"type": "array", "items": {"type": "object"}},
                "scope": {"type": "object"},
            },
            "required": ["query"],
        },
    },
    "find_related": {
        "name": "find_related",
        "description": FIND_RELATED_DESCRIPTION,
        "inputSchema": {
            "type": "object",
            "properties": {
                "obs_id": {"type": "integer"},
                "content": {"type": "string"},
                "corpus": {"type": "array", "items": {"type": "object"}},
                "top_k": {"type": "integer", "default": 5},
                "scope": {"type": "object"},
            },
            "required": ["obs_id"],
        },
    },
    "build_context": {
        "name": "build_context",
        "description": BUILD_CONTEXT_DESCRIPTION,
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_tokens": {"type": "integer"},
                "top_k": {"type": "integer"},
                "scope": {"type": "object"},
            },
            "required": ["query", "max_tokens"],
        },
    },
    "prospective_due": {
        "name": "prospective_due",
        "description": PROSPECTIVE_DUE_DESCRIPTION,
        "inputSchema": {
            "type": "object",
            "properties": {
                "intentions": {"type": "array", "items": {"type": "object"}},
                "now": {"type": "string"},
                "event": {"type": "string"},
            },
            "required": ["intentions", "now"],
        },
    },
    "transactive_who_knows": {
        "name": "transactive_who_knows",
        "description": TRANSACTIVE_WHO_KNOWS_DESCRIPTION,
        "inputSchema": {
            "type": "object",
            "properties": {
                "records": {"type": "array", "items": {"type": "object"}},
                "query": {"type": "string"},
                "scope_kind": {"type": "string", "enum": ["agent", "project", "user"]},
                "limit": {"type": "integer"},
            },
            "required": ["records", "query"],
        },
    },
    "schema_derive": {
        "name": "schema_derive",
        "description": SCHEMA_DERIVE_DESCRIPTION,
        "inputSchema": {
            "type": "object",
            "properties": {
                "episodes": {"type": "array", "items": {"type": "object"}},
                "min_support": {"type": "integer"},
                "max_gist_tokens": {"type": "integer"},
            },
            "required": ["episodes"],
        },
    },
}


def log_error(msg: str):
    sys.stderr.write(f"ERROR: {msg}\n")
    sys.stderr.flush()

def _fusion_for_plan(plan: "gating.RetrievalPlan"):
    """Build the fusion the plan names. The plan is the only source of that name.

    A plan carrying a fusion this transport cannot build is a programming error:
    it fails loudly here instead of leaving the retriever on some other default,
    because a silent fallback would make the logged plan false.
    """
    from fusion import GatedFusion, KeywordOnlyFusion, RRFFusion, WeightedFusion

    builders = {
        "weighted": WeightedFusion,
        "rrf": RRFFusion,
        "keyword": KeywordOnlyFusion,
        "gated": lambda: GatedFusion(RRFFusion()),
    }
    strategy = plan.fusion_strategy
    if strategy not in builders:
        raise ValueError(
            f"unknown plan fusion {strategy!r}; expected "
            + " | ".join(sorted(builders))
        )
    return builders[strategy]()


def resolve_rerank_depth(env: Optional[Mapping[str, str]] = None) -> int:
    """How many candidates the reranker sees (``NAN_RERANK_DEPTH``, default 20).

    Read once per retriever construction and once per routed query, from the same
    place, so a plan and the retriever it builds cannot disagree about the depth
    they were decided for.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    return int(source.get("NAN_RERANK_DEPTH", "20"))


def semantic_provider_available(env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether a semantic provider can rank right now, using the offline check.

    Derived from ``provider_config`` rather than restated here: detection and
    selection must not drift, because the router treats this answer as a fact and
    a transport that selects a different provider than the one this predicted
    makes every logged plan false. The credential precedence is the config's own
    (``RHIZOMA_EMBED_API_KEY``, then the legacy ``JAI_CTX_EMBED_API_KEY`` / ``NAN_EMBED_API_KEY``, then the
    shared ``NAN_API_KEY`` for the default provider; ``OPENAI_API_KEY`` for the
    OpenAI client) and the rule stays the cheap one the providers already expose
    -- a credential is present, no network probe. With the process environment,
    which is what production passes, it answers exactly what
    ``NaNProvider().is_available()`` / ``OpenAIProvider().is_available()`` answer,
    and a test pins that.

    Under the local-only guard (S9 / T16) the openai branch stays accurate too:
    the generic client's construction boundary (T12) refuses any non-loopback
    base URL -- an explicit one, ``OPENAI_BASE_URL``, or the shipped remote
    default -- so the credential alone would answer ``True`` for a build that
    can never exist. The probe then classifies the base URL offline and answers
    ``False`` for a configuration the guard would reject; with the guard off,
    nothing moves.
    """
    import provider_config

    source: Mapping[str, str] = os.environ if env is None else env
    name = provider_config.resolve_provider_name(source)

    if name == "keyword":
        return False
    openai_present = bool((source.get("OPENAI_API_KEY") or "").strip())
    if name == "openai":
        # The construction boundary refuses a non-loopback base URL under the
        # guard, so availability is the credential *and* a base URL the
        # constructor would accept. Resolved exactly as ``OpenAIProvider``
        # resolves it -- a constructor argument is not in play here, so the
        # environment and the shipped default decide -- and classified, never
        # probed: this answers offline, whatever the guard decides.
        if provider_config.resolve_local_only(source):
            import providers

            base_url = source.get(
                providers.OPENAI_BASE_URL_ENV,
                providers.OPENAI_DEFAULT_BASE_URL,
            ).rstrip("/")
            if not provider_config.is_local_endpoint(base_url):
                return False
        return openai_present

    # ``nan`` and ``auto`` are served by the same recipe, so the answer is the
    # config's own embed credential: both entry points embed before they can rank
    # anything, so a rerank-only configuration is not a semantic provider.
    config = provider_config.resolve_provider_config(environ=source)
    if (config.embed_api_key or "").strip():
        return True
    # ``auto`` alone may fall through to the generic client. An explicitly named
    # provider is a choice, not an availability answer.
    return name == provider_config.AUTO_PROVIDER and openai_present


def _has_timestamp_metadata(items: Optional[List[Dict[str, Any]]]) -> bool:
    """Whether any candidate carries a real instant under the temporal view.

    ``R2`` is the one rule the text of a query cannot decide: the temporal cue is
    in the query, the date is in the pool. Reading it here — from the candidates
    already fetched — is why routing adds no request. A ``None``/``NULL`` value is
    no metadata, so the rule stays inert exactly as the document describes.
    """
    from sources import TEMPORAL_METADATA_PREFIX, TemporalFields

    for item in items or ():
        if not isinstance(item, Mapping):
            continue
        view = item.get(TEMPORAL_METADATA_PREFIX)
        if isinstance(view, TemporalFields) and view.effective() is not None:
            return True
        if isinstance(view, Mapping) and (
            view.get("updated_at") is not None or view.get("created_at") is not None
        ):
            return True
        if item.get("updated_at") is not None or item.get("created_at") is not None:
            return True
    return False


def query_plan(
    query: str,
    keyword_results: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 10,
    env: Optional[Mapping[str, str]] = None,
) -> "gating.RetrievalPlan":
    """The retrieval plan for *query*, as the tool path will decide it.

    One function so the transport, a test and an evidence table cannot disagree:
    ``NAN_STRATEGY`` / ``NAN_FUSION`` win, ``NAN_ROUTER=off`` (the default) keeps
    today's plan, and ``NAN_ROUTER=on`` lets the query decide. The two facts the
    query cannot know are supplied here — the offline provider probe and the
    candidates' own temporal metadata — and no extra read is made for either.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    return gating.plan_for_query(
        query,
        top_k=top_k,
        rerank_depth=resolve_rerank_depth(source),
        env=source,
        has_provider=semantic_provider_available(source),
        has_timestamp=_has_timestamp_metadata(keyword_results),
    )


# Process-level retriever cache (ontological-perf T4, S1).
#
# The MCP transport built a fresh retriever per call: a fresh EmbeddingStore
# (which reads the whole disk cache at construction), a fresh RerankStore, a
# fresh provider and fusion, and a fresh SmartRetrieval whose single-slot
# index caches (_keyword_index_cache / _ann_cache in rhizoma_core) died with
# the instance -- so the index builds they guard were re-paid per query. The
# cache below amortizes that construction. Its full invalidation story is on
# ``get_smart_retrieval``'s docstring; the short version: the key is the plan
# plus a snapshot of the whole process environment, so only a different
# configuration is a different entry, and the retriever's own content-keyed
# index caches make staleness impossible by design.
RETRIEVER_CACHE_MAX_ENTRIES = 4
_RETRIEVER_CACHE: "OrderedDict[Tuple[Any, ...], Any]" = OrderedDict()


def _retriever_cache_key(plan: Optional["gating.RetrievalPlan"]):
    """The cache key for *plan* plus the current environment, or ``None``.

    The key is ``(plan, sorted environment items)``: every variable the
    construction reads -- provider, strategy, fusion, top_k, rerank depth,
    cache paths, strict, reranker, explain, the ANN knobs, the keyword-index
    knob -- travels in the environment snapshot, so any environment change is
    a miss and a fresh build. A plan this mapping cannot hash (not a
    ``RetrievalPlan``) disables caching for the call instead of failing: the
    pre-cache transport accepted any plan object, and the cache must not
    narrow that.
    """
    try:
        key = (plan, tuple(sorted(os.environ.items())))
        hash(key)
    except TypeError:
        return None
    return key


def get_smart_retrieval(plan: Optional["gating.RetrievalPlan"] = None):
    """The retriever for this configuration, built once and reused per call.

    Process-level retriever cache (ontological-perf T4, S1).

    Lifetime: this process. The MCP server is a long-lived stdio process; the
    cache dies with it and nothing is persisted.

    Key: the plan the retriever is built from (the resolved plan when the
    caller passes none) plus a snapshot of the whole process environment --
    see ``_retriever_cache_key``.

    What invalidates: only a different key. There is no time-based expiry and
    no store-content invalidation, and neither is needed for staleness: the
    retriever's own index caches (``_keyword_index_cache`` / ``_ann_cache`` in
    ``rhizoma_core``) are content-keyed single slots whose keys are recomputed
    from the current pool on every search, so a changed pool rebuilds the
    index and an entry can never outlive its pool; the embedding store is
    content-hash keyed per vector, so a cached store serves exactly the
    vectors a fresh store would load from the same file.

    Bounded: at most ``RETRIEVER_CACHE_MAX_ENTRIES`` entries, oldest inserted
    evicted first. Under ``NAN_ROUTER=on`` with highly varied plans the cache
    can thrash to the pre-T4 shape -- a fresh build per call -- which is never
    wrong, only never faster than before.

    Concurrency: the stdio loop is single-threaded; a concurrent build race
    would at worst build twice and keep one, both valid.

    The first call over an empty cache builds exactly what the pre-T4
    transport built, and the results are byte-identical: the retriever is a
    function of its construction inputs and the per-call arguments, and every
    per-search state it carries is either recomputed per search or content
    keyed.
    """
    # Add src to path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    src_path = os.path.abspath(os.path.join(current_dir, '..', '..', 'src'))
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    
    import provider_config
    import providers  # noqa: F401 -- importing registers the shipped factories
    import rhizoma_core
    from stores import EmbeddingStore
    from memory import MemoryFactors

    # Load configuration from environment variables. The provider name is resolved
    # by the config layer, so a typo raises there instead of silently meaning
    # ``auto``, and the factory comes from the registry: one place decides which
    # names exist.
    provider_name = provider_config.resolve_provider_name(os.environ)
    rerank_depth = resolve_rerank_depth()
    top_k = int(os.environ.get("NAN_TOP_K", "10"))
    cache_path = resolve_cache_path(os.environ.get("NAN_CACHE_PATH"))
    engram_db = os.environ.get("NAN_ENGRAM_DB")

    # Determine Fusion from the strategy plan. The strategy is a decision, not a
    # bare fusion name: the plan validates it loudly (an unknown value must fail
    # instead of silently falling back, or the setting becomes a lie and the run
    # unreproducible) and the transport builds the fusion the plan names. A
    # per-query plan arrives from ``query_plan`` (NAN_ROUTER=on) instead.
    if plan is None:
        plan = gating.plan_for_strategy(
            gating.resolve_strategy(os.environ),
            top_k=top_k,
            rerank_depth=rerank_depth,
        )

    # The cache lookup (ontological-perf T4, S1): a hit returns the retriever
    # this exact configuration built before, with the plan re-attached so
    # telemetry reads the decision that produced these results. A miss falls
    # through to the untouched construction below.
    cache_key = _retriever_cache_key(plan)
    if cache_key is not None:
        cached = _RETRIEVER_CACHE.get(cache_key)
        if cached is not None:
            cached.plan = plan
            return cached

    # Determine Provider
    provider = None
    if provider_name != provider_config.AUTO_PROVIDER:
        provider = provider_config.PROVIDER_REGISTRY[provider_name]()
    # "auto" is handled by SmartRetrieval's __init__ if provider is None

    fusion = _fusion_for_plan(plan)

    # Determine Store
    store = EmbeddingStore(cache_path=cache_path)

    # Determine MemoryFactors
    memory_factors = MemoryFactors()

    retriever = rhizoma_core.SmartRetrieval(
        provider=provider,
        fusion=fusion,
        store=store,
        rerank_depth=rerank_depth,
        top_k=top_k,
        memory_factors=memory_factors,
        # The keyword-index opt-in (P3b) is deliberately NOT resolved here:
        # ``SmartRetrieval`` resolves ``RHIZOMA_KEYWORD_INDEX`` itself -- the
        # ``RHIZOMA_ANN`` literal-1 rule -- when its argument is ``None``, so
        # the knob is resolved exactly once, at the retriever (S6 T3 / S3: the
        # transport used to pre-resolve and pass the flag, resolving the same
        # knob twice per build). The resolved flag is identical to the
        # pre-resolved one the transport used to pass, and the default off
        # stays byte-identical.
    )
    # The plan the retriever was built from travels with it. Telemetry reads the
    # decision from here instead of recomputing it, so a logged strategy can
    # never disagree with the fusion that actually ranked the results.
    retriever.plan = plan
    if cache_key is not None:
        _RETRIEVER_CACHE[cache_key] = retriever
        if len(_RETRIEVER_CACHE) > RETRIEVER_CACHE_MAX_ENTRIES:
            _RETRIEVER_CACHE.popitem(last=False)
    return retriever

def get_memory_graph(retriever=None):
    """The opt-in relationship sidecar behind ``find_related``, or ``None``.

    ``NAN_MEMORY_GRAPH_PATH`` names the sidecar; unset, it is looked for beside
    the embedding cache (``memory_graph.sqlite3``), and ``-``/``off`` or an
    in-memory cache mean no graph at all. It is opened **read-only and is never
    created**, so the absence of the file is exactly the shipped behaviour: an
    expansion nobody configured cannot appear out of an unset variable, and no
    search ever writes state.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    src_path = os.path.abspath(os.path.join(current_dir, '..', '..', 'src'))
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    import memory_graph

    store = getattr(retriever, "store", None)
    path = memory_graph.resolve_memory_graph_path(
        os.environ, embedding_cache_path=getattr(store, "cache_path", None)
    )
    if not path:
        return None
    graph = memory_graph.MemoryGraph(path, read_only=True)
    if not graph.is_available():
        graph.close()
        return None
    return graph


def get_engram_source():
    """The read-only ``EngramSource`` the ``engram`` candidate store wraps.

    Kept as its own function because it is the seam three things already meet
    at: the ``NAN_ENGRAM_DB`` setting, the observation-by-id lookup
    ``find_related`` cannot do without (a candidate pool is not a row store),
    and the tests that replace it with a recording stand-in. One function, one
    open, one place to patch.
    """
    # Add src to path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    src_path = os.path.abspath(os.path.join(current_dir, '..', '..', 'src'))
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    
    import sources
    return sources.EngramSource(db_path=os.environ.get("NAN_ENGRAM_DB") or None)


def resolve_candidate_source_name(env: Optional[Mapping[str, str]] = None) -> str:
    """Which candidate store feeds the pool: ``NAN_CANDIDATE_SOURCE``, else ``engram``.

    Asked once per call and before any read, so a typo in the variable raises
    as the configuration error it is instead of being reported as a failed
    Engram read. Unset, blank or ``engram`` leaves the shipped behaviour alone.
    """
    import candidate_store

    source: Mapping[str, str] = os.environ if env is None else env
    return candidate_store.resolve_candidate_name(environ=source)


def get_candidate_store(name: Optional[str] = None, engram_source=None):
    """The candidate store ``name`` names, or the configured one.

    The ``engram`` adapter wraps ``get_engram_source()`` -- or the source the
    caller already resolved, so a tool that needs both never opens the database
    twice -- and every other name comes from ``candidate_store``'s registry,
    where an optional adapter owns its own optional import. The default is
    ``engram``, and an unknown name raises instead of falling back.
    """
    import candidate_store

    key = candidate_store.resolve_candidate_name(name)
    if key == "engram":
        return candidate_store.EngramCandidateStore(
            source=engram_source if engram_source is not None else get_engram_source()
        )
    return candidate_store.resolve_candidate_source(key)


def resolve_local_store_path(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The configured standalone LocalStore path, or ``None``.

    Standalone mode (audit-2026-12 S4): ``RHIZOMA_LOCAL_STORE_PATH`` (settings
    key ``localStorePath``) names the ``local_store.LocalStore`` file the
    candidate path reads when Rhizoma runs without Engram. Delegated to
    ``sources.resolve_local_store_path`` so the resolver lives with the
    candidate sources, not restated here.
    """
    import sources

    return sources.resolve_local_store_path(env=env)


def _canonical_observation_tags(obs) -> Tuple[str, ...]:
    """The canonical tag slugs of one stored observation, in store order.

    perf-040 S3 follow-up: the standalone candidate path maps
    ``Observation.tags`` through the shared slug normalization
    (``candidate_store.normalize_tag_slug``, imported, never restated), so a
    ``#tag`` query through the MCP surface meets the same canonical slugs the
    facet index and the query parser use. Empty slugs (punctuation-only tags)
    are not tags and are skipped, duplicates collapse in order -- the same
    canonicalization the store's facet index applies -- and an observation
    without tags maps to the empty tuple, so its rows keep the exact
    historical shape.
    """
    import candidate_store

    slugs: List[str] = []
    seen: set = set()
    for tag in obs.tags or ():
        slug = candidate_store.normalize_tag_slug(tag)
        if slug and slug not in seen:
            seen.add(slug)
            slugs.append(slug)
    return tuple(slugs)


class LocalStoreCandidateStore:
    """Read-only keyword candidate store over a standalone ``LocalStore``.

    Standalone mode (audit-2026-12 S4): when ``RHIZOMA_LOCAL_STORE_PATH`` is
    configured, this is the candidate source instead of Engram. It is
    deliberately NOT registered in ``candidate_store``'s global registry -- the
    shipped registry stays exactly ``{engram, memory, caller}`` (pinned by
    ``tests/test_candidate_store.py``) -- it is built here for the standalone
    candidate path only.

    ``search`` scores every stored row with the same term policy and
    ``keyword_score`` the SQL adapters reproduce (``candidate_store.query_terms``
    / ``keyword_score``), so a standalone pool ranks exactly like the Engram pool
    on the same rows. The rows carry the observations' canonical tag slugs
    (perf-040 S3 follow-up), mapped through the shared
    ``candidate_store.normalize_tag_slug``, so the core's pre-ranking ``#tag``
    filter sees the same subset the CLI's standalone path scans; the additive
    field never reaches the tool's result contract -- the core's contract
    funnel drops it. ``get`` resolves one observation by id, the row-store
    lookup ``find_related`` needs. Writes are refused: the standalone store is
    the caller's, and this transport never writes to it.
    """

    name = "local_store"

    def __init__(self, store, path, *, keyword_index: bool = False):
        self._store = store
        self._path = path
        self.last_error: Optional[str] = None
        # The opt-in indexed bound (ontological-perf T1, S1): off by default,
        # the shipped per-row scan is exactly what it was; on, the build bounds
        # the scored rows through ``keyword_index.KeywordIndex`` (the postings
        # union per query term) and scores/ranks them with the default's own
        # rules. The index is imported lazily inside the opt-in branch.
        self.keyword_index = bool(keyword_index)
        # Single-slot cache of the pool index: ``(validity_key, index, payload)``,
        # keyed by the store's O(1) write-counter ``content_fingerprint()``.
        # A fingerprint hit reuses the cached index and its scoring payload and
        # never re-reads the store; only a committed mutation rebuilds. See
        # ``_indexed_search`` and ``candidate_store._indexed_selection``.
        self._keyword_index_cache = None

    def is_available(self) -> bool:
        """The store file exists and is a readable version-1 store. Never raises."""
        import local_store

        try:
            stats = self._store.stats()
        except ValueError as exc:
            # The loud unknown-version refusal is a fact of the store, not a crash.
            self.last_error = f"local_store_unavailable: {exc}"
            return False
        except Exception as exc:
            self.last_error = f"local_store_unavailable: {type(exc).__name__}: {exc}"
            return False
        if not stats.present:
            self.last_error = f"local_store_unavailable: no store file at {self._path}"
            return False
        if stats.schema_version != local_store.SCHEMA_VERSION:
            self.last_error = (
                f"local_store_unavailable: {self._path} has unsupported version "
                f"{stats.schema_version!r}; this build reads version "
                f"{local_store.SCHEMA_VERSION}"
            )
            return False
        return True

    def search(self, query: str, top_k: int = 10):
        """Candidates matching *query*, best first. Never raises."""
        import candidate_store

        self.last_error = None
        if top_k is None or top_k <= 0:
            return []
        # The opt-in indexed bound (ontological-perf T1b): it may answer entirely
        # from a cached index -- skipping the ``observations()`` read on a
        # fingerprint hit -- or decline to the untouched default path below. A
        # decline (``None``) falls through; the default is then exactly what it
        # was. A store read failure inside the opt-in is returned with
        # ``last_error`` set, exactly as the default path would.
        if self.keyword_index:
            indexed = self._indexed_search(query, top_k)
            if indexed is not None:
                return indexed
        # Default path (memory-migration T4): the pre-opt-in shape, byte-identical
        # -- read the whole store first, then the terms, then the score-only pass.
        try:
            stored = self._store.observations()
        except ValueError as exc:
            self.last_error = f"local_store_read_failed: {exc}"
            return []
        except Exception as exc:
            self.last_error = f"local_store_read_failed: {type(exc).__name__}: {exc}"
            return []
        terms = candidate_store.query_terms(query)
        if not terms:
            return []
        # Score-only pass (memory-migration T4): the term scan runs per row,
        # but a ``Candidate`` -- and with it the canonical tag mapping -- is
        # built only for the rows the top-k selection keeps, and the full
        # sort becomes a bounded selection. The ranking key is the same
        # ``(-score, position)`` the full sort used, so the output is
        # byte-identical (pinned by ``tests/test_candidate_pool_perf.py``).
        scored = []
        for position, obs in enumerate(stored):
            score = candidate_store.keyword_score(
                terms, obs.title or "", obs.content or ""
            )
            if score <= 0.0:
                continue
            scored.append((score, position, obs))
        if len(scored) > top_k:
            scored = heapq.nsmallest(
                top_k, scored, key=lambda row: (-row[0], row[1])
            )
        else:
            scored.sort(key=lambda row: (-row[0], row[1]))
        return [
            candidate_store.Candidate(
                id=obs.id,
                title=obs.title,
                content=obs.content,
                score=score,
                tags=_canonical_observation_tags(obs),
            )
            for score, _position, obs in scored
        ]

    def _indexed_search(self, query: str, top_k: int):
        """The opt-in indexed search; ``None`` means decline (run the default).

        Returns the ranked ``Candidate`` list -- or ``[]`` on a store read
        failure, with ``last_error`` set exactly as the default path would -- or
        ``None`` when the bound declines and ``search`` should run the untouched
        default instead.

        The O(1) invalidation (ontological-perf T1b): the store's write-counter
        ``content_fingerprint()`` is the validity key. A fingerprint hit reuses
        the cached index and its scoring payload and never calls
        ``observations()``; only a committed mutation changes the fingerprint and
        rebuilds. A legacy store (no counter table) reports ``None`` -- decline,
        so the opt-in never runs slower than the default on a store it cannot be
        invalidated cheaply. The bound itself (postings union, the default
        scorer's arithmetic, the ``(-score, position)`` ranking) lives in
        ``candidate_store._indexed_selection``.
        """
        import candidate_store

        terms = candidate_store.query_terms(query)
        if not terms:
            # Degenerate query: decline, let the default answer byte-identically.
            return None
        fingerprint = self._store.content_fingerprint()
        if fingerprint is None:
            # A legacy or unreadable store: no cheap invalidation, decline.
            return None
        try:
            selected, self._keyword_index_cache = candidate_store._indexed_selection(
                terms, top_k,
                validity_key=fingerprint,
                cache=self._keyword_index_cache,
                get_rows=self._store.observations,
                get_id=lambda obs: obs.id,
                get_texts=lambda obs: (obs.title, obs.content),
            )
        except ValueError as exc:
            # A read failure during the rebuild: the default path would fail the
            # same way, so report it the same way.
            self.last_error = f"local_store_read_failed: {exc}"
            return []
        except Exception as exc:
            self.last_error = f"local_store_read_failed: {type(exc).__name__}: {exc}"
            return []
        if selected is None:
            # Declined: incompatible terms, an unimportable index, or a build
            # refusal. Run the default path.
            return None
        return [
            candidate_store.Candidate(
                id=obs.id,
                title=obs.title,
                content=obs.content,
                score=score,
                tags=_canonical_observation_tags(obs),
            )
            for score, _position, obs in selected
        ]

    def get(self, obs_id):
        """Resolve one observation by id, or ``None``. Never raises."""
        self.last_error = None
        try:
            (obs,) = self._store.read(str(obs_id))
        except ValueError as exc:
            self.last_error = f"local_store_read_failed: {exc}"
            return None
        except Exception as exc:
            self.last_error = f"local_store_read_failed: {type(exc).__name__}: {exc}"
            return None
        if obs is None:
            return None
        return {"id": obs.id, "title": obs.title, "content": obs.content}

    def _refuse(self, operation: str):
        import candidate_store

        self.last_error = f"read_only: {operation} refused on the local store"
        raise candidate_store.ReadOnlyCandidateStoreError(
            f"local store candidate stores are read-only; {operation} was refused"
        )

    def add(self, candidates):
        self._refuse("add")

    def upsert(self, candidates):
        self._refuse("upsert")

    def delete(self, ids):
        self._refuse("delete")


def get_local_store_candidate_store(path):
    """The LocalStore-backed candidate store for standalone mode.

    Built here, never registered in ``candidate_store``'s global registry: the
    standalone candidate source is a transport concern, and the shipped registry
    stays exactly ``{engram, memory, caller}``.
    """
    import local_store

    return LocalStoreCandidateStore(local_store.LocalStore(path), path)


def standalone_unavailable_message(path, store) -> str:
    """The loud remedy for an unavailable standalone LocalStore.

    Names the configured path and the three ways out -- seed it, point the
    variable at a readable store, or unset it to fall back to Engram -- so a
    standalone misconfiguration is never a silent empty.
    """
    reason = store.last_error or "the local store could not be read"
    return (
        f"Standalone candidate source is unavailable: {reason}. Seed the local "
        f"store at {path}, or point localStorePath / "
        f"RHIZOMA_LOCAL_STORE_PATH at a readable version-1 store, or unset it to "
        "fall back to Engram."
    )


def get_telemetry() -> telemetry.NullTelemetry:
    """Telemetry is opt-in: only a NAN_TELEMETRY_PATH setting turns it on."""
    return telemetry.get_telemetry(os.environ.get("NAN_TELEMETRY_PATH"))


def _validate_scope(scope: Optional[Mapping[str, Any]]) -> Any:
    """Reject an unusable S3 scope filter before any read or ranking.

    ``None`` and an empty mapping pass through as "no filter". Otherwise the
    filter is validated through ``candidate_store.normalize_scope`` -- the one
    function that owns the taxonomy -- so an unknown kind or visibility, or a
    non-mapping, raises here: before the Engram pool is fetched, before a
    provider is called, and on the same path a missing parameter already
    travels (``handle_call`` raises, and the stdio loop answers with the usual
    JSON-RPC error). A typo must never look like a working filter that happens
    to match nothing.
    """
    if scope is None or not scope:
        return scope
    import candidate_store

    candidate_store.normalize_scope(scope)
    return scope


def _quality_fields(
    plan: Optional[Any],
    results: List[Dict[str, Any]],
    degraded_reason: Optional[str] = None,
    retriever: Optional[Any] = None,
) -> Dict[str, Any]:
    """The optional T13 fields one call can state without inventing anything.

    Three groups, each with its own rule:

    * ``strategy`` / ``fusion_name`` / ``rule_id`` come from the plan the
      retriever was built from, so they describe the decision that produced
      these results rather than the setting someone meant to use. Omitted when
      no plan is known.
    * ``outcome`` is derived from what the call itself measured — a degradation
      it recorded, an empty result, or neither — and is always present.
    * the counters exist only when something measured them, which today means a
      retriever exposing ``last_stats``. Nothing is derived from result counts,
      because an estimate in a counter is worse than an absent counter.
    """
    fields: Dict[str, Any] = {}
    if plan is not None:
        fields["strategy"] = getattr(plan, "strategy", None)
        fields["fusion_name"] = getattr(plan, "fusion_name", None)
        fields["rule_id"] = getattr(plan, "rule_id", None)
    if degraded_reason:
        fields["outcome"] = "degraded"
    elif not results:
        fields["outcome"] = "empty"
    else:
        fields["outcome"] = "ok"
    fields.update(_reported_counters(retriever))
    return fields


# The counters a retriever may report on ``last_stats``. Only these names are
# read, so a provider cannot introduce an unqueryable field through the back
# door, and only a real measurement is kept.
REPORTED_COUNTERS = ("rerank_calls", "cache_hits", "tokens_in", "tokens_out")


def _reported_counters(retriever: Optional[Any]) -> Dict[str, int]:
    """Counter fields the retriever/provider reported, validated, or nothing."""
    stats = getattr(retriever, "last_stats", None)
    if not isinstance(stats, Mapping):
        return {}
    reported: Dict[str, int] = {}
    for name in REPORTED_COUNTERS:
        value = stats.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            continue
        reported[name] = value
    return reported


def _provider_name(retriever, results: List[Dict[str, Any]]) -> str:
    for r in results:
        name = r.get("provider")
        if isinstance(name, str) and name:
            return name
    try:
        return retriever.provider.name()
    except Exception:
        return ""


# Candidate generation is the ceiling of the whole pipeline: asking the lexical
# first stage for exactly top_k candidates left the semantic, rerank and fusion
# stages reordering those k memories, so no ordering improvement could ever beat
# that permutation. The transport over-fetches instead and the retriever keeps
# trimming to top_k.
DEFAULT_POOL_MULTIPLIER = 4
DEFAULT_POOL_FLOOR = 60


def resolve_pool_width(top_k: int, env: Optional[Mapping[str, str]] = None) -> int:
    """How many candidates the first stage is asked for, for *top_k* results.

    default        -> max(4 * top_k, 60)
    NAN_POOL_WIDTH -> that positive integer, verbatim
    anything else  -> the default: a malformed setting must not fail or shrink
                      a query, it just stops overriding
    """
    source: Mapping[str, str] = os.environ if env is None else env
    try:
        requested = int(top_k or 0)
    except (TypeError, ValueError):
        requested = 0
    default = max(DEFAULT_POOL_MULTIPLIER * requested, DEFAULT_POOL_FLOOR)
    raw = source.get("NAN_POOL_WIDTH")
    if raw is None:
        return default
    try:
        width = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return width if width > 0 else default


def run_smart_search(
    query: str,
    keyword_results: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 10,
    scope: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """The single instrumented execution path for smart_search.

    Both transports (native bridge and MCP server) call this, so telemetry and
    the Engram-candidate fallback cannot drift between them.
    Returns (results, error); exactly one is None.

    ``scope`` (audit S3 / T2) is the optional agent-contextual filter, validated
    before any read and forwarded to the retriever, which applies it to the
    keyword results and to the candidate pool this function resolved.

    The opt-in semantic candidate expansion (product-evolution E3b,
    S13/S14/S15) travels here too: when the ``candidate_expansion``
    capability resolves ON for this workspace AND a semantic provider is
    available, the bounded corpus slice (``EngramSource.corpus``) and the
    expansion limit are passed to the retriever, which runs the shipped scope
    filter on the corpus rows first and merges the top rows by cosine before
    the unchanged ranking stages. With the capability off -- the default -- the
    call is exactly what it was: no corpus read, no extra arguments, and
    byte-identical output and provider call count. A corpus read or expansion
    failure degrades through the shipped path and never raises; no endpoint
    other than the configured provider is ever contacted.
    """
    scope = _validate_scope(scope)
    # Routing is a per-query decision, so when it is on the retriever is built
    # after the pool is known: R2 needs the candidates' own timestamp metadata.
    # Off (the default) — or with an explicit NAN_STRATEGY/NAN_FUSION — the whole
    # call is exactly what it was, including when the retriever is constructed.
    route_per_query = (
        gating.resolve_router(os.environ) == "on"
        and gating.explicit_strategy(os.environ) is None
    )
    retriever = None if route_per_query else get_smart_retrieval()
    pool_width = resolve_pool_width(top_k)
    source = "candidates" if keyword_results is not None else None
    use_engram_candidates = os.environ.get("NAN_USE_ENGRAM_CANDIDATES", "true").lower() == "true"
    degraded_reason: Optional[str] = None
    # The Engram source the pool fetch may open: the expansion corpus read
    # below reuses it when there is one, and opens its own when not.
    source_obj: Optional[Any] = None

    # Standalone mode (audit-2026-12 S4): a configured LocalStore is the
    # candidate source instead of Engram. The store is built here, never
    # registered in candidate_store's global registry (the shipped registry stays
    # exactly engram/memory/caller). An unavailable store is a loud error naming
    # the remedy, never a silent empty.
    local_store_path = resolve_local_store_path()
    if keyword_results is None and local_store_path:
        store = get_local_store_candidate_store(local_store_path)
        if not store.is_available():
            return [], standalone_unavailable_message(local_store_path, store)
        from candidate_store import candidate_row

        keyword_results = [
            candidate_row(candidate) for candidate in store.search(query, top_k=pool_width)
        ]
        source = "local_store"
        if store.last_error:
            degraded_reason = "local_store_read_failed"
            log_error(f"smart_search: local store read failed ({store.last_error})")
    elif keyword_results is None and use_engram_candidates:
        source_obj = None
        try:
            from candidate_store import candidate_row

            # Resolved first: an unknown NAN_CANDIDATE_SOURCE is a configuration
            # error and raises past the read's handlers (see `except ValueError`).
            candidate_name = resolve_candidate_source_name()
            if candidate_name == "engram":
                source_obj = get_engram_source()
            store = get_candidate_store(candidate_name, source_obj)
            if not store.is_available():
                if store.name == "engram":
                    return [], (
                        "Engram DB is unavailable. Please ensure Engram is running "
                        "and ~/.engram/engram.db is accessible, or run standalone: "
                        "seed a LocalStore and set localStorePath "
                        "(RHIZOMA_LOCAL_STORE_PATH)."
                    )
                return [], f"Candidate source '{store.name}' is unavailable."
            # Wider than top_k: the first stage is a LIKE over at most eight
            # OR-joined terms, so the requested count is a ceiling on the pool
            # only after the semantic stages have ranked a real neighbourhood.
            keyword_results = [
                candidate_row(candidate) for candidate in store.search(query, top_k=pool_width)
            ]
            # The telemetry value names where the pool came from. ``engram_db``
            # is unchanged for the default; a swapped store says its own name.
            source = "engram_db" if store.name == "engram" else f"{store.name}_store"
            if store.last_error:
                # The read never raises; it records what went wrong instead.
                # A broken read returns [] exactly like a legitimately empty
                # pool, so the cause is surfaced here: one stderr line marking
                # the event degraded. What the tool returns does not change.
                kind, _, detail = str(store.last_error).partition(": ")
                if kind == "engram_unavailable":
                    degraded_reason = "engram_unavailable"
                    log_error(f"smart_search: Engram store unavailable ({detail})")
                else:
                    degraded_reason = "engram_read_failed"
                    log_error(f"smart_search: Engram read failed ({detail})")
        except ImportError:
            return [], "Keyword results were requested but EngramSource (src/sources.py) is missing. Please provide keyword_results or install the module."
        except ValueError:
            # A misconfigured NAN_CANDIDATE_SOURCE is not an Engram read failure:
            # a typo must fail loudly instead of degrading into an empty result.
            raise
        except Exception as e:
            return [], f"Error fetching candidates from Engram: {str(e)}"

    if keyword_results is None:
        keyword_results = []
        source = "none"

    # Opt-in semantic candidate expansion (product-evolution E3b, S13/S14/S15).
    # The capability switch decides: off (the default) the retriever is called
    # exactly as today -- no corpus read, no extra arguments, byte-identical
    # output and provider call count. On, with a semantic provider available,
    # the bounded corpus slice and the expansion limit travel to the retriever,
    # which runs the shipped scope filter on the corpus rows first and merges
    # the top rows by cosine before the unchanged ranking stages. The corpus
    # read reuses the source the pool fetch already opened when there is one;
    # a read that fails costs the expansion, never the query.
    expansion_corpus: Optional[List[Dict[str, Any]]] = None
    expansion_limit: Optional[int] = None
    if capabilities.is_candidate_expansion_enabled(env=os.environ) and \
            semantic_provider_available(os.environ):
        corpus_source = source_obj if source_obj is not None else get_engram_source()
        try:
            if corpus_source is not None and corpus_source.is_available():
                import sources

                expansion_corpus = corpus_source.corpus(
                    sources.resolve_expansion_pool(os.environ)
                )
                expansion_limit = sources.resolve_expansion_limit(os.environ)
        except Exception:
            expansion_corpus = None
            expansion_limit = None

    if retriever is None:
        retriever = get_smart_retrieval(
            plan=query_plan(query, keyword_results=keyword_results, top_k=top_k)
        )

    started = time.monotonic()
    # With the capability off the retriever is called exactly as today -- the
    # expansion arguments are not even passed -- so a recording stand-in and
    # the call log see the pre-E3b shape; with it on, the corpus and the limit
    # travel to the shipped retriever.
    search_kwargs: Dict[str, Any] = {}
    if expansion_corpus is not None:
        search_kwargs["expansion_corpus"] = expansion_corpus
        search_kwargs["expansion_limit"] = expansion_limit
    results = retriever.smart_search(
        query,
        keyword_results=keyword_results,
        top_k=top_k,
        scope=scope,
        **search_kwargs,
    )
    latency_ms = (time.monotonic() - started) * 1000.0
    # The retriever already trims to top_k on its ranked paths, but its
    # degraded fallback returns the whole pool. The widened pool must not
    # become a widened answer, so the ceiling is enforced here too. top_k == 0
    # keeps its old meaning (the retriever's own default), so it is not sliced.
    if top_k and len(results) > top_k:
        results = results[:top_k]

    rank_degraded_reason = next(
        (r["degraded_reason"] for r in results if r.get("degraded_reason")), None
    )
    # A failed Engram read outranks a rank-level degradation: the pool was
    # broken, so whatever the ranking concluded is not the story to tell.
    degraded_reason = degraded_reason or rank_degraded_reason
    get_telemetry().log_event(
        telemetry.event_fields(
            tool="smart_search",
            query=query,
            source=source,
            n_candidates=len(keyword_results),
            results=results,
            provider=_provider_name(retriever, results),
            degraded=degraded_reason is not None,
            degraded_reason=degraded_reason,
            latency_ms=latency_ms,
            extra=_quality_fields(
                getattr(retriever, "plan", None), results, degraded_reason, retriever
            ),
        )
    )
    return results, None


def run_find_related(
    obs_id: int,
    content: Optional[str] = None,
    corpus: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 5,
    scope: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """The single instrumented execution path for find_related.

    Resolution contract: what the caller supplies wins as-is; what is missing
    is read here from Engram — the observation row by id, and, when no corpus
    was given, a candidate pool built by the same read-only candidate source
    run_smart_search uses when the caller supplies none. This function stays
    the only place that fetches, so both transports cannot drift apart.

    ``scope`` (audit S3 / T2) is the optional agent-contextual filter, validated
    before any read and forwarded to the retriever, which applies it to the
    corpus — the caller's rows and the pool resolved below alike — before any
    embedding or similarity runs.
    """
    scope = _validate_scope(scope)
    retriever = get_smart_retrieval()
    # T17 / P2-15: the relationship sidecar is read here and nowhere else, and
    # only when one exists. With no sidecar (or NAN_MEMORY_GRAPH_PATH=-) the
    # retriever keeps relationships=None and find_related returns exactly what it
    # returned before this feature existed.
    retriever.relationships = get_memory_graph(retriever)
    source = "candidates" if corpus else "none"
    degraded_reason: Optional[str] = None

    # find_related is a semantic-only operation: a KeywordProvider can never
    # rank it, and the spec (S3) says that case returns []. Every Engram read
    # below exists only when semantic ranking is possible, so skip it there too.
    from providers import KeywordProvider
    can_rank = not isinstance(retriever.provider, KeywordProvider)

    if can_rank and (content is None or not corpus):
        # Standalone mode (audit-2026-12 S4): a configured LocalStore resolves
        # the observation and builds the pool instead of Engram. An unavailable
        # store degrades exactly like an unavailable Engram read (find_related
        # is semantic-only and returns []), and is recorded, never swallowed.
        local_store_path = resolve_local_store_path()
        if local_store_path:
            store = get_local_store_candidate_store(local_store_path)
            if not store.is_available():
                degraded_reason = "local_store_unavailable"
                log_error(
                    f"find_related: standalone local store unavailable ({store.last_error})"
                )
            else:
                try:
                    from candidate_store import candidate_row

                    if content is None:
                        row = store.get(obs_id)  # None for unknown ids
                        if row:
                            content = row.get("content")
                    if not corpus and content is not None:
                        # Wider than top_k so the semantic layer orders a real
                        # neighbourhood instead of just the requested count.
                        corpus = [
                            candidate_row(candidate)
                            for candidate in store.search(content, top_k=max(top_k, 20))
                        ]
                        source = "local_store"
                except Exception as e:
                    degraded_reason = "local_store_read_failed"
                    log_error(
                        f"find_related: local store read failed ({type(e).__name__}: {e})"
                    )
                if degraded_reason is None and store.last_error:
                    degraded_reason = "local_store_read_failed"
                    log_error(f"find_related: local store read failed ({store.last_error})")
        else:
            source_obj = None
            try:
                source_obj = get_engram_source()
            except ImportError as e:
                degraded_reason = "engram_unavailable"
                log_error(f"find_related: EngramSource is unavailable ({e})")
            except Exception as e:
                degraded_reason = "engram_read_failed"
                log_error(f"find_related: building EngramSource failed ({type(e).__name__}: {e})")

            if source_obj is not None:
                if not source_obj.is_available():
                    degraded_reason = "engram_unavailable"
                    log_error(f"find_related: Engram DB unavailable; obs {obs_id} was not resolved")
                else:
                    try:
                        from candidate_store import candidate_row

                        # The observation is still resolved from Engram -- it is the
                        # row store, and a candidate source is not -- while the pool
                        # comes from whichever store NAN_CANDIDATE_SOURCE names.
                        candidate_name = resolve_candidate_source_name()
                        store = get_candidate_store(candidate_name, source_obj)
                        if content is None:
                            row = source_obj.get(obs_id)  # None for unknown/deleted ids
                            if row:
                                content = row.get("content")
                        if not corpus and content is not None:
                            # Wider than top_k so the semantic layer orders a real
                            # neighbourhood instead of just the requested count.
                            corpus = [
                                candidate_row(candidate)
                                for candidate in store.search(content, top_k=max(top_k, 20))
                            ]
                            source = "engram_db" if store.name == "engram" else f"{store.name}_store"
                    except ValueError:
                        # A misconfigured NAN_CANDIDATE_SOURCE is not a degraded read.
                        raise
                    except ImportError as e:
                        degraded_reason = "engram_unavailable"
                        log_error(f"find_related: Engram read is unavailable ({e})")
                    except Exception as e:
                        degraded_reason = "engram_read_failed"
                        log_error(f"find_related: Engram read failed ({type(e).__name__}: {e})")
                    if degraded_reason is None and source_obj.last_error:
                        # The read never raises; it records what went wrong instead.
                        kind, _, detail = str(source_obj.last_error).partition(": ")
                        if kind == "engram_unavailable":
                            degraded_reason = kind
                            log_error(f"find_related: Engram store unavailable ({detail})")
                        else:
                            degraded_reason = "engram_read_failed"
                            log_error(f"find_related: Engram read failed ({detail})")

    started = time.monotonic()
    try:
        results = retriever.find_related(
            obs_id, content=content, corpus=corpus, top_k=top_k, scope=scope
        )
    except Exception as e:
        results = []
        degraded_reason = "provider_error"
        log_error(f"find_related: provider or ranking failed ({type(e).__name__}: {e})")
    latency_ms = (time.monotonic() - started) * 1000.0
    # find_related records why it returned nothing (content_unresolved,
    # no_candidates, only_self, top_k_zero, provider_error, ...). Without it the
    # log could not tell an empty pool from a failed read: both showed
    # n_results 0, n_corpus 0.
    diagnostics = getattr(retriever, "related_diagnostics", None) or {}
    empty_reason = diagnostics.get("reason") if not results else None

    # The retriever's own diagnosis decides whether an empty event is degraded;
    # guessing from "these inputs look rankable" marked a caller-requested
    # top_k=0 as a provider failure. Only the diagnosis may name a failure, and
    # an explainable empty is neither degraded nor loud. A degradation already
    # established by the Engram read outranks this, so it is never overwritten.
    if not results and degraded_reason is None and empty_reason == "provider_error":
        degraded_reason = "provider_error"
        log_error(
            "find_related: provider or ranking failed "
            f"({diagnostics.get('error_type', 'unknown')})"
        )
    get_telemetry().log_event(
        telemetry.event_fields(
            tool="find_related",
            obs_id=obs_id,
            source=source,
            n_candidates=len(corpus) if corpus else 0,
            n_corpus=len(corpus) if corpus else 0,
            results=results,
            provider=_provider_name(retriever, results),
            latency_ms=latency_ms,
            degraded=degraded_reason is not None,
            degraded_reason=degraded_reason,
            empty_reason=empty_reason,
        )
    )
    return results, None


def run_build_context(
    query: str,
    max_tokens: Any,
    top_k: int = 10,
    scope: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The single instrumented execution path for build_context (T15 / S6).

    Both transports (native bridge and MCP server) call this, so the retrieval
    and the bundle cannot drift between them. Runs the same retrieval
    ``smart_search`` runs -- through ``run_smart_search``, telemetry and the
    Engram-candidate fallback included -- and packs the ranked results into a
    strict ``max_tokens`` bundle with ``context_builder.build_context``.
    Returns ``(bundle, error)``; exactly one is None.

    *max_tokens* is validated here, on the one path both transports travel:
    a non-positive or non-integer budget is a programming error and raises,
    through the same path a missing parameter already travels. *scope* is
    validated by ``run_smart_search`` before any read, like everywhere else.
    """
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError(
            f"Parameter max_tokens must be a positive integer, got {max_tokens!r}"
        )
    results, error = run_smart_search(query, top_k=top_k, scope=scope)
    if error is not None:
        return None, error
    bundle = build_context(results, max_tokens=max_tokens)
    return {
        "text": bundle.text,
        "items": bundle.items,
        "dropped": bundle.dropped,
        "tokens_used": bundle.tokens_used,
        "max_tokens": bundle.max_tokens,
    }, None


# ---------------------------------------------------------------------------
# Memory-OS curation tools (P2): prospective_due, transactive_who_knows and
# schema_derive. Three pure, read-only tools over the shipped memory-OS
# modules. They share one contract: JSON in, JSON out, deterministic, stdlib
# only, no writes, no network, no environment reads, and a validation problem
# is a structured {"error": ...} result -- the same shape the Engram
# degradation path already uses -- never a traceback on the protocol. The
# shipped modules do the validating; these paths only translate the JSON input
# into their record shapes and hand back their documented results.
# ---------------------------------------------------------------------------

# The fields a JSON intention may carry, exactly the Intention shape.
_INTENTION_FIELDS = (
    "id",
    "content",
    "trigger_kind",
    "due_at",
    "event",
    "status",
    "scope",
    "created_at",
    "completed_at",
)

# The fields a JSON knows-record may carry, exactly the KnowsRecord shape.
# topics/tags arrive as JSON arrays and are converted to the tuples the
# record demands; anything else reaches the constructor, which refuses it.
_KNOWS_RECORD_FIELDS = (
    "id",
    "owner",
    "scope_kind",
    "topics",
    "tags",
    "title",
    "content",
    "salience",
)
_KNOWS_RECORD_TUPLE_FIELDS = ("topics", "tags")


def _intention_from_mapping(item: Any, position: int):
    """One JSON intention as a validated ``memory_prospective.Intention``.

    A foreign element and an unknown field are both refused loudly with the
    position, so a caller can never smuggle a shape the shipped record does not
    carry; the module's own validation messages travel with the position.
    """
    import memory_prospective

    if not isinstance(item, Mapping):
        raise ValueError(
            f"prospective_due: intention at position {position} must be an "
            f"object, got {type(item).__name__}"
        )
    unknown = sorted(set(item) - set(_INTENTION_FIELDS))
    if unknown:
        raise ValueError(
            f"prospective_due: intention at position {position} has unknown "
            f"field(s): {', '.join(unknown)}"
        )
    try:
        return memory_prospective.Intention(
            **{key: item[key] for key in _INTENTION_FIELDS if key in item}
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"prospective_due: intention at position {position}: {exc}"
        ) from None


def _knows_record_from_mapping(item: Any, position: int):
    """One JSON record as a validated ``memory_transactive.KnowsRecord``.

    Same refusal rule as the intention: a foreign element and an unknown field
    are refused with the position, and topics/tags arrays are converted to the
    tuples the record demands before the constructor validates them.
    """
    import memory_transactive

    if not isinstance(item, Mapping):
        raise ValueError(
            f"transactive_who_knows: record at position {position} must be an "
            f"object, got {type(item).__name__}"
        )
    unknown = sorted(set(item) - set(_KNOWS_RECORD_FIELDS))
    if unknown:
        raise ValueError(
            f"transactive_who_knows: record at position {position} has "
            f"unknown field(s): {', '.join(unknown)}"
        )
    kwargs: Dict[str, Any] = {}
    for key in _KNOWS_RECORD_FIELDS:
        if key not in item:
            continue
        value = item[key]
        if key in _KNOWS_RECORD_TUPLE_FIELDS:
            if value is None:
                value = ()
            elif isinstance(value, (list, tuple)):
                value = tuple(value)
            # Anything else (a string included) reaches the constructor, which
            # refuses it with the record's own message.
        kwargs[key] = value
    try:
        return memory_transactive.KnowsRecord(**kwargs)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"transactive_who_knows: record at position {position}: {exc}"
        ) from None


def run_prospective_due(
    arguments: Mapping[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The pure execution path for prospective_due. Returns (payload, error).

    The injected clock is the caller's ``now`` -- validated by the shipped
    module -- and the result is the documented total order of the module's own
    query functions: due ids (inclusive boundary), triggered ids when an event
    is given, every pending id, upcoming ids.
    """
    intentions = arguments.get("intentions")
    now = arguments.get("now")
    event = arguments.get("event")
    if intentions is None:
        return None, "Missing required parameter: intentions"
    if now is None:
        return None, "Missing required parameter: now"
    if not isinstance(intentions, list):
        return None, (
            f"prospective_due: intentions must be an array, "
            f"got {type(intentions).__name__}"
        )
    if event is not None and not isinstance(event, str):
        return None, (
            f"prospective_due: event must be a string, got {type(event).__name__}"
        )
    try:
        import memory_prospective

        items = tuple(
            _intention_from_mapping(item, position)
            for position, item in enumerate(intentions)
        )
        due = memory_prospective.due_intentions(items, now=now)
        payload: Dict[str, Any] = {"due": [item.id for item in due]}
        if event is not None:
            triggered = memory_prospective.trigger_event(items, event, now=now)
            payload["triggered"] = [item.id for item in triggered]
        pending = memory_prospective.pending_intentions(items)
        payload["pending"] = [item.id for item in pending]
        upcoming = memory_prospective.upcoming_intentions(items, now=now)
        payload["upcoming"] = [item.id for item in upcoming]
    except (TypeError, ValueError) as exc:
        return None, str(exc)
    return payload, None


def run_transactive_who_knows(
    arguments: Mapping[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The pure execution path for transactive_who_knows. Returns (payload, error).

    Builds the read-only index from the caller's records and answers the ranked
    question the shipped module pins; scope_kind and limit travel through to it
    unchanged, so its validation is the validation.
    """
    records = arguments.get("records")
    query = arguments.get("query")
    scope_kind = arguments.get("scope_kind")
    limit = arguments.get("limit")
    if records is None:
        return None, "Missing required parameter: records"
    if query is None:
        return None, "Missing required parameter: query"
    if not isinstance(records, list):
        return None, (
            f"transactive_who_knows: records must be an array, "
            f"got {type(records).__name__}"
        )
    if not isinstance(query, str):
        return None, (
            f"transactive_who_knows: query must be a string, "
            f"got {type(query).__name__}"
        )
    if scope_kind is not None and not isinstance(scope_kind, str):
        return None, (
            f"transactive_who_knows: scope_kind must be a string, "
            f"got {type(scope_kind).__name__}"
        )
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int)):
        return None, (
            f"transactive_who_knows: limit must be a positive integer, "
            f"got {limit!r}"
        )
    try:
        import memory_transactive

        items = tuple(
            _knows_record_from_mapping(item, position)
            for position, item in enumerate(records)
        )
        index = memory_transactive.build_index(items)
        matches = memory_transactive.who_knows(
            index, query, scope_kind=scope_kind, limit=limit
        )
    except (TypeError, ValueError) as exc:
        return None, str(exc)
    return {
        "matches": [{"owner": owner, "score": score} for owner, score in matches],
        "count": len(matches),
    }, None


def run_schema_derive(
    arguments: Mapping[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The pure execution path for schema_derive. Returns (payload, error).

    Episodes travel as the mappings the shipped module already accepts; the
    optional knobs are passed through only when present, so the module's own
    documented priors (min_support 2, max_gist_tokens 6) stay the defaults.
    Each derived record also carries its gist_coverage, measured over its own
    sources -- cheap, deterministic, and the measurement S10 exists for.
    """
    episodes = arguments.get("episodes")
    min_support = arguments.get("min_support")
    max_gist_tokens = arguments.get("max_gist_tokens")
    if episodes is None:
        return None, "Missing required parameter: episodes"
    if not isinstance(episodes, list):
        return None, (
            f"schema_derive: episodes must be an array, got {type(episodes).__name__}"
        )
    for name, value in (("min_support", min_support), ("max_gist_tokens", max_gist_tokens)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            return None, f"schema_derive: {name} must be an integer, got {value!r}"
    try:
        import memory_schema

        kwargs: Dict[str, Any] = {}
        if min_support is not None:
            kwargs["min_support"] = min_support
        if max_gist_tokens is not None:
            kwargs["max_gist_tokens"] = max_gist_tokens
        schemas = memory_schema.derive_schemas(episodes, **kwargs)
        records = [
            {
                "id": schema.id,
                "topic": schema.topic,
                "gist": schema.gist,
                "source_ids": list(schema.source_ids),
                "tags": list(schema.tags),
                "token_count": schema.token_count,
                "gist_coverage": memory_schema.gist_coverage(episodes, schema),
            }
            for schema in schemas
        ]
    except (TypeError, ValueError) as exc:
        return None, str(exc)
    return {"schemas": records, "count": len(records)}, None


def _tool_content(
    payload: Any, env: Optional[Mapping[str, str]] = None
) -> Dict[str, Any]:
    """Build the MCP text content for *payload*, guarded when the capability is on.

    When the ``output_guardrail`` capability (product-evolution E13, S23(f))
    resolves ON for this workspace, every string field of *payload* is fenced in
    the documented delimiters and the findings are recorded in a ``guardrail``
    metadata key added to the result. When it is off -- the default -- the result
    is exactly what it was: no ``guardrail`` key and the plain serialization of
    *payload*, byte-identical to the pre-E13 server.

    A scan never raises into the tool path: any internal error falls back to the
    unguarded payload and records nothing loud. That cannot hide a real finding,
    because the unguarded text still carries it -- the worst case is the
    guardrail simply does not annotate it, and the capability is off by default
    so this path is opt-in.
    """
    if not capabilities.is_output_guardrail_enabled(env=env):
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}
    try:
        from mcp_guardrail import guard_result

        guarded, metadata = guard_result(payload, mode="wrap")
        return {
            "content": [{"type": "text", "text": json.dumps(guarded)}],
            "guardrail": metadata,
        }
    except Exception:
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}


def handle_call(
    name: str,
    arguments: Dict[str, Any],
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Dispatch one call. *env* defaults to this process's environment.

    A disabled tool is refused here, before any read and before a retriever is
    built, by the same rule that keeps it out of ``tools/list``: one decision, so
    the list and the dispatch cannot disagree about what is loaded. The
    stored rule is checked first (its message is the shipped one); a tool the
    per-session narrowing removed is refused next, with a message that names
    the session variable — the narrowing never edits the stored rule.
    """
    if name in TOOL_SWITCHES and not tool_enabled(name, env):
        raise ValueError(disabled_tool_error(name, env=env))
    if name in capabilities.denied_tool_names(env=env):
        raise ValueError(session_denied_tool_error(name))

    if name == "smart_search":
        query = arguments.get("query")
        if not query:
            raise ValueError("Missing required parameter: query")

        results, error = run_smart_search(
            query,
            keyword_results=arguments.get("keyword_results"),
            top_k=arguments.get("top_k", 10),
            scope=arguments.get("scope"),
        )
        if error is not None:
            return {"error": error}
        return _tool_content(results, env)

    elif name == "find_related":
        obs_id = arguments.get("obs_id")
        if obs_id is None:
            raise ValueError("Missing required parameter: obs_id")

        results, error = run_find_related(
            obs_id,
            content=arguments.get("content"),
            corpus=arguments.get("corpus"),
            top_k=arguments.get("top_k", 5),
            scope=arguments.get("scope"),
        )
        if error is not None:
            return {"error": error}
        return _tool_content(results, env)

    elif name == "build_context":
        query = arguments.get("query")
        if not query:
            raise ValueError("Missing required parameter: query")

        bundle, error = run_build_context(
            query,
            arguments.get("max_tokens"),
            top_k=arguments.get("top_k", 10),
            scope=arguments.get("scope"),
        )
        if error is not None:
            return {"error": error}
        return _tool_content(bundle, env)

    elif name == "prospective_due":
        payload, error = run_prospective_due(arguments)
        if error is not None:
            return {"error": error}
        return _tool_content(payload, env)

    elif name == "transactive_who_knows":
        payload, error = run_transactive_who_knows(arguments)
        if error is not None:
            return {"error": error}
        return _tool_content(payload, env)

    elif name == "schema_derive":
        payload, error = run_schema_derive(arguments)
        if error is not None:
            return {"error": error}
        return _tool_content(payload, env)

    else:
        raise ValueError(f"Tool '{name}' not found")

def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            method = request.get("method")
            params = request.get("params", {})

            if method == "initialize":
                # Echo the version the client asked for: we implement the common
                # initialize / tools.list / tools.call subset that every published
                # version shares. Pinning a stale constant made a current Pi
                # (which asks for >= 2025-06-18) negotiate down or reject us.
                negotiated = (params.get("protocolVersion") or "2025-06-18")
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": negotiated,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "rhizoma-mcp", "version": "1.0.0"}
                    }
                }
            elif method == "tools/list":
                # Only the tools this configuration loads. A disabled tool is
                # absent, never listed and rejected later: a client that cannot
                # see it cannot ask for it.
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "tools": [TOOLS[name] for name in enabled_tool_names()]
                    }
                }
            elif method == "tools/call":
                tool_name = params.get("name")
                tool_args = params.get("arguments", {})
                try:
                    result_data = handle_call(tool_name, tool_args)
                    # If result_data is a dict with 'error', we return it inside the result field
                    # so it's a successful tool call that contains an error message.
                    if isinstance(result_data, dict) and "error" in result_data:
                         response = {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "result": {"content": [{"type": "text", "text": json.dumps(result_data)}] }
                        }
                    else:
                        response = {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "result": result_data
                        }
                except Exception as e:
                    response = {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32603, "message": str(e)}
                    }
            elif method == "notifications/initialized":
                continue # Notifications don't require a response
            else:
                if request_id is not None:
                    response = {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32601, "message": f"Method '{method}' not found"}
                    }
                else:
                    continue # Ignore unknown notification

            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()

        except json.JSONDecodeError:
            if request_id is not None:
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32700, "message": "Parse error"}
                }
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
            else:
                log_error("Malformed JSON request (no ID found)")
        except Exception:
            log_error(traceback.format_exc())
            if request_id is not None:
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32603, "message": "Internal error"}
                }
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()

if __name__ == "__main__":
    main()
