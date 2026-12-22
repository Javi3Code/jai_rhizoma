"""The canonical offline env-scrub tuple for the retriever test fixtures.

``tests/test_mcp_retriever_cache.py`` and
``tests/test_keyword_index_transport.py`` both pin their retriever-cache and
transport tests against a host environment that must never decide what they
resolve. The scrub list used to be duplicated inline in both fixtures; this
module is the single source both iterate.

Contract:

* ``OFFLINE_RETRIEVER_ENV`` is the shared scrub list, in the order the
  fixtures have always scrubbed it;
* a fixture that needs one more knob scrubs it *after* iterating the tuple
  (the keyword-index transport fixture appends ``RHIZOMA_KEYWORD_INDEX``),
  never by editing this tuple for one suite's sake;
* adding a knob here scrubs it for every fixture that iterates the tuple --
  that is the point of the single source.

This module defines names only and imports nothing; no test reads
``~/.engram`` and no test touches the network.
"""

OFFLINE_RETRIEVER_ENV = (
    "NAN_ROUTER",
    "NAN_STRATEGY",
    "NAN_FUSION",
    "NAN_TELEMETRY_PATH",
    "NAN_RERANK_CACHE_PATH",
    "NAN_ENGRAM_DB",
    "NAN_EMBED_API_KEY",
    "NAN_API_KEY",
    "NAN_POOL_WIDTH",
    "NAN_TOP_K",
    "NAN_RERANK_DEPTH",
    "NAN_RERANKER",
    "NAN_EXPLAIN",
    "NAN_CANDIDATE_SOURCE",
    "NAN_USE_ENGRAM_CANDIDATES",
    "RHIZOMA_ANN",
    "RHIZOMA_ANN_NPROBE",
    "RHIZOMA_ANN_K",
    "RHIZOMA_ANN_MIN_POOL",
    "RHIZOMA_STRICT",
    "JAI_CTX_STRICT",
    "NAN_STRICT",
    "RHIZOMA_LOCAL_STORE_PATH",
)