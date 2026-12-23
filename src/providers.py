"""
Provider abstraction for embedding and reranking.

Two capabilities, one interface: an embedding function that produces vectors and
a rerank function that scores documents against a query. Neither is tied to a
vendor -- the endpoint, credential and model of each come from
``provider_config``, and the models are whatever the configured endpoint serves
-- while the names in this module stay what callers already ask for.
"""

import os
import json
import time
import warnings
import urllib.request
import urllib.error
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor

from provider_config import (
    DEFAULT_BASE_URL as _DEFAULT_BASE_URL,
    SHARED_API_KEY_FIELD,
    ProviderConfig,
    enforce_local_only,
    is_local_endpoint,
    local_only_rejection,
    missing_credential_message,
    register_provider,
    resolve_local_only,
    resolve_provider_config,
)
from typing import Any, Dict, List, Mapping, Optional


# The generic client's endpoint settings (T12): the base URL feeds both
# capabilities and the shipped default is remote, so local-only mode (S9)
# rejects any non-loopback base URL at construction, before a client exists.
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
OPENAI_BASE_URL_ENV = "OPENAI_BASE_URL"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"


# The pre-embedding text cap: a measurement knob, off unless set.
#
# The remaining levers for embedding cost are a smaller model or fewer tokens
# per document, and both change what a vector represents -- so neither may be
# adopted on intuition (odd/tasks/rerank-cache-and-embed-variants.md, S4/S6).
# This knob exists so the second one can be *measured* on the same queries with
# the reranker held constant, and stays off unless someone asks for it.
#
# It is expressed in characters (Unicode code points) because a character is a
# unit a human can reason about and a cut that needs no tokenizer: the same text
# and the same limit always send the same bytes, on every machine, and the cut
# never lands inside a code point. "Tokens" would mean trusting whichever
# tokenizer this layer does not own.
#
# Unset, blank, unparsable, ``0`` and negative all mean *off*, never "empty".
EMBED_MAX_CHARS_ENV = "NAN_EMBED_MAX_CHARS"


def resolve_embed_max_chars(value: Optional[str]) -> int:
    """Parse the cap: characters per text, or ``0`` for off.

    Only a positive integer turns the cap on. Everything else -- unset, blank,
    a negative number, or text that is not an integer -- is off, because a knob
    typed at a shell prompt must never silently send empty strings instead of
    the caller's text.
    """
    raw = (value or "").strip()
    if not raw:
        return 0
    try:
        limit = int(raw)
    except (TypeError, ValueError):
        return 0
    return limit if limit > 0 else 0


def truncate_for_embedding(text: str, limit: int) -> str:
    """The text actually sent for *text*: a deterministic prefix, or all of it.

    A prefix, in characters, from the start: no summarisation, no tokenizer, no
    ellipsis, and nothing that depends on the text's content. A limit of ``0``
    or less, or one longer than the text, returns *text* untouched -- which is
    what keeps an unconfigured run byte-identical to the run before this knob
    existed.
    """
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit]


# The query-side task instruction, in the ``NAN_EMBED_*`` family.
#
# Instruction-aware embedding models expect a task instruction on the **query**
# side only. Measured on this corpus -- pure cosine ranking, the same 70
# documents and 75 queries -- the 8B model scores recall@1 0.620, recall@5 0.893
# and nDCG@5 0.805 with the instruction against 0.467 / 0.733 / 0.639 without it,
# and the human chose the instructed arm. The code sent the raw query, so what
# shipped was not what was chosen; this knob is the defect closed
# (odd/tasks/rerank-cache-and-embed-variants.md, T3 outcome, S5-S6).
#
# It carries the *instruction*, never the scaffolding around it: the ``Instruct:``
# and ``Query:`` lines are the format the model family documents and are not a
# matter of taste. Unset or blank means off, so every existing caller, every
# existing request body and every existing cache key is unchanged.
EMBED_INSTRUCTION_ENV = "NAN_EMBED_INSTRUCTION"

EMBED_QUERY_INSTRUCTION_FORMAT = "Instruct: {instruction}\nQuery: {text}"

# A role says what a text is *for*: a query carries a task, a document carries
# content. Nothing else is a role. Reading a typo as a document would silently
# drop the instruction the human chose, which is exactly the failure being fixed.
EMBED_ROLES = ("query", "document")


def resolve_embed_instruction(value: Optional[str]) -> str:
    """Parse the instruction: the text to prefix the queries with, or ``""``.

    Blank and whitespace-only are off, not "an empty prefix": an empty prefix is
    a different text for the same meaning, which would cost a re-embedding for
    nothing. Nothing else is normalised -- an instruction is free text and its
    own whitespace, punctuation and language are the caller's business.
    """
    return (value or "").strip()


def apply_embed_instruction(text: str, instruction: str) -> str:
    """The text sent for a query: the instruction line, then the query.

    An empty *instruction* returns *text* untouched, which is what keeps an
    unconfigured run -- and every request body and cache key it writes --
    byte-identical to the run before this knob existed.
    """
    if not instruction:
        return text
    return EMBED_QUERY_INSTRUCTION_FORMAT.format(instruction=instruction, text=text)


# The chunk-level parallel fan-out knob (T4 of
# odd/tasks/search-embed-rerank-optimization.md), in the ``RHIZOMA_*`` family
# the repo's env chain heads with. ``1`` is the shipped behaviour: the plain
# sequential chunk loop, no thread, and the returned vectors byte-identical to
# the run before this knob existed. Above ``1`` the chunks fan out over
# threads and the results still come back **in declaration order**, whatever
# order the chunks finished in -- position is identity, not timing.
#
# The seam pattern is ``parallel.py`` / ``parallel_scoring.py``: unset and
# blank count as unset (the sequential default); a bad value is a
# ``RuntimeWarning`` naming the variable, the value and the default, then the
# default -- a typo must not fail a search, and must not silently look like
# the parallel arm either.
EMBED_PARALLEL_ENV = "RHIZOMA_EMBED_PARALLEL"
DEFAULT_EMBED_WORKERS = 1

# The chunk size the sequential path has always used: the fan-out changes
# *who* sends a chunk, never *how many* chunks exist or what they contain.
EMBED_CHUNK_SIZE = 100


def normalize_embed_parallel(
    value: Any, variable: str = EMBED_PARALLEL_ENV
) -> int:
    """One accepted worker count, or a loud ``ValueError`` naming the knob.

    The same rule as ``parallel.normalize_parallel_sources`` and
    ``parallel_scoring.normalize_parallel_workers``: a silent fallback would
    make an experiment report the wrong arm. A bool is rejected even though
    ``int(True) == 1``, because ``True`` as a worker count is a mistake, not a
    configuration.
    """
    number: Optional[int] = None
    if not isinstance(value, bool):
        try:
            number = int(str(value).strip())
        except (TypeError, ValueError):
            number = None
    if number is None or number < DEFAULT_EMBED_WORKERS:
        raise ValueError(
            f"{variable}={value!r} is not a positive integer; expected "
            f"{DEFAULT_EMBED_WORKERS} (sequential, the default) or more to fan "
            "the embedding chunks out"
        )
    return number


def resolve_embed_parallel(
    env: Optional[Mapping[str, str]] = None,
    variable: str = EMBED_PARALLEL_ENV,
) -> int:
    """The worker count the environment asks for; unset is the sequential default.

    Unset and blank count as unset, so a variable exported empty keeps today's
    byte-identical path instead of failing a search. Anything else that is not
    a positive integer is a ``RuntimeWarning`` naming the variable, the value
    and the default, and then the default: the search still runs sequentially,
    and the warning is the record that nothing was parallelised.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    raw = source.get(variable)
    if raw is None or not str(raw).strip():
        return DEFAULT_EMBED_WORKERS
    try:
        return normalize_embed_parallel(raw, variable=variable)
    except ValueError:
        warnings.warn(
            f"{variable}={str(raw)!r} is not a positive integer; falling back to "
            f"{DEFAULT_EMBED_WORKERS} (sequential). Set {variable}=1 to silence "
            "this, or a larger integer to fan the embedding chunks out.",
            RuntimeWarning,
            stacklevel=3,
        )
        return DEFAULT_EMBED_WORKERS


class Provider(ABC):
    """Base class — all providers implement these methods."""

    @abstractmethod
    def embed(
        self, texts: List[str], *, role: str = "document"
    ) -> List[List[float]]:
        """Embed multiple texts. Returns list of vectors.

        *role* states what the texts are for: ``"query"`` is a task to search
        with, ``"document"`` is content to be found. It defaults to
        ``"document"`` so every existing caller sends exactly what it always
        sent, and it is the only thing that decides whether the query-side
        instruction (``NAN_EMBED_INSTRUCTION``) is applied.
        """
        pass

    @abstractmethod
    def rerank(self, query: str, docs: List[str]) -> List[Dict[str, Any]]:
        """Rerank docs for query. Returns list of dicts with index and score."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Can this provider operate right now?"""
        pass

    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name."""
        pass

    @property
    def embed_text_limit(self) -> int:
        """How many characters of each text may reach the embedder; 0 is off.

        Resolved from ``NAN_EMBED_MAX_CHARS`` on every call rather than once in
        ``__init__``, so the cap and the cache key derived from it can never
        disagree: a measurement run may change the limit between calls, and
        every key then reflects the text that call really sent.

        Deliberately not part of ``fingerprint()``: the cache is keyed by the
        sent text, so an unchanged text must keep its unchanged key, and the
        limit is already expressed there whenever it bites.
        """
        return resolve_embed_max_chars(os.environ.get(EMBED_MAX_CHARS_ENV))

    @property
    def embed_instruction(self) -> str:
        """The query-side instruction; ``""`` means off.

        Resolved from ``NAN_EMBED_INSTRUCTION`` on every call, for the same
        reason the cap is: the cache key is derived from the text actually sent,
        so a setting read once could disagree with what a later call sends.

        Deliberately not part of ``fingerprint()``: the instruction reaches the
        cache through the hashed text (a query with an instruction is a different
        text), so it must not invalidate the vectors of documents, which never
        carry one.
        """
        return resolve_embed_instruction(os.environ.get(EMBED_INSTRUCTION_ENV))

    def embed_input(self, text: str, *, role: str = "document") -> str:
        """The exact text this provider will send for *text* in *role*.

        ``embed()`` applies this to every input, and a content-addressed cache
        must key on the result rather than on the caller's original text: a
        cached vector was computed from what the endpoint saw, so keying on
        anything else serves a vector for text the endpoint never received.
        Providers that preprocess text must override this in step with
        ``embed()``.

        Two knobs meet here, in this order, and the order is load-bearing: the
        truncation cap bounds the caller's text first, then a ``query`` gets the
        instruction in front of it. Capping afterwards would send the first
        characters of the instruction and drop the query -- a corrupted
        instruction that still looks like configuration. A ``document`` never
        gets the instruction, at any length.
        """
        if role not in EMBED_ROLES:
            raise ValueError(
                f"unknown embed role {role!r}; expected one of {', '.join(EMBED_ROLES)}"
            )
        prepared = truncate_for_embedding(text, self.embed_text_limit)
        if role == "query":
            return apply_embed_instruction(prepared, self.embed_instruction)
        return prepared

    def fingerprint(self) -> str:
        """Identity of the embedding function, for content-addressed caching.

        ``name()`` is a class-level label: two NaN requests to different models
        still say "nan". A cache keyed by that serves one model's vectors for
        another, which is a wrong answer, not a slow one. Providers whose vector
        space depends on configuration (model id, endpoint) must override this
        to include everything that changes the vectors. The default preserves
        the historical ``name()`` key for providers that have no such knobs.
        """
        return self.name()

    def rerank_fingerprint(self) -> str:
        """Identity of the rerank function, for content-addressed score caching.

        Kept separate from ``fingerprint()`` on purpose. The two capabilities
        resolve their endpoint, credential and model independently, so a rerank
        knob must not invalidate a cache of embeddings (which no rerank setting
        can move) and an embedding knob must not invalidate a cache of scores.
        Providers whose scores depend on configuration must override this to
        include everything that changes them; the default preserves a
        ``name()`` key for providers that have no such knobs.
        """
        return self.name()


class NaNProvider(Provider):
    """
    The default semantic provider: embeddings + reranking on any
    OpenAI-compatible endpoint.

    The name is historical -- it is what callers and the settings enum ask for --
    and no behaviour depends on it: the endpoint, the credential and the model id
    of each capability come from ``resolve_provider_config()``, so a local server,
    a metered cluster or a hosted API all serve this class. Any model id the
    endpoint serves is a legal value; nothing here knows which models exist.

    Base URL, credential and model are resolved **per capability**, so one
    instance can embed against a local OpenAI-compatible server while it
    reranks elsewhere, and either half can be moved again by configuration alone.
    Resolution is first-match-wins per capability -- an explicit constructor
    argument, then ``JAI_CTX_*``, then the legacy ``NAN_*`` names, then the
    default -- and ``NAN_BASE_URL`` / ``NAN_API_KEY`` stay the shared fallback, so
    an environment that sets only those two behaves exactly as it always has.

    ``NAN_EMBED_MAX_CHARS`` optionally caps how many characters of each text
    reach the embedder (see the module docstring and ``embed_input``). It is a
    measurement knob, off by default, and it applies to every text embedded --
    queries included -- never to the rerank texts and never to the batch total.

    ``NAN_EMBED_INSTRUCTION`` optionally prefixes the instruction-aware model's
    task instruction to the texts embedded as ``role="query"``. Documents never
    receive it: the asymmetry is the point, because a document vector represents
    content and a query vector represents a task. Neither the instruction nor
    the cap touches the rerank texts.
    """

    DEFAULT_BASE_URL = _DEFAULT_BASE_URL

    def __init__(
        self,
        api_key: Optional[str] = None,
        config: Optional[ProviderConfig] = None,
    ):
        """Build the provider, resolving both capabilities from one configuration.

        *api_key* is the **shared** credential: it feeds the embed and the rerank
        side alike, which is what a caller passing one key has always meant. A
        per-capability key stated through *config* (or through
        ``provider_config.resolve_provider_config(explicit=...)``) wins on its own
        side. ``None``, ``""`` and whitespace-only are "not stated" and leave the
        environment to decide, so ``NaNProvider(api_key=os.environ.get(...))``
        keeps working when the variable is unset.

        An injected *config* did not go through ``resolve_provider_config``'s
        guard, so it is validated here at the construction boundary (T12):
        under local-only mode a non-loopback endpoint stated in it raises the
        same named error the resolution guard raises, and with the guard off
        nothing moves.
        """
        if config is None:
            self.config = resolve_provider_config(
                explicit={SHARED_API_KEY_FIELD: api_key}
            )
        else:
            # The construction boundary (T12): an injected config skips
            # resolve_provider_config's guard entirely, so a remote endpoint
            # stated there would bypass local-only mode. Enforce before any
            # client can be built from it -- a no-op when the guard is off.
            enforce_local_only(config)
            self.config = config
        self.embed_base_url = self.config.embed_base_url
        self.rerank_base_url = self.config.rerank_base_url
        self.embed_api_key = self.config.embed_api_key
        self.rerank_api_key = self.config.rerank_api_key
        self.embed_model = self.config.embed_model
        self.rerank_model = self.config.rerank_model

        # Shared knobs, deliberately not split: timeout and retry policy are
        # properties of this client, not of one capability.
        self.timeout = self.config.timeout
        self.max_retries = self.config.max_retries
        self.max_retry_wait = self.config.max_retry_wait

    def _request(
        self,
        method: str,
        path: str,
        body: Dict[str, Any],
        *,
        base_url: str,
        api_key: Optional[str],
        capability: str,
    ) -> Dict[str, Any]:
        # The credential rule, per capability (odd/tasks/local-inference-
        # integration.md, S2-S3): a stated key always rides along; a keyless
        # call is allowed only against a loopback endpoint -- the local omlx /
        # "Jai inference" server serves embeddings and reranking with no key --
        # and then the request goes out with no ``Authorization`` header at
        # all. A remote endpoint without a key keeps raising exactly what it
        # always raised.
        if api_key:
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        elif is_local_endpoint(base_url):
            headers = {"Content-Type": "application/json"}
        else:
            raise ValueError(missing_credential_message(capability))

        url = f"{base_url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method=method,
        )

        # A timeout is mandatory: this module promises graceful degradation, and a
        # hung socket behind that promise is worse than a visible error.
        #
        # Bounded retry on transient statuses. Without it a 429 from the rerank
        # endpoint made the semantic arm degrade to keyword for that query, which
        # is indistinguishable from "the semantic layer found nothing" -- both a
        # robustness bug and a measurement-integrity bug.
        attempt = 0
        while True:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                transient = exc.code == 429 or 500 <= exc.code < 600
                if not transient or attempt >= self.max_retries:
                    raise
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = float(retry_after) if retry_after else 2.0 ** attempt
                except (TypeError, ValueError):
                    delay = 2.0 ** attempt
                time.sleep(min(delay, self.max_retry_wait))
                attempt += 1

    def _embed_chunk(self, chunk: List[str], *, role: str) -> List[List[float]]:
        """One chunk's whole call: the request, then its vectors in chunk order.

        Module-internal and shared by both arms of ``embed`` -- sequential and
        parallel -- so the request body, the per-text preparation and the
        within-chunk ordering are one implementation, not two that can drift.
        """
        # Per text, never the batch: the cap bounds what one vector
        # represents, so a batch of three texts still sends three capped
        # texts, and a query batch is three instructed queries.
        # ``embed_input`` is the same call the cache keys on.
        body = {
            "model": self.embed_model,
            "input": [self.embed_input(text, role=role) for text in chunk],
        }
        resp = self._request(
            "POST",
            "/embeddings",
            body,
            base_url=self.embed_base_url,
            api_key=self.embed_api_key,
            capability="embed",
        )

        # OpenAI-compatible response: {"data":[{"index":0,"embedding":[...]}]}
        # Order by `index` inside each chunk: if the service ever returns the
        # items out of order, positionally appending would silently pair every
        # document with the wrong vector and corrupt the ranking.
        data = resp.get("data", [])
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        return [item.get("embedding", []) for item in ordered]

    def embed(
        self, texts: List[str], *, role: str = "document"
    ) -> List[List[float]]:
        if not texts:
            return []

        # API accepts arrays, but we chunk to be safe if needed (though 32K
        # input is large). The chunk geometry is fixed: the parallel knob
        # changes *who* sends a chunk, never *how many* chunks exist.
        bounds = [
            (start, min(start + EMBED_CHUNK_SIZE, len(texts)))
            for start in range(0, len(texts), EMBED_CHUNK_SIZE)
        ]
        workers = resolve_embed_parallel()
        if workers <= DEFAULT_EMBED_WORKERS or len(bounds) <= 1:
            # The shipped path: one plain loop, declaration order, no thread,
            # no executor at all -- byte-identical to the run before the knob
            # existed.
            all_embeddings: List[List[float]] = []
            for start, end in bounds:
                all_embeddings.extend(self._embed_chunk(texts[start:end], role=role))
            return all_embeddings

        # Opt-in fan-out (T4): at most min(workers, chunks) threads, one per
        # chunk, and the results are re-collected in declaration order -- a
        # chunk that finishes first does not move up, and a slow one does not
        # move down. A chunk that raises: the first error in declaration order
        # propagates, never a race-dependent exception (the
        # ``parallel_scoring`` rule).
        width = max(1, min(workers, len(bounds)))
        pool = ThreadPoolExecutor(
            max_workers=width, thread_name_prefix="nan-embed-chunk"
        )
        futures = []
        try:
            futures = [
                pool.submit(self._embed_chunk, texts[start:end], role=role)
                for start, end in bounds
            ]
            results: List[List[List[float]]] = []
            first_error: Optional[BaseException] = None
            # Declaration order decides which error propagates: the scan runs
            # in ascending chunk index, so the first exception found is the
            # smallest chunk index, whatever order the chunks finished in.
            for future in futures:
                try:
                    results.append(future.result())
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
            if first_error is not None:
                raise first_error
            return [vector for chunk in results for vector in chunk]
        finally:
            # Pending work is cancelled in declaration order; a chunk already
            # running is abandoned instead of joined.
            for future in futures:
                future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)

    def rerank(self, query: str, docs: List[str]) -> List[Dict[str, Any]]:
        if not docs:
            return []
        
        body = {
            "model": self.rerank_model,
            "query": query,
            "documents": docs,
        }
        resp = self._request(
            "POST",
            "/rerank",
            body,
            base_url=self.rerank_base_url,
            api_key=self.rerank_api_key,
            capability="rerank",
        )

        # Parsing tolerance: accept 'results' or 'data', each item with 'index'/'document_index' 
        # and a score under 'relevance_score'/'score'.
        results_raw = resp.get("results") or resp.get("data")
        if not results_raw:
            return []

        parsed_results = []
        if isinstance(results_raw, list):
            for item in results_raw:
                # Extract index and score
                idx = item.get("index") if item.get("index") is not None else item.get("document_index")
                score = item.get("relevance_score") if item.get("relevance_score") is not None else item.get("score")
                
                if idx is not None and score is not None:
                    parsed_results.append({"index": int(idx), "score": float(score)})
        
        return parsed_results

    def is_available(self) -> bool:
        """Whether this provider can be used.

        Deliberately cheap and offline: it must not perform a network probe,
        because it runs on every ``SmartRetrieval()`` auto-selection. A wrong
        key, a dead endpoint or a rate limit surfaces on the first real call and
        degrades there -- which is where the fallback belongs.

        The embed credential is the one that decides: both ``smart_search``
        and ``find_related`` embed before they can rank anything, so a
        rerank-only configuration would be selected and then fail on every
        single call, hiding the failure instead of reporting it. A loopback
        embed endpoint counts as available without a credential: the local
        omlx / "Jai inference" server serves embeddings keyless, so an
        installation pointed at it must select the semantic provider too
        (odd/tasks/local-inference-integration.md, S2-S3).
        """
        return bool(self.embed_api_key) or is_local_endpoint(self.embed_base_url)

    def name(self) -> str:
        return "nan"

    def fingerprint(self) -> str:
        """Provider, embed model and embed endpoint: the vector space itself.

        The rerank endpoint and model are deliberately absent. They produce no
        vectors, so moving rerank must not invalidate a cache of embeddings,
        while moving the embed endpoint or model must.
        """
        return f"{self.name()}:{self.embed_model}:{self.embed_base_url}"

    def rerank_fingerprint(self) -> str:
        """Provider, rerank model and rerank endpoint: the scoring function.

        The counterpart of ``fingerprint()``: everything that can change a
        score, and nothing that cannot. Neither the credential nor any other
        secret is part of it -- a cache file is never allowed to hold one.
        """
        return f"{self.name()}:{self.rerank_model}:{self.rerank_base_url}"


class KeywordProvider(Provider):
    """
    Fallback: keyword-based similarity (pure Python, no deps).
    Uses weighted word overlap for similarity scoring.
    """

    def _tokenize(self, text: str) -> set[str]:
        # Simple tokenizer: lowercase, alphanumeric only
        import re
        return set(re.findall(r"\w+", text.lower()))

    def embed(
        self, texts: List[str], *, role: str = "document"
    ) -> List[List[float]]:
        # The role is accepted and ignored: this provider produces no vectors, so
        # there is no text to instruct. It stays in the signature so the two
        # providers remain interchangeable.
        #
        # KeywordProvider doesn't return dense vectors. 
        # Returning sparse-like representation or empty is tricky for cosine sim.
        # However, the SmartRetrieval class will handle the logic.
        # For consistency with the interface, we might return a dummy/constant vector 
        # but semantic search will be bypassed if this provider is used.
        # Instead, we'll use this as a "null" embedding provider.
        return [[0.0] * 4096 for _ in texts]

    def rerank(self, query: str, docs: List[str]) -> List[Dict[str, Any]]:
        """Always returns empty for KeywordProvider as SmartRetrieval bypasses it."""
        return []

    def is_available(self) -> bool:
        return True

    def name(self) -> str:
        return "keyword"


class OpenAIProvider(Provider):
    """
    Generic: any OpenAI-compatible API.
    Requires 'openai' package to be installed, imported lazily.

    The base URL comes from the *base_url* argument, ``OPENAI_BASE_URL``, or
    the shipped remote default, in that order. Under local-only mode (S9) the
    constructor refuses any non-loopback base URL -- argument or environment
    included, and the remote default too -- before a client exists and before
    any network call; a loopback override stays allowed (T12).
    """

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, 
                 embed_model: str = "text-embedding-3-small", rerank_model: str = None):
        self.api_key = api_key or os.environ.get(OPENAI_API_KEY_ENV)
        self.base_url = (
            base_url or os.environ.get(OPENAI_BASE_URL_ENV, OPENAI_DEFAULT_BASE_URL)
        ).rstrip("/")
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.timeout = float(os.environ.get("OPENAI_TIMEOUT", "30"))
        # The local-only guard (S9 / T12) at the construction boundary: this
        # client's base URL feeds both capabilities and the shipped default is
        # remote, so with the guard on any non-loopback base URL is refused
        # here -- before a client exists and before any network call -- naming
        # the variable and the offending URL. Refused even without a credential:
        # the default URL is remote, and a rerank model set would otherwise
        # POST to it. A loopback override stays allowed; with the guard off
        # nothing moves.
        if resolve_local_only() and not is_local_endpoint(self.base_url):
            if base_url is not None and str(base_url).strip():
                origin = "stated explicitly as base_url"
            elif (os.environ.get(OPENAI_BASE_URL_ENV) or "").strip():
                origin = f"set by {OPENAI_BASE_URL_ENV}"
            else:
                origin = "the unconfigured default"
            raise ValueError(
                local_only_rejection(
                    "embed/rerank",
                    "base_url",
                    self.base_url,
                    origin,
                    OPENAI_BASE_URL_ENV,
                )
            )

    def embed(
        self, texts: List[str], *, role: str = "document"
    ) -> List[List[float]]:
        import openai
        client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        # Same optional cap and query-side instruction as NaNProvider: the rule
        # belongs to the embedding path a caller can reason about, not to one
        # vendor's provider class.
        resp = client.embeddings.create(
            input=[self.embed_input(text, role=role) for text in texts],
            model=self.embed_model,
        )
        return [data.embedding for data in resp.data]

    def rerank(self, query: str, docs: List[str]) -> List[Dict[str, Any]]:
        # OpenAI doesn't have a native rerank endpoint in the standard SDK common usage, 
        # but many providers do. We'll implement if rerank_model is set via generic POST.
        if not self.rerank_model:
            return []
        
        # Note: This is a fallback implementation for OpenAI-compatible rerankers
        import urllib.request
        import json
        url = f"{self.base_url}/rerank"
        req = urllib.request.Request(
            url,
            data=json.dumps({"query": query, "documents": docs, "model": self.rerank_model}).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        # Mandatory timeout: this provider backs the same graceful-degradation
        # guarantee as NaNProvider, so a silent hang is not acceptable here either.
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            resp = json.loads(response.read().decode("utf-8"))
            # Same parsing logic as NaNProvider for compatibility
            results_raw = resp.get("results") or resp.get("data")
            parsed = []
            for item in results_raw:
                idx = item.get("index") if item.get("index") is not None else item.get("document_index")
                score = item.get("relevance_score") if item.get("relevance_score") is not None else item.get("score")
                if idx is not None and score is not None:
                    parsed.append({"index": int(idx), "score": float(score)})
            return parsed

    def is_available(self) -> bool:
        return self.api_key is not None

    def name(self) -> str:
        return "openai"

    def fingerprint(self) -> str:
        """Same generic client, env-configurable model and base URL."""
        return f"{self.name()}:{self.embed_model}:{self.base_url}"

    def rerank_fingerprint(self) -> str:
        """Provider, rerank model and base URL: the scoring function."""
        return f"{self.name()}:{self.rerank_model}:{self.base_url}"


# The three shipped factories, registered under the names callers already ask
# for. ``replace=True`` because a module imported under a second path must not
# raise on its own canonical registration: these are this module's factories, not
# a second occupant of the name.
register_provider("nan", NaNProvider, replace=True)
register_provider("keyword", KeywordProvider, replace=True)
register_provider("openai", OpenAIProvider, replace=True)
