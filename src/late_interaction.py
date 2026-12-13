"""Late-interaction (MaxSim) reranking, in the standard library, off by default.

Spec: ``odd/tasks/advanced-retrieval.md`` T15 and
``docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md`` card P2-14.

The card is explicit that this is an **optional extra and never the core**. In
RAGatouille that role is played by ColBERT, whose ``_colbert_score`` is four
lines and whose install is ``colbert-ai``, ``torch`` and ``faiss``. This module
keeps the four lines and drops the install: no model is loaded, nothing is
trained, no socket is opened, no vector database is touched, and no dependency --
required or otherwise -- is imported. Token-level vectors arrive from the caller
because a bi-encoder cannot produce them: ``Provider.embed`` returns one vector
per *text*, and late interaction scores per *token*.

The score is the documented one. Every (query token, document token) pair gets a
dot product; the ``max`` over the document's tokens answers "how well does the
document cover this query token?"; the ``sum`` over the query's tokens answers
"how much of the query is covered?".

    maxsim(Q, D) = Σ_{q ∈ Q} max_{d ∈ D} (q · d)

Two consequences follow from using dot products and are worth stating rather
than discovering: the caller must L2-normalise the token vectors if it wants a
cosine (a long vector otherwise covers everything), and the result is not
comparable across corpora or models -- it is a ranking signal for one query over
one pool, exactly like ``fusion_score``.

What it is not: a quality claim. Nothing here was trained, and this repository
holds no late-interaction model, so no recall, precision or nDCG number can be
attributed to it. The measured comparison in ``README.md`` is an ordering of
three synthetic documents, not a retrieval result.

Determinism, because a ranking that changes between runs is not evidence:

* no clock, no environment read inside a score, no floating-point reduction over
  an unordered container;
* empty means zero -- no query tokens, or no document tokens, scores ``0.0``,
  never ``NaN`` and never an exception;
* a dimension mismatch, a ragged token block or a non-finite coordinate is
  rejected loudly. A dot product between two vector spaces is a wrong answer,
  and trimming it to the common prefix would return a number that cannot be
  compared with anything;
* results come back sorted by score descending, then by index ascending, so two
  equal scores keep the caller's order.
"""

import inspect
import math
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable


# The knob the card names. ``provider`` is the shipped path -- whatever
# ``Provider.rerank`` the configured provider implements -- and is the default,
# so an unset environment reranks exactly as it did before this module existed.
RERANKER_ENV: str = "NAN_RERANKER"
DEFAULT_RERANKER: str = "provider"
RERANKER_CHOICES: Tuple[str, ...] = ("provider", "maxsim")

# The strategy identity, in the same shape as ``fusion``'s names: a stable label
# a cache key, a telemetry row or an evidence table can carry. It names the
# formula, because there is nothing else to it -- no model, no weights, no knob.
STRATEGY_NAME: str = "LateInteraction(maxsim)"
# Suffix for ``rerank_fingerprint()``, the identity a score cache keys on. A
# reranker and a provider answering the same query are different scoring
# functions and must not share cached scores.
FINGERPRINT_SUFFIX: str = "maxsim"


def normalize_reranker(value: Any, variable: str = RERANKER_ENV) -> str:
    """One accepted reranker name, or a loud error naming the variable.

    Same rule as ``gating.normalize_strategy``: a silent fallback would make the
    setting a lie and the run unreproducible.
    """
    name = str(value or "").strip()
    if name not in RERANKER_CHOICES:
        raise ValueError(
            f"unknown {variable}={value!r}; expected " + " | ".join(RERANKER_CHOICES)
        )
    return name


def resolve_reranker(env: Optional[Mapping[str, str]] = None) -> str:
    """The reranker the environment asks for; unset is the shipped default.

    Blank counts as unset, so a variable exported empty keeps today's path
    instead of failing a search. Anything else unknown raises, because a typo
    that silently reran the default would report a measurement of the wrong arm.
    """
    values = env if env is not None else {}
    raw = (values.get(RERANKER_ENV) or "").strip()
    if not raw:
        return DEFAULT_RERANKER
    return normalize_reranker(raw)


@runtime_checkable
class TokenEmbeddingProvider(Protocol):
    """A provider that can produce vectors per token, not per text.

    The card's own signature is ``token_vectors(texts)``. ``role`` is accepted by
    this protocol because the embedding path already distinguishes a query from
    a document (``Provider.embed``), and an instruction-aware model needs the
    same distinction here. A provider that implements only the bare
    ``token_vectors(texts)`` still works: the role is passed only when the
    callable accepts it.

    The shape is one token block per text: ``texts[i]`` yields
    ``[[float, ...], ...]``. A text that produced no tokens yields ``[]``, which
    is scored ``0.0`` rather than dropped.
    """

    def token_vectors(
        self, texts: List[str], *, role: str = "document"
    ) -> List[List[List[float]]]:
        ...


def supports_token_vectors(provider: Any) -> bool:
    """Whether *provider* declares the capability MaxSim activates on.

    Duck-typed on one callable attribute, so a caller can inject any object --
    a local test fake, a real provider, a wrapper -- without importing anything
    and without this module knowing which vendor it is. Absence of the
    capability is the shipped path, never an error.
    """
    return callable(getattr(provider, "token_vectors", None))


def _accepts_role(callable_object: Any) -> bool:
    """Whether *callable_object* takes a ``role`` keyword or ``**kwargs``."""
    try:
        parameters = inspect.signature(callable_object).parameters
    except (TypeError, ValueError):
        return False
    if "role" in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _token_vector(token: Any, index: int, role: str) -> Tuple[float, ...]:
    """One token's coordinates, finite and float, or a loud ``ValueError``.

    A ``NaN`` or an infinity that reached a score would silently poison every
    comparison it touches, and the module promises it never emits one -- so it
    never accepts one either.
    """
    try:
        values = tuple(float(value) for value in token)
    except (TypeError, ValueError):
        raise ValueError(
            f"{role} token {index} is not a sequence of numbers: {token!r}"
        ) from None
    for value in values:
        if not math.isfinite(value):
            raise ValueError(
                f"{role} token {index} carries the non-finite value {value!r}; "
                "MaxSim scores with dot products and cannot rank it"
            )
    return values


def _token_vectors(tokens: Sequence[Any], role: str) -> List[Tuple[float, ...]]:
    """Every token of one side, with a single dimension or a loud error."""
    if isinstance(tokens, (str, bytes)):
        raise ValueError(f"{role} tokens must be a sequence of vectors, got {tokens!r}")
    vectors = [_token_vector(token, index, role) for index, token in enumerate(tokens)]
    if vectors:
        dimension = len(vectors[0])
        for index, vector in enumerate(vectors):
            if len(vector) != dimension:
                raise ValueError(
                    f"{role} token {index} has {len(vector)} dimensions, "
                    f"{role} token 0 has {dimension}; one side needs one vector space"
                )
    return vectors


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def maxsim(query_tokens: Sequence[Sequence[float]], document_tokens: Sequence[Sequence[float]]) -> float:
    """The ColBERT/RAGatouille score: ``max`` over document tokens, then ``sum``.

    Both sides are caller-supplied token vectors and both are required to live in
    the same vector space. An empty side scores ``0.0``: a document with no
    tokens has nothing to match, and a query with no tokens asks nothing -- both
    are a ranking signal of zero, not a ``NaN`` that would poison a sort.
    """
    query = _token_vectors(query_tokens, "query")
    document = _token_vectors(document_tokens, "document")
    if not query or not document:
        return 0.0

    query_dimension = len(query[0])
    document_dimension = len(document[0])
    if query_dimension != document_dimension:
        raise ValueError(
            f"token dimension mismatch: the query has {query_dimension} dimensions "
            f"and the document has {document_dimension}; MaxSim needs one vector "
            "space, which usually means one model embedded both sides"
        )

    total = 0.0
    for query_vector in query:
        best: Optional[float] = None
        for document_vector in document:
            score = _dot(query_vector, document_vector)
            if best is None or score > best:
                best = score
        total += best if best is not None else 0.0
    return total


def maxsim_scores(
    query_tokens: Sequence[Sequence[float]],
    documents: Sequence[Sequence[Sequence[float]]],
) -> List[float]:
    """``maxsim`` for every document, in the caller's order.

    No sorting and no filtering: the pool's own order is the caller's, and the
    reranker is the one place where a ranking decision is made.
    """
    return [maxsim(query_tokens, document) for document in documents]


class LateInteractionReranker:
    """Opt-in late-interaction reranking over caller-supplied token vectors.

    Two entry points, because the two callers need different things:

    * ``rerank_tokens(query_tokens, documents)`` scores vectors the caller
      already has -- vectors from a model this module never sees. This is the
      pure path: no provider, nothing to load, usable from a test.
    * ``rerank(query, docs)`` answers ``Provider.rerank``'s contract. It uses
      the provider's ``token_vectors`` **only** when the provider declares it;
      a provider without that capability reranks with its own ``rerank``, which
      is the shipped default and stays the default.

    Neither path changes a result key or the default strategy: this class is
    only active when someone constructs it and hands it a token-capable
    provider, so the shipped ``NAN_RERANKER`` value (``provider``) is reached
    with no construction at all.

    Cost is O(query tokens × document tokens) per document in pure Python --
    tens of thousands of multiplications for a 200-word document -- which is why
    the card keeps this out of the core path.
    """

    def __init__(self, provider: Any = None):
        self._provider = provider

    def name(self) -> str:
        """Stable strategy identity, in ``fusion.name()``'s shape."""
        return STRATEGY_NAME

    def rerank_fingerprint(self) -> str:
        """Identity of this scoring function, for a content-addressed score cache.

        Separate from ``name()`` for the same reason
        ``Provider.rerank_fingerprint`` is separate from ``Provider.name()``: a
        cached score belongs to the function that produced it, and ``maxsim``
        over one provider's token vectors is not the provider's own rerank.

        The wrapped provider's embedding fingerprint is part of it, because that
        is the identity of the vector space the token vectors live in: two
        providers answering MaxSim over the same query and documents are two
        different scoring functions, and the default ``name()`` of a provider
        (``"nan"``) is exactly the label that cannot tell them apart. A provider
        with neither method contributes ``"unknown"`` -- a stable key, never a
        missing one.
        """
        base = f"{STRATEGY_NAME}:{FINGERPRINT_SUFFIX}"
        if self._provider is None:
            # No provider: the pure formula, which caches nothing -- there is no
            # vector space to add and nothing to disambiguate.
            return base
        inner = getattr(self._provider, "fingerprint", None)
        if callable(inner):
            value = inner()
            if isinstance(value, str) and value:
                return f"{base}:{value}"
        label = getattr(self._provider, "name", None)
        if callable(label):
            value = label()
            if isinstance(value, str) and value:
                return f"{base}:{value}"
        return f"{base}:unknown"

    def is_available(self) -> bool:
        """Whether the provider in hand can produce token vectors at all.

        Cheap and offline, like ``Provider.is_available``: no probe, no call.
        """
        return supports_token_vectors(self._provider)

    def rerank(self, query: str, docs: List[str]) -> List[Dict[str, Any]]:
        """``Provider.rerank``'s contract: ``index``/``score``, best first.

        With no token capability -- no provider, or a provider that embeds whole
        texts -- the provider's own ``rerank`` is what runs. Returning an empty
        list instead would delete the rerank signal rather than leave it alone.
        """
        if not docs:
            return []
        if not self.is_available():
            fallback = getattr(self._provider, "rerank", None)
            return list(fallback(query, docs)) if callable(fallback) else []

        token_vectors = self._provider.token_vectors
        if _accepts_role(token_vectors):
            query_tokens = token_vectors([query], role="query")
            document_tokens = token_vectors(docs, role="document")
        else:
            query_tokens = token_vectors([query])
            document_tokens = token_vectors(docs)
        return self.rerank_tokens(query_tokens[0] if query_tokens else [], document_tokens)

    def rerank_tokens(
        self,
        query_tokens: Sequence[Sequence[float]],
        documents: Sequence[Sequence[Sequence[float]]],
    ) -> List[Dict[str, Any]]:
        """Score supplied token blocks and return the ``index``/``score`` contract.

        Every document is returned, including one that produced no tokens
        (score ``0.0``): dropping it would hide that it was considered, and the
        caller's ``top_k`` is the only thing allowed to hide a candidate. Order
        is score descending, then index ascending, so a tie cannot reorder
        between two runs.
        """
        scores = maxsim_scores(query_tokens, documents)
        order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        return [{"index": index, "score": scores[index]} for index in order]
