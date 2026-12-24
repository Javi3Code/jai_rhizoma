"""Late-interaction (MaxSim) reranking: the formula, the degenerate inputs, and the extra.

Spec: ``odd/tasks/advanced-retrieval.md`` T15, ``docs/architecture-evolution/
IMPROVEMENT_PROPOSALS.md`` card P2-14. The card's own rule is the shape of this
file: MaxSim is an **optional extra, never the core**. ``colbert-ai``, ``torch``
and ``faiss`` are mandatory in RAGatouille and forbidden here, so the four-line
``_colbert_score`` formula is reimplemented over caller-supplied vectors with
nothing imported: no model, no network, no vector DB, no new dependency.

Rules pinned here, and nothing else:

* the formula is the documented one -- dot product per (query token, document
  token) pair, ``max`` over the document's tokens, ``sum`` over the query's --
  checked against a hand-computed example and against its own definition;
* MaxSim is not pooled cosine: the small unit-vector fixture below reverses the
  two orders, which is the whole reason a per-token score exists;
* a degenerate input is a number, never a ``NaN``: no query tokens or no
  document tokens scores ``0.0``, and a document without tokens stays in the
  output at ``0.0`` instead of vanishing;
* a dimension mismatch, a ragged block or a non-finite coordinate is rejected
  loudly and deterministically -- a dot product between two vector spaces is a
  wrong answer, not a smaller one;
* the result of a rerank is the provider contract (``index``/``score``), sorted
  by score and then by index, so equal scores cannot reorder between runs;
* the reranker activates only when the provider declares ``token_vectors``; a
  provider without that capability keeps its own ``rerank``, which is the
  shipped default;
* the extra is declared and empty: no required dependency, no forbidden package,
  and importing the module pulls none of them in.
"""

import math
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import late_interaction  # noqa: E402  (path setup must run first)
from providers import KeywordProvider  # noqa: E402

# The packages the card forbids. ``colbert_ai`` is the importable name.
FORBIDDEN_PACKAGES = ("torch", "faiss", "colbert_ai")

# Unit vectors, so a dot product is a cosine and the two scores are comparable.
QUERY_TOKENS = [[1.0, 0.0], [0.0, 1.0]]
# A: one topic, repeated -- perfectly aligned with the query's *pooled* vector.
DOC_A = [[0.8, 0.6], [0.8, 0.6]]
# B: two topics, one per query token -- covers both, blurs the pooled vector.
DOC_B = [[1.0, 0.0], [0.6, 0.8]]
# C: the first query token only.
DOC_C = [[1.0, 0.0], [1.0, 0.0]]


def _pooled_cosine(query_tokens, document_tokens):
    """The single-vector baseline MaxSim has to be told apart from.

    Mean the token vectors of each side, then cosine the two means: the shape of
    a ``bi-encoder`` score, computed here so the comparison needs no provider.
    """

    def pooled(vectors):
        count = len(vectors)
        return [sum(vector[i] for vector in vectors) / count for i in range(len(vectors[0]))]

    left, right = pooled(query_tokens), pooled(document_tokens)
    dot = sum(a * b for a, b in zip(left, right))
    norms = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norms if norms else 0.0


# ---------------------------------------------------------------------------
# The formula.
# ---------------------------------------------------------------------------


def test_maxsim_matches_the_hand_computed_example():
    # q1 = [1, 0]: the document tokens score 0.5 and 1.0 -> max 1.0.
    # q2 = [0, 1]: the document tokens score 0.5 and 0.0 -> max 0.5.
    # Sum over the query tokens: 1.5, exactly representable, no tolerance needed.
    assert late_interaction.maxsim(QUERY_TOKENS, [[0.5, 0.5], [1.0, 0.0]]) == 1.5


def test_maxsim_maxes_over_document_tokens_then_sums_over_query_tokens():
    query = [[0.25, 0.5, -0.75], [1.0, 0.0, 0.5]]
    document = [[0.5, -0.5, 0.0], [0.1, 0.2, 0.3], [-1.0, 0.5, 0.5]]
    expected = 0.0
    for q in query:
        expected += max(sum(a * b for a, b in zip(q, d)) for d in document)
    assert late_interaction.maxsim(query, document) == pytest.approx(expected)


def test_maxsim_uses_no_softmax_and_no_mean():
    # Swapping the inner max for a mean, or the outer sum for a max, changes this
    # fixture: the three quantities below are all different, and only one is MaxSim.
    query = [[1.0, 0.0], [0.0, 1.0]]
    document = [[1.0, 0.0], [0.0, 0.5], [0.0, 0.5]]
    per_query = [1.0, 0.5]
    maxsim = late_interaction.maxsim(query, document)
    assert maxsim == pytest.approx(sum(per_query))
    assert maxsim != pytest.approx(max(per_query)), "the outer reduction is a sum"
    assert maxsim != pytest.approx(sum(per_query) / len(per_query)), "the outer reduction is not a mean"


def test_maxsim_orders_documents_differently_from_pooled_cosine():
    cosine = [_pooled_cosine(QUERY_TOKENS, doc) for doc in (DOC_A, DOC_B, DOC_C)]
    maxsim = [late_interaction.maxsim(QUERY_TOKENS, doc) for doc in (DOC_A, DOC_B, DOC_C)]

    cosine_order = sorted(range(3), key=lambda i: (-cosine[i], i))
    maxsim_order = sorted(range(3), key=lambda i: (-maxsim[i], i))

    # Measured: cosine 0.98995 / 0.94868 / 0.70711, MaxSim 1.4 / 1.8 / 1.0.
    assert cosine_order == [0, 1, 2], "the pooled baseline prefers the blurred document"
    assert maxsim_order == [1, 0, 2], "per-token coverage must move B ahead of A"
    assert cosine[0] > cosine[1]
    assert maxsim[1] > maxsim[0]


# ---------------------------------------------------------------------------
# Degenerate inputs: a number, deterministically, never a NaN.
# ---------------------------------------------------------------------------


def test_maxsim_without_query_tokens_is_zero():
    assert late_interaction.maxsim([], DOC_A) == 0.0


def test_maxsim_without_document_tokens_is_zero():
    assert late_interaction.maxsim(QUERY_TOKENS, []) == 0.0


def test_maxsim_of_two_empty_sides_is_zero_and_not_nan():
    score = late_interaction.maxsim([], [])
    assert score == 0.0
    assert not math.isnan(score)


def test_maxsim_rejects_a_dimension_mismatch():
    with pytest.raises(ValueError) as excinfo:
        late_interaction.maxsim([[1.0, 0.0]], [[1.0, 0.0, 0.0]])
    message = str(excinfo.value)
    assert "dimension" in message.lower()
    assert "2" in message and "3" in message


def test_maxsim_rejects_a_ragged_token_block():
    with pytest.raises(ValueError):
        late_interaction.maxsim([[1.0, 0.0], [1.0, 0.0, 0.0]], [[1.0, 0.0]])


def test_maxsim_rejects_a_non_finite_coordinate():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            late_interaction.maxsim([[1.0, 0.0]], [[1.0, bad]])


def test_maxsim_rejects_a_token_that_is_not_a_sequence_of_numbers():
    with pytest.raises(ValueError):
        late_interaction.maxsim([[1.0, 0.0]], [["x", "y"]])


# ---------------------------------------------------------------------------
# The rerank contract, over caller-supplied vectors.
# ---------------------------------------------------------------------------


def test_rerank_tokens_returns_the_provider_contract_sorted_by_score():
    reranker = late_interaction.LateInteractionReranker()
    results = reranker.rerank_tokens(QUERY_TOKENS, [DOC_A, DOC_B, DOC_C])

    assert [result["index"] for result in results] == [1, 0, 2]
    assert [result["score"] for result in results] == pytest.approx([1.8, 1.4, 1.0])
    for result in results:
        assert set(result) == {"index", "score"}, "the rerank contract carries two keys"


def test_rerank_tokens_breaks_ties_by_index_deterministically():
    reranker = late_interaction.LateInteractionReranker()
    pool = [DOC_B, DOC_A, DOC_B, DOC_A]
    first = reranker.rerank_tokens(QUERY_TOKENS, pool)
    assert [result["index"] for result in first] == [0, 2, 1, 3]
    for _ in range(3):
        assert reranker.rerank_tokens(QUERY_TOKENS, pool) == first


def test_rerank_tokens_keeps_a_document_without_tokens_at_zero():
    results = late_interaction.LateInteractionReranker().rerank_tokens(
        QUERY_TOKENS, [DOC_A, [], DOC_B]
    )
    assert [result["index"] for result in results] == [2, 0, 1]
    assert results[-1] == {"index": 1, "score": 0.0}


def test_rerank_tokens_without_documents_returns_nothing():
    assert late_interaction.LateInteractionReranker().rerank_tokens(QUERY_TOKENS, []) == []


def test_rerank_tokens_never_emits_a_nan_for_any_degenerate_pool():
    reranker = late_interaction.LateInteractionReranker()
    for query, documents in (
        ([], [DOC_A]),
        (QUERY_TOKENS, [[]]),
        ([], []),
        (QUERY_TOKENS, [[[0.0, 0.0]], DOC_C]),
    ):
        for result in reranker.rerank_tokens(query, documents):
            assert math.isfinite(result["score"]), (query, documents, result)


# ---------------------------------------------------------------------------
# Identity: the name and the cache fingerprint, like every other strategy here.
# ---------------------------------------------------------------------------


def test_name_identifies_the_strategy_and_is_stable():
    reranker = late_interaction.LateInteractionReranker()
    assert reranker.name() == "LateInteraction(maxsim)"
    assert reranker.name() == late_interaction.LateInteractionReranker().name()
    # It must not collide with a provider's identity, which is what a cache key
    # and a telemetry row already use.
    assert reranker.name() != KeywordProvider().name()
    assert reranker.name() not in (p.name() for p in (KeywordProvider(),))


def test_rerank_fingerprint_is_stable_and_distinct_from_a_provider():
    reranker = late_interaction.LateInteractionReranker()
    assert reranker.rerank_fingerprint() == "LateInteraction(maxsim):maxsim"
    assert reranker.rerank_fingerprint() != "keyword"
    # A provider with neither identity method cannot be told apart, so its key
    # says so with a stable word instead of a missing or empty suffix.
    anonymous = late_interaction.LateInteractionReranker(provider=object())
    assert anonymous.rerank_fingerprint() == "LateInteraction(maxsim):maxsim:unknown"


# ---------------------------------------------------------------------------
# Capability: MaxSim only runs when the provider declares token vectors.
# ---------------------------------------------------------------------------


class _PlainProvider:
    """No ``token_vectors``: the shipped default rerank, which must still win."""

    def __init__(self):
        self.calls = []

    def rerank(self, query, docs):
        self.calls.append((query, list(docs)))
        return [{"index": index, "score": 0.5} for index in range(len(docs))]

    def name(self):
        return "plain"


class _TokenProvider(_PlainProvider):
    """Declares ``token_vectors``: the capability the reranker activates on."""

    def __init__(self, tokens=None, accept_role=True):
        super().__init__()
        self.tokens = tokens or {"q": QUERY_TOKENS, "d": [DOC_A, DOC_B]}
        self.accept_role = accept_role
        self.token_calls = []

    def token_vectors(self, texts, role="document"):
        self.token_calls.append((list(texts), role))
        # One token block per text, which is the provider contract.
        return [self.tokens["q"]] if role == "query" else self.tokens["d"]

    def rerank(self, query, docs):
        raise AssertionError("a token-capable provider must not fall back to its own rerank")


def _token_provider_without_role(tokens):
    """The card's bare signature: ``token_vectors(texts)``, no role.

    Both sides arrive through the same call, so this fake answers by call order:
    the query first, then the documents.
    """

    class _NoRoleProvider(_TokenProvider):
        def token_vectors(self, texts):
            self.token_calls.append((list(texts), None))
            return [self.tokens["q"]] if len(self.token_calls) == 1 else self.tokens["d"]

    return _NoRoleProvider(tokens)


def test_a_provider_without_the_capability_keeps_its_own_rerank():
    provider = _PlainProvider()
    reranker = late_interaction.LateInteractionReranker(provider=provider)
    assert reranker.is_available() is False
    assert reranker.rerank("query", ["a", "b"]) == [
        {"index": 0, "score": 0.5},
        {"index": 1, "score": 0.5},
    ]
    assert provider.calls == [("query", ["a", "b"])], "the default rerank is the one that ran"


def test_a_token_capable_provider_drives_maxsim_with_the_role_of_each_side():
    provider = _TokenProvider()
    reranker = late_interaction.LateInteractionReranker(provider=provider)
    assert reranker.is_available() is True
    results = reranker.rerank("query text", ["doc a", "doc b"])
    assert [result["index"] for result in results] == [1, 0]
    assert [result["score"] for result in results] == pytest.approx([1.8, 1.4])
    assert provider.token_calls == [
        (["query text"], "query"),
        (["doc a", "doc b"], "document"),
    ]


def test_a_provider_implementing_the_cards_bare_signature_still_works():
    tokens = {"q": QUERY_TOKENS, "d": [DOC_B]}
    provider = _token_provider_without_role(tokens)
    reranker = late_interaction.LateInteractionReranker(provider=provider)
    assert reranker.is_available() is True
    results = reranker.rerank("query", ["doc b"])
    assert results == [{"index": 0, "score": pytest.approx(1.8)}]


def test_a_reranker_without_a_provider_is_unavailable_and_returns_nothing():
    reranker = late_interaction.LateInteractionReranker()
    assert reranker.is_available() is False
    assert reranker.rerank("query", ["a"]) == []


def test_rerank_without_documents_touches_no_provider():
    provider = _TokenProvider()
    assert late_interaction.LateInteractionReranker(provider=provider).rerank("q", []) == []
    assert provider.token_calls == []


# ---------------------------------------------------------------------------
# Selection: ``NAN_RERANKER``, ``provider`` by default.
# ---------------------------------------------------------------------------


def test_resolve_reranker_is_the_provider_default_when_unset():
    assert late_interaction.resolve_reranker({}) == "provider"
    assert late_interaction.resolve_reranker({"NAN_RERANKER": "   "}) == "provider"
    assert late_interaction.DEFAULT_RERANKER == "provider"


def test_resolve_reranker_accepts_the_card_values():
    assert late_interaction.resolve_reranker({"NAN_RERANKER": "maxsim"}) == "maxsim"
    assert late_interaction.resolve_reranker({"NAN_RERANKER": " provider "}) == "provider"


def test_resolve_reranker_is_loud_on_an_unknown_value():
    with pytest.raises(ValueError) as excinfo:
        late_interaction.resolve_reranker({"NAN_RERANKER": "colbert"})
    message = str(excinfo.value)
    assert "NAN_RERANKER" in message
    assert "provider" in message and "maxsim" in message


# ---------------------------------------------------------------------------
# The extra: declared, optional, and empty.
# ---------------------------------------------------------------------------


def _pyproject():
    import tomllib

    with open(os.path.join(REPO, "pyproject.toml"), "rb") as handle:
        return tomllib.load(handle)


def test_the_project_keeps_zero_required_dependencies():
    assert _pyproject()["project"]["dependencies"] == []


def test_the_late_interaction_extra_is_declared_and_carries_no_dependency():
    extras = _pyproject()["project"]["optional-dependencies"]
    assert "late-interaction" in extras, "the card names the extra explicitly"
    assert extras["late-interaction"] == [], "the extra is a name, not a dependency"


def test_no_extra_pulls_a_forbidden_package():
    extras = _pyproject()["project"]["optional-dependencies"]
    declared = " ".join(str(requirement) for values in extras.values() for requirement in values)
    for forbidden in ("torch", "faiss", "colbert-ai", "colbert_ai"):
        assert forbidden not in declared, f"{forbidden} must never be a dependency"


def test_the_module_is_shipped_by_the_package():
    assert "late_interaction" in _pyproject()["tool"]["setuptools"]["py-modules"]


def test_importing_the_module_pulls_in_no_forbidden_package():
    code = (
        "import sys\n"
        "import late_interaction\n"
        "loaded = {name.split('.')[0] for name in sys.modules}\n"
        "banned = sorted(loaded & {'torch', 'faiss', 'colbert_ai', 'numpy'})\n"
        "assert not banned, banned\n"
        "print(late_interaction.maxsim([[1.0, 0.0]], [[1.0, 0.0]]))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=SRC,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "1.0"


def test_the_module_imports_nothing_but_the_standard_library():
    source = open(os.path.join(SRC, "rhizoma", "core", "late_interaction.py"), encoding="utf-8").read()
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            module = stripped.split()[1].split(".")[0]
            assert module in sys.stdlib_module_names, f"non-stdlib import: {stripped}"


# ---------------------------------------------------------------------------
# PRESERVE: the shipped default rerank is what it was.
# ---------------------------------------------------------------------------


def test_the_keyword_provider_default_rerank_is_untouched():
    provider = KeywordProvider()
    assert provider.name() == "keyword"
    assert provider.rerank("anything", ["a", "b"]) == []
    # A KeywordProvider has no token capability, so MaxSim cannot take over the
    # default path even when a reranker is constructed around it.
    assert late_interaction.LateInteractionReranker(provider=provider).is_available() is False
    assert late_interaction.LateInteractionReranker(provider=provider).rerank("q", ["a"]) == []
    # The shipped selection is untouched: an environment that names nothing reranks
    # with the provider, as it did before this module existed. Asserted on an empty
    # mapping so the test cannot depend on the shell it runs in.
    assert late_interaction.resolve_reranker({}) == "provider"


# ---------------------------------------------------------------------------
# Wiring: ``NAN_RERANKER=maxsim`` reaches ``smart_search``'s one rerank call.
#
# The rule the card sets is that MaxSim is optional, so these tests pin both
# arms of the selection and the seam itself: the engine the score cache is asked
# with. ``provider`` must stay byte-identical -- same call, same key, same
# numbers -- and ``maxsim`` must only ever run when the provider declares
# ``token_vectors``, degrading loudly and explicitly when it does not.
# ---------------------------------------------------------------------------

import rhizoma_core  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

QUERY_TEXT = "topic a and topic b"
TOKENS_BY_CONTENT = {"doc a": DOC_A, "doc b": DOC_B}
CANDIDATES = [
    {"id": 1, "title": "A", "content": "doc a", "keyword_score": 0.5},
    {"id": 2, "title": "B", "content": "doc b", "keyword_score": 0.5},
]
CONTRACT_KEYS = {
    "id",
    "title",
    "content",
    "keyword_score",
    "semantic_score",
    "rerank_score",
    "fusion_score",
    "hybrid_score",
    "provider",
    "tier",
}


class _SearchProvider:
    """A whole-text provider: the shape ``Provider.rerank`` has today."""

    def __init__(self):
        self.rerank_calls = []

    def embed(self, texts, *, role="document"):
        return [[1.0, 0.0] for _ in texts]

    def rerank(self, query, docs):
        self.rerank_calls.append((query, list(docs)))
        return [{"index": index, "score": 0.5} for index in range(len(docs))]

    def is_available(self):
        return True

    def name(self):
        return "fake"

    def fingerprint(self):
        return "fake:embed:local"

    def rerank_fingerprint(self):
        return "fake:rerank:local"


class _TokenSearchProvider(_SearchProvider):
    """The same provider, plus the capability MaxSim activates on."""

    def __init__(self):
        super().__init__()
        self.token_calls = []

    def token_vectors(self, texts, *, role="document"):
        self.token_calls.append((list(texts), role))
        if role == "query":
            return [QUERY_TOKENS]
        return [TOKENS_BY_CONTENT[text] for text in texts]


def _retriever(provider, reranker=None, rerank_store=None):
    kwargs = {
        "provider": provider,
        "store": EmbeddingStore(),
        "rerank_store": rerank_store if rerank_store is not None else RerankStore(),
    }
    if reranker is not None:
        kwargs["reranker"] = reranker
    return rhizoma_core.SmartRetrieval(**kwargs)


def _scores_by_content(results):
    return {result["content"]: result["rerank_score"] for result in results}


def test_the_shipped_selection_is_the_provider_even_when_maxsim_is_available(monkeypatch):
    monkeypatch.delenv(late_interaction.RERANKER_ENV, raising=False)
    provider = _TokenSearchProvider()
    retriever = _retriever(provider)
    assert retriever.reranker == "provider"
    assert retriever.rerank_engine is provider, "the engine is the provider itself"
    results = retriever.smart_search(QUERY_TEXT, keyword_results=CANDIDATES)
    assert _scores_by_content(results) == {"doc a": 0.5, "doc b": 0.5}
    assert provider.token_calls == [], "the default path must not ask for token vectors"


def test_maxsim_scores_every_candidate_per_token_end_to_end(monkeypatch):
    monkeypatch.delenv(late_interaction.RERANKER_ENV, raising=False)
    provider = _TokenSearchProvider()
    retriever = _retriever(provider, reranker="maxsim")
    assert retriever.reranker == "maxsim"
    assert retriever.rerank_engine.name() == "LateInteraction(maxsim)"

    results = retriever.smart_search(QUERY_TEXT, keyword_results=CANDIDATES)

    # Measured per-token coverage: doc b answers both query tokens (1.8), doc a
    # answers both only partially (1.4). The provider's flat 0.5 never runs.
    assert _scores_by_content(results) == pytest.approx({"doc a": 1.4, "doc b": 1.8})
    assert [result["content"] for result in results] == ["doc b", "doc a"]
    assert provider.rerank_calls == [], "maxsim must replace the whole-text rerank"
    assert provider.token_calls == [
        ([QUERY_TEXT], "query"),
        (["doc a", "doc b"], "document"),
    ]
    for result in results:
        assert set(result) == CONTRACT_KEYS, "the result contract must not grow a key"


def test_the_default_path_is_unchanged_by_the_selection_seam(monkeypatch):
    monkeypatch.delenv(late_interaction.RERANKER_ENV, raising=False)
    implicit = _retriever(_TokenSearchProvider()).smart_search(
        QUERY_TEXT, keyword_results=CANDIDATES
    )
    explicit = _retriever(_TokenSearchProvider(), reranker="provider").smart_search(
        QUERY_TEXT, keyword_results=CANDIDATES
    )
    assert implicit == explicit
    # And it is the provider's answer, not MaxSim's: the two arms disagree by
    # design, which is what makes this comparison informative.
    maxsim = _retriever(_TokenSearchProvider(), reranker="maxsim").smart_search(
        QUERY_TEXT, keyword_results=CANDIDATES
    )
    assert _scores_by_content(implicit) != _scores_by_content(maxsim)


def test_maxsim_without_the_capability_degrades_loudly_and_keeps_the_provider(monkeypatch):
    monkeypatch.delenv(late_interaction.RERANKER_ENV, raising=False)
    provider = _SearchProvider()
    with pytest.warns(RuntimeWarning) as recorded:
        retriever = _retriever(provider, reranker="maxsim")

    message = str(recorded[0].message)
    assert late_interaction.RERANKER_ENV in message
    assert "token_vectors" in message
    assert retriever.reranker == "provider"
    assert retriever.reranker_fallback_reason == "provider_without_token_vectors"
    assert retriever.rerank_engine is provider

    results = retriever.smart_search(QUERY_TEXT, keyword_results=CANDIDATES)
    assert _scores_by_content(results) == {"doc a": 0.5, "doc b": 0.5}
    assert provider.rerank_calls == [(QUERY_TEXT, ["doc a", "doc b"])]


def test_a_keyword_only_provider_degrades_instead_of_crashing(monkeypatch):
    monkeypatch.delenv(late_interaction.RERANKER_ENV, raising=False)
    with pytest.warns(RuntimeWarning):
        retriever = _retriever(KeywordProvider(), reranker="maxsim")
    assert retriever.reranker == "provider"
    results = retriever.smart_search(QUERY_TEXT, keyword_results=CANDIDATES)
    assert [result["tier"] for result in results] == ["keyword", "keyword"]


def test_the_environment_selects_maxsim(monkeypatch):
    monkeypatch.setenv(late_interaction.RERANKER_ENV, "maxsim")
    provider = _TokenSearchProvider()
    retriever = _retriever(provider)
    assert retriever.reranker == "maxsim"
    results = retriever.smart_search(QUERY_TEXT, keyword_results=CANDIDATES)
    assert _scores_by_content(results) == pytest.approx({"doc a": 1.4, "doc b": 1.8})


def test_an_explicit_constructor_argument_beats_the_environment(monkeypatch):
    monkeypatch.setenv(late_interaction.RERANKER_ENV, "maxsim")
    provider = _TokenSearchProvider()
    retriever = _retriever(provider, reranker="provider")
    assert retriever.reranker == "provider"
    results = retriever.smart_search(QUERY_TEXT, keyword_results=CANDIDATES)
    assert _scores_by_content(results) == {"doc a": 0.5, "doc b": 0.5}


def test_an_unknown_selection_raises_from_the_constructor(monkeypatch):
    for value in ("colbert", "MaxSim", "max_sim"):
        monkeypatch.setenv(late_interaction.RERANKER_ENV, value)
        with pytest.raises(ValueError) as excinfo:
            _retriever(_TokenSearchProvider())
        assert late_interaction.RERANKER_ENV in str(excinfo.value)
    # Surrounding blanks are stripped, not rejected: the value is a shell export.
    monkeypatch.setenv(late_interaction.RERANKER_ENV, " maxsim ")
    assert _retriever(_TokenSearchProvider()).reranker == "maxsim"


def test_maxsim_scores_are_not_served_from_the_providers_cache(monkeypatch):
    monkeypatch.delenv(late_interaction.RERANKER_ENV, raising=False)
    # One cache, two scoring functions over the same query and documents: the
    # identity a score is cached under is the engine's, so a provider's 0.5 can
    # never come back as a MaxSim score.
    store = RerankStore()
    provider = _TokenSearchProvider()
    provider_first = _retriever(provider, reranker="provider", rerank_store=store)
    assert _scores_by_content(
        provider_first.smart_search(QUERY_TEXT, keyword_results=CANDIDATES)
    ) == {"doc a": 0.5, "doc b": 0.5}

    maxsim = _retriever(_TokenSearchProvider(), reranker="maxsim", rerank_store=store)
    assert _scores_by_content(
        maxsim.smart_search(QUERY_TEXT, keyword_results=CANDIDATES)
    ) == pytest.approx({"doc a": 1.4, "doc b": 1.8})


def test_maxsim_scores_are_cached_and_replay_identically(monkeypatch):
    monkeypatch.delenv(late_interaction.RERANKER_ENV, raising=False)
    store = RerankStore()
    retriever = _retriever(_TokenSearchProvider(), reranker="maxsim", rerank_store=store)
    first = retriever.smart_search(QUERY_TEXT, keyword_results=CANDIDATES)
    second = retriever.smart_search(QUERY_TEXT, keyword_results=CANDIDATES)
    assert first == second
    assert store.hits >= 1, "the second search replayed cached MaxSim scores"
    assert _scores_by_content(second) == pytest.approx({"doc a": 1.4, "doc b": 1.8})


def test_the_reranker_fingerprint_carries_the_token_providers_identity():
    provider = _TokenSearchProvider()
    fingerprint = late_interaction.LateInteractionReranker(provider=provider).rerank_fingerprint()
    assert provider.fingerprint() in fingerprint
    assert fingerprint != provider.rerank_fingerprint()
    assert fingerprint.startswith("LateInteraction(maxsim)")
