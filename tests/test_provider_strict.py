"""Strict mode: a run that cannot rank must not pass as a healthy one (T1, S5).

The shipped behaviour is a graceful degradation -- no semantic provider means
the keyword-ordered pool comes back with ``degraded_reason`` set -- and it has
to stay exactly that for interactive use, because a typed query is not a
measurement. A *benchmark* arm is the opposite: an arm that ranked nothing
still returned a list, so a comparison could publish a non-ranking arm as a
zero-gain result and exit 0.

``JAI_CTX_STRICT`` / ``NAN_STRICT`` is that distinction made explicit. With the
literal ``1``:

* ``_auto_select_provider`` raises instead of settling for keyword ranking;
* the ``smart_search`` degradation handler re-raises instead of returning the
  pool, so the message that names the missing variable reaches the caller.

Every other value, unset included, is off and never raises: strict mode is an
opt-in guard, so a typo must not break an interactive search.
"""

import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (os.path.join(REPO_ROOT, "src"), os.path.join(REPO_ROOT, "tools", "mcp")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import provider_config  # noqa: E402
import providers  # noqa: E402
import rhizoma_core as sr  # noqa: E402
import rhizoma_mcp as mcp  # noqa: E402
from stores import EmbeddingStore  # noqa: E402

STRICT_VARS = (
    "RHIZOMA_STRICT",
    "RHIZOMA_PROVIDER",
    "RHIZOMA_EMBED_API_KEY",
    "RHIZOMA_EMBED_BASE_URL",
    "RHIZOMA_RERANK_API_KEY",
    "RHIZOMA_RERANK_BASE_URL",
    "JAI_CTX_STRICT",
    "NAN_STRICT",
    "JAI_CTX_PROVIDER",
    "NAN_PROVIDER",
    "JAI_CTX_EMBED_API_KEY",
    "JAI_CTX_EMBED_BASE_URL",
    "JAI_CTX_RERANK_API_KEY",
    "NAN_API_KEY",
    "NAN_EMBED_API_KEY",
    "NAN_EMBED_BASE_URL",
    "NAN_RERANK_API_KEY",
    "NAN_BASE_URL",
    "NAN_TIMEOUT",
    "NAN_CACHE_PATH",
    "OPENAI_API_KEY",
)

CANDIDATES = [
    {"id": 1, "keyword_score": 3.0, "content": "worktree cleanup notes"},
    {"id": 2, "keyword_score": 1.0, "content": "release checklist"},
]


@pytest.fixture(autouse=True)
def clean_strict_env(monkeypatch):
    for name in STRICT_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def failing_provider(monkeypatch, error):
    """A semantic provider whose first real call raises *error*."""
    provider = providers.NaNProvider()

    def boom(*args, **kwargs):
        raise error

    monkeypatch.setattr(provider, "_request", boom)
    return provider


# --- the switch itself -----------------------------------------------------


def test_strict_is_off_by_default(clean_strict_env):
    assert provider_config.resolve_strict_mode() is False
    assert provider_config.resolve_strict_mode({}) is False


def test_only_the_literal_one_turns_strict_on(clean_strict_env):
    """Every other spelling is off -- and none of them raises."""
    for value in ("1", " 1 ", "1\n"):
        assert provider_config.resolve_strict_mode({"JAI_CTX_STRICT": value}) is True

    for value in ("", "0", "true", "yes", "on", "2", "bogus", "TRUE"):
        assert (
            provider_config.resolve_strict_mode({"JAI_CTX_STRICT": value}) is False
        ), f"{value!r} must not enable strict mode"


def test_the_generic_key_replaces_the_legacy_one(clean_strict_env):
    assert provider_config.resolve_strict_mode({"NAN_STRICT": "1"}) is True
    assert (
        provider_config.resolve_strict_mode(
            {"JAI_CTX_STRICT": "0", "NAN_STRICT": "1"}
        )
        is False
    ), "the generic key must win over the legacy one, including when it says off"


def test_the_rhizoma_key_is_the_head_and_the_generic_one_still_works(
    clean_strict_env,
):
    """``RHIZOMA_STRICT`` wins over ``JAI_CTX_STRICT`` (T1, S1); the legacy
    ``JAI_CTX_STRICT`` keeps working when the new head is absent (S4)."""
    assert (
        provider_config.resolve_strict_mode(
            {"RHIZOMA_STRICT": "1", "JAI_CTX_STRICT": "0", "NAN_STRICT": "0"}
        )
        is True
    ), "the Rhizoma key must win over the generic and legacy ones"
    assert (
        provider_config.resolve_strict_mode(
            {"JAI_CTX_STRICT": "1", "NAN_STRICT": "0"}
        )
        is True
    ), "the legacy generic key keeps working when the new head is absent"


def test_an_explicit_argument_wins_over_the_environment(clean_strict_env):
    """``SmartRetrieval(strict=...)`` is the caller's last word."""
    clean_strict_env.setenv("JAI_CTX_STRICT", "1")

    # An explicit provider keeps auto-selection -- and therefore the strict
    # refusal -- out of this test: only the resolved flag is under test here.
    assert sr.SmartRetrieval(provider=providers.KeywordProvider(), strict=False).strict is False
    clean_strict_env.delenv("JAI_CTX_STRICT")
    assert sr.SmartRetrieval(provider=providers.KeywordProvider(), strict=True).strict is True


# --- non-strict is today ---------------------------------------------------


def test_non_strict_without_a_credential_is_todays_degraded_result(
    clean_strict_env,
):
    """The shipped fallback, pinned value for value: nothing about it moved."""
    retriever = sr.SmartRetrieval()

    assert isinstance(retriever.provider, providers.KeywordProvider)
    assert retriever._auto_fallback_reason == "no_semantic_provider"

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["id"] for result in results] == [1, 2]
    for result in results:
        assert result["provider"] == "keyword"
        assert result["tier"] == "keyword"
        assert result["degraded_reason"] == "no_semantic_provider"
        assert result["hybrid_score"] == result["keyword_score"]
        assert result["fusion_score"] == result["keyword_score"]
    assert retriever.stats()["degraded_count"] == 0, "the fallback is not a failed call"


def test_non_strict_swallows_a_provider_failure_into_the_pool(clean_strict_env):
    """A dead endpoint costs the semantic stage, never the caller's results."""
    provider = failing_provider(clean_strict_env, ConnectionError("refused"))
    retriever = sr.SmartRetrieval(
        provider=provider, store=EmbeddingStore(cache_path=None)
    )

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["id"] for result in results] == [1, 2]
    assert {result["degraded_reason"] for result in results} == {"ConnectionError"}
    assert retriever.stats()["degraded_count"] == 1


def test_the_mcp_stays_non_strict_with_no_configuration(clean_strict_env):
    """Interactive use does not change shape: strict is opt-in, not a new default."""
    retriever = mcp.get_smart_retrieval()

    assert retriever.strict is False


# --- strict raises ---------------------------------------------------------


def test_strict_without_a_credential_names_the_variables_to_set(clean_strict_env):
    """The error must say what to set, not only that something is missing."""
    clean_strict_env.setenv("JAI_CTX_STRICT", "1")

    with pytest.raises(RuntimeError) as excinfo:
        sr.SmartRetrieval()

    message = str(excinfo.value)
    assert "JAI_CTX_EMBED_API_KEY" in message, "the message hides the generic variable"
    assert "NAN_EMBED_API_KEY" in message, "the message hides the legacy fallback"
    assert "NAN_API_KEY" in message


def test_strict_re_raises_a_mid_search_failure_instead_of_returning_the_pool(
    clean_strict_env,
):
    """No silent keyword ordering: the caller learns the arm never ranked."""
    provider = failing_provider(clean_strict_env, ConnectionError("refused"))
    retriever = sr.SmartRetrieval(
        provider=provider, store=EmbeddingStore(cache_path=None), strict=True
    )

    with pytest.raises(ConnectionError):
        retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert retriever.stats()["degraded_count"] == 0, "a raised failure is not a degradation"


def test_strict_re_raises_the_missing_credential_error_of_a_named_provider(
    clean_strict_env,
):
    """A provider built without a key fails on the first call, and strict says so."""
    retriever = sr.SmartRetrieval(
        provider=providers.NaNProvider(),
        store=EmbeddingStore(cache_path=None),
        strict=True,
    )

    with pytest.raises(ValueError) as excinfo:
        retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    message = str(excinfo.value)
    assert "JAI_CTX_EMBED_API_KEY" in message
    assert "NAN_EMBED_API_KEY" in message


def test_strict_does_not_change_a_search_that_can_rank(clean_strict_env):
    """The guard is inert when the semantic path works: same scores, no raise."""
    monkeypatch = clean_strict_env
    provider = providers.NaNProvider()
    monkeypatch.setattr(
        provider,
        "_request",
        lambda *args, **kwargs: {
            "data": [
                {"index": 0, "embedding": [1.0, 0.0]},
                {"index": 1, "embedding": [0.0, 1.0]},
            ]
        },
    )
    retriever = sr.SmartRetrieval(
        provider=provider, store=EmbeddingStore(cache_path=None), strict=True
    )

    results = retriever.smart_search("worktree", keyword_results=list(CANDIDATES))

    assert [result["id"] for result in results] == [1, 2]
    assert all("degraded_reason" not in result for result in results)
    assert retriever.stats()["degraded_count"] == 0
