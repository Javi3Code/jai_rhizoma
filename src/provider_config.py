"""Provider-neutral configuration for context retrieval (T1, S3/S4/S5).

Nothing here is tied to one vendor. Embeddings and rerank are two *capabilities*
that each resolve their own endpoint, credential and model, so either half can
be served by any OpenAI-compatible endpoint: a local server, a metered cluster,
a hosted API. The model ids are whatever the endpoint was configured with --
nothing in this module knows which models exist.

The names are ``RHIZOMA_*``, the head of the chain since the Rhizoma rebrand
(T1). The generic ``JAI_CTX_*`` names and the legacy ``NAN_*`` names stay
honoured, field by field, because an install that already works must keep
resolving byte-identically after the rename (S4 outranks everything else in
this task). The chain, first match wins:

    explicit constructor argument  >  ``RHIZOMA_*``  >  ``JAI_CTX_*``  >  legacy ``NAN_*``  >  default

Every default below reproduces the value the modules carried before this file
existed, so an empty environment resolves to the shipped configuration.

One explicit guard rides on top of the resolution: ``RHIZOMA_LOCAL_ONLY``
(local-only mode, S9) makes ``resolve_provider_config`` refuse any configured
embed/rerank endpoint that is not loopback, and any capability that carries a
credential on the unconfigured remote default, so queries and documents cannot
reach an external service while the guard is on. Off by default.

The same refusal is available at the construction boundary (T12):
``enforce_local_only`` validates a directly built ``ProviderConfig`` -- an
injected client included -- before any client can make a network call, and the
generic OpenAI client's base URL is covered by the same rule in ``providers``.

Two rules this file exists to keep in one place:

* a credential is never rendered -- ``__repr__`` and ``redacted()`` mask it, and
  no fingerprint includes one, because a cache file or a log line outlives the
  process that wrote it;
* a blank variable is "not set", never "set to nothing". A value typed at a
  prompt as ``RHIZOMA_TIMEOUT=`` must fall through to the next link of the chain
  instead of sending an empty endpoint or an unparsable number.

Stdlib only, and no import of ``providers``: that module imports this one.
"""

import os
from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

DEFAULT_BASE_URL = "https://api.nan.builders/v1"
DEFAULT_EMBED_MODEL = "qwen3-embedding"
DEFAULT_RERANK_MODEL = "rerank"
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_RETRY_WAIT = 5.0
DEFAULT_PROVIDER = "auto"

# What a rendered credential is replaced with. Three asterisks, not the value's
# shape: even the length of a key is a fact about it.
MASKED_VALUE = "***"

# ``explicit`` may carry this pseudo-field: one credential for *both*
# capabilities, which each of them uses unless it states its own. It is the
# ``NaNProvider(api_key=...)`` argument, and it stays a shared key because that
# is what a single-key caller has always meant -- making it embed-only silently
# produced a provider that is selected and then fails on the first rerank.
SHARED_API_KEY_FIELD = "api_key"

# One chain per setting, most specific first. Order is the contract: a deployment
# that names ``RHIZOMA_EMBED_MODEL`` must not be overridden by a stale
# ``JAI_CTX_EMBED_MODEL`` or ``NAN_EMBED_MODEL`` left in the same environment,
# and a capability-specific variable always beats the shared one.
EMBED_BASE_URL_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_EMBED_BASE_URL",
    "JAI_CTX_EMBED_BASE_URL",
    "NAN_EMBED_BASE_URL",
    "NAN_BASE_URL",
)
EMBED_API_KEY_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_EMBED_API_KEY",
    "JAI_CTX_EMBED_API_KEY",
    "NAN_EMBED_API_KEY",
    "NAN_API_KEY",
)
EMBED_MODEL_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_EMBED_MODEL",
    "JAI_CTX_EMBED_MODEL",
    "NAN_EMBED_MODEL",
)
RERANK_BASE_URL_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_RERANK_BASE_URL",
    "JAI_CTX_RERANK_BASE_URL",
    "NAN_RERANK_BASE_URL",
    "NAN_BASE_URL",
)
RERANK_API_KEY_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_RERANK_API_KEY",
    "JAI_CTX_RERANK_API_KEY",
    "NAN_RERANK_API_KEY",
    "NAN_API_KEY",
)
RERANK_MODEL_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_RERANK_MODEL",
    "JAI_CTX_RERANK_MODEL",
    "NAN_RERANK_MODEL",
)
TIMEOUT_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_TIMEOUT",
    "JAI_CTX_TIMEOUT",
    "NAN_TIMEOUT",
)
MAX_RETRIES_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_MAX_RETRIES",
    "JAI_CTX_MAX_RETRIES",
    "NAN_MAX_RETRIES",
)
MAX_RETRY_WAIT_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_MAX_RETRY_WAIT",
    "JAI_CTX_MAX_RETRY_WAIT",
    "NAN_MAX_RETRY_WAIT",
)
PROVIDER_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_PROVIDER",
    "JAI_CTX_PROVIDER",
    "NAN_PROVIDER",
)
STRICT_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_STRICT",
    "JAI_CTX_STRICT",
    "NAN_STRICT",
)

# The local-only guard (S9): the Rhizoma head with the legacy ``JAI_CTX_*``
# spelling as the fallback -- it is not a new setting, so an existing install
# keeps its guard through the rename (S4).
LOCAL_ONLY_ENV = "RHIZOMA_LOCAL_ONLY"
LOCAL_ONLY_CHAIN: Tuple[str, ...] = (LOCAL_ONLY_ENV, "JAI_CTX_LOCAL_ONLY")

# The spellings that turn the guard on. Anything else -- unset, blank, ``0``,
# ``false``, a typo -- is off without raising, the same asymmetry strict mode
# uses: an interactive or MCP caller must not break on a mistyped variable.
LOCAL_ONLY_TRUTHY = frozenset({"1", "true", "yes", "on"})

# The only hosts local-only mode accepts. ``::1`` covers the bracketed IPv6
# form because ``urlparse`` reports the hostname without brackets.
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

# Per capability: the resolved field, its variable chain and its credential
# field, in the order the guard checks them.
LOCAL_ONLY_CAPABILITIES: Tuple[Tuple[str, str, Tuple[str, ...], str], ...] = (
    ("embed", "embed_base_url", EMBED_BASE_URL_CHAIN, "embed_api_key"),
    ("rerank", "rerank_base_url", RERANK_BASE_URL_CHAIN, "rerank_api_key"),
)

# The variables an operator is told to set when a capability has no credential.
# Named per capability because the two are resolved independently: telling
# someone to set the embed key when the rerank key is what is missing costs a
# round trip.
CAPABILITY_KEY_CHAINS: Dict[str, Tuple[str, ...]] = {
    "embed": EMBED_API_KEY_CHAIN,
    "rerank": RERANK_API_KEY_CHAIN,
}

# ``auto`` is not a factory: it means "let the retriever pick". These names are
# what the transport accepts today and must keep accepting; the registry below is
# where the factories live.
AUTO_PROVIDER = DEFAULT_PROVIDER
BUILTIN_PROVIDER_NAMES: Tuple[str, ...] = (
    AUTO_PROVIDER,
    "nan",
    "keyword",
    "openai",
)

# name -> factory. ``providers.py`` registers the three shipped factories under
# the names callers already ask for; anything else may add its own without this
# module importing it.
PROVIDER_REGISTRY: Dict[str, Callable[..., Any]] = {}

# The fields that hold a credential, in one place, so a new capability cannot
# forget one: masking and the redacted form read this, never a hand-written list.
MASKED_FIELDS: Tuple[str, ...] = ("embed_api_key", "rerank_api_key")


@dataclass
class ProviderConfig:
    """One resolved configuration, for both capabilities.

    The fields are exactly the knobs the provider layer reads: an endpoint,
    credential and model per capability, plus the client-wide retry policy. The
    defaults are the shipped configuration, so ``ProviderConfig()`` is a usable
    object and never a half-configured one.

    Rendering is the redacted form: ``repr(config)``, ``str(config)`` and
    ``config.redacted()`` all mask every credential, which is what makes this
    object safe to log, and ``None`` stays ``None`` so "unset" is still
    distinguishable from "set, and therefore masked".
    """

    embed_base_url: str = DEFAULT_BASE_URL
    embed_api_key: Optional[str] = None
    embed_model: str = DEFAULT_EMBED_MODEL
    rerank_base_url: str = DEFAULT_BASE_URL
    rerank_api_key: Optional[str] = None
    rerank_model: str = DEFAULT_RERANK_MODEL
    timeout: float = DEFAULT_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES
    max_retry_wait: float = DEFAULT_MAX_RETRY_WAIT

    def redacted(self) -> Dict[str, Any]:
        """This config as a plain dict, every credential replaced or ``None``."""
        rendered: Dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in MASKED_FIELDS and value is not None:
                rendered[field.name] = MASKED_VALUE
            else:
                rendered[field.name] = value
        return rendered

    def __repr__(self) -> str:
        """The redacted form. There is no rendering that prints a key."""
        fields = ", ".join(
            f"{name}={value!r}" for name, value in self.redacted().items()
        )
        return f"ProviderConfig({fields})"


def _source(environ: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    """The mapping to read: the caller's, or the process environment."""
    return os.environ if environ is None else environ


def _first_set(
    source: Mapping[str, str],
    chain: Tuple[str, ...],
    default: Optional[str] = None,
) -> Optional[str]:
    """The first non-blank value of *chain*, or *default*.

    Blank is absent: ``""`` and whitespace-only mean "not configured here", so the
    next, more general variable decides. That is what keeps a shell that exports
    an empty variable from silently resolving to an empty endpoint.
    """
    for name in chain:
        raw = source.get(name)
        if raw is None:
            continue
        value = str(raw).strip()
        if value:
            return value
    return default


def _first_set_name(source: Mapping[str, str], chain: Tuple[str, ...]) -> Optional[str]:
    """Which variable of *chain* a value came from: the one to fix on a typo."""
    for name in chain:
        raw = source.get(name)
        if raw is not None and str(raw).strip():
            return name
    return None


def _number(
    source: Mapping[str, str],
    chain: Tuple[str, ...],
    default: Any,
    parse: Callable[[str], Any],
    kind: str,
) -> Any:
    """Parse a numeric setting, naming the variable that has to be fixed."""
    raw = _first_set(source, chain)
    if raw is None:
        return default
    try:
        return parse(raw)
    except (TypeError, ValueError):
        name = _first_set_name(source, chain) or chain[0]
        raise ValueError(f"{name} must be {kind}, got {raw!r}") from None


def _as_float(source: Mapping[str, str], chain: Tuple[str, ...], default: float) -> float:
    return _number(source, chain, default, float, "a number")


def _as_int(source: Mapping[str, str], chain: Tuple[str, ...], default: int) -> int:
    return _number(source, chain, default, int, "an integer")


def stated_fields(explicit: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The fields the caller actually stated, in ``explicit``'s own vocabulary.

    ``None`` is an omitted argument, and a blank or whitespace-only *string* is the
    same non-statement: ``NaNProvider(api_key=os.environ.get(...))`` is a one-line
    idiom whose value is legitimately empty when nothing is configured, and reading
    that empty text as a credential turned the semantic layer off without a word.
    A number is never blank, so ``0`` and ``0.0`` stay stated values.
    """
    stated: Dict[str, Any] = {}
    for name, value in (explicit or {}).items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        stated[name] = value
    return stated


def resolve_provider_config(
    environ: Optional[Mapping[str, str]] = None,
    explicit: Optional[Mapping[str, Any]] = None,
) -> ProviderConfig:
    """Resolve both capabilities from *explicit*, the environment and defaults.

    *explicit* is keyed by ``ProviderConfig`` field name, plus the shared
    ``api_key`` pseudo-field: one credential for both capabilities, overridden per
    side by ``embed_api_key`` / ``rerank_api_key`` when the caller states them. A
    field whose value is ``None``, blank or whitespace-only is *not stated* and
    falls through, because that is what an omitted or unset constructor argument
    looks like.
    """
    source = _source(environ)
    given = stated_fields(explicit)
    shared_key = given.get(SHARED_API_KEY_FIELD)

    def text(field: str, chain: Tuple[str, ...], default: str) -> str:
        """An endpoint is normalised once, so the fingerprint cannot grow a slash."""
        if field in given:
            value = str(given[field])
        else:
            value = _first_set(source, chain, default) or default
        return value.rstrip("/") if field.endswith("_base_url") else value

    def credential(field: str, chain: Tuple[str, ...]) -> Optional[str]:
        """Per side: an explicit key, then the shared explicit key, then the env."""
        if field in given:
            return str(given[field])
        if shared_key is not None:
            return str(shared_key)
        return _first_set(source, chain)

    timeout = (
        float(given["timeout"])
        if given.get("timeout") is not None
        else _as_float(source, TIMEOUT_CHAIN, DEFAULT_TIMEOUT)
    )
    max_retries = (
        int(given["max_retries"])
        if given.get("max_retries") is not None
        else _as_int(source, MAX_RETRIES_CHAIN, DEFAULT_MAX_RETRIES)
    )
    max_retry_wait = (
        float(given["max_retry_wait"])
        if given.get("max_retry_wait") is not None
        else _as_float(source, MAX_RETRY_WAIT_CHAIN, DEFAULT_MAX_RETRY_WAIT)
    )
    config = ProviderConfig(
        embed_base_url=text("embed_base_url", EMBED_BASE_URL_CHAIN, DEFAULT_BASE_URL),
        embed_api_key=credential("embed_api_key", EMBED_API_KEY_CHAIN),
        embed_model=text("embed_model", EMBED_MODEL_CHAIN, DEFAULT_EMBED_MODEL),
        rerank_base_url=text(
            "rerank_base_url", RERANK_BASE_URL_CHAIN, DEFAULT_BASE_URL
        ),
        rerank_api_key=credential("rerank_api_key", RERANK_API_KEY_CHAIN),
        rerank_model=text("rerank_model", RERANK_MODEL_CHAIN, DEFAULT_RERANK_MODEL),
        timeout=timeout,
        max_retries=max_retries,
        max_retry_wait=max_retry_wait,
    )
    # The local-only guard (S9) validates the resolved endpoints here, so every
    # client build path that resolves a configuration -- ``NaNProvider()`` among
    # them -- is checked before any network call can be made. Off by default:
    # this is an explicit guard, not a new default (see ``resolve_local_only``).
    if resolve_local_only(source):
        _enforce_local_only(config, given, source)
    return config


def register_provider(
    name: str, factory: Callable[..., Any], replace: bool = False
) -> Callable[..., Any]:
    """Register *factory* under *name* and return it.

    A name that already exists raises unless *replace* is true: two factories
    under one name means the provider a run actually used depends on import
    order, which is not a decision anyone can audit afterwards.
    """
    key = str(name or "").strip()
    if not key:
        raise ValueError("a provider name cannot be blank")
    if key == AUTO_PROVIDER:
        raise ValueError(
            f"{AUTO_PROVIDER!r} is the 'choose for me' name, not a provider; "
            "register the concrete provider it should pick"
        )
    if key in PROVIDER_REGISTRY and not replace:
        raise ValueError(
            f"provider {key!r} is already registered; pass replace=True to replace it"
        )
    PROVIDER_REGISTRY[key] = factory
    return factory


def known_provider_names() -> Tuple[str, ...]:
    """Every name a configuration may ask for, sorted."""
    return tuple(sorted({AUTO_PROVIDER, *BUILTIN_PROVIDER_NAMES, *PROVIDER_REGISTRY}))


def resolve_provider_name(environ: Optional[Mapping[str, str]] = None) -> str:
    """Which provider to build: ``RHIZOMA_PROVIDER``, ``JAI_CTX_PROVIDER``,
    ``NAN_PROVIDER``, ``auto``.

    An unknown name raises instead of falling back to ``auto``: a typo that
    silently chooses a different provider makes the setting a lie and the run
    unreproducible. ``auto`` (the default) keeps the existing selection rule.
    """
    source = _source(environ)
    name = _first_set(source, PROVIDER_CHAIN, DEFAULT_PROVIDER) or DEFAULT_PROVIDER
    name = name.strip()
    known = known_provider_names()
    if name not in known:
        raise ValueError(
            f"unknown provider {name!r}; expected one of {', '.join(known)}"
        )
    return name


def resolve_strict_mode(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether a missing semantic provider is an error instead of a degradation.

    Only the literal ``1`` (surrounding whitespace ignored) turns it on, and every
    other value -- unset, blank, ``0``, ``true``, a typo -- is off without
    raising. The asymmetry is deliberate: this guard exists for measurement runs,
    and the interactive path it must never break is the one a mistyped variable
    would break. ``RHIZOMA_STRICT`` wins over ``JAI_CTX_STRICT``, which wins over
    ``NAN_STRICT``.
    """
    source = _source(environ)
    return (_first_set(source, STRICT_CHAIN) or "").strip() == "1"


def is_local_endpoint(url: str) -> bool:
    """Whether *url* names a loopback endpoint: ``localhost``, ``127.0.0.1`` or ``::1``.

    The classifier for local-only mode (S9), and deliberately narrow: it is true
    only for those three hosts -- the bracketed IPv6 form included, because
    ``urlparse`` reports ``[::1]`` as ``::1`` -- and false for everything else,
    including empty and relative values, malformed URLs and hosts that merely
    look like loopback (``localhost.evil.example``, ``127.0.0.2``, ``0.0.0.0``).
    A URL that cannot be parsed is not a local endpoint.
    """
    if not url:
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    host = parsed.hostname
    return host is not None and host in LOOPBACK_HOSTS


def resolve_local_only(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether local-only mode is on: ``RHIZOMA_LOCAL_ONLY`` (or the legacy
    ``JAI_CTX_LOCAL_ONLY``), truthy or not.

    ``1``, ``true``, ``yes`` and ``on`` turn it on, in any case and with
    surrounding whitespace ignored; every other value is off without raising.
    Off is the default and stays the default: the guard is an explicit choice
    (S9), never a new configuration an install inherits.
    """
    source = _source(environ)
    raw = _first_set(source, LOCAL_ONLY_CHAIN)
    if raw is None:
        return False
    return raw.strip().lower() in LOCAL_ONLY_TRUTHY


def local_only_rejection(
    capability: str,
    field: str,
    url: str,
    origin: str,
    setting: str,
) -> str:
    """One local-only rejection, in the single error style the guard uses.

    Names the capability, the field, the offending URL, where the value came
    from and the variable to set -- the same sentence every guard path raises,
    so a fix reads the same whether it came from a resolution error, a
    directly built config or the generic OpenAI client's constructor.
    """
    return (
        f"local-only mode ({LOCAL_ONLY_ENV}) requires a loopback endpoint "
        f"for {capability}: {field} is {url!r} ({origin}); local-only mode "
        "accepts only localhost, 127.0.0.1 or ::1. Set "
        f"{setting} to a loopback endpoint, or unset {LOCAL_ONLY_ENV}."
    )


def _enforce_local_only(
    config: "ProviderConfig",
    given: Mapping[str, Any],
    source: Mapping[str, str],
) -> None:
    """Refuse any capability whose endpoint is not loopback, while the guard is on.

    Two configurations are refused, and one is not:

    * a *configured* URL (explicit argument or a variable of the capability's
      chain) that is not loopback -- the setting to fix is named in the error;
    * a capability with a credential but no configured URL, which resolves to
      the shipped remote default: that is the path where queries would still
      slip off-machine, so it is refused too, naming the variable to set;
    * a capability with no credential and no configured URL is *not* refused:
      nothing would send anywhere, and the keyword fallback must stay available
      with an unconfigured remote default (S5).
    """
    violations = []
    for capability, field, chain, key_field in LOCAL_ONLY_CAPABILITIES:
        url = getattr(config, field)
        if is_local_endpoint(url):
            continue
        origin: Optional[str] = None
        if field in given:
            origin = f"stated explicitly as {field}"
        else:
            name = _first_set_name(source, chain)
            if name is not None:
                origin = f"set by {name}"
        if origin is None and getattr(config, key_field) is None:
            continue
        if origin is None:
            origin = "the unconfigured default while the capability has a credential"
        violations.append(
            local_only_rejection(capability, field, url, origin, chain[0])
        )
    if violations:
        raise ValueError(" ".join(violations))


def enforce_local_only(
    config: "ProviderConfig",
    environ: Optional[Mapping[str, str]] = None,
) -> None:
    """Refuse a directly built *config* whose endpoints are not loopback.

    The construction boundary (T12): a ``ProviderConfig`` built by hand and
    injected -- ``NaNProvider(config=ProviderConfig(...))`` among them -- never
    passes through ``resolve_provider_config``'s guard, so a remote endpoint
    stated there would bypass local-only mode entirely. Every client build path
    that accepts a config object runs it through here before the client can be
    used, so no injected configuration can reach a non-loopback endpoint while
    the guard is on.

    The rule is the resolution guard's, per capability: a loopback endpoint is
    accepted; a URL that is not the shipped remote default is refused, whether
    or not it carries a credential, because the URL is stated; a capability
    left on the unconfigured remote default *without* a credential is not
    refused -- nothing would send anywhere, and the keyword fallback must stay
    available (S5). With the guard off this is a no-op: nothing is normalised,
    the config is left untouched.
    """
    if not resolve_local_only(environ):
        return
    violations: List[str] = []
    for capability, field, chain, key_field in LOCAL_ONLY_CAPABILITIES:
        url = getattr(config, field)
        if is_local_endpoint(url):
            continue
        if url == DEFAULT_BASE_URL and getattr(config, key_field) is None:
            continue
        violations.append(
            local_only_rejection(
                capability, field, url, "stated in the ProviderConfig", chain[0]
            )
        )
    if violations:
        raise ValueError(" ".join(violations))


def missing_credential_message(capability: str) -> str:
    """The error for a capability that has no credential, naming what to set.

    Both families are named in the order they are resolved: the generic variable
    first, because it is the one to set from now on, then the legacy pair that
    still works. Nothing here quotes a value.
    """
    chain = CAPABILITY_KEY_CHAINS.get(capability)
    if chain is None:
        raise ValueError(
            f"unknown capability {capability!r}; expected "
            + ", ".join(sorted(CAPABILITY_KEY_CHAINS))
        )
    generic, *legacy = chain
    return (
        f"no credential for {capability}: set {generic} "
        f"(legacy: {' or '.join(legacy)})"
    )


def missing_semantic_provider_message(environ: Optional[Mapping[str, str]] = None) -> str:
    """Why there is no semantic provider, and what to set to get one.

    Reads the resolution rather than restating it, so the variable it names is the
    one this environment would actually have consulted.
    """
    source = _source(environ)
    chain = CAPABILITY_KEY_CHAINS["embed"]
    generic, *legacy = chain
    named = " or ".join((generic, *legacy))
    return (
        f"no semantic provider available: set {named} so embeddings can rank. "
        "Without a credential the retriever would return the keyword-ordered pool "
        "instead of a ranking, which is why strict mode refuses to continue "
        "(RHIZOMA_STRICT=1, legacy JAI_CTX_STRICT=1 / NAN_STRICT=1)."
    )
