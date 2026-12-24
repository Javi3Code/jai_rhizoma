"""Flat shim: ``provider_config`` moved to ``rhizoma.core.provider_config`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import provider_config`` /
``from provider_config import ...`` keeps working, unchanged.
"""

from rhizoma.core import provider_config as _provider_config_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_provider_config_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_provider_config_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from provider_config import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "AUTO_PROVIDER", "Any", "BUILTIN_PROVIDER_NAMES",
    "CAPABILITY_KEY_CHAINS", "Callable", "DEFAULT_BASE_URL",
    "DEFAULT_EMBED_MODEL", "DEFAULT_MAX_RETRIES",
    "DEFAULT_MAX_RETRY_WAIT", "DEFAULT_PROVIDER",
    "DEFAULT_RERANK_MODEL", "DEFAULT_TIMEOUT", "Dict",
    "EMBED_API_KEY_CHAIN", "EMBED_BASE_URL_CHAIN", "EMBED_MODEL_CHAIN",
    "LOCAL_ONLY_CAPABILITIES", "LOCAL_ONLY_CHAIN", "LOCAL_ONLY_ENV",
    "LOCAL_ONLY_TRUTHY", "LOOPBACK_HOSTS", "List", "MASKED_FIELDS",
    "MASKED_VALUE", "MAX_RETRIES_CHAIN", "MAX_RETRY_WAIT_CHAIN",
    "Mapping", "Optional", "PROVIDER_CHAIN", "PROVIDER_REGISTRY",
    "ProviderConfig", "RERANK_API_KEY_CHAIN", "RERANK_BASE_URL_CHAIN",
    "RERANK_MODEL_CHAIN", "SHARED_API_KEY_FIELD", "STRICT_CHAIN",
    "TIMEOUT_CHAIN", "Tuple", "dataclass", "enforce_local_only",
    "fields", "is_local_endpoint", "known_provider_names",
    "local_only_rejection", "missing_credential_message",
    "missing_semantic_provider_message", "os", "register_provider",
    "resolve_local_only", "resolve_provider_config",
    "resolve_provider_name", "resolve_strict_mode", "stated_fields",
    "urlparse"
]
