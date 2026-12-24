"""Flat shim: ``providers`` moved to ``rhizoma.core.providers`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import providers`` /
``from providers import ...`` keeps working, unchanged.
"""

from rhizoma.core import providers as _providers_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_providers_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_providers_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from providers import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "ABC", "Any", "DEFAULT_EMBED_WORKERS", "Dict", "EMBED_CHUNK_SIZE",
    "EMBED_INSTRUCTION_ENV", "EMBED_MAX_CHARS_ENV",
    "EMBED_PARALLEL_ENV", "EMBED_QUERY_INSTRUCTION_FORMAT",
    "EMBED_ROLES", "KeywordProvider", "List", "Mapping", "NaNProvider",
    "OPENAI_API_KEY_ENV", "OPENAI_BASE_URL_ENV",
    "OPENAI_DEFAULT_BASE_URL", "OpenAIProvider", "Optional", "Provider",
    "ProviderConfig", "SHARED_API_KEY_FIELD", "ThreadPoolExecutor",
    "abstractmethod", "apply_embed_instruction", "enforce_local_only",
    "is_local_endpoint", "json", "local_only_rejection",
    "missing_credential_message", "normalize_embed_parallel", "os",
    "register_provider", "resolve_embed_instruction",
    "resolve_embed_max_chars", "resolve_embed_parallel",
    "resolve_local_only", "resolve_provider_config", "time",
    "truncate_for_embedding", "urllib", "warnings"
]
