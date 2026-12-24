"""Flat shim: ``stores`` moved to ``rhizoma.core.stores`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import stores`` /
``from stores import ...`` keeps working, unchanged.
"""

from rhizoma.core import stores as _stores_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_stores_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_stores_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from stores import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "ANN_SIDECAR_FILENAME", "Any", "CACHE_DISABLE_VALUES",
    "DEFAULT_EMBED_ROLE", "Dict", "EMBEDDING_BINARY_ENV",
    "EMBEDDING_BINARY_MAGIC", "EMBEDDING_BINARY_VERSION",
    "EMBED_CACHE_COMPACT_ENTRIES", "EMBED_CACHE_COMPACT_RATIO",
    "EMBED_CACHE_JOURNAL_FROM_ENTRIES", "EMBED_CACHE_JOURNAL_SUFFIX",
    "EMBED_SIDECAR_VERSION", "EMBED_SIDECAR_VERSION_KEY",
    "ENV_FLAG_ON_VALUES", "EmbeddingStore", "List", "Optional", "Path",
    "RERANK_CACHE_FILENAME", "RERANK_CACHE_VERSION", "RerankStore",
    "Tuple", "hashlib", "inspect", "json", "os",
    "resolve_ann_sidecar_path", "resolve_rerank_cache_path", "struct"
]
