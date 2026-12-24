"""Flat shim: ``memory_identity`` moved to ``rhizoma.memory.memory_identity`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import memory_identity`` /
``from memory_identity import ...`` keeps working, unchanged.
"""

from rhizoma.memory import memory_identity as _memory_identity_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_memory_identity_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_memory_identity_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from memory_identity import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "Any", "CANONICAL_KEY_CACHE_SIZE", "DEFAULT_MIN_WEIGHT", "Dict", "EntityIdentity",
    "IdentityConflictError", "IdentityGraphPort", "IdentityLayerAdapter", "IdentityRegistry", "Iterable",
    "List", "Optional", "Set", "TYPE_CHECKING", "Tuple",
    "canonical_key", "canonicalize_key", "canonicalize_relation_record", "dataclass", "dataclass_replace",
    "lru_cache", "unicodedata",
]
