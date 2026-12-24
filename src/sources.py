"""Flat shim: ``sources`` moved to ``rhizoma.core.sources`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import sources`` /
``from sources import ...`` keeps working, unchanged.
"""

from rhizoma.core import sources as _sources_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_sources_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_sources_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from sources import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "Any", "DEFAULT_EXPANSION_LIMIT", "DEFAULT_EXPANSION_POOL", "Dict",
    "ENGRAM_BOUND_ENV", "EXPANSION_LIMIT_ENV", "EXPANSION_POOL_ENV",
    "EngramSource", "LOCAL_STORE_PATH_ENV", "List", "Mapping",
    "Optional", "TEMPORAL_METADATA_PREFIX", "TemporalFields",
    "Timestamp", "Tuple", "Union", "dataclass", "os", "re",
    "resolve_engram_bound", "resolve_expansion_limit",
    "resolve_expansion_pool", "resolve_local_store_path", "sqlite3"
]
