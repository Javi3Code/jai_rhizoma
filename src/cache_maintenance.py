"""Flat shim: ``cache_maintenance`` moved to ``rhizoma.memory.cache_maintenance`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import cache_maintenance`` /
``from cache_maintenance import ...`` keeps working, unchanged.
"""

from rhizoma.memory import cache_maintenance as _cache_maintenance_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_cache_maintenance_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_cache_maintenance_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from cache_maintenance import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "Any", "CacheMaintenanceError", "CacheReport", "CacheStats", "CompactReport",
    "Dict", "EMBED_CACHE_JOURNAL_SUFFIX", "EMBED_SIDECAR_VERSION_KEY", "List", "Optional",
    "Path", "ResetReport", "Tuple", "annotations", "argparse",
    "asdict", "cache_stats", "compact_cache", "dataclass", "hashlib",
    "json", "main", "os", "reset_cache", "sys",
    "verify_cache",
]

# The moved module ships a CLI; ``python -m cache_maintenance`` keeps working
# through the shim (the legacy ``jai_cli`` shim carries the same passthrough).
if __name__ == "__main__":
    sys.exit(main())
