"""Flat shim: ``memory`` moved to ``rhizoma.core.memory`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import memory`` /
``from memory import ...`` keeps working, unchanged.
"""

from rhizoma.core import memory as _memory_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_memory_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_memory_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from memory import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "Any", "Callable", "Clock", "DEFAULT_HALF_LIFE_DAYS", "Dict",
    "Mapping", "MemoryFactors", "Optional", "TEMPORAL_METADATA_PREFIX",
    "Union", "datetime", "math", "time"
]
