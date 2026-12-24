"""Flat shim: ``memory_migration`` moved to ``rhizoma.memory.memory_migration`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import memory_migration`` /
``from memory_migration import ...`` keeps working, unchanged.
"""

from rhizoma.memory import memory_migration as _memory_migration_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_memory_migration_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_memory_migration_impl, _name)

__all__ = list(_memory_migration_impl.__all__)
