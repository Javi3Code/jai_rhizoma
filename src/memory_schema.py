"""Flat shim: ``memory_schema`` moved to ``rhizoma.memory.memory_schema`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import memory_schema`` /
``from memory_schema import ...`` keeps working, unchanged.
"""

from rhizoma.memory import memory_schema as _memory_schema_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_memory_schema_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_memory_schema_impl, _name)

__all__ = list(_memory_schema_impl.__all__)
