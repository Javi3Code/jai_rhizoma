"""Flat shim: ``memory_placement`` moved to ``rhizoma.memory.memory_placement`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import memory_placement`` /
``from memory_placement import ...`` keeps working, unchanged.
"""

from rhizoma.memory import memory_placement as _memory_placement_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_memory_placement_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_memory_placement_impl, _name)

__all__ = list(_memory_placement_impl.__all__)
