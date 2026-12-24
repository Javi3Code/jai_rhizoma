"""Flat shim: ``memory_placement_model`` moved to ``rhizoma.memory.memory_placement_model`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import memory_placement_model`` /
``from memory_placement_model import ...`` keeps working, unchanged.
"""

from rhizoma.memory import memory_placement_model as _memory_placement_model_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_memory_placement_model_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_memory_placement_model_impl, _name)

__all__ = list(_memory_placement_model_impl.__all__)
