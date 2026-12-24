"""Flat shim: ``contradiction`` moved to ``rhizoma.memory.contradiction`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import contradiction`` /
``from contradiction import ...`` keeps working, unchanged.
"""

from rhizoma.memory import contradiction as _contradiction_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_contradiction_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_contradiction_impl, _name)

__all__ = list(_contradiction_impl.__all__)
