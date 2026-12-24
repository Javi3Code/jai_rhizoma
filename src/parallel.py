"""Flat shim: ``parallel`` moved to ``rhizoma.core.parallel`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import parallel`` /
``from parallel import ...`` keeps working, unchanged.
"""

from rhizoma.core import parallel as _parallel_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_parallel_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_parallel_impl, _name)

__all__ = list(_parallel_impl.__all__)
