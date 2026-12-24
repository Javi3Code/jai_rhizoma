"""Flat shim: ``context_builder`` moved to ``rhizoma.context.context_builder`` (T2/S2, slice 4).

Re-exports the whole module so every existing ``import context_builder`` /
``from context_builder import ...`` keeps working, unchanged.
"""

from rhizoma.context import context_builder as _context_builder_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_context_builder_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_context_builder_impl, _name)

__all__ = list(_context_builder_impl.__all__)