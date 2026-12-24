"""Flat shim: ``context_compaction`` moved to ``rhizoma.context.context_compaction`` (T2/S2, slice 4).

Re-exports the whole module so every existing ``import context_compaction`` /
``from context_compaction import ...`` keeps working, unchanged.
"""

from rhizoma.context import context_compaction as _context_compaction_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_context_compaction_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_context_compaction_impl, _name)

__all__ = list(_context_compaction_impl.__all__)