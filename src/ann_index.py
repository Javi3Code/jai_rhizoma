"""Flat shim: ``ann_index`` moved to ``rhizoma.core.ann_index`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import ann_index`` /
``from ann_index import ...`` keeps working, unchanged.
"""

from rhizoma.core import ann_index as _ann_index_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_ann_index_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_ann_index_impl, _name)

__all__ = list(_ann_index_impl.__all__)
