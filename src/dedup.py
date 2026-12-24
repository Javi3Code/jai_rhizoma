"""Flat shim: ``dedup`` moved to ``rhizoma.core.dedup`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import dedup`` /
``from dedup import ...`` keeps working, unchanged.
"""

from rhizoma.core import dedup as _dedup_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_dedup_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_dedup_impl, _name)

__all__ = list(_dedup_impl.__all__)
