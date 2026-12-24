"""Flat shim: ``local_store`` moved to ``rhizoma.core.local_store`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import local_store`` /
``from local_store import ...`` keeps working, unchanged.
"""

from rhizoma.core import local_store as _local_store_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_local_store_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_local_store_impl, _name)

__all__ = list(_local_store_impl.__all__)
