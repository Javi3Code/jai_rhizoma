"""Flat shim: ``candidate_store`` moved to ``rhizoma.core.candidate_store`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import candidate_store`` /
``from candidate_store import ...`` keeps working, unchanged.
"""

from rhizoma.core import candidate_store as _candidate_store_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_candidate_store_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_candidate_store_impl, _name)

__all__ = list(_candidate_store_impl.__all__)
