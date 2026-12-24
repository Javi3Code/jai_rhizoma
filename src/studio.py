"""Flat shim: ``studio`` moved to ``rhizoma.surfaces.studio`` (T2/S2, slice 4).

Re-exports the whole module so every existing ``import studio`` /
``from studio import ...`` keeps working, unchanged.
"""

from rhizoma.surfaces import studio as _studio_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_studio_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_studio_impl, _name)

__all__ = list(_studio_impl.__all__)