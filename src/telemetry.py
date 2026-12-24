"""Flat shim: ``telemetry`` moved to ``rhizoma.surfaces.telemetry`` (T2/S2, slice 4).

Re-exports the whole module so every existing ``import telemetry`` /
``from telemetry import ...`` keeps working, unchanged.
"""

from rhizoma.surfaces import telemetry as _telemetry_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_telemetry_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_telemetry_impl, _name)

__all__ = list(_telemetry_impl.__all__)