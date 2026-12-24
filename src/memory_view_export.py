"""Flat shim: ``memory_view_export`` moved to ``rhizoma.memory.memory_view_export`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import memory_view_export`` /
``from memory_view_export import ...`` keeps working, unchanged.
"""

import sys

from rhizoma.memory import memory_view_export as _memory_view_export_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_memory_view_export_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_memory_view_export_impl, _name)

__all__ = list(_memory_view_export_impl.__all__)

# The moved module ships a CLI; ``python -m memory_view_export`` keeps working
# through the shim (the legacy ``jai_cli`` shim carries the same passthrough).
if __name__ == "__main__":
    sys.exit(main())
