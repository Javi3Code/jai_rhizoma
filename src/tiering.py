"""Flat shim: ``tiering`` moved to ``rhizoma.core.tiering`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import tiering`` /
``from tiering import ...`` keeps working, unchanged.
"""

from rhizoma.core import tiering as _tiering_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_tiering_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_tiering_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from tiering import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "List", "heapq", "math", "tiers"
]
