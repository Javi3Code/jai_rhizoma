"""Flat shim: ``fusion`` moved to ``rhizoma.core.fusion`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import fusion`` /
``from fusion import ...`` keeps working, unchanged.
"""

from rhizoma.core import fusion as _fusion_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_fusion_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_fusion_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from fusion import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "Any", "ConvexFusion", "DEFAULT_W_KEYWORD", "DEFAULT_W_RERANK",
    "DEFAULT_W_SEMANTIC", "GatedFusion", "KeywordOnlyFusion", "List",
    "LogOddsFusion", "NEUTRAL_SCORE", "RRFFusion", "WeightedFusion",
    "math", "normalize_convex", "normalize_logodds",
    "should_use_semantics"
]
