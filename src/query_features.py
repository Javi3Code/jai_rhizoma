"""Flat shim: ``query_features`` moved to ``rhizoma.core.query_features`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import query_features`` /
``from query_features import ...`` keeps working, unchanged.
"""

from rhizoma.core import query_features as _query_features_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_query_features_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_query_features_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from query_features import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "ANALYZER_VERSION", "Any", "CANDIDATE_BANDS", "Optional",
    "QUERY_CLASSES", "QueryFeatures", "Tuple", "analyze", "dataclass",
    "normalize_tokens", "re", "unicodedata"
]
