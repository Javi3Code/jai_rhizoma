"""Flat shim: ``metamemory`` moved to ``rhizoma.core.metamemory`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import metamemory`` /
``from metamemory import ...`` keeps working, unchanged.
"""

from rhizoma.core import metamemory as _metamemory_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_metamemory_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_metamemory_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from metamemory import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "Any", "DEFAULT_N_BINS", "Dict", "Iterable", "List", "Mapping",
    "Optional", "RECENCY_EVIDENCE_SATURATION_SECONDS", "SCORE_KEYS",
    "TEMPORAL_VIEW_PREFIX", "Tuple", "annotations",
    "confidence_from_results", "datetime", "expected_calibration_error",
    "math", "reliability_bins", "timezone"
]
