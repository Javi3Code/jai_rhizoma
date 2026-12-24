"""Flat shim: ``late_interaction`` moved to ``rhizoma.core.late_interaction`` (T2/S2, slice 2).

Re-exports the whole module so every existing ``import late_interaction`` /
``from late_interaction import ...`` keeps working, unchanged.
"""

from rhizoma.core import late_interaction as _late_interaction_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_late_interaction_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_late_interaction_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from late_interaction import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "Any", "DEFAULT_RERANKER", "Dict", "FINGERPRINT_SUFFIX",
    "LateInteractionReranker", "List", "Mapping", "Optional",
    "Protocol", "RERANKER_CHOICES", "RERANKER_ENV", "STRATEGY_NAME",
    "Sequence", "TokenEmbeddingProvider", "Tuple", "inspect", "math",
    "maxsim", "maxsim_scores", "normalize_reranker", "resolve_reranker",
    "runtime_checkable", "supports_token_vectors"
]
