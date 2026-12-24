"""Rhizoma package: the public facade, re-exported.

Package architecture (odd/tasks/comment-quality-and-package-architecture.md,
T2/S2, slice 1): the flat ``rhizoma.py`` facade moved to ``rhizoma/facade.py``
and this ``__init__`` re-exports its whole public surface, so ``import
rhizoma`` / ``from rhizoma import ContextRetrieval`` keep working exactly as
the flat module did. The re-export shape mirrors the legacy-shim pattern
(``smart_retrieval``): ``import *`` plus an explicit ``__all__`` copy.
"""

from rhizoma.facade import *  # noqa: F401,F403
from rhizoma.facade import __all__ as _facade_all

__all__ = list(_facade_all)