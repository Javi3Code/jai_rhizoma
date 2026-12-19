"""Legacy shim: ``jai_context_retrieval`` was renamed to ``rhizoma`` in the
Rhizoma rebrand (T1, S4).

This module re-exports the whole facade so every existing
``import jai_context_retrieval`` / ``from jai_context_retrieval import ...``
keeps working, unchanged. New code should import ``rhizoma`` (``Rhizoma`` is an
alias of ``ContextRetrieval``); the class name ``ContextRetrieval`` stays
importable from both modules.
"""

from rhizoma import *  # noqa: F401,F403
from rhizoma import __all__ as _rhizoma_all

__all__ = list(_rhizoma_all)
