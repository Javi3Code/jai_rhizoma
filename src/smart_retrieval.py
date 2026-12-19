"""Legacy shim: ``smart_retrieval`` was renamed to ``rhizoma_core`` in the
Rhizoma rebrand (T1, S4).

This module re-exports the whole engine so every existing
``import smart_retrieval`` / ``from smart_retrieval import ...`` keeps working,
unchanged. New code should import ``rhizoma_core`` (``RhizomaCore`` is an alias
of ``SmartRetrieval``); the class name ``SmartRetrieval`` stays importable from
both modules.
"""

from rhizoma_core import *  # noqa: F401,F403
from rhizoma_core import __all__ as _rhizoma_core_all

__all__ = list(_rhizoma_core_all)
