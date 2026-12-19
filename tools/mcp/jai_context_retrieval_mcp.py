"""Legacy shim: ``jai_context_retrieval_mcp`` was renamed to ``rhizoma_mcp``
in the Rhizoma rebrand (T1, S4).

Installed extension copies still spawn this path until the migration (T7);
this shim re-exports the renamed server so the six published tool names and
the whole stdio transport keep working unchanged. New code should import
``rhizoma_mcp``.
"""

from rhizoma_mcp import *  # noqa: F401,F403
from rhizoma_mcp import main  # noqa: F401

if __name__ == "__main__":
    main()
