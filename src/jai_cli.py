"""Legacy shim: ``jai_cli`` was renamed to ``rhizoma_cli`` in the Rhizoma
rebrand (T1, S4).

This module re-exports the whole CLI so every existing ``import jai_cli`` /
``python -m jai_cli`` keeps working, unchanged. New code should import
``rhizoma_cli``; the ``jai-ctx`` console script is a legacy alias of the same
``rhiz`` entry point (both point at ``rhizoma_cli:main``).
"""

import sys

from rhizoma_cli import *  # noqa: F401,F403

if __name__ == "__main__":
    sys.exit(main())
