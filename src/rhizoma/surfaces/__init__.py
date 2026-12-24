"""``rhizoma.surfaces`` — the product surfaces (T2/S2, slice 4).

The three surface modules moved here from the flat ``src/`` layout; a flat
shim module stays at each old path (the legacy-shim pattern) so every
existing ``import <name>`` surface keeps working.

This ``__init__`` is deliberately a minimal namespace: the package
re-exports nothing itself, so importing one member (e.g.
``rhizoma.surfaces.studio``) never loads the other two — the lazy-import
hygiene the opt-in surfaces rely on (the studio server and the MCP
guardrail stay off the default retrieval path). Consumers import the member
module directly (``from rhizoma.surfaces.studio import ...``) or the flat
shim.
"""