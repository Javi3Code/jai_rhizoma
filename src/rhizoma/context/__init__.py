"""``rhizoma.context`` — context assembly and compaction (T2/S2, slice 4).

The three context modules moved here from the flat ``src/`` layout; a flat
shim module stays at each old path (the legacy-shim pattern) so every
existing ``import <name>`` surface keeps working.

This ``__init__`` is deliberately a minimal namespace: the package
re-exports nothing itself, so importing one member (e.g.
``rhizoma.context.context_builder``) never loads the other two — the
lazy-import hygiene the opt-in hosts rely on. Consumers import the member
module directly (``from rhizoma.context.context_builder import ...``) or the
flat shim.
"""