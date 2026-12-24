"""``rhizoma.memory`` — the memory OS (T2/S2, slice 3).

The 23 memory-OS modules moved here from the flat ``src/`` layout; a flat
shim module stays at each old path (the legacy-shim pattern) so every
existing ``import <name>`` surface keeps working.

This ``__init__`` is deliberately a minimal namespace: the package
re-exports nothing itself, so importing one member (e.g.
``rhizoma.memory.memory_stack``) never loads the other twenty-two — the
lazy-import hygiene the inert modules (backup, transactive, cache
maintenance, scope guard, envelope) rely on. Consumers import the member
module directly (``from rhizoma.memory.memory_stack import ...``) or the
flat shim.
"""