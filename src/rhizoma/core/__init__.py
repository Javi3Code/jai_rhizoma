"""``rhizoma.core`` — the retrieval engine (T2/S2, slice 2).

The 20 core retrieval-engine modules moved here from the flat ``src/``
layout; a flat shim module stays at each old path (the legacy-shim
pattern) so every existing ``import <name>`` surface keeps working.

This ``__init__`` is deliberately a minimal namespace: the package
re-exports nothing itself, so importing one member (e.g.
``rhizoma.core.ann_index``) never loads the other nineteen — the
lazy-import hygiene the opt-in hosts (the keyword index, the ANN
index) rely on. Consumers import the member module directly
(``from rhizoma.core.candidate_store import ...``) or the flat shim.
"""