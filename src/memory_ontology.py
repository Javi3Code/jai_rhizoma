"""Flat shim: ``memory_ontology`` moved to ``rhizoma.memory.memory_ontology`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import memory_ontology`` /
``from memory_ontology import ...`` keeps working, unchanged.
"""

from rhizoma.memory import memory_ontology as _memory_ontology_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_memory_ontology_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_memory_ontology_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from memory_ontology import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "ConceptType", "Dict", "FrozenSet", "Iterable", "List",
    "Mapping", "MappingProxyType", "OntologyLayerAdapter", "OntologySchema", "OntologyValidationError",
    "Optional", "RelationPredicate", "RelationRecord", "Set", "TYPE_CHECKING",
    "Tuple", "build_relation_record", "dataclass", "json", "read_relation_record",
]
