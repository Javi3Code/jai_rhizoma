"""Flat shim: ``memory_stack`` moved to ``rhizoma.memory.memory_stack`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import memory_stack`` /
``from memory_stack import ...`` keeps working, unchanged.
"""

from rhizoma.memory import memory_stack as _memory_stack_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_memory_stack_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_memory_stack_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from memory_stack import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "ADAPTERS", "Callable", "Dict", "EPISODIC_VERSION", "EpisodicMemoryAdapter",
    "FUNCTIONAL_LEVELS", "Iterable", "KnowledgeAdapter", "LAYERS", "LAYER_ORDER",
    "LONG_TERM_SIDECAR_VERSION_KEY", "LONG_TERM_VERSION", "LayerSpec", "List", "LongTermMemoryAdapter",
    "MEMORY_LAYERS_ENV", "MEMORY_LAYERS_LEGACY_ENV", "Mapping", "MappingProxyType", "MemoryPort",
    "MemoryStack", "MemoryStackError", "Observation", "Optional", "OrderedDict",
    "Path", "Protocol", "RelationalMemoryAdapter", "Set", "ShortTermMemoryAdapter",
    "Tuple", "Union", "WorkingMemoryAdapter", "configured_adapters", "dataclass",
    "dataclass_replace", "datetime", "json", "math", "os",
    "register_adapter", "resolve_adapter", "runtime_checkable", "stack_from_env", "time",
    "timezone",
]
