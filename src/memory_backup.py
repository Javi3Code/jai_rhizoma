"""Flat shim: ``memory_backup`` moved to ``rhizoma.memory.memory_backup`` (T2/S2, slice 3).

Re-exports the whole module so every existing ``import memory_backup`` /
``from memory_backup import ...`` keeps working, unchanged.
"""

from rhizoma.memory import memory_backup as _memory_backup_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_memory_backup_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_memory_backup_impl, _name)

# The moved module defines no ``__all__``: its full public surface is
# enumerated explicitly so ``from memory_backup import *`` binds exactly the names
# it bound before the move.
__all__ = [
    "Any", "BACKUP_BUNDLE_VERSION", "BackupError", "BackupManifest", "Dict",
    "IMPORT_MANIFEST_VERSION", "Iterable", "KNOWN_FILENAMES", "List", "Mapping",
    "Optional", "Path", "PurePosixPath", "RestoreReport", "RestoredFile",
    "SIDECAR_KINDS", "SQLITE_MAGIC", "SidecarEntry", "SidecarKind", "Tuple",
    "UNVERSIONED", "UnsupportedSidecarVersionError", "ZIP_CREATE_SYSTEM", "ZIP_MEMBER_MODE", "ZIP_TIMESTAMP",
    "annotations", "copy", "create_backup", "dataclass", "detect_sidecar_version",
    "hashlib", "inspect_backup", "json", "known_kinds", "migrate_sidecar",
    "os", "read_sqlite_sidecar_version", "restore_backup", "sqlite3", "zipfile",
]
