"""Backup/restore and sidecar schema version migration (T50, S6).

Spec: ``odd/tasks/memory-os.md`` S6 -- backup/restore and sidecar schema version
migration: explicit version, loud on unknown version, never a silent empty loss.

The audit gap this module closes: a sidecar whose version marker does not match
the build currently reads as empty -- a silent loss -- and there is no
backup/restore at all. This module makes both explicit and stdlib-only:

* ``create_backup`` packs an explicit list of sidecar file paths into a
  deterministic zip with a ``manifest.json`` (``bundle_version``, ``created_at``,
  and one entry per file: relative name, kind, size, sha256, and the stored
  schema version marker recorded verbatim -- backup preserves, restore judges);
* ``inspect_backup`` is read-only: it validates the manifest and every member's
  size and sha256, and raises a loud ``BackupError`` on anything wrong;
* ``restore_backup`` verifies checksums first, refuses to overwrite existing
  files unless ``overwrite=True``, validates every member's name and (with
  ``migrate=True``) its version before writing anything -- so a refused or
  unknown-version restore leaves no partial debris -- and writes atomically per
  file (temp sibling + ``os.replace``);
* ``detect_sidecar_version`` / ``migrate_sidecar`` are the sidecar version
  registry: every known version below is verified from code, an unknown version
  raises ``UnsupportedSidecarVersionError`` loudly, and migrations are pure,
  deterministic and idempotent.

Determinism, pinned honestly: with the same source bytes and the same
``created_at``, ``create_backup`` produces a byte-identical zip. That holds
because every zip member carries a fixed timestamp (1980-01-01 00:00:00, the
documented ``ZIP_TIMESTAMP``), a fixed Unix create-system and mode, a fixed
deflate setting, and a fixed member order (``manifest.json`` first, then members
sorted by name). The manifest is serialized with sorted keys and a stable
separator set. Byte-identity is pinned within one interpreter/build; the
manifest-level determinism (identical entries and checksums) holds by
construction regardless.

Sidecar version registry -- every entry verified from code, nothing invented:

===================  ==========================  ==========================  =====================
kind                 owner                       shape                         known versions
===================  ==========================  ==========================  =====================
``rerank``           ``stores.RerankStore``      ``{"version": 2,            2 (``RERANK_CACHE_VERSION``)
                     (``rerank.json``)            "entries": {...}}``
``ledger``           ``memory_manager``          ``{"version": 1,            1 (``LEDGER_VERSION``)
                     (T46 ledger)                 "records", "history",
                                                  "provenance", "decisions"}``
``episodic``         ``memory_stack``            ``{"version": 1,            1 (``EPISODIC_VERSION``)
                     (T47 episodic log)           "episodes": [...]}``
``invalidations``    ``contradiction``           ``{"version": 1,            1 (``INVALIDATIONS_VERSION``)
                     (``invalidations.json``)     "invalidations": [...]}``
``wiki``             ``jai_context_retrieval``   ``{"version": 1,            1 (``WIKI_VERSION``)
                     (``wiki.json``)              "notes": [...]}``
``provenance``       ``jai_context_retrieval``   ``{"version": 1,            1 (``PROVENANCE_VERSION``)
                     (``provenance.json``)        "provenance": [...]}``
``links``            ``jai_context_retrieval``   ``{"version": 1,            1 (``LINKS_VERSION``)
                     (``links.json``)             "links": [...]}``
``envelope``         T49 portable envelope       ``{"envelope_version": 1,   1 (``ENVELOPE_VERSION``)
                     (T49 portable envelope)      ...}``
``import_manifest``  ``rhizoma_cli`` migrate      ``{"version": 1,            1 (``IMPORT_MANIFEST_VERSION``)
                     (``<store>.import-           "source", "store", "kept",
                      manifest.json``)             "invalidated",
                                                  "skipped_blank", "records",
                                                  "migrated_at"}``
``embedding``        ``stores.EmbeddingStore``   flat ``{hash: vector}``     1 (``EMBED_SIDECAR_VERSION``);
                     (cache snapshot)             snapshot, additive          additive ``sidecar_version``
                                                  ``sidecar_version: 1``      key; unversioned legacy
                                                                             tolerated as v1
``long_term``        ``memory_stack``            flat ``{id: row}``          1 (``LONG_TERM_VERSION``);
                     (L2 long-term adapter)       + additive ``sidecar_       additive stamp; unversioned
                                                  version: 1``                legacy tolerated as v1
``embedding_journal`` ``stores.EmbeddingStore``  JSONL ``{"k": ..., "v":     1 (``EMBED_SIDECAR_VERSION``);
                     (cache journal)              ...}``, header first        header first line; headerless
                                                  line ``sidecar_version``     legacy tolerated as v1
``memory_graph``     ``memory_graph``            sqlite binary               1, read from the
                     (sqlite sidecar)                                   ``memory_graph_meta``
                                                                       table; never migrated
===================  ==========================  ==========================  =====================

``file`` is the opaque fallback kind for any path whose name is not one of the
known sidecar filenames: it is backed up byte-for-byte and restored verbatim
with checksum verification, with no version detection.

Known migrations: none exist, and that is documented rather than invented. The
one older rerank shape -- a whole-batch file keyed by the full document list --
carries no per-document identity to migrate (``stores.py`` pins that reading it
as an empty cache is the only honest option there); here the honest option is a
loud refusal, because the legacy shape carries no version marker. ``migrate_
sidecar`` therefore validates the stored version, refuses unknown or missing
markers loudly, and returns a pure copy when the document is already at the
target. A future registered shape change would add the rewrite step here and
bump the kind's version list.

Non-goals (documented, deliberately out of scope):

* no cloud or remote backup -- bundles are local files;
* no encryption -- bundles are plain zips;
* no scheduling -- this module is called, never run as a daemon;
* no sqlite binary migration -- sqlite sidecars are backed up byte-for-byte and
  restored verbatim with checksum verification; their schema version lives in
  the ``memory_graph_meta`` table and is read for the manifest, never rewritten.

Inert by default: no module in ``src/`` imports this one. Backup and restore
are explicit curation actions a caller opts into.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sqlite3
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

# The manifest schema of every bundle this module writes. An unknown value on
# read is a loud error, never a best-effort interpretation.
BACKUP_BUNDLE_VERSION = 1

# The version marker of the import manifest sidecar ``rhiz migrate`` writes
# beside the store (``<store>.import-manifest.json``): the source export, the
# target store, the kept/invalidated/skipped counts, the kept ids and the run
# timestamp. Registered as a versioned sidecar kind below so backup/restore
# validates it like every other kind.
IMPORT_MANIFEST_VERSION = 1

# The version marker of the kinds that carry none. Reported as-is so a caller
# can tell "no marker by design" from "no marker: damaged".
UNVERSIONED = "unversioned"

# The fixed zip member timestamp (MS-DOS epoch). Pinning it -- with a fixed
# create-system, mode and member order -- is what makes two backups of
# identical inputs byte-identical.
ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
ZIP_MEMBER_MODE = 0o644 << 16
ZIP_CREATE_SYSTEM = 3  # unix


class BackupError(Exception):
    """A backup/restore contract was violated; the message names the file."""


class UnsupportedSidecarVersionError(BackupError):
    """A sidecar carries a version this build does not know.

    Loud by design: the alternative is reading the file as empty, which is the
    silent data loss S6 exists to prevent.
    """


@dataclass(frozen=True)
class SidecarKind:
    """One registered sidecar kind, verified from the owning module's code.

    ``version_key`` is ``None`` for kinds that carry no version marker (they
    are reported as ``UNVERSIONED``); ``versions`` lists every stored version
    this build knows, ascending; ``format`` is the storage the bytes are in;
    ``tolerates_unversioned`` marks the kinds whose legacy stores carry no
    marker yet: a missing marker reads as ``versions[0]`` instead of being
    refused, so an existing unversioned store keeps working. An unknown
    version is refused loudly for every kind, tolerant or not.
    """

    version_key: Optional[str]
    versions: Tuple[int, ...]
    format: str  # "json" | "jsonl" | "sqlite" | "blob"
    tolerates_unversioned: bool = False


SIDECAR_KINDS: Dict[str, SidecarKind] = {
    # stores.RerankStore: the versioned envelope, RERANK_CACHE_VERSION = 2.
    # The older whole-batch shape has no documented migratable identity and no
    # version marker, so it is refused loudly rather than migrated or emptied.
    "rerank": SidecarKind("version", (2,), "json"),
    # memory_manager.MemoryManager ledger (T46): LEDGER_VERSION = 1.
    "ledger": SidecarKind("version", (1,), "json"),
    # memory_stack.EpisodicMemoryAdapter (T47): EPISODIC_VERSION = 1.
    "episodic": SidecarKind("version", (1,), "json"),
    # contradiction invalidations sidecar: INVALIDATIONS_VERSION = 1.
    "invalidations": SidecarKind("version", (1,), "json"),
    # jai_context_retrieval wiki/provenance/links payloads: all version 1.
    "wiki": SidecarKind("version", (1,), "json"),
    "provenance": SidecarKind("version", (1,), "json"),
    "links": SidecarKind("version", (1,), "json"),
    # The T49 portable envelope: ENVELOPE_VERSION = 1 under "envelope_version".
    "envelope": SidecarKind("envelope_version", (1,), "json"),
    # rhizoma_cli migrate import manifest (memory-migration T2):
    # IMPORT_MANIFEST_VERSION = 1 under "version".
    "import_manifest": SidecarKind("version", (1,), "json"),
    # stores.EmbeddingStore snapshot: a flat {hash: vector} dict. T16 added an
    # additive ``sidecar_version`` key (EMBED_SIDECAR_VERSION = 1); a legacy
    # file with no marker is tolerated as v1, an unknown version is refused.
    "embedding": SidecarKind("sidecar_version", (1,), "json", True),
    # memory_stack.LongTermMemoryAdapter: a flat {id: row} dict. T16 added the
    # same additive stamp (LONG_TERM_VERSION = 1); unversioned legacy tolerated.
    "long_term": SidecarKind("sidecar_version", (1,), "json", True),
    # stores.EmbeddingStore journal: JSONL {"k": ..., "v": ...} lines. T16
    # stamps the version as a header first line (EMBED_SIDECAR_VERSION = 1);
    # a headerless legacy journal is tolerated as v1.
    "embedding_journal": SidecarKind("sidecar_version", (1,), "jsonl", True),
    # memory_graph sqlite sidecar: binary, version in memory_graph_meta.
    "memory_graph": SidecarKind(None, (1,), "sqlite"),
    # The opaque fallback: any file not recognised as a known sidecar.
    "file": SidecarKind(None, (), "blob"),
}

# Filenames the owning modules guarantee, used to infer the kind when the
# caller does not state one. Ledger and episodic paths are caller-chosen, so
# those kinds must be stated explicitly in ``kinds``.
KNOWN_FILENAMES: Dict[str, str] = {
    "rerank.json": "rerank",
    "invalidations.json": "invalidations",
    "wiki.json": "wiki",
    "provenance.json": "provenance",
    "links.json": "links",
    "memory_graph.sqlite3": "memory_graph",
}

# The sqlite file header magic, for inferring a sqlite sidecar by content.
SQLITE_MAGIC = b"SQLite format 3\x00"


@dataclass(frozen=True)
class SidecarEntry:
    """One file in a bundle: where it sits and what its bytes claim to be."""

    name: str
    kind: str
    size: int
    sha256: str
    sidecar_version: Any = None  # int | UNVERSIONED | None


@dataclass(frozen=True)
class BackupManifest:
    """The parsed ``manifest.json`` of a bundle."""

    bundle_version: int
    created_at: str
    entries: Tuple[SidecarEntry, ...]


@dataclass(frozen=True)
class RestoredFile:
    """One file a restore wrote: what it is and which version it carries.

    ``migrated_from`` is the version a migration stepped down from; it is
    ``None`` whenever the stored bytes were already at the target version --
    which is every kind in this build, because no legacy shape is migratable.
    """

    name: str
    kind: str
    version: Any
    migrated_from: Optional[Any]


@dataclass(frozen=True)
class RestoreReport:
    """The outcome of a restore: how many files, and one line per file."""

    restored: int
    files: Tuple[RestoredFile, ...]


def known_kinds() -> Tuple[str, ...]:
    """Every registered kind name, sorted."""
    return tuple(sorted(SIDECAR_KINDS))


def _kind_spec(kind: Any) -> SidecarKind:
    """The registry entry for *kind*, or a loud ``ValueError``."""
    if not isinstance(kind, str) or kind not in SIDECAR_KINDS:
        raise ValueError(
            f"unknown sidecar kind: {kind!r}; known kinds: {', '.join(known_kinds())}"
        )
    return SIDECAR_KINDS[kind]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _serialize_document(document: Any) -> bytes:
    """The deterministic JSON text every migrated sidecar would be written as."""
    return (
        json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


# --- the version registry ----------------------------------------------------


def detect_sidecar_version(kind: str, data: Any) -> Any:
    """The stored version marker of *data*, or ``UNVERSIONED`` when it carries none.

    *kind* names a registered kind. Versioned JSON kinds must be objects
    carrying their version key with a known integer value: an unknown version
    raises ``UnsupportedSidecarVersionError`` loudly -- never a silent empty,
    which is the loss S6 exists to prevent. A kind registered with
    ``tolerates_unversioned`` reads a *missing* marker as its first known
    version instead (its legacy stores carry no marker yet); the unknown-version
    refusal is unchanged for every kind. Unversioned kinds report
    ``UNVERSIONED`` without judging the payload. JSONL kinds (the embedding
    journal) take the file's *raw text*: their version lives in the header first
    line, and the entry lines are never judged here. SQLite and blob kinds carry
    no JSON marker and are not detected here: the sqlite version is read from
    the file with :func:`read_sqlite_sidecar_version`.
    """
    spec = _kind_spec(kind)
    if spec.format in ("sqlite", "blob"):
        raise BackupError(
            f"sidecar kind {kind!r} is a {spec.format} file with no JSON "
            "version marker; use read_sqlite_sidecar_version for sqlite"
        )
    if spec.version_key is None:
        return UNVERSIONED
    if spec.format == "jsonl":
        # The journal's version lives in its header first line; the rest of the
        # file is entry lines this function never judges. *data* is the
        # journal's raw text (str or bytes), not a parsed document.
        if isinstance(data, bytes):
            data = data.decode("utf-8", errors="replace")
        if not isinstance(data, str):
            raise BackupError(
                f"sidecar kind {kind!r} is a jsonl journal: its version is read "
                f"from the raw text's header line, got {type(data).__name__}"
            )
        lines = data.splitlines()
        record = None
        if lines:
            try:
                record = json.loads(lines[0])
            except ValueError:
                record = None
        if isinstance(record, dict) and spec.version_key in record:
            version = record[spec.version_key]
            if not _is_real_int(version) or version not in spec.versions:
                raise UnsupportedSidecarVersionError(
                    f"sidecar kind {kind!r} has unsupported version {version!r}; "
                    f"this build reads version {spec.versions[0]}"
                )
            return version
        # No recognizable header: a legacy journal, or a damaged first line.
        if spec.tolerates_unversioned:
            return spec.versions[0]
        raise UnsupportedSidecarVersionError(
            f"sidecar kind {kind!r} has no {spec.version_key!r} header; "
            f"this build reads version {spec.versions[0]}"
        )
    if not isinstance(data, dict):
        raise BackupError(
            f"sidecar kind {kind!r} has an unexpected shape: "
            f"the top level must be an object, got {type(data).__name__}"
        )
    if spec.version_key not in data:
        if spec.tolerates_unversioned:
            # A legacy unversioned store: tolerated as the first known version.
            return spec.versions[0]
        raise UnsupportedSidecarVersionError(
            f"sidecar kind {kind!r} has no {spec.version_key!r} marker; "
            f"this build reads version {spec.versions[0]}"
        )
    version = data[spec.version_key]
    if not _is_real_int(version) or version not in spec.versions:
        raise UnsupportedSidecarVersionError(
            f"sidecar kind {kind!r} has unsupported version {version!r}; "
            f"this build reads version {spec.versions[0]}"
        )
    return version


def migrate_sidecar(
    kind: str, data: Any, *, target_version: Any = None
) -> Any:
    """The pure, deterministic migration of *data* to *target_version*.

    *target_version* omitted means the kind's current version. The input is
    never mutated (the result is a deep copy), the migration is idempotent
    (already at the target -> the same copy), and an unknown or missing
    version marker raises ``UnsupportedSidecarVersionError`` loudly.

    No registered kind has a legacy shape to migrate in this build: the one
    older rerank shape carries no per-document identity to migrate (see the
    module docstring), so a document at a known version comes back as a copy
    and anything else is refused. A future shape change registers the rewrite
    here.
    """
    spec = _kind_spec(kind)
    if spec.format in ("sqlite", "blob"):
        raise BackupError(
            f"sidecar kind {kind!r} is a {spec.format} file with no JSON "
            "version marker to migrate"
        )
    if spec.version_key is None:
        if target_version is not None and target_version != UNVERSIONED:
            raise UnsupportedSidecarVersionError(
                f"sidecar kind {kind!r} is unversioned; it has no version "
                f"{target_version!r}"
            )
        return copy.deepcopy(data)
    if target_version is None:
        target = spec.versions[0]
    else:
        if not _is_real_int(target_version) or target_version not in spec.versions:
            raise UnsupportedSidecarVersionError(
                f"sidecar kind {kind!r} has no version {target_version!r}; "
                f"known versions: {', '.join(str(v) for v in spec.versions)}"
            )
        target = target_version
    current = detect_sidecar_version(kind, data)
    if current != target:
        # No registered migration rewrites a document between known versions
        # in this build; a future one would replace this with the rewrite.
        raise UnsupportedSidecarVersionError(
            f"sidecar kind {kind!r} has unsupported version {current!r}; "
            f"this build reads version {target}"
        )
    return copy.deepcopy(data)


def read_sqlite_sidecar_version(path: Any) -> Optional[int]:
    """The ``memory_graph_meta`` version of a sqlite sidecar, or ``None``.

    Read-only and defensive: a missing file, a file that is not sqlite, a
    missing table or an unusable value all answer ``None`` -- this is manifest
    metadata, never a gate. The gate lives at restore, on the JSON kinds.
    """
    try:
        target = Path(str(path))
        if not target.is_file():
            return None
        connection = sqlite3.connect(f"file:{target.resolve()}?mode=ro", uri=True)
        try:
            row = connection.execute(
                "SELECT value FROM memory_graph_meta WHERE key = 'version'"
            ).fetchone()
        finally:
            connection.close()
    except sqlite3.Error:
        return None
    if not row:
        return None
    try:
        value = int(row[0])
    except (TypeError, ValueError):
        return None
    return value


def _recorded_version(kind: str, spec: SidecarKind, data: bytes, path: Path) -> Any:
    """The version marker recorded in the manifest, verbatim and unjudged.

    Backup preserves; restore judges. A kind whose bytes cannot be parsed
    records ``None`` so the bundle still exists and restore raises loudly on
    it; an unversioned kind records ``UNVERSIONED``; sqlite reads the meta
    table; blobs record ``None``.
    """
    if spec.format == "sqlite":
        return read_sqlite_sidecar_version(path)
    if spec.format == "blob":
        return None
    if spec.version_key is None:
        return UNVERSIONED
    if spec.format == "jsonl":
        # The journal's version is its header first line; a file with no
        # recognizable header records None (the manifest records verbatim).
        try:
            text = data.decode("utf-8", errors="replace")
        except (UnicodeDecodeError, ValueError):
            return None
        lines = text.splitlines()
        record = None
        if lines:
            try:
                record = json.loads(lines[0])
            except ValueError:
                record = None
        if isinstance(record, dict) and spec.version_key in record:
            return record[spec.version_key]
        return None
    try:
        loaded = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if isinstance(loaded, dict) and spec.version_key in loaded:
        return loaded[spec.version_key]
    return None


# --- backup -------------------------------------------------------------------


def _infer_kind(path: Path, data: bytes) -> str:
    """The kind of an unlabelled source: known filename, sqlite magic, or blob."""
    if path.name in KNOWN_FILENAMES:
        return KNOWN_FILENAMES[path.name]
    if data.startswith(SQLITE_MAGIC):
        return "memory_graph"
    return "file"


def _write_member(zf: zipfile.ZipFile, name: str, data: bytes) -> None:
    """One member with fixed metadata, so the zip bytes are reproducible."""
    info = zipfile.ZipInfo(name, date_time=ZIP_TIMESTAMP)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = ZIP_MEMBER_MODE
    info.create_system = ZIP_CREATE_SYSTEM
    zf.writestr(info, data)


def create_backup(
    paths: Iterable[Any],
    out_zip: Any,
    *,
    created_at: str,
    kinds: Optional[Mapping[Any, str]] = None,
) -> BackupManifest:
    """Pack the explicit list of sidecar *paths* into a deterministic bundle.

    Args:
        paths: source files; every one must exist, and the member name of each
            is its path relative to the common root of all sources.
        out_zip: the bundle to write, atomically (temp sibling + replace).
        created_at: the bundle timestamp, required -- a fixed value is what
            makes two backups of identical inputs byte-identical.
        kinds: optional mapping of source path (given form, resolved form or
            basename) to a registered kind. Omitted, the kind is inferred from
            the known filenames and the sqlite magic, falling back to the
            opaque ``file`` kind.

    Raises ``BackupError`` on a missing source, an empty list, a duplicate
    member name or an unsafe member name; ``ValueError`` on an unknown kind.
    """
    if not isinstance(created_at, str) or not created_at.strip():
        raise BackupError("created_at must be a non-empty string")

    sources: List[Tuple[Any, Path]] = []
    for raw in paths:
        if not isinstance(raw, (str, Path)):
            raise BackupError(
                f"backup source must be a path string or Path, "
                f"got {type(raw).__name__}"
            )
        resolved = Path(raw).resolve()
        if not resolved.is_file():
            raise BackupError(f"backup source missing: {raw}")
        sources.append((raw, resolved))
    if not sources:
        raise BackupError("backup source list is empty")

    kind_map: Dict[str, str] = {}
    if kinds:
        for raw_key, value in kinds.items():
            _kind_spec(value)
            kind_map[str(raw_key)] = value

    # The member root is the common *parent* directory of the sources: a single
    # source names its member as its basename, and siblings keep their relative
    # shape. (``commonpath`` of one path would be the file itself.)
    root = os.path.commonpath([str(path.parent) for _, path in sources])
    members: List[Tuple[str, str, bytes, Path]] = []
    seen: set = set()
    for raw, path in sources:
        kind: Optional[str] = None
        if kind_map:
            for candidate in (str(raw), str(path), path.name):
                if candidate in kind_map:
                    kind = kind_map[candidate]
                    break
        data = path.read_bytes()
        if kind is None:
            kind = _infer_kind(path, data)
        relative = os.path.relpath(str(path), root)
        if relative.startswith("..") or os.path.isabs(relative):
            raise BackupError(f"backup member name is unsafe: {relative}")
        if relative in seen:
            raise BackupError(f"duplicate backup member name: {relative}")
        seen.add(relative)
        members.append((relative, kind, data, path))
    members.sort(key=lambda member: member[0])

    entries: List[SidecarEntry] = []
    for name, kind, data, path in members:
        entries.append(
            SidecarEntry(
                name=name,
                kind=kind,
                size=len(data),
                sha256=_sha256_bytes(data),
                sidecar_version=_recorded_version(
                    kind, SIDECAR_KINDS[kind], data, path
                ),
            )
        )

    manifest_dict = {
        "bundle_version": BACKUP_BUNDLE_VERSION,
        "created_at": created_at,
        "entries": [
            {
                "name": entry.name,
                "kind": entry.kind,
                "size": entry.size,
                "sha256": entry.sha256,
                "sidecar_version": entry.sidecar_version,
            }
            for entry in entries
        ],
    }
    manifest_bytes = _serialize_document(manifest_dict)

    out_path = Path(out_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(temp_path, "w") as zf:
            _write_member(zf, "manifest.json", manifest_bytes)
            for name, _kind, data, _path in members:
                _write_member(zf, name, data)
        os.replace(temp_path, out_path)
    except BaseException:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise

    return BackupManifest(
        bundle_version=BACKUP_BUNDLE_VERSION,
        created_at=created_at,
        entries=tuple(entries),
    )


# --- inspect ------------------------------------------------------------------


def _manifest_dict_to_entries(raw: Any, zip_path: Path) -> Tuple[BackupManifest, List[Dict[str, Any]]]:
    """Validate the manifest object and return ``(manifest, raw_entries)``."""
    if not isinstance(raw, dict):
        raise BackupError(
            "backup bundle manifest has an unexpected shape: "
            f"the top level must be an object, got {type(raw).__name__}"
        )
    for key in ("bundle_version", "created_at", "entries"):
        if key not in raw:
            raise BackupError(f"backup bundle manifest is missing key {key!r}")
    bundle_version = raw["bundle_version"]
    if bundle_version != BACKUP_BUNDLE_VERSION:
        raise BackupError(
            f"backup bundle manifest has unsupported bundle_version "
            f"{bundle_version!r}; this build reads version {BACKUP_BUNDLE_VERSION}"
        )
    created_at = raw["created_at"]
    if not isinstance(created_at, str):
        raise BackupError(
            "backup bundle manifest has an unexpected shape: "
            f"created_at must be a string, got {type(created_at).__name__}"
        )
    entries_raw = raw["entries"]
    if not isinstance(entries_raw, list):
        raise BackupError(
            "backup bundle manifest has an unexpected shape: "
            f"entries must be an array, got {type(entries_raw).__name__}"
        )
    entries = []
    for index, item in enumerate(entries_raw):
        if not isinstance(item, dict):
            raise BackupError(
                f"backup bundle manifest entry {index} has an unexpected shape: "
                f"expected an object, got {type(item).__name__}"
            )
        for key in ("name", "kind", "size", "sha256"):
            if key not in item:
                raise BackupError(
                    f"backup bundle manifest entry {index} is missing key {key!r}"
                )
        name = item["name"]
        kind = item["kind"]
        size = item["size"]
        digest = item["sha256"]
        if not isinstance(name, str) or not isinstance(size, int) or isinstance(size, bool) \
                or not isinstance(digest, str):
            raise BackupError(
                f"backup bundle manifest entry {index} has an unexpected shape: "
                "name/kind must be strings, size an integer, sha256 a string"
            )
        _kind_spec(kind)  # ValueError -> re-raised as BackupError below
        entries.append(
            SidecarEntry(
                name=name,
                kind=kind,
                size=size,
                sha256=digest,
                sidecar_version=item.get("sidecar_version"),
            )
        )
    return BackupManifest(bundle_version, created_at, tuple(entries)), entries_raw


def inspect_backup(zip_path: Any) -> BackupManifest:
    """Read-only validation of a bundle: manifest shape plus every checksum.

    Raises ``BackupError`` naming the bundle or member when the file is
    missing, not a zip, has no manifest, carries an unsupported bundle
    version, or when a member is missing, the wrong size or the wrong sha256.
    The stored version markers are reported verbatim -- judging them is the
    restore's job, so inspect never refuses a bundle for holding an old
    version; it refuses only bundles whose bytes do not match their manifest.
    """
    path = Path(zip_path)
    if not path.is_file():
        raise BackupError(f"backup bundle not found: {zip_path}")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise BackupError(f"backup bundle is not a valid zip: {zip_path}: {exc}") from exc
    with archive:
        names = set(archive.namelist())
        if "manifest.json" not in names:
            raise BackupError("backup bundle has no manifest.json")
        try:
            raw = archive.read("manifest.json")
        except zipfile.BadZipFile as exc:
            raise BackupError(
                f"backup bundle is not a valid zip: {zip_path}: {exc}"
            ) from exc
        try:
            manifest_dict = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise BackupError(
                f"backup bundle manifest is not valid JSON: {exc}"
            ) from exc
        try:
            manifest, _entries_raw = _manifest_dict_to_entries(manifest_dict, path)
        except ValueError as exc:
            raise BackupError(str(exc)) from exc

        entries: List[SidecarEntry] = []
        for entry in manifest.entries:
            if entry.name not in names:
                raise BackupError(f"backup member missing from bundle: {entry.name}")
            try:
                data = archive.read(entry.name)
            except zipfile.BadZipFile as exc:
                raise BackupError(
                    f"backup member is unreadable: {entry.name}: {exc}"
                ) from exc
            if len(data) != entry.size:
                raise BackupError(
                    f"backup member size mismatch: {entry.name}: "
                    f"manifest says {entry.size}, zip holds {len(data)}"
                )
            actual = _sha256_bytes(data)
            if actual != entry.sha256:
                raise BackupError(
                    f"backup member checksum mismatch: {entry.name}: "
                    f"expected {entry.sha256}, got {actual}"
                )
            entries.append(entry)
        return BackupManifest(
            bundle_version=manifest.bundle_version,
            created_at=manifest.created_at,
            entries=tuple(entries),
        )


# --- restore ------------------------------------------------------------------


def _safe_member_name(name: str) -> PurePosixPath:
    """The member name as a safe relative path, or a loud ``BackupError``."""
    member = PurePosixPath(name)
    if not name or member.is_absolute() or ".." in member.parts or "\\" in name:
        raise BackupError(f"backup member has unsafe path: {name}")
    return member


def restore_backup(
    zip_path: Any,
    target_dir: Any,
    *,
    overwrite: bool = False,
    migrate: bool = True,
) -> RestoreReport:
    """Restore a bundle into *target_dir*, atomically and debris-free.

    Checksums are verified first (via :func:`inspect_backup`), then every
    member is validated -- safe name, no collision, overwrite allowed, and
    with ``migrate=True`` a JSON parse and a known version -- before a single
    byte is written, so a refusal never leaves a partial restore behind.
    Existing files are refused unless ``overwrite=True`` (the message names
    the file). Each file lands atomically (temp sibling + ``os.replace``).

    With ``migrate=True`` a known sidecar kind's version is detected and
    migrated before writing; an unknown version raises
    ``UnsupportedSidecarVersionError`` loudly, never a silent empty. With
    ``migrate=False`` every file is written byte-verbatim with no version
    check -- the explicit escape hatch for restoring bytes as stored.
    """
    manifest = inspect_backup(zip_path)
    target_root = Path(target_dir)
    root_resolved = target_root.resolve()

    prepared: List[Tuple[SidecarEntry, Path, bytes, Any]] = []
    seen: set = set()
    with zipfile.ZipFile(zip_path) as archive:
        for entry in manifest.entries:
            _safe_member_name(entry.name)
            if entry.name in seen:
                raise BackupError(
                    f"duplicate backup member name: {entry.name}"
                )
            seen.add(entry.name)
            target_path = target_root / entry.name
            if not target_path.resolve().is_relative_to(root_resolved):
                raise BackupError(f"backup member has unsafe path: {entry.name}")
            if target_path.exists() and not overwrite:
                raise BackupError(
                    f"restore target exists: {target_path}; "
                    "pass overwrite=True to replace it"
                )
            try:
                data = archive.read(entry.name)
            except zipfile.BadZipFile as exc:
                raise BackupError(
                    f"backup member is unreadable: {entry.name}: {exc}"
                ) from exc

            spec = SIDECAR_KINDS[entry.kind]
            version: Any = entry.sidecar_version
            payload = data
            if migrate and spec.format == "json" and spec.version_key is not None:
                try:
                    parsed = json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise BackupError(
                        f"backup member is not valid JSON: {entry.name}: {exc}"
                    ) from exc
                current = detect_sidecar_version(entry.kind, parsed)
                migrated = migrate_sidecar(entry.kind, parsed, target_version=current)
                # No registered migration changes bytes in this build; a
                # future one would be written deterministically here.
                payload = (
                    data if migrated == parsed else _serialize_document(migrated)
                )
                version = current
            elif migrate and spec.format == "jsonl" and spec.version_key is not None:
                # The journal's version is its header first line: validate it
                # before writing anything, then write the bytes verbatim (no
                # registered migration rewrites entry lines). An unknown header
                # version raises loudly here, before any member is written.
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise BackupError(
                        f"backup member is not valid UTF-8: {entry.name}: {exc}"
                    ) from exc
                current = detect_sidecar_version(entry.kind, text)
                migrate_sidecar(entry.kind, text, target_version=current)
                payload = data
                version = current
            elif migrate and spec.format in ("json", "jsonl") and spec.version_key is None:
                version = UNVERSIONED
            prepared.append((entry, target_path, payload, version))

    target_root.mkdir(parents=True, exist_ok=True)
    files: List[RestoredFile] = []
    for entry, target_path, payload, version in prepared:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
        try:
            temp_path.write_bytes(payload)
            os.replace(temp_path, target_path)
        except BaseException:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise
        files.append(
            RestoredFile(
                name=entry.name, kind=entry.kind, version=version, migrated_from=None
            )
        )
    return RestoreReport(restored=len(files), files=tuple(files))
