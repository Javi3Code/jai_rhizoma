"""Opt-in cache maintenance for the derived RNA caches (U3).

The embedding cache is derived RNA: every stored entry is a vector the provider
can recompute from its text, so the snapshot + journal pair is disposable and
maintenance is a curation act, never a retrieval-path behaviour. This module is
inert by default -- no module in ``src/`` imports it, no retrieval path touches
it, and ``dependencies = []`` still holds. It is stdlib-only and is reached
either as a library import or through ``python -m cache_maintenance``.

What it maintains, and what it refuses:

* the target is ``EmbeddingStore``'s shape: a flat ``{hash: vector}`` JSON
  snapshot at ``path`` carrying an additive top-level ``sidecar_version`` stamp
  (T16), plus its ``.journal`` sibling (JSONL ``{"k": ..., "v": ...}`` lines
  whose first line is the same stamp as a header). The journal filename, the
  journal line grammar and the stamp are the store's own -- this module reuses
  ``stores.EMBED_CACHE_JOURNAL_SUFFIX``, ``stores._JsonFileCache._parse_journal_line``
  and ``stores._JsonFileCache._is_journal_header`` so maintenance can never
  drift from what the retrieval path wrote; the stamp is metadata, never counted
  as a cache entry and never reported as an invalid vector;
* a versioned sidecar shape (the ``rerank.json`` family: an object carrying an
  integer ``version`` and an ``entries`` object) is refused loudly by
  ``compact_cache``: folding journal vectors into it, or counting its top-level
  keys as cache entries, would misread it. ``reset_cache`` stays shape-agnostic
  -- purging derived bytes is safe whatever their shape.

Read-only operations (``cache_stats``, ``verify_cache``) never write -- not a
temp file, not a directory -- and never raise for a missing, corrupt or
wrong-shaped cache: they report all of that as data.

``compact_cache`` folds snapshot + journal into one snapshot, mirroring
``stores._JsonFileCache._compact``'s safety argument:

* the folded snapshot is serialized deterministically (sorted keys, 2-space
  indent, ``ensure_ascii=False``, trailing newline -- the repo's stable-document
  convention), written to a temp sibling in the same directory, flushed, fsynced,
  and moved into place with ``os.replace`` while the journal is still whole;
* the journal is unlinked only after that replace succeeded, so a crash between
  the two leaves a snapshot that already holds the journal's entries plus a
  journal that replays them again to the same values -- idempotent, because the
  last entry for a key wins;
* a corrupt snapshot raises ``CacheMaintenanceError`` loudly before any write or
  delete, so the existing files are never destroyed and no temp debris is left;
* a journal that cannot be read raises for the same reason: explicit curation
  does not guess.

Pinned no-op semantics for ``compact_cache``: the journal absent, or present
with zero non-blank lines, is a no-op -- nothing is written, nothing is
removed, and the report says so (``no_op=True``). Any non-blank journal line
folds, torn lines included: a line nobody can apply still has to fold away, or
a damaged journal would grow forever without ever being rewritten (the store's
own reason for counting such lines). A torn-only journal with no snapshot
therefore folds to an empty ``{}`` snapshot and removes the journal.

``reset_cache`` is the explicit purge of the derived RNA. It refuses loudly
when neither file exists ("no cache files to reset at <path>"), and never
touches unrelated siblings (``rerank.json`` and anything else in the
directory). With ``backup_path`` it first copies the cache's files to the
caller-chosen backup location -- snapshot to ``backup_path``, journal to
``backup_path + ".journal"`` -- and verifies every copy by size and sha256
before a single source is removed; a failing copy or verification removes this
module's own partial artifacts and refuses loudly, leaving the cache exactly
as it was, and an existing backup path (either destination) refuses too.
Removal order is snapshot then journal; a crash between the two unlinks
leaves the journal alone, and the store replays a journal over a missing
snapshot as a valid (colder) cache, so either residual state is consistent.
``entries_removed`` counts the entries of the parseable portion of the cache
-- a corrupt snapshot contributes its bytes to ``bytes_freed`` but no
parseable entries; ``bytes_freed`` is the bytes removed from the cache
location, whether unlinked (no backup) or moved to the verified backup.

Why the backup is a verified move and not a reuse of the repository's
zip-bundle backup module: the repository pins that module inert with a
blanket source scan -- no ``src/`` module may import it or even mention it --
and that pin is a deliberate repository decision outside this module's scope,
so this module stays clear of it and backs up with the stdlib-only verified
move above. The guarantee that matters is kept either way: no destructive
purge happens without a checksum-verified copy elsewhere.

Journal decoding is honest rather than fatal: undecodable bytes are replaced
and the affected lines count as torn, because maintenance never raises for a
damaged cache. (The retrieval store's ``_load_journal`` catches only
``OSError``; an undecodable journal is a latent error there that this module
deliberately does not reproduce.)

``prune_cache`` -- deliberately omitted, and this is the documented decision:

* the cache key is ``sha256(fingerprint + ":" + sent_text)`` and the stored
  file keeps only the hash and the vector: the fingerprint is NOT recoverable
  from the file, so no entry can be selected by provider or model;
* the format carries no timestamp, no access count and no other recency signal,
  and the JSON insertion order is NOT a safe recency signal: journal replay and
  last-wins overrides reorder entries, and a cache hit never rewrites a file;
* the cache is recomputable RNA, so partial eviction has no safe selection rule
  to justify -- ``reset_cache`` (optionally with a verified backup) is the
  honest operation. A prune built on any of the above would be faked semantics
  the file data cannot support, so it does not exist here.

CLI: ``python -m cache_maintenance <stats|verify|compact|reset> <path>
[--backup PATH]`` prints the report as JSON on stdout; exit codes are 0 success,
1 a loud refusal naming the path, 2 usage (argparse).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rhizoma.core.stores import (
    EMBED_CACHE_JOURNAL_SUFFIX,
    EMBED_SIDECAR_VERSION_KEY,
    _JsonFileCache,
)

# The journal line grammar is the store's own contract: reuse its parser so a
# valid/torn judgement here can never drift from what the retrieval path wrote.
_parse_journal_line = _JsonFileCache._parse_journal_line
# The journal header (the additive version stamp) is the store's own contract
# too: reuse its header check so maintenance skips the stamp exactly as the
# retrieval path's loader does.
_is_journal_header = _JsonFileCache._is_journal_header


class CacheMaintenanceError(Exception):
    """An explicit curation action was refused; the message names the path."""


def _journal_path_for(target: Path) -> Path:
    """The journal sibling of a snapshot path, exactly as the store names it."""
    return target.with_name(target.name + EMBED_CACHE_JOURNAL_SUFFIX)


def _is_numeric_vector(value: Any) -> bool:
    """A JSON vector: a list of real numbers. Bools are not numbers."""
    return isinstance(value, list) and all(
        isinstance(item, (int, float)) and not isinstance(item, bool)
        for item in value
    )


def _entry_count(entries: Dict[str, Any]) -> int:
    """The number of cache entries, excluding the additive version stamp.

    T16 stamped every snapshot with a top-level ``sidecar_version`` key; the
    stamp is metadata, not a cached vector, so it is never counted as an entry
    and never reported as an invalid vector.
    """
    return sum(1 for key in entries if key != EMBED_SIDECAR_VERSION_KEY)


def _is_versioned_envelope(loaded: Dict[str, Any]) -> bool:
    """The ``rerank.json`` family shape: an integer ``version`` + ``entries``.

    A flat embedding snapshot is keyed by 64-char sha256 hex, so it can never
    carry these two keys; the check exists to refuse the wrong shape loudly
    instead of misreading it.
    """
    version = loaded.get("version")
    entries = loaded.get("entries")
    return (
        isinstance(version, int)
        and not isinstance(version, bool)
        and isinstance(entries, dict)
    )


def _read_snapshot(
    target: Path,
) -> Tuple[bool, Optional[int], str, Optional[str], Optional[Dict[str, Any]]]:
    """``(present, bytes, status, reason, loaded)`` -- never raises.

    ``status`` is ``"ok"`` (a JSON object), ``"missing"`` (no file) or
    ``"corrupt"`` (unreadable, not a regular file, not valid JSON, or a
    top-level shape that is not an object). ``reason`` explains anything but
    ``"ok"`` and ``"missing"``.
    """
    if not target.exists():
        return False, None, "missing", None, None
    if not target.is_file():
        return True, None, "corrupt", "path exists but is not a regular file", None
    size = target.stat().st_size
    try:
        data = target.read_bytes()
    except OSError as exc:
        return True, size, "corrupt", f"snapshot unreadable: {exc}", None
    try:
        loaded = json.loads(data)
    except ValueError as exc:
        # ValueError covers json.JSONDecodeError and UnicodeDecodeError:
        # undecodable bytes are corrupt data, never a raise.
        return True, size, "corrupt", f"snapshot is not valid JSON: {exc}", None
    if not isinstance(loaded, dict):
        return (
            True,
            size,
            "corrupt",
            f"snapshot top level must be a JSON object, got {type(loaded).__name__}",
            None,
        )
    return True, size, "ok", None, loaded


def _read_journal(
    target: Path,
) -> Tuple[bool, Optional[int], int, List[Tuple[str, Any]], int, Optional[str]]:
    """``(present, bytes, lines, valid_records_in_order, torn, reason)``.

    Mirrors ``stores._JsonFileCache._load_journal``: blank lines are skipped
    and not counted; every other non-blank line is one journal line; a line
    that does not parse to ``{"k": non-empty str, "v": ...}`` is torn --
    counted, never applied. Undecodable bytes are replaced, so a damaged
    journal is reported as data instead of raising.
    """
    path = _journal_path_for(target)
    if not path.exists():
        return False, None, 0, [], 0, None
    if not path.is_file():
        return True, None, 0, [], 0, "journal exists but is not a regular file"
    size = path.stat().st_size
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return True, size, 0, [], 0, f"journal unreadable: {exc}"
    text = raw.decode("utf-8", errors="replace")
    lines = 0
    torn = 0
    records: List[Tuple[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if _is_journal_header(line):
            # The version stamp is a header line, not an entry and not a torn
            # line: metadata, skipped exactly as the store's loader skips it.
            continue
        lines += 1
        record = _parse_journal_line(line)
        if record is None:
            torn += 1
            continue
        records.append(record)
    return True, size, lines, records, torn, None


# --- cache_stats ---------------------------------------------------------------


@dataclass(frozen=True)
class CacheStats:
    """The on-disk shape of one cache, as data -- never a raise.

    ``snapshot_status`` is ``"ok"``, ``"missing"`` or ``"corrupt"``;
    ``snapshot_reason`` explains anything but ``"ok"`` and ``"missing"``.
    ``journal_reason`` is set when the journal exists but cannot be read.
    ``dims`` are the sorted distinct lengths of every usable numeric vector on
    disk (snapshot values plus valid journal values, before replay dedup).
    """

    path: str
    snapshot_present: bool
    snapshot_bytes: Optional[int]
    snapshot_entries: int
    snapshot_status: str
    snapshot_reason: Optional[str]
    journal_present: bool
    journal_bytes: Optional[int]
    journal_lines: int
    journal_valid_lines: int
    journal_torn_lines: int
    journal_reason: Optional[str]
    dims: Tuple[int, ...]


def cache_stats(path: Any) -> CacheStats:
    """Report the shape of the cache at *path* as data. Read-only; never writes.

    A missing, corrupt or wrong-shaped cache is reported, never raised: the
    retrieval path treats any of those as an empty cache, and maintenance
    reports what the bytes claim instead of failing over a typo.
    """
    target = Path(str(path))
    present, size, status, reason, loaded = _read_snapshot(target)
    entries = _entry_count(loaded) if loaded is not None else 0
    (
        j_present,
        j_size,
        j_lines,
        records,
        j_torn,
        j_reason,
    ) = _read_journal(target)
    values: List[Any] = list(loaded.values()) if loaded is not None else []
    values.extend(value for _key, value in records)
    dims = tuple(sorted({len(value) for value in values if _is_numeric_vector(value)}))
    return CacheStats(
        path=str(target),
        snapshot_present=present,
        snapshot_bytes=size,
        snapshot_entries=entries,
        snapshot_status=status,
        snapshot_reason=reason,
        journal_present=j_present,
        journal_bytes=j_size,
        journal_lines=j_lines,
        journal_valid_lines=len(records),
        journal_torn_lines=j_torn,
        journal_reason=j_reason,
        dims=dims,
    )


# --- verify_cache ----------------------------------------------------------------


@dataclass(frozen=True)
class CacheReport:
    """The read-only consistency result of one cache.

    ``entries`` is the effective entry count after replaying the journal over
    the snapshot (last entry for a key wins). ``shadowed_keys`` are journal keys
    that also exist in the snapshot; ``repeated_keys`` are keys stored more than
    once inside the journal -- together, the duplicate keys. ``invalid_vectors``
    are effective keys whose value is not a numeric vector; ``dims`` the sorted
    distinct lengths of the effective numeric vectors, and ``length_mismatch``
    says when those lengths disagree. ``valid`` is False exactly when there are
    ``errors`` (a corrupt snapshot or an unreadable journal); a missing cache is
    valid and empty.
    """

    path: str
    snapshot_entries: int
    journal_records: int
    entries: int
    torn_lines: int
    shadowed_keys: Tuple[str, ...]
    repeated_keys: Tuple[str, ...]
    invalid_vectors: Tuple[str, ...]
    dims: Tuple[int, ...]
    length_mismatch: bool
    valid: bool
    errors: Tuple[str, ...]


def verify_cache(path: Any) -> CacheReport:
    """Check the cache at *path* for consistency. Read-only; never writes.

    Parses the snapshot, replays the journal in order (last wins, torn lines
    skipped) and reports the outcome. A corrupt snapshot makes the report
    invalid but the journal is still replayed and reported; a journal that
    cannot be read is an error. A missing cache is valid and empty.
    """
    target = Path(str(path))
    errors: List[str] = []
    _present, _size, status, reason, loaded = _read_snapshot(target)
    if status == "corrupt":
        errors.append(f"snapshot: {reason}")
    snapshot = loaded if loaded is not None else {}

    (
        j_present,
        _j_size,
        _j_lines,
        records,
        torn,
        j_reason,
    ) = _read_journal(target)
    if j_present and j_reason:
        errors.append(f"journal: {j_reason}")

    effective = dict(snapshot)
    shadowed: set = set()
    repeated: set = set()
    seen_journal_keys: set = set()
    for key, value in records:
        if key in snapshot:
            shadowed.add(key)
        if key in seen_journal_keys:
            repeated.add(key)
        seen_journal_keys.add(key)
        effective[key] = value

    invalid = sorted(
        key
        for key, value in effective.items()
        if key != EMBED_SIDECAR_VERSION_KEY and not _is_numeric_vector(value)
    )
    dims = tuple(
        sorted(
            {len(value) for value in effective.values() if _is_numeric_vector(value)}
        )
    )
    return CacheReport(
        path=str(target),
        snapshot_entries=_entry_count(snapshot),
        journal_records=len(records),
        entries=_entry_count(effective),
        torn_lines=torn,
        shadowed_keys=tuple(sorted(shadowed)),
        repeated_keys=tuple(sorted(repeated)),
        invalid_vectors=tuple(invalid),
        dims=dims,
        length_mismatch=len(dims) > 1,
        valid=not errors,
        errors=tuple(errors),
    )


# --- compact_cache ---------------------------------------------------------------


@dataclass(frozen=True)
class CompactReport:
    """The outcome of one fold.

    ``snapshot_entries_before`` is what the snapshot held; ``journal_lines_folded``
    every non-blank journal line folded away (torn included); ``entries_after``
    the effective entries of the folded snapshot; ``bytes_before`` the snapshot
    plus journal bytes before, ``bytes_after`` the folded snapshot's bytes.
    ``no_op`` is True exactly when there was nothing to fold (journal absent or
    line-free), in which case nothing was written and nothing was removed.
    ``reason`` explains a no-op or a journal removal that failed.
    """

    path: str
    no_op: bool
    reason: Optional[str]
    snapshot_entries_before: int
    journal_lines_folded: int
    journal_torn_lines: int
    entries_after: int
    bytes_before: int
    bytes_after: int
    journal_removed: bool


def _serialize_snapshot(entries: Dict[str, Any]) -> bytes:
    """The deterministic snapshot text: sorted keys, 2-space indent, newline."""
    return (
        json.dumps(entries, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def compact_cache(path: Any) -> CompactReport:
    """Fold the journal into the snapshot, atomically and deterministically.

    Refuses loudly (``CacheMaintenanceError``) on a corrupt snapshot, a
    versioned sidecar shape, or an unreadable journal -- before any write or
    delete, so the existing files are never destroyed and no temp debris is
    left. Otherwise the folded snapshot (sorted keys, 2-space indent, trailing
    newline) replaces the old one via temp + fsync + ``os.replace`` while the
    journal is still whole, and the journal is unlinked only afterwards.

    No-op, pinned: journal absent or with zero non-blank lines writes nothing
    and removes nothing. Any non-blank journal line folds -- torn lines
    included -- because a line nobody can apply still has to fold away, or a
    damaged journal would grow forever.
    """
    target = Path(str(path))
    _present, size, status, reason, loaded = _read_snapshot(target)
    if status == "corrupt":
        raise CacheMaintenanceError(
            f"corrupt snapshot at {target}: {reason}; refusing to compact -- "
            "existing files are untouched"
        )
    if loaded is not None and _is_versioned_envelope(loaded):
        raise CacheMaintenanceError(
            f"snapshot at {target} carries a versioned sidecar shape "
            "(version + entries); cache maintenance targets the flat embedding "
            "snapshot, refusing to fold into it"
        )
    snapshot = loaded if loaded is not None else {}

    (
        j_present,
        j_size,
        j_lines,
        records,
        torn,
        j_reason,
    ) = _read_journal(target)
    if j_present and j_reason:
        raise CacheMaintenanceError(
            f"journal at {_journal_path_for(target)} cannot be read ({j_reason}); "
            "refusing to fold -- existing files are untouched"
        )

    snapshot_bytes = size or 0
    journal_bytes = j_size or 0
    if not j_present or j_lines == 0:
        return CompactReport(
            path=str(target),
            no_op=True,
            reason="journal absent" if not j_present else "journal has no lines",
            snapshot_entries_before=_entry_count(snapshot),
            journal_lines_folded=0,
            journal_torn_lines=0,
            entries_after=_entry_count(snapshot),
            bytes_before=snapshot_bytes + journal_bytes,
            bytes_after=snapshot_bytes,
            journal_removed=False,
        )

    effective = dict(snapshot)
    for key, value in records:
        effective[key] = value
    # The folded snapshot keeps the additive version stamp (it is still a v1
    # snapshot); only the entry counts below exclude it.
    payload = _serialize_snapshot(effective)

    # Same directory (a rename across filesystems is not atomic) and a name no
    # reader will mistake for the cache itself -- the store's own temp shape.
    temp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(temp_path, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
    except OSError as exc:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise CacheMaintenanceError(
            f"could not write the folded snapshot at {target}: {exc}; "
            "existing files are untouched"
        ) from exc

    # The snapshot is durable now: only then may the journal go.
    journal_removed = True
    removal_reason = None
    try:
        os.unlink(_journal_path_for(target))
    except FileNotFoundError:
        pass  # vanished concurrently; there is nothing left to fold away
    except OSError as exc:
        journal_removed = False
        removal_reason = (
            f"snapshot folded but the journal could not be removed: {exc}; "
            "replaying it again is idempotent"
        )
    return CompactReport(
        path=str(target),
        no_op=False,
        reason=removal_reason,
        snapshot_entries_before=_entry_count(snapshot),
        journal_lines_folded=j_lines,
        journal_torn_lines=torn,
        entries_after=_entry_count(effective),
        bytes_before=snapshot_bytes + journal_bytes,
        bytes_after=len(payload),
        journal_removed=journal_removed,
    )


# --- reset_cache ------------------------------------------------------------------


@dataclass(frozen=True)
class ResetReport:
    """The outcome of one purge.

    ``removed`` lists the deleted paths (snapshot first, then journal);
    ``bytes_freed`` their combined size, removed from the cache location
    whether unlinked or moved to the verified backup; ``entries_removed`` the
    effective entries of the parseable portion of the cache (a corrupt
    snapshot contributes bytes but no parseable entries); ``journal_lines_removed``
    the journal lines that existed. ``backup_path`` / ``backup_journal_path``
    are the destinations the snapshot / journal were moved to, or ``None``
    when no backup was asked for (or the journal had no file to move).
    """

    path: str
    backup_path: Optional[str]
    backup_journal_path: Optional[str]
    removed: Tuple[str, ...]
    bytes_freed: int
    entries_removed: int
    journal_lines_removed: int


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _copy_verified(source: Path, dest: Path) -> None:
    """Copy *source* to *dest* atomically and verify the copy by size + sha256.

    Raises ``CacheMaintenanceError`` on any failure, having removed this
    module's own partial artifact; the source is never touched here -- removal
    of the cache files happens only after every backup copy is verified.
    """
    data = source.read_bytes()
    digest = _sha256_bytes(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        with open(temp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, dest)
    except OSError as exc:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise CacheMaintenanceError(
            f"backup copy failed for {source}: {exc}; the cache is untouched"
        ) from exc
    if dest.stat().st_size != len(data) or _sha256_bytes(dest.read_bytes()) != digest:
        try:
            os.unlink(dest)
        except OSError:
            pass
        raise CacheMaintenanceError(
            f"backup verification failed for {source}: the copy at {dest} does "
            "not match the source bytes; the cache is untouched"
        )


def reset_cache(path: Any, *, backup_path: Optional[Any] = None) -> ResetReport:
    """Purge the derived RNA at *path*. Loud on a missing cache; never a sibling.

    Refuses with ``CacheMaintenanceError`` when neither the snapshot nor the
    journal exists ("no cache files to reset at <path>"). With ``backup_path``
    the cache's files are first copied to the chosen backup location (snapshot
    to ``backup_path``, journal to ``backup_path + ".journal"``) and verified
    by size and sha256 before a single source is removed; an existing backup
    path -- either destination -- refuses, and a failed copy or verification
    removes this module's own partial artifacts and refuses loudly, leaving
    the cache untouched. Removal is snapshot then journal: a crash between the
    two unlinks leaves the journal alone, and the store replays a journal over
    a missing snapshot as a valid (colder) cache, so either residual state is
    consistent. Only the two exact paths are touched -- ``rerank.json`` and
    every other sibling stay as they are.
    """
    target = Path(str(path))
    journal = _journal_path_for(target)
    candidates = ((target, "embedding"), (journal, "embedding_journal"))
    existing = [(candidate, kind) for candidate, kind in candidates if candidate.exists()]
    if not existing:
        raise CacheMaintenanceError(
            f"no cache files to reset at {target}; nothing to purge"
        )

    # Best-effort entry count from the parseable portion; never raises, because
    # a corrupt cache is exactly what a reset purges.
    _present, _size, _status, _reason, loaded = _read_snapshot(target)
    snapshot = loaded if loaded is not None else {}
    _jp, _js, j_lines, records, _jt, _jr = _read_journal(target)
    effective = dict(snapshot)
    for key, value in records:
        effective[key] = value
    entries_removed = _entry_count(effective)

    backup_dest: Optional[Path] = None
    backup_journal_dest: Optional[Path] = None
    journal_backup_reported: Optional[str] = None
    if backup_path is not None:
        backup_dest = Path(str(backup_path))
        backup_journal_dest = Path(str(backup_path) + ".journal")
        for dest in (backup_dest, backup_journal_dest):
            if dest.exists():
                raise CacheMaintenanceError(
                    f"backup path already exists: {dest}; refusing to overwrite a "
                    "previous backup -- the cache is untouched"
                )
        # Every copy is verified before a single source is removed, so a
        # failed backup leaves the cache exactly as it was.
        created_dests: List[Path] = []
        try:
            for source, _kind in existing:
                dest = backup_dest if source == target else backup_journal_dest
                _copy_verified(source, dest)
                created_dests.append(dest)
        except CacheMaintenanceError:
            # Remove this act's own partial artifacts; a previous backup at
            # either destination was already refused above, so nothing of the
            # user's is ever deleted here.
            for dest in created_dests:
                try:
                    os.unlink(dest)
                except OSError:
                    pass
            raise
        journal_backup_reported = (
            str(backup_journal_dest) if any(source == journal for source, _ in existing) else None
        )

    bytes_freed = 0
    removed: List[str] = []
    for candidate, _kind in existing:
        try:
            size = candidate.stat().st_size
            os.unlink(candidate)
        except OSError as exc:
            raise CacheMaintenanceError(
                f"could not remove {candidate}: {exc}; cache partially reset "
                f"({len(removed)} file(s) already removed)"
            ) from exc
        bytes_freed += size
        removed.append(str(candidate))
    return ResetReport(
        path=str(target),
        backup_path=str(backup_dest) if backup_dest is not None else None,
        backup_journal_path=journal_backup_reported,
        removed=tuple(removed),
        bytes_freed=bytes_freed,
        entries_removed=entries_removed,
        journal_lines_removed=j_lines,
    )


# --- CLI --------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cache_maintenance",
        description=(
            "Opt-in maintenance for the derived RNA caches: the flat "
            "{hash: vector} embedding snapshot and its .journal sibling."
        ),
    )
    sub = parser.add_subparsers(dest="operation", required=True)
    for name, help_text in (
        ("stats", "report the on-disk shape as JSON (read-only, never raises)"),
        ("verify", "replay snapshot + journal and report consistency (read-only)"),
        ("compact", "fold the journal into a deterministic snapshot, atomically"),
    ):
        operation = sub.add_parser(name, help=help_text)
        operation.add_argument(
            "path", help="the cache snapshot path (its journal is the .journal sibling)"
        )
    reset = sub.add_parser("reset", help="purge the derived RNA, optionally after a verified backup")
    reset.add_argument(
        "path", help="the cache snapshot path (its journal is the .journal sibling)"
    )
    reset.add_argument(
        "--backup",
        default=None,
        help="backup location: the cache files are moved there (snapshot to PATH, "
        "journal to PATH.journal) and verified before anything is removed",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """``python -m cache_maintenance <stats|verify|compact|reset> <path> [--backup PATH]``.

    Prints the report as JSON on stdout. Exit codes: 0 success, 1 a loud
    refusal naming the path (on stderr), 2 usage (argparse).
    """
    args = _build_parser().parse_args(argv)
    try:
        if args.operation == "stats":
            report = cache_stats(args.path)
        elif args.operation == "verify":
            report = verify_cache(args.path)
        elif args.operation == "compact":
            report = compact_cache(args.path)
        else:
            report = reset_cache(args.path, backup_path=args.backup)
    except CacheMaintenanceError as exc:
        sys.stderr.write(f"cache_maintenance: {exc}\n")
        return 1
    sys.stdout.write(json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())