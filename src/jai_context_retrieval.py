"""JAI Context Retrieval — context memory/wiki, over the retrieval that exists.

Spec: ``odd/tasks/jai-context-retrieval.md``, T3 (S0, S2, S5).

This is a **parallel module**, not a rewrite. ``ContextRetrieval`` composes a
``SmartRetrieval`` and delegates both tools to it, so the result dictionaries,
the ordering and the numbers are the ones ``smart_retrieval`` already produced:
no key is added, none is renamed and none is dropped. Everything this module
adds lives beside that contract, in two side channels and one switch.

The switch is ``JAI_CTX_MODE``:

``read`` (the default, and today's behaviour)
    The facade delegates and nothing else. No write, no cache, no sidecar, no
    directory: Engram stays read-only and a host that already runs gentle Engram
    sees exactly what it saw before. This is the mode an interactive install
    stays in, so it must remain byte-identical and never create state
    (S5 outranks every other spec in the task).

``full``
    The facade may own its own state, and **only** under the two paths it is
    given: ``JAI_CTX_WIKI_PATH`` (the note rows) and ``JAI_CTX_SIDECAR_PATH``
    (the provenance ledger), both defaulting under
    ``~/.engram/smart-retrieval/jai-context/``. ``engram.db`` is never opened
    for writing by anything here — this module does not even import
    ``sqlite3``. An unknown mode raises instead of falling back, like
    ``NAN_STRATEGY``: a typo that silently picks "read" makes the setting a lie.

Two deliberate shapes:

* **Provenance is a side channel.** ``provenance()`` returns where a note or a
  query came from as its own dictionary. No result ever carries provenance: the
  result contract is frozen, and a side channel that moved it would be a new
  contract.
* **Idempotent ingestion.** ``ingest_note(title, content)`` keys a note on its
  title and the SHA-256 of its content, so re-ingesting the same note adds 0
  rows and writes no bytes at all — not even a rewritten file with the same
  count.

No quality gain is claimed anywhere in this module: it is the same retriever
behind a mode switch, and the point is that read mode cannot have changed it.

Stdlib only, and one import of the sibling module it wraps.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

from smart_retrieval import SmartRetrieval

__all__ = [
    "ContextRetrieval",
    "resolve_mode",
    "resolve_wiki_path",
    "resolve_sidecar_path",
    "load_wiki",
    "save_wiki",
    "load_provenance",
    "save_provenance",
    "content_hash",
    "MODE_ENV",
    "MODES",
    "MODE_READ",
    "MODE_FULL",
    "DEFAULT_MODE",
    "WIKI_PATH_ENV",
    "SIDECAR_PATH_ENV",
    "DEFAULT_SIDECAR_DIR",
    "WIKI_FILENAME",
    "SIDECAR_FILENAME",
    "WIKI_VERSION",
    "PROVENANCE_VERSION",
    "NOTE_SOURCE",
]

# --------------------------------------------------------------------------
# The names. `JAI_CTX_*`, like the provider layer (`provider_config.py`): the
# legacy `NAN_*` family belongs to the retriever being wrapped, not to the mode
# this facade adds, so there is no alias to honour here.
# --------------------------------------------------------------------------

MODE_ENV = "JAI_CTX_MODE"
MODE_READ = "read"
MODE_FULL = "full"
MODES = (MODE_READ, MODE_FULL)
DEFAULT_MODE = MODE_READ

# Where full mode may write. Two files, both under one directory the module owns
# (`~/.engram/smart-retrieval/jai-context/`), because a sidecar that can land
# anywhere is a sidecar nobody can find, back up or delete.
WIKI_PATH_ENV = "JAI_CTX_WIKI_PATH"
SIDECAR_PATH_ENV = "JAI_CTX_SIDECAR_PATH"
DEFAULT_SIDECAR_DIR = "~/.engram/smart-retrieval/jai-context"
WIKI_FILENAME = "wiki.json"
SIDECAR_FILENAME = "provenance.json"

# Shape markers, for the same reason the caches and the invalidation sidecar
# carry one: a future shape change must be able to refuse an old file instead of
# misreading it as the new one.
WIKI_VERSION = 1
PROVENANCE_VERSION = 1

# What `ingest_note` records as the provenance of a note it created. A caller
# may state its own source; the default names the function.
NOTE_SOURCE = "ingest_note"


def _source(env: Optional[Mapping[str, str]] = None) -> Mapping[str, str]:
    """The mapping to read: the caller's, or the process environment."""
    return os.environ if env is None else env


def _text(source: Mapping[str, str], name: str) -> Optional[str]:
    """A non-blank value, or ``None``.

    Blank is absent, exactly as in ``provider_config``: ``JAI_CTX_MODE=`` typed
    as an empty export must fall through to the default instead of becoming a
    third, meaningless mode name.
    """
    raw = source.get(name)
    if raw is None:
        return None
    value = str(raw).strip()
    return value or None


def _normalize_mode(value: Any) -> str:
    """One spelling of the mode decision, shared by the resolver and the facade.

    Surrounding whitespace and case are ignored (a variable typed at a prompt),
    blank means "not stated" and resolves to the default, and anything else
    raises naming the variable, the value and the two names it accepts.
    """
    text = "" if value is None else str(value).strip().lower()
    if not text:
        return DEFAULT_MODE
    if text in MODES:
        return text
    raise ValueError(
        f"unknown {MODE_ENV} value {value!r}; expected one of: {', '.join(MODES)}"
    )


def resolve_mode(env: Optional[Mapping[str, str]] = None) -> str:
    """``JAI_CTX_MODE``: ``read`` (default) or ``full``.

    Unset or blank is ``read``, which is the behaviour every existing install
    already has. An unknown value raises instead of falling back: a mode that
    silently became ``read`` would make ``full`` look like it ran and did
    nothing.
    """
    return _normalize_mode(_source(env).get(MODE_ENV))


def _resolve_path(env, name: str, filename: str) -> str:
    """An explicit path, else the default inside the module's own directory."""
    explicit = _text(_source(env), name)
    if explicit:
        return os.path.expanduser(explicit)
    return os.path.expanduser(os.path.join(DEFAULT_SIDECAR_DIR, filename))


def resolve_wiki_path(env: Optional[Mapping[str, str]] = None) -> str:
    """The note rows: ``JAI_CTX_WIKI_PATH``, else ``<default dir>/wiki.json``."""
    return _resolve_path(env, WIKI_PATH_ENV, WIKI_FILENAME)


def resolve_sidecar_path(env: Optional[Mapping[str, str]] = None) -> str:
    """The provenance ledger: ``JAI_CTX_SIDECAR_PATH``, else ``provenance.json``."""
    return _resolve_path(env, SIDECAR_PATH_ENV, SIDECAR_FILENAME)


def content_hash(content: Any) -> str:
    """The identity of a note's text: SHA-256 of its UTF-8 bytes.

    One function so ingestion, provenance and any later reader cannot disagree
    about what "the same note" means.
    """
    return hashlib.sha256(str(content).encode("utf-8")).hexdigest()


def _now() -> str:
    """One timestamp format for both files: UTC, whole seconds, sortable."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_payload(path: Optional[Any], key: str, version: int) -> List[Dict[str, Any]]:
    """The entries under *key* at *path*; ``[]`` when the file is unusable.

    A missing file, an unreadable one, invalid JSON, a shape that is not the
    documented one and an unknown ``version`` are all the same answer: nothing
    recorded. A damaged sidecar costs a provenance lookup, never a search —
    the same rule the invalidation sidecar follows.
    """
    if not path:
        return []
    try:
        raw = Path(str(path)).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return []
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []
    if payload.get("version") != version:
        return []
    entries = payload.get(key)
    if not isinstance(entries, list):
        return []
    return [dict(entry) for entry in entries if isinstance(entry, dict)]


def _write_payload(
    path: Optional[Any], key: str, version: int, entries: Iterable[Mapping[str, Any]]
) -> Optional[str]:
    """Write *entries* under *key* at *path*, atomically, and return the path.

    Scratch file beside the target and ``os.replace`` into place, so a
    concurrent reader sees the previous file or the new one, never half of
    either. A path of ``None`` writes nothing.
    """
    if not path:
        return None
    payload = {"version": version, key: [dict(entry) for entry in entries]}
    target = Path(str(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_name(target.name + ".tmp")
    scratch.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(scratch, target)
    return str(target)


def load_wiki(path: Optional[Any]) -> List[Dict[str, Any]]:
    """The note rows at *path*, in ingestion order; ``[]`` when unusable."""
    return _read_payload(path, "notes", WIKI_VERSION)


def save_wiki(path: Optional[Any], notes: Iterable[Mapping[str, Any]]) -> Optional[str]:
    """Write the note rows at *path* and return the path written."""
    return _write_payload(path, "notes", WIKI_VERSION, notes)


def load_provenance(path: Optional[Any]) -> List[Dict[str, Any]]:
    """The provenance entries at *path*; ``[]`` when unusable."""
    return _read_payload(path, "provenance", PROVENANCE_VERSION)


def save_provenance(
    path: Optional[Any], entries: Iterable[Mapping[str, Any]]
) -> Optional[str]:
    """Write the provenance entries at *path* and return the path written."""
    return _write_payload(path, "provenance", PROVENANCE_VERSION, entries)


def _note_key(note_id: int) -> str:
    """The ledger key of a note: ids and queries are keyed apart on purpose."""
    return f"id:{int(note_id)}"


def _provenance_key(query_or_id: Union[int, str]) -> Tuple[str, str]:
    """``(kind, key)`` for a lookup.

    An ``int`` is a note id and a ``str`` is a query, and the two spell different
    keys, so a digit-only query can never report a note's provenance. A boolean
    and any other type are refused: a silent ``True == 1`` would report note 1.
    """
    if isinstance(query_or_id, bool) or not isinstance(query_or_id, (int, str)):
        raise TypeError(
            "provenance() takes a memory id (int) or a query (str), got "
            f"{type(query_or_id).__name__}"
        )
    if isinstance(query_or_id, int):
        return "note", _note_key(query_or_id)
    return "query", query_or_id.strip()


class ContextRetrieval:
    """Context memory/wiki in front of a ``SmartRetrieval``.

    Args:
        retrieval: The retriever to delegate to. ``None`` constructs the default
            ``SmartRetrieval()``, which is what a host that just wants the
            shipped behaviour gets; a caller that already built one passes it,
            and then the facade adds nothing between the caller and it.
        mode: ``read`` or ``full``. ``None`` resolves ``JAI_CTX_MODE``. An
            explicit argument wins over the environment, like every other
            setting in this repository, and an unknown value raises.
        env: The mapping to resolve the mode and the two paths from. ``None``
            reads the process environment.
        wiki_path / sidecar_path: The two files full mode may write. ``None``
            resolves ``JAI_CTX_WIKI_PATH`` / ``JAI_CTX_SIDECAR_PATH``, then the
            default under ``~/.engram/smart-retrieval/jai-context/``.

    The facade is a seam, not a second retriever: it holds no cache, no corpus
    and no state of its own beyond the two sidecars full mode owns.
    """

    def __init__(
        self,
        retrieval: Optional[SmartRetrieval] = None,
        mode: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        wiki_path: Optional[Any] = None,
        sidecar_path: Optional[Any] = None,
    ):
        self.env: Mapping[str, str] = (
            os.environ if env is None else env
        )
        self.mode: str = (
            resolve_mode(self.env) if mode is None else _normalize_mode(mode)
        )
        self.wiki_path: str = (
            os.path.expanduser(str(wiki_path))
            if wiki_path
            else resolve_wiki_path(self.env)
        )
        self.sidecar_path: str = (
            os.path.expanduser(str(sidecar_path))
            if sidecar_path
            else resolve_sidecar_path(self.env)
        )
        self.retrieval: SmartRetrieval = (
            SmartRetrieval() if retrieval is None else retrieval
        )

    # -- the two tools, delegated verbatim --------------------------------

    @property
    def full(self) -> bool:
        """Whether this retriever may write its own sidecars."""
        return self.mode == MODE_FULL

    @property
    def related_diagnostics(self) -> Dict[str, Any]:
        """Why the last ``related()`` returned what it returned (delegate's)."""
        return getattr(self.retrieval, "related_diagnostics", {})

    def search(
        self,
        query: str,
        keyword_results: Optional[List[Dict[str, Any]]] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """``SmartRetrieval.smart_search``, with the frozen result keys.

        Delegated with the same arguments and returned untouched: read mode's
        contract is that this list is byte-identical to the delegate's, and a
        search never writes, in either mode.
        """
        return self.retrieval.smart_search(
            query, keyword_results=keyword_results, top_k=top_k
        )

    def related(
        self,
        obs_id: int,
        content: Optional[str] = None,
        corpus: Optional[List[Dict[str, Any]]] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """``SmartRetrieval.find_related``, with its four result keys."""
        return self.retrieval.find_related(
            obs_id, content=content, corpus=corpus, top_k=top_k
        )

    # -- the side channels ------------------------------------------------

    def wiki_index(self) -> Dict[str, Any]:
        """A read-only view of the note rows, in ingestion order.

        Read-only in both modes, and tolerant of a missing or damaged file: an
        index is a report, so it never creates the file it reports on and never
        rewrites one it could not parse. ``notes`` lists one summary per row,
        without the note text, because an index is what a caller scans and the
        text is what a caller fetches by id.
        """
        notes = load_wiki(self.wiki_path)
        return {
            "mode": self.mode,
            "path": self.wiki_path,
            "exists": os.path.exists(self.wiki_path),
            "count": len(notes),
            "notes": [
                {
                    "id": note.get("id"),
                    "title": str(note.get("title", "")),
                    "content_hash": str(note.get("content_hash", "")),
                    "created_at": note.get("created_at"),
                }
                for note in notes
            ],
        }

    def provenance(self, query_or_id: Union[int, str]) -> Dict[str, Any]:
        """Where a note or a query came from: a lookup, never a result key.

        The returned dictionary always has the same keys, so a caller can read
        ``found`` instead of branching on the shape. ``id``/``title``/
        ``content_hash``/``source``/``recorded_at`` describe the recording when
        one exists and are empty or ``None`` when it does not.

        This is a side channel by design: the result dictionaries of ``search``
        and ``related`` are a frozen contract and never carry provenance, so the
        two cannot drift into one shape.
        """
        kind, key = _provenance_key(query_or_id)
        entry: Optional[Dict[str, Any]] = None
        for candidate in reversed(load_provenance(self.sidecar_path)):
            if candidate.get("kind") == kind and candidate.get("key") == key:
                entry = candidate
                break
        found = entry is not None
        return {
            "mode": self.mode,
            "kind": kind,
            "key": key,
            "found": found,
            "id": entry.get("id") if found else None,
            "title": str(entry.get("title", "")) if found else "",
            "content_hash": str(entry.get("content_hash", "")) if found else "",
            "source": str(entry.get("source", "")) if found else "",
            "recorded_at": entry.get("recorded_at") if found else None,
        }

    # -- the one write ----------------------------------------------------

    def ingest_note(
        self, title: str, content: Any, source: str = NOTE_SOURCE
    ) -> Dict[str, Any]:
        """Record one note in the wiki, once.

        Idempotent by ``(title, content_hash)``: re-ingesting the same note
        returns the same row with ``added: 0`` and writes **no bytes at all**,
        not even a rewrite of an unchanged file. A note is the same note when
        its title and its content are the same; the same text under a different
        title is a different note, because the title is what an index shows.

        Read mode refuses: it owns no state, so a write here would be a state
        the rest of read mode's contract says cannot exist. ``PermissionError``
        names the variable to set instead of silently writing.
        """
        if not self.full:
            raise PermissionError(
                "ingest_note() writes the wiki and this retriever is in "
                f"{MODE_READ!r} mode, which owns no state; set "
                f"{MODE_ENV}={MODE_FULL} to let it write under "
                f"{WIKI_PATH_ENV} / {SIDECAR_PATH_ENV}"
            )

        note_title = "" if title is None else str(title)
        text = "" if content is None else str(content)
        digest = content_hash(text)

        notes = load_wiki(self.wiki_path)
        for note in notes:
            if note.get("title") == note_title and note.get("content_hash") == digest:
                return self._ingested(note, notes, added=0)

        note_id = max((int(note.get("id") or 0) for note in notes), default=0) + 1
        recorded_at = _now()
        note = {
            "id": note_id,
            "title": note_title,
            "content": text,
            "content_hash": digest,
            "created_at": recorded_at,
        }
        notes.append(note)
        save_wiki(self.wiki_path, notes)

        # One ledger entry per recorded note: the wiki says what, the ledger says
        # where it came from. Both are written before this call returns, so a
        # row never exists without its provenance.
        entries = load_provenance(self.sidecar_path)
        entries.append(
            {
                "kind": "note",
                "key": _note_key(note_id),
                "id": note_id,
                "title": note_title,
                "content_hash": digest,
                "source": str(source),
                "recorded_at": recorded_at,
            }
        )
        save_provenance(self.sidecar_path, entries)
        return self._ingested(note, notes, added=1)

    def _ingested(
        self, note: Mapping[str, Any], notes: List[Dict[str, Any]], added: int
    ) -> Dict[str, Any]:
        """The ingestion report: same keys whether a row was added or not."""
        return {
            "id": note.get("id"),
            "title": str(note.get("title", "")),
            "content_hash": str(note.get("content_hash", "")),
            "created_at": note.get("created_at"),
            "added": added,
            "total": len(notes),
            "wiki_path": self.wiki_path,
            "sidecar_path": self.sidecar_path,
        }
