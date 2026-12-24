"""Rhizoma — context memory/wiki, over the retrieval that exists.

Spec: ``odd/tasks/rhizoma-rebrand.md``, T1 (S1, S4). The facade was
``jai_context_retrieval.ContextRetrieval``; the module is now ``rhizoma`` and
the class keeps its name, with ``Rhizoma`` as the rebrand alias (S4).

Spec: ``odd/tasks/jai-context-retrieval.md``, T3 (S0, S2, S5) and T4 (S0, S1, S2).

This is a **parallel module**, not a rewrite. ``ContextRetrieval`` composes a
``SmartRetrieval`` and delegates both tools to it, so the result dictionaries,
the ordering and the numbers are the ones ``rhizoma_core`` already produced:
no key is added, none is renamed and none is dropped. Everything this module
adds lives beside that contract, in three side channels and one switch.

The switch is ``RHIZOMA_MODE``, with the legacy ``JAI_CTX_MODE`` still honoured
as the second link of the chain (S4):

``read`` (the default, and today's behaviour)
    The facade delegates and nothing else. No write, no cache, no sidecar, no
    directory: Engram stays read-only and a host that already runs gentle Engram
    sees exactly what it saw before. This is the mode an interactive install
    stays in, so it must remain byte-identical and never create state
    (S5 outranks every other spec in the task).

``full``
    The facade may own its own state, and **only** under the two paths it is
    given: ``RHIZOMA_WIKI_PATH`` (the note rows) and ``RHIZOMA_SIDECAR_PATH``
    (the provenance ledger), each with its legacy ``JAI_CTX_*`` spelling as the
    fallback, both defaulting under
    ``~/.engram/smart-retrieval/jai-context/``. Two files are derived from
    those, never configured separately: ``links.json`` beside the notes and
    ``invalidations.json`` beside the provenance ledger (or wherever
    ``NAN_INVALIDATIONS_PATH`` already points the reader). ``engram.db`` is
    never opened for writing by anything here — this module does not even import
    ``sqlite3``. An unknown mode raises instead of falling back, like
    ``NAN_STRATEGY``: a typo that silently picks "read" makes the setting a lie.

Three deliberate shapes (T4 adds the two after the first):

* **Provenance is a side channel.** ``provenance()`` returns where a note or a
  query came from as its own dictionary — including the note's ``source_path``
  and its ``created_at``/``updated_at``, read from the wiki row when one exists.
  No result ever carries provenance: the result contract is frozen, and a side
  channel that moved it would be a new contract.
* **Links are derived, never generated.** ``context_links(note_or_query)``
  answers the backlinks (notes whose ``[[target]]`` link resolves to the subject)
  and the unlinked mentions (notes that use every one of the subject's 3+
  character terms and link to it nowhere) with a deterministic scan of the note
  rows: one tokeniser, one closed stopword list, no model, no network. It is
  computed in memory in ``read`` mode and stored in a ``links.json`` sidecar in
  ``full`` mode, keyed by a content hash so an unchanged answer writes no byte.
* **The invalidation producer only obeys an explicit marker.**
  ``record_invalidations()`` reads whole ``supersedes: <id>`` lines from the
  notes and appends the matching entries through ``contradiction``'s own
  ``save_invalidations`` — the writer whose reader ``InvalidationStage`` already
  is. It never calls ``decide()`` and never guesses: prose that carries the word
  records nothing, and a marker naming a note that does not exist is reported as
  unresolved and writes nothing at all.
* **Idempotent ingestion.** ``ingest_note(title, content)`` keys a note on its
  title and the SHA-256 of its content, so re-ingesting the same note adds 0
  rows and writes no bytes at all — not even a rewritten file with the same
  count. The two sidecars follow the same rule: an unchanged derivation and an
  already-recorded invalidation each write nothing.

No quality gain is claimed anywhere in this module: it is the same retriever
behind a mode switch, and the point is that read mode cannot have changed it.
Backlinks and unlinked mentions are a side channel too — a ``dict`` beside the
result, not a scoring change — so no recall gain is claimed for them either.

Stdlib only, plus the sibling modules it wraps or writes for:
``rhizoma_core`` (the retriever it delegates to), ``contradiction`` (the
invalidation sidecar whose reader already exists), ``dedup``'s one tokeniser and
``context_builder`` (the token-budgeted assembly ``context()`` delegates to).
"""

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

from rhizoma.memory.contradiction import (
    NAN_INVALIDATIONS_PATH,
    RELATION_FOR_VERDICT,
    VERDICT_WEIGHTS,
    EdgeDecision,
    InvalidationStage,
    invalidations_from_decisions,
    load_invalidations,
    resolve_invalidations_path,
    save_invalidations,
)
from rhizoma.context.context_builder import build_context
from rhizoma.core.dedup import normalize_tokens
from rhizoma.memory.memory_graph import MemoryGraph, resolve_memory_graph_path
from rhizoma.core.rhizoma_core import SmartRetrieval, resolve_keyword_index

__all__ = [
    "ContextRetrieval",
    "Rhizoma",
    "resolve_mode",
    "resolve_wiki_path",
    "resolve_sidecar_path",
    "resolve_links_path",
    "load_wiki",
    "save_wiki",
    "load_provenance",
    "save_provenance",
    "load_links",
    "save_links",
    "derive_links",
    "note_terms",
    "extract_links",
    "supersedes_targets",
    "content_hash",
    "LINK_STOPWORDS",
    "MIN_TERM_LENGTH",
    "MODE_ENV",
    "MODE_LEGACY_ENV",
    "MODES",
    "MODE_READ",
    "MODE_FULL",
    "DEFAULT_MODE",
    "WIKI_PATH_ENV",
    "WIKI_PATH_LEGACY_ENV",
    "SIDECAR_PATH_ENV",
    "SIDECAR_PATH_LEGACY_ENV",
    "DEFAULT_SIDECAR_DIR",
    "WIKI_FILENAME",
    "SIDECAR_FILENAME",
    "LINKS_FILENAME",
    "WIKI_VERSION",
    "PROVENANCE_VERSION",
    "LINKS_VERSION",
    "SUPERSEDES_MARKER",
    "NOTE_SOURCE",
]

# --------------------------------------------------------------------------
# The names. `RHIZOMA_*` is the head of the chain, with the legacy `JAI_CTX_*`
# spelling as the second link (T1, S4): an install that already works keeps
# resolving byte-identically when no Rhizoma variable is set. The retriever's
# own `NAN_*` family belongs to the layer being wrapped, not to the mode this
# facade adds.
# --------------------------------------------------------------------------

MODE_ENV = "RHIZOMA_MODE"
MODE_LEGACY_ENV = "JAI_CTX_MODE"
MODE_READ = "read"
MODE_FULL = "full"
MODES = (MODE_READ, MODE_FULL)
DEFAULT_MODE = MODE_READ

# Where full mode may write. Two files, both under one directory the module owns
# (`~/.engram/smart-retrieval/jai-context/`), because a sidecar that can land
# anywhere is a sidecar nobody can find, back up or delete.
WIKI_PATH_ENV = "RHIZOMA_WIKI_PATH"
WIKI_PATH_LEGACY_ENV = "JAI_CTX_WIKI_PATH"
SIDECAR_PATH_ENV = "RHIZOMA_SIDECAR_PATH"
SIDECAR_PATH_LEGACY_ENV = "JAI_CTX_SIDECAR_PATH"
DEFAULT_SIDECAR_DIR = "~/.engram/smart-retrieval/jai-context"
WIKI_FILENAME = "wiki.json"
SIDECAR_FILENAME = "provenance.json"
# The links sidecar is derived from the notes, so it lives beside them (the
# same rule `contradiction.INVALIDATIONS_FILENAME` follows with the cache it
# sits next to) and never lands anywhere the caller did not point at.
LINKS_FILENAME = "links.json"

# Shape markers, for the same reason the caches and the invalidation sidecar
# carry one: a future shape change must be able to refuse an old file instead of
# misreading it as the new one.
WIKI_VERSION = 1
PROVENANCE_VERSION = 1
LINKS_VERSION = 1

# What `ingest_note` records as the provenance of a note it created. A caller
# may state its own source; the default names the function.
NOTE_SOURCE = "ingest_note"

# The one marker the invalidation producer obeys: a whole line naming the note
# this one replaces. `RELATION_FOR_VERDICT` is the closed table the invalidation
# stage already uses, so the marker and a decision cannot disagree about which
# verdict the word `supersedes` is.
SUPERSEDES_MARKER = "supersedes"
_VERDICT_FOR_MARKER: Dict[str, str] = {
    relation: verdict for verdict, relation in RELATION_FOR_VERDICT.items() if relation
}

# A term has to be 3 characters to name anything: below that, a scanner matches
# prepositions and initials and every note mentions every other note.
MIN_TERM_LENGTH = 3

# Function words that survive the length rule. This is a closed list on purpose:
# an open one would be a guess, and every entry here is a word that carries no
# subject.
LINK_STOPWORDS = frozenset(
    {
        "all", "also", "and", "any", "are", "but", "can", "com", "con",
        "could", "del", "des", "desde", "does", "donde", "each", "entre",
        "era", "esta", "este", "esto", "estos", "estas", "fue", "han",
        "has", "hasta", "have", "hay", "her", "his", "into", "las", "los",
        "mas", "más", "may", "muy", "not", "otra", "otro", "para", "per",
        "pero", "por", "porque", "que", "qué", "según", "segun", "ser",
        "she", "sin", "sobre", "son", "sus", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "those", "todo",
        "todos", "tras", "una", "unas", "uno", "unos", "was", "were",
        "what", "when", "where", "which", "while", "who", "will", "with",
        "would", "you", "your",
    }
)

# `[[Target]]`: the explicit link syntax the scan reads. A target is a note id or
# a note title, and nothing else resolves — an ambiguous or unknown target is not
# a backlink, because guessing one is exactly what this module must not do.
_LINK_RE = re.compile(r"\[\[([^\[\]]{1,200})\]\]")

# `supersedes: <id>`, on a line of its own, case-insensitive, optionally
# indented. Prose that carries the word in a sentence does not match: a marker is
# a statement, not a mention.
_SUPERSEDES_RE = re.compile(
    r"(?im)^[ \t]*" + SUPERSEDES_MARKER + r"[ \t]*:[ \t]*(\d{1,9})[ \t\r]*$"
)


def _source(env: Optional[Mapping[str, str]] = None) -> Mapping[str, str]:
    """The mapping to read: the caller's, or the process environment."""
    return os.environ if env is None else env


def _text(source: Mapping[str, str], name: str) -> Optional[str]:
    """A non-blank value, or ``None``.

    Blank is absent, exactly as in ``provider_config``: ``RHIZOMA_MODE=`` typed
    as an empty export must fall through to the default instead of becoming a
    third, meaningless mode name.
    """
    raw = source.get(name)
    if raw is None:
        return None
    value = str(raw).strip()
    return value or None


def _normalize_mode(value: Any, variable: str = MODE_ENV) -> str:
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
        f"unknown {variable} value {value!r}; expected one of: {', '.join(MODES)}"
    )


def resolve_mode(env: Optional[Mapping[str, str]] = None) -> str:
    """``RHIZOMA_MODE``, then the legacy ``JAI_CTX_MODE``: ``read`` or ``full``.

    Unset or blank is ``read``, which is the behaviour every existing install
    already has. An unknown value raises instead of falling back: a mode that
    silently became ``read`` would make ``full`` look like it ran and did
    nothing, and the error names the variable that actually carried the value.
    """
    source = _source(env)
    for name in (MODE_ENV, MODE_LEGACY_ENV):
        raw = _text(source, name)
        if raw is not None:
            return _normalize_mode(raw, name)
    return DEFAULT_MODE


def _resolve_path(env, names: Tuple[str, ...], filename: str) -> str:
    """An explicit path from the chain, else the default in the module's directory."""
    source = _source(env)
    for name in names:
        explicit = _text(source, name)
        if explicit:
            return os.path.expanduser(explicit)
    return os.path.expanduser(os.path.join(DEFAULT_SIDECAR_DIR, filename))


def resolve_wiki_path(env: Optional[Mapping[str, str]] = None) -> str:
    """The note rows: ``RHIZOMA_WIKI_PATH``, then ``JAI_CTX_WIKI_PATH``, else
    ``<default dir>/wiki.json``."""
    return _resolve_path(env, (WIKI_PATH_ENV, WIKI_PATH_LEGACY_ENV), WIKI_FILENAME)


def resolve_sidecar_path(env: Optional[Mapping[str, str]] = None) -> str:
    """The provenance ledger: ``RHIZOMA_SIDECAR_PATH``, then
    ``JAI_CTX_SIDECAR_PATH``, else ``provenance.json``."""
    return _resolve_path(
        env, (SIDECAR_PATH_ENV, SIDECAR_PATH_LEGACY_ENV), SIDECAR_FILENAME
    )


def resolve_links_path(wiki_path: Optional[Any]) -> str:
    """The links sidecar: beside the notes it is derived from.

    Derived rather than configured, because it is not a third thing to move: the
    notes are its only input and the resolved path is exactly
    ``<dir of the wiki>/links.json``. An explicit ``links_path=`` argument on the
    facade wins, for a caller that keeps its notes elsewhere.
    """
    return str(Path(str(wiki_path)).with_name(LINKS_FILENAME))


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


def load_links(path: Optional[Any]) -> List[Dict[str, Any]]:
    """The links rows at *path*, in the order they were first derived."""
    return _read_payload(path, "links", LINKS_VERSION)


def save_links(path: Optional[Any], entries: Iterable[Mapping[str, Any]]) -> Optional[str]:
    """Write the links rows at *path* and return the path written."""
    return _write_payload(path, "links", LINKS_VERSION, entries)


# -- the deterministic scan ------------------------------------------------


def note_terms(text: Any) -> List[str]:
    """The 3+ character terms of *text*, normalized, de-duplicated and sorted.

    ``dedup.normalize_tokens`` is the project's one tokeniser (case, accents,
    punctuation), reused so a term here and a shingle there cannot disagree. The
    function words in ``LINK_STOPWORDS`` are dropped because every one of them is
    3+ characters, and a term that matches every note names nothing.
    """
    return sorted(
        {
            token
            for token in normalize_tokens(text)
            if len(token) >= MIN_TERM_LENGTH and token not in LINK_STOPWORDS
        }
    )


def extract_links(content: Any) -> List[str]:
    """Every ``[[target]]`` in *content*, in reading order, trimmed."""
    if not isinstance(content, str):
        return []
    return [
        match.group(1).strip()
        for match in _LINK_RE.finditer(content)
        if match.group(1).strip()
    ]


def supersedes_targets(content: Any) -> List[int]:
    """Every id named by its own ``supersedes: <id>`` line, in reading order.

    A whole line, not a phrase: "the note supersedes 1", "supersedes: see
    above" and "supersedes: one" name nothing and therefore record nothing.
    Nothing here reads the text for a contradiction — the id is the statement.
    """
    if not isinstance(content, str):
        return []
    return [int(match.group(1)) for match in _SUPERSEDES_RE.finditer(content)]


def _note_index(
    notes: Iterable[Mapping[str, Any]],
) -> Tuple[Dict[Any, Any], Dict[str, Any]]:
    """``(id -> note, folded title -> id)``, first row winning a duplicate."""
    by_id: Dict[Any, Any] = {}
    for note in notes:
        if note.get("id") is None:
            continue
        by_id[note["id"]] = note
    by_title: Dict[str, Any] = {}
    for note_id, note in by_id.items():
        title = str(note.get("title", "")).strip().casefold()
        if title and title not in by_title:
            by_title[title] = note_id
    return by_id, by_title


def _resolve_link(
    target: str, by_id: Mapping[Any, Any], by_title: Mapping[str, Any]
) -> Optional[Any]:
    """The note a ``[[target]]`` names: an id, a title, or nothing."""
    text = target.strip()
    if text.isdigit():
        wanted = int(text)
        return wanted if wanted in by_id else None
    return by_title.get(text.casefold())


def _incoming_links(
    notes: Iterable[Mapping[str, Any]],
    by_id: Mapping[Any, Any],
    by_title: Mapping[str, Any],
) -> Dict[Any, List[Tuple[Mapping[str, Any], str]]]:
    """``target id -> [(source note, raw link)]``, in row order.

    An unresolved target is dropped and a self-link names nothing new, so neither
    can become a backlink.
    """
    incoming: Dict[Any, List[Tuple[Mapping[str, Any], str]]] = {}
    for note in notes:
        source_id = note.get("id")
        if source_id is None:
            continue
        for raw in extract_links(note.get("content")):
            target = _resolve_link(raw, by_id, by_title)
            if target is None or target == source_id:
                continue
            incoming.setdefault(target, []).append((note, raw))
    return incoming


def _mentions(note: Mapping[str, Any], terms: List[str]) -> bool:
    """Whether *note* uses **every** term, in its title or its content.

    Every one, not any: a single shared word is a coincidence, and a mention that
    is a coincidence is worse than no mention at all.
    """
    if not terms:
        return False
    found = set(
        note_terms(
            str(note.get("title", "")) + "\n" + str(note.get("content", ""))
        )
    )
    return all(term in found for term in terms)


def _mention_row(note: Mapping[str, Any], terms: List[str]) -> Dict[str, Any]:
    """One unlinked-mention row: which note, its title, and the terms it uses."""
    return {
        "id": note.get("id"),
        "title": str(note.get("title", "")),
        "terms": list(terms),
    }


def derive_links(
    notes: Iterable[Mapping[str, Any]], note_or_query: Union[int, str]
) -> Dict[str, Any]:
    """The links record for one subject, from the note rows and nothing else.

    Pure: no file is read or written, so the same rows answer the same way in
    both modes and a test can compare two derivations directly.

    A subject that resolves to a note is ``kind: "note"`` and has backlinks. A
    string that names no note is a ``kind: "query"``: nothing can link to it, so
    its backlinks are empty and the notes that use all of its terms are its
    unlinked mentions. An empty list is an answer here, never an exception.
    """
    rows = list(notes)
    by_id, by_title = _note_index(rows)
    if isinstance(note_or_query, int):
        if note_or_query not in by_id:
            # An id is an id: a caller that asked about note 99 asked about a
            # note, not about a query. Nothing exists, so nothing is derived.
            return {
                "kind": "note",
                "key": _note_key(note_or_query),
                "note": note_or_query,
                "title": "",
                "terms": [],
                "backlinks": [],
                "unlinked_mentions": [],
            }
        subject_id: Optional[Any] = note_or_query
    else:
        subject_id = by_title.get(note_or_query.strip().casefold())

    if subject_id is not None:
        subject = by_id[subject_id]
        title = str(subject.get("title", ""))
        terms = note_terms(title)
        backlinks = sorted(
            (
                {
                    "id": source.get("id"),
                    "title": str(source.get("title", "")),
                    "link": raw,
                }
                for source, raw in _incoming_links(rows, by_id, by_title).get(
                    subject_id, []
                )
            ),
            key=lambda row: row["id"],
        )
        linked = {row["id"] for row in backlinks}
        mentioned = sorted(
            (
                _mention_row(note, terms)
                for note in rows
                if note.get("id") is not None
                and note.get("id") != subject_id
                and note.get("id") not in linked
                and _mentions(note, terms)
            ),
            key=lambda row: row["id"],
        )
        return {
            "kind": "note",
            "key": _note_key(subject_id),
            "note": subject_id,
            "title": title,
            "terms": terms,
            "backlinks": backlinks,
            "unlinked_mentions": mentioned,
        }

    terms = note_terms(note_or_query)
    mentioned = sorted(
        (
            _mention_row(note, terms)
            for note in rows
            if note.get("id") is not None and _mentions(note, terms)
        ),
        key=lambda row: row["id"],
    )
    return {
        "kind": "query",
        "key": "terms:" + "+".join(terms),
        "note": None,
        "title": "",
        "terms": terms,
        "backlinks": [],
        "unlinked_mentions": mentioned,
    }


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
            ``SmartRetrieval()``, wired to the recorded state this facade owns
            -- the invalidation sidecar (T22) and a memory graph on disk --
            which is what a host that just wants the shipped behaviour gets;
            a caller that already built one passes it, and then the facade
            adds nothing between the caller and it.
        mode: ``read`` or ``full``. ``None`` resolves ``RHIZOMA_MODE``, then the
            legacy ``JAI_CTX_MODE``. An
            explicit argument wins over the environment, like every other
            setting in this repository, and an unknown value raises.
        env: The mapping to resolve the mode and the two paths from. ``None``
            reads the process environment.
        wiki_path / sidecar_path: The two files full mode may write. ``None``
            resolves ``RHIZOMA_WIKI_PATH`` / ``RHIZOMA_SIDECAR_PATH``, then the
            legacy ``JAI_CTX_*`` spellings, then the
            default under ``~/.engram/smart-retrieval/jai-context/``.
        links_path: The links sidecar. ``None`` derives it beside the notes
            (``resolve_links_path``), because the notes are its only input.
        invalidation_path: The sidecar the invalidation producer appends to.
            ``None`` resolves ``NAN_INVALIDATIONS_PATH`` and, unset, sits beside
            the provenance ledger — the same rule
            ``contradiction.resolve_invalidations_path`` follows with the cache,
            so the reader and this writer cannot land in two different files.
        keyword_index: Whether the ``SmartRetrieval`` this facade constructs
            when no retriever is passed opts into the exact inverted index for
            the keyword branch (P3b). ``None`` (the default) resolves the
            shipped knob ``RHIZOMA_KEYWORD_INDEX`` through
            ``rhizoma_core.resolve_keyword_index`` -- the ``RHIZOMA_ANN``
            literal-1 rule, so only the literal ``1`` (surrounding whitespace
            ignored) turns it on and unset stays off, byte-identical to the
            shipped path; an explicit ``True``/``False`` wins over the
            environment. Like every other option here it reaches only the
            default-constructed retriever -- a caller that passes its own
            ``retrieval`` keeps full control and the facade adds nothing
            between the caller and it.

    The facade is a seam, not a second retriever: it holds no cache, no corpus
    and no state of its own beyond the sidecars full mode owns.
    """

    def __init__(
        self,
        retrieval: Optional[SmartRetrieval] = None,
        mode: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        wiki_path: Optional[Any] = None,
        sidecar_path: Optional[Any] = None,
        links_path: Optional[Any] = None,
        invalidation_path: Optional[Any] = None,
        keyword_index: Optional[bool] = None,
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
        self.links_path: str = (
            os.path.expanduser(str(links_path))
            if links_path
            else resolve_links_path(self.wiki_path)
        )
        resolved_invalidations = (
            os.path.expanduser(str(invalidation_path))
            if invalidation_path
            else resolve_invalidations_path(
                self.env, embedding_cache_path=self.sidecar_path
            )
        )
        self.invalidations_path: Optional[str] = (
            str(resolved_invalidations) if resolved_invalidations else None
        )
        if retrieval is not None:
            # A caller that built its own retriever keeps full control: the
            # facade adds nothing between the caller and it.
            self.retrieval: SmartRetrieval = retrieval
        else:
            # The default retriever wires the recorded state this facade owns
            # (T22 / S15): the invalidation sidecar ``record_invalidations()``
            # writes is read by an ``InvalidationStage``, inert -- every factor
            # 1.0 -- while nothing is recorded, and a memory graph that exists
            # on disk is opened read-only for ``find_related``'s one-hop
            # expansion. With neither recorded the retriever behaves exactly
            # like an unwired one.
            resolved_graph = resolve_memory_graph_path(
                self.env, embedding_cache_path=self.sidecar_path
            )
            graph_path = (
                str(resolved_graph)
                if resolved_graph and Path(str(resolved_graph)).is_file()
                else None
            )
            # The shipped knob (P3b), on the RHIZOMA_ANN pattern: the facade
            # resolves RHIZOMA_KEYWORD_INDEX through the same literal-1 rule
            # the MCP transport uses, so the knob reaches the default
            # retriever and the unset default stays byte-identical (False).
            resolved_keyword_index = resolve_keyword_index(
                self.env, explicit=keyword_index
            )
            self.retrieval: SmartRetrieval = SmartRetrieval(
                invalidations=(
                    InvalidationStage(path=self.invalidations_path)
                    if self.invalidations_path
                    else None
                ),
                relationships=(
                    MemoryGraph(graph_path, read_only=True) if graph_path else None
                ),
                keyword_index=resolved_keyword_index,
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
        scope: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """``SmartRetrieval.smart_search``, with the frozen result keys.

        Delegated with the same arguments and returned untouched: read mode's
        contract is that this list is byte-identical to the delegate's, and a
        search never writes, in either mode. ``scope`` (audit S3 / T2) is
        forwarded to the delegate unchanged -- the facade adds no filtering of
        its own, so the filter rules live in one place (the retrieval core and
        ``candidate_store.scope_matches``).
        """
        return self.retrieval.smart_search(
            query, keyword_results=keyword_results, top_k=top_k, scope=scope
        )

    def related(
        self,
        obs_id: int,
        content: Optional[str] = None,
        corpus: Optional[List[Dict[str, Any]]] = None,
        top_k: int = 5,
        scope: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """``SmartRetrieval.find_related``, with its four result keys.

        ``scope`` (audit S3 / T2) is forwarded to the delegate unchanged, like
        every other argument: the facade is a seam, not a second retriever.
        """
        return self.retrieval.find_related(
            obs_id, content=content, corpus=corpus, top_k=top_k, scope=scope
        )

    def context(
        self,
        query: str,
        *,
        max_tokens: int,
        top_k: Optional[int] = None,
        scope: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """The definitive token-budgeted context for *query* (T15 / S6).

        Runs ``search`` with the same ``top_k``/``scope`` contract and packs the
        ranked results through ``context_builder.build_context``: sections
        ordered by relevance, trust and recency, deduplicated, strict
        ``max_tokens`` budget. The bundle is serialized with the facade's
        dictionary convention -- ``text``, ``items``, ``dropped``,
        ``tokens_used``, ``max_tokens`` -- so every transport (the MCP tool,
        the settings bridge, the Pi extension) returns the same shape.

        Read-only in both modes: a context is a read, like ``search``, and
        never writes a sidecar.
        """
        results = self.search(query, top_k=top_k, scope=scope)
        bundle = build_context(results, max_tokens=max_tokens)
        return {
            "text": bundle.text,
            "items": bundle.items,
            "dropped": bundle.dropped,
            "tokens_used": bundle.tokens_used,
            "max_tokens": bundle.max_tokens,
        }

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
        ``found`` instead of branching on the shape. ``source``/``recorded_at``
        describe the recording in the provenance ledger; ``source_path``,
        ``content_hash``, ``created_at``, ``updated_at``, ``title`` and ``id``
        come from the wiki row when one exists, because the row is the note. A
        row written before those two fields existed reads ``source_path`` as
        empty and its ``updated_at`` as its ``created_at`` — never as a blank.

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

        note: Optional[Dict[str, Any]] = None
        if kind == "note":
            wanted = int(key.split(":", 1)[1])
            for row in load_wiki(self.wiki_path):
                if row.get("id") == wanted:
                    note = row
                    break

        source = note if note is not None else entry
        found = source is not None
        created_at = source.get("created_at") if found else None
        return {
            "mode": self.mode,
            "kind": kind,
            "key": key,
            "found": found,
            "id": source.get("id") if found else None,
            "title": str(source.get("title", "")) if found else "",
            "content_hash": str(source.get("content_hash", "")) if found else "",
            "source": str(entry.get("source", "")) if entry is not None else "",
            "source_path": (
                str(source.get("source_path", "") or "") if found else ""
            ),
            "created_at": created_at,
            "updated_at": (
                (source.get("updated_at") or created_at) if found else None
            ),
            "recorded_at": entry.get("recorded_at") if entry is not None else None,
        }

    # -- the writes --------------------------------------------------------

    def ingest_note(
        self,
        title: str,
        content: Any,
        source: str = NOTE_SOURCE,
        source_path: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Record one note in the wiki, once.

        Idempotent by ``(title, content_hash)``: re-ingesting the same note
        returns the same row with ``added: 0`` and writes **no bytes at all**,
        not even a rewrite of an unchanged file. A note is the same note when
        its title and its content are the same; the same text under a different
        title is a different note, because the title is what an index shows.

        ``source_path`` is the file the note came from, recorded on the row so
        ``provenance()`` can report it without a second lookup. A row is
        immutable once written, so its ``updated_at`` equals its ``created_at``;
        nothing here rewrites a note's text in place, and a later version of the
        same title is a new row with its own timestamps.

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
            "source_path": "" if source_path is None else str(source_path),
            "created_at": recorded_at,
            "updated_at": recorded_at,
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

    def context_links(self, note_or_query: Union[int, str]) -> Dict[str, Any]:
        """Wiki backlinks and unlinked mentions of one note or query.

        Three rules, all deterministic and all stated:

        * a backlink is a note whose ``[[target]]`` link resolves to the subject
          — by note id or by title, case-insensitively. An unresolved target is
          not a backlink;
        * an unlinked mention is a note that uses **every** 3+ character term of
          the subject's title (or of the query) and links to the subject
          nowhere. A word of two characters is not a term;
        * neither list is ever a result key. This is a side channel: ``search``
          and ``related`` keep their frozen ten and four keys.

        ``read`` mode derives the record in memory and writes nothing — not the
        sidecar, not a directory. ``full`` mode stores it in ``links.json``
        beside the notes, keyed by the subject and stamped with a hash of the
        derivation: an unchanged answer adds 0 rows and writes no byte. A
        subject that derives nothing (an unknown id, a query with no term) is
        never stored, because a row that says nothing is not state.
        """
        if isinstance(note_or_query, bool) or not isinstance(
            note_or_query, (int, str)
        ):
            raise TypeError(
                "context_links() takes a note id (int) or a query (str), got "
                f"{type(note_or_query).__name__}"
            )

        record = derive_links(load_wiki(self.wiki_path), note_or_query)
        result: Dict[str, Any] = {
            "mode": self.mode,
            "kind": record["kind"],
            "key": record["key"],
            "note": record["note"],
            "title": record["title"],
            "terms": record["terms"],
            "backlinks": record["backlinks"],
            "unlinked_mentions": record["unlinked_mentions"],
            "links_path": self.links_path,
            "written": False,
            "added": 0,
            "total": 0,
        }
        derivable = bool(
            record["terms"] or record["backlinks"] or record["unlinked_mentions"]
        )
        if not self.full or not derivable:
            return result

        rows = load_links(self.links_path)
        digest = content_hash(
            json.dumps(
                {
                    field: record[field]
                    for field in ("kind", "terms", "backlinks", "unlinked_mentions")
                },
                sort_keys=True,
            )
        )
        index = next(
            (
                position
                for position, row in enumerate(rows)
                if row.get("key") == record["key"]
            ),
            None,
        )
        if index is not None and rows[index].get("content_hash") == digest:
            result["total"] = len(rows)
            return result

        row = dict(record)
        row["content_hash"] = digest
        row["computed_at"] = _now()
        if index is None:
            rows.append(row)
        else:
            rows[index] = row
        save_links(self.links_path, rows)
        result["written"] = True
        result["added"] = 1
        result["total"] = len(rows)
        return result

    def record_invalidations(self) -> Dict[str, Any]:
        """Append the invalidations the notes' own markers state, once each.

        The reader exists (``contradiction.InvalidationStage`` reads
        ``invalidations.json``); this is the producer for it, and it obeys one
        explicit syntax and nothing else: a whole line ``supersedes: <id>`` in a
        note's content. The note holding the marker is the newer fact, the id it
        names is the older one whose window closes.

        What it deliberately does not do: it never calls ``decide()``, never
        reads prose for a contradiction and never guesses. Text that merely
        mentions the word records nothing, a marker naming a note that does not
        exist is reported as ``unresolved`` and writes nothing, and a note that
        names itself is refused — unknown stays unknown.

        Idempotent: an entry already recorded for the same ``(id,
        superseded_by, kind)`` is not written again, so a second call adds 0 rows
        and writes no byte. Entries another producer wrote are preserved, never
        replaced, because the sidecar is an audit and appending a correction is
        how it changes its reading.
        """
        if not self.full:
            raise PermissionError(
                "record_invalidations() writes the invalidation sidecar and this "
                f"retriever is in {MODE_READ!r} mode, which owns no state; set "
                f"{MODE_ENV}={MODE_FULL} to let it write under "
                f"{SIDECAR_PATH_ENV}"
            )
        if not self.invalidations_path:
            raise ValueError(
                f"{NAN_INVALIDATIONS_PATH} disables the invalidation sidecar "
                f"(-/{'off'}), so there is nowhere for record_invalidations() to "
                "write; set a path to record one"
            )

        notes = load_wiki(self.wiki_path)
        by_id, _ = _note_index(notes)
        decisions: List[EdgeDecision] = []
        unresolved: List[Dict[str, Any]] = []
        invalidated: List[Any] = []
        markers = 0
        for note in notes:
            note_id = note.get("id")
            if note_id is None:
                continue
            for target in supersedes_targets(note.get("content")):
                markers += 1
                marker = f"{SUPERSEDES_MARKER}: {target}"
                if target == note_id:
                    unresolved.append(
                        {
                            "note": note_id,
                            "marker": marker,
                            "reason": "a note cannot supersede itself",
                        }
                    )
                    continue
                if target not in by_id:
                    unresolved.append(
                        {"note": note_id, "marker": marker, "reason": "unknown note id"}
                    )
                    continue
                decisions.append(
                    EdgeDecision(
                        src_id=target,
                        dst_id=note_id,
                        verdict=_VERDICT_FOR_MARKER[SUPERSEDES_MARKER],
                        relation=SUPERSEDES_MARKER,
                        weight=VERDICT_WEIGHTS[
                            _VERDICT_FOR_MARKER[SUPERSEDES_MARKER]
                        ],
                        # Valid time is read from the rows themselves: when the
                        # older fact started, and when the newer one took over.
                        valid_at=by_id[target].get("created_at"),
                        invalid_at=note.get("created_at"),
                    )
                )
                invalidated.append(target)

        # The entry shape, the closed verdict check and the transaction instant
        # all come from the module that owns them, so the producer and the
        # decisions the contradiction stage records cannot disagree.
        entries = invalidations_from_decisions(decisions)
        existing = load_invalidations(self.invalidations_path)
        seen = {
            (entry.get("id"), entry.get("superseded_by"), entry.get("kind"))
            for entry in existing
        }
        fresh: List[Dict[str, Any]] = []
        for entry in entries:
            identifier = (
                entry.get("id"),
                entry.get("superseded_by"),
                entry.get("kind"),
            )
            if identifier in seen:
                continue
            seen.add(identifier)
            fresh.append(entry)

        written = bool(fresh)
        if written:
            save_invalidations(self.invalidations_path, list(existing) + fresh)
        return {
            "mode": self.mode,
            "path": self.invalidations_path,
            "markers": markers,
            "added": len(fresh),
            "written": written,
            "rows_before": len(existing),
            "rows_after": len(existing) + len(fresh),
            "unresolved": unresolved,
            "invalidated": sorted(set(invalidated)),
            "entries": fresh,
        }


# The T1 rebrand alias: ``Rhizoma`` names the same facade the legacy
# ``jai_context_retrieval`` module shipped as ``ContextRetrieval``. The class
# name stays importable under both names (S4).
Rhizoma = ContextRetrieval
