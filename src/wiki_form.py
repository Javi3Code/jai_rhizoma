"""Digest/capture and wiki form as a neutral interchange surface (T5, S3/S4/S5).

Spec: ``odd/tasks/graph-mem-wiki-layers.md`` T5 (S3, S4, S5). The wiki is a
plain Markdown surface -- ``[[wikilinks]]`` plus backlinks, an index catalog and
an append-only log -- that any memory system can emit into and read from. It is
an *interchange format*, not an integration: this module imports nothing but the
standard library, knows nothing about Engram, Obsidian, Neo4j, Letta or any other
memory system, and never writes unless a caller hands it a ``Path`` and calls a
write helper. ``dependencies`` stays ``[]``.

Rules, stated so they are not mistaken for behaviour:

* **Wikilinks.** A link is ``[[BODY]]`` where BODY is 1-200 characters with no
  ``[`` or ``]`` inside. Inside BODY, the target is the text before the first
  ``|`` (alias) and before the first ``#`` (heading), surrounding whitespace
  trimmed. ``extract_wikilinks`` returns unique targets in first-appearance
  order; an empty target after trimming (``[[]]``, ``[[ ]]``, ``[[#only]]``),
  an unclosed ``[[``, a nested bracket, a body over 200 characters or an alias
  with extra ``|`` is ignored, never guessed. Unicode targets are kept verbatim.
* **Emitting.** ``emit_wikilink(target, label=None)`` yields ``[[target]]`` or
  ``[[target|label]]``, with the target trimmed. A target that could not
  round-trip -- blank, containing ``[``, ``]``, ``|``, ``#``, a newline, or a
  combined body over 200 characters -- raises ``ValueError``; so does a blank
  label or one containing brackets, ``|`` or a newline. Every emitted link is
  read back by ``extract_wikilinks`` as exactly its target.
* **Backlinks.** ``derive_backlinks(notes)`` scans each note's ``content`` only.
  A target resolves by exact slug first, then by an exact title that belongs to
  exactly one note; unknown targets, ambiguous titles and self-links are
  ignored. The result maps every note slug (sorted keys, orphans included with
  ``()``) to the sorted tuple of distinct slugs linking to it. Duplicate slugs
  raise ``ValueError``.
* **Lint rules** (``lint(notes)`` returns a frozen ``LintReport``; every field is
  a sorted tuple of distinct strings):
  - ``contradictions``: (a) an own-line marker ``contradicts: <target>``
    (case-insensitive, optional indentation and spaces around the colon) whose
    target resolves to another note yields ``"<slug> contradicts <other>"``; an
    unresolved, ambiguous or self target is ignored; (b) two or more notes that
    share the exact same ``title`` yield ``"duplicate title: <title>"``.
  - ``stale_claims``: an own-line marker ``stale: <claim>`` (same marker
    syntax) yields ``"<slug>: <claim>"``; a marker with a blank claim is
    ignored. A word in a sentence is not a marker.
  - ``orphan_pages``: the sorted slugs of notes with zero inbound links from
    another note (self-links ignored).
* **Capture.** ``capture(observations)`` takes mappings with a required
  non-blank ``slug`` and ``item`` and an optional ``reason`` (default
  ``"captured"``). It trims the three strings, groups by slug (deltas sorted by
  slug), sorts and deduplicates each group's items, and uses the group's reason
  when the group has one distinct reason, else ``"mixed"``. The result depends
  only on the observations' content, never on their input order. A malformed
  observation raises ``ValueError`` and leaves nothing changed.
* **Append-only deltas.** ``apply_deltas(notes, deltas)`` returns a new tuple of
  frozen ``WikiNote``: existing notes keep their order, slug, title and sources,
  and their original content is an exact prefix of the new content (never
  rewritten). Each delta item becomes a ``- <item>`` line appended only when
  that exact line is not already present, so applying the same deltas twice is
  a no-op (idempotent). A new slug gets a note whose title is the slug, with no
  sources. An empty delta changes nothing and invents no note. Blank slugs or
  items and duplicate note slugs raise ``ValueError`` before any state is
  produced.
* **Digest.** ``digest(observations, notes)`` composes ``capture`` and ``lint``
  into a frozen ``Digest`` and touches nothing else.
* **Markdown surfaces.** ``index_md(notes)`` is a catalog sorted by slug:
  one ``- [[slug]] -- Title (sources: N, backlinks: M)`` line per note (with an
  em dash in the actual text); an empty wiki renders ``# Wiki Index`` plus
  ``(no notes)``. ``log_md(entries)`` renders ``# Wiki Log`` and one entry line
  per entry in the caller's order (never sorted, because the log is
  chronological and append-only): ``- <at> -- <text>`` when ``at`` is present,
  else ``- <text>``. An entry is a string or a mapping with required non-blank
  ``text`` and optional ``at``; newlines inside either are rejected.
* **Paths and writes.** ``RHIZOMA_WIKI_DIR`` (legacy ``JAI_CTX_WIKI_DIR``) is
  read only by
  ``resolve_wiki_dir(env)``, which takes an injectable ``env`` mapping (the
  process environment only when ``env is None``) and never creates the
  directory; unset or blank falls back to ``~/.jai-context/wiki``. Write helpers
  (``write_index``, ``append_log``) take a ``Path``, validate and render before
  touching the filesystem, and leave it untouched when input is rejected.
  Read-only functions (``extract_wikilinks``, ``emit_wikilink``,
  ``derive_backlinks``, ``lint``, ``capture``, ``apply_deltas``, ``digest``,
  ``index_md``, ``log_md``, ``resolve_wiki_dir``) never write.

Deliberate limits: no embeddings, no LLM, no quality metric, no filesystem
scanning and no note loading -- callers pass in records and paths. Backlink and
lint resolution never guesses, so an ambiguous title resolves to nothing and the
lint reports the ambiguity instead.
"""

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

__all__ = [
    "CAPTURED_REASON",
    "CONTRADICTS_MARKER",
    "ContextDelta",
    "DEFAULT_WIKI_DIR",
    "Digest",
    "INDEX_FILENAME",
    "LOG_FILENAME",
    "LintReport",
    "MAX_LINK_BODY",
    "MIXED_REASON",
    "STALE_MARKER",
    "WIKI_DIR_ENV",
    "WikiNote",
    "append_log",
    "apply_deltas",
    "capture",
    "derive_backlinks",
    "digest",
    "emit_wikilink",
    "extract_wikilinks",
    "index_md",
    "lint",
    "log_md",
    "resolve_wiki_dir",
    "write_index",
]

# ``RHIZOMA_WIKI_DIR`` names the wiki directory, with the legacy
# ``JAI_CTX_WIKI_DIR`` as the second link of the chain (T1, S4), and only
# ``resolve_wiki_dir`` reads it; write helpers always require an explicit path.
WIKI_DIR_ENV = "RHIZOMA_WIKI_DIR"
WIKI_DIR_LEGACY_ENV = "JAI_CTX_WIKI_DIR"
DEFAULT_WIKI_DIR = "~/.jai-context/wiki"
INDEX_FILENAME = "index.md"
LOG_FILENAME = "log.md"

# The link body bound and markers are part of the format's rules, not knobs.
MAX_LINK_BODY = 200
CONTRADICTS_MARKER = "contradicts"
STALE_MARKER = "stale"
CAPTURED_REASON = "captured"
MIXED_REASON = "mixed"

# ``[[BODY]]`` with no brackets inside BODY and at most MAX_LINK_BODY chars: a
# longer or nested body simply does not match, so it is ignored rather than
# truncated or guessed.
_WIKILINK_RE = re.compile(r"\[\[([^\[\]]{1,200})\]\]")

# Own-line markers: optional indentation, the marker name, optional spaces
# around the colon, a non-blank rest of line. Prose that mentions the word in a
# sentence does not match.
_CONTRADICTS_RE = re.compile(
    r"(?im)^[ \t]*" + CONTRADICTS_MARKER + r"[ \t]*:[ \t]*(.+?)[ \t\r]*$"
)
_STALE_RE = re.compile(
    r"(?im)^[ \t]*" + STALE_MARKER + r"[ \t]*:[ \t]*(.+?)[ \t\r]*$"
)

_BAD_TARGET_CHARS = frozenset("[]|#\n\r")
_BAD_LABEL_CHARS = frozenset("[]|\n\r")
_EM_DASH = "\u2014"


@dataclass(frozen=True)
class WikiNote:
    """One wiki page: a stable slug, a title, its Markdown content, sources."""

    slug: str
    title: str
    content: str
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class LintReport:
    """Sorted, deduplicated lint findings for one set of notes."""

    contradictions: tuple[str, ...] = ()
    stale_claims: tuple[str, ...] = ()
    orphan_pages: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContextDelta:
    """Append-only capture for one slug: items to add and why."""

    slug: str
    items: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class Digest:
    """The composed read-only result: captured deltas plus the lint report."""

    deltas: tuple[ContextDelta, ...] = ()
    report: LintReport = field(default_factory=LintReport)


def extract_wikilinks(text: str) -> tuple[str, ...]:
    """The unique link targets in *text*, in first-appearance order.

    Target identity is the text before the first ``|`` (alias) and before the
    first ``#`` (heading), trimmed. Malformed link bodies are ignored: the wiki
    surface never guesses what an unreadable link meant.
    """
    if not isinstance(text, str):
        raise ValueError("wikilink text must be a string")
    seen: dict[str, None] = {}
    for match in _WIKILINK_RE.finditer(text):
        body = match.group(1)
        target = body.split("|", 1)[0].split("#", 1)[0].strip()
        if target and target not in seen:
            seen[target] = None
    return tuple(seen)


def emit_wikilink(target: str, label: Optional[str] = None) -> str:
    """``[[target]]`` or ``[[target|label]]`` for input that can round-trip.

    Raises ``ValueError`` for a blank target or one containing ``[``, ``]``,
    ``|``, ``#`` or a newline, a blank label or one containing brackets, ``|``
    or a newline, or a body over ``MAX_LINK_BODY`` characters.
    """
    if not isinstance(target, str):
        raise ValueError("wikilink target must be a string")
    clean = target.strip()
    if not clean:
        raise ValueError("wikilink target must not be blank")
    if any(ch in _BAD_TARGET_CHARS for ch in clean):
        raise ValueError(
            f"wikilink target {target!r} contains a character that cannot round-trip"
        )
    if label is None:
        body = clean
    else:
        if not isinstance(label, str):
            raise ValueError("wikilink label must be a string")
        if not label.strip():
            raise ValueError("wikilink label must not be blank")
        if any(ch in _BAD_LABEL_CHARS for ch in label):
            raise ValueError(
                f"wikilink label {label!r} contains a character that cannot round-trip"
            )
        body = f"{clean}|{label}"
    if len(body) > MAX_LINK_BODY:
        raise ValueError(
            f"wikilink body is {len(body)} characters; "
            f"the maximum is {MAX_LINK_BODY}"
        )
    return f"[[{body}]]"


def _validated_notes(notes: Iterable[WikiNote]) -> tuple[list[WikiNote], dict[str, WikiNote]]:
    """The notes as a list and by slug; duplicate or blank slugs raise."""
    rows = list(notes)
    by_slug: dict[str, WikiNote] = {}
    for index, note in enumerate(rows):
        if not isinstance(note, WikiNote):
            raise ValueError(f"note {index} must be a WikiNote")
        if not isinstance(note.slug, str) or not note.slug.strip():
            raise ValueError(f"note {index} has a blank slug")
        if note.slug in by_slug:
            raise ValueError(f"duplicate wiki slug: {note.slug!r}")
        by_slug[note.slug] = note
    return rows, by_slug


def _title_index(by_slug: Mapping[str, WikiNote]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for slug, note in by_slug.items():
        index.setdefault(note.title, []).append(slug)
    return index


def _resolve_target(
    target: str, by_slug: Mapping[str, WikiNote], titles: Mapping[str, list[str]]
) -> Optional[str]:
    """Exact slug first, else a title owned by exactly one note; else nothing."""
    if target in by_slug:
        return target
    matches = titles.get(target, ())
    if len(matches) == 1:
        return matches[0]
    return None


def _inbound_map(
    rows: Iterable[WikiNote],
    by_slug: Mapping[str, WikiNote],
    titles: Mapping[str, list[str]],
) -> dict[str, set[str]]:
    inbound: dict[str, set[str]] = {slug: set() for slug in by_slug}
    for note in rows:
        for target in extract_wikilinks(note.content):
            resolved = _resolve_target(target, by_slug, titles)
            if resolved is None or resolved == note.slug:
                continue
            inbound[resolved].add(note.slug)
    return inbound


def derive_backlinks(notes: Iterable[WikiNote]) -> dict[str, tuple[str, ...]]:
    """Every note slug mapped to the sorted slugs that link to it.

    Orphan pages are present with ``()``. Self-links, unknown targets and
    targets that match more than one note's title are ignored.
    """
    rows, by_slug = _validated_notes(notes)
    titles = _title_index(by_slug)
    inbound = _inbound_map(rows, by_slug, titles)
    return {
        slug: tuple(sorted(inbound[slug]))
        for slug in sorted(by_slug)
    }


def _marker_target(raw: str) -> str:
    """A marker's target, read with the same target identity as a wikilink."""
    return raw.split("|", 1)[0].split("#", 1)[0].strip()


def lint(notes: Iterable[WikiNote]) -> LintReport:
    """The deterministic lint report for *notes* (see the module docstring)."""
    rows, by_slug = _validated_notes(notes)
    titles = _title_index(by_slug)

    contradictions: set[str] = set()
    for title, slugs in titles.items():
        if len(slugs) > 1:
            contradictions.add(f"duplicate title: {title}")

    stale_claims: set[str] = set()
    for note in rows:
        for match in _CONTRADICTS_RE.finditer(note.content):
            target = _marker_target(match.group(1))
            if not target:
                continue
            resolved = _resolve_target(target, by_slug, titles)
            if resolved is None or resolved == note.slug:
                continue
            contradictions.add(f"{note.slug} contradicts {resolved}")
        for match in _STALE_RE.finditer(note.content):
            claim = match.group(1).strip()
            if claim:
                stale_claims.add(f"{note.slug}: {claim}")

    inbound = _inbound_map(rows, by_slug, titles)
    orphan_pages = tuple(sorted(slug for slug, sources in inbound.items() if not sources))
    return LintReport(
        contradictions=tuple(sorted(contradictions)),
        stale_claims=tuple(sorted(stale_claims)),
        orphan_pages=orphan_pages,
    )


def capture(observations: Iterable[Mapping[str, Any]]) -> tuple[ContextDelta, ...]:
    """Group observations into one deterministic delta per slug.

    An observation is a mapping with non-blank string ``slug`` and ``item`` and
    an optional non-blank string ``reason`` (default ``"captured"``). Values are
    trimmed; items are sorted and deduplicated within a slug; a slug whose
    observations disagree on the reason gets ``"mixed"``. Deltas are ordered by
    slug, so the output depends on content and not on input order.
    """
    groups: dict[str, dict[str, Any]] = {}
    for index, observation in enumerate(observations):
        if not isinstance(observation, Mapping):
            raise ValueError(f"observation {index} must be a mapping")
        slug = observation.get("slug")
        item = observation.get("item")
        reason = observation.get("reason", CAPTURED_REASON)
        if not isinstance(slug, str) or not slug.strip():
            raise ValueError(f"observation {index} needs a non-blank string slug")
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"observation {index} needs a non-blank string item")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"observation {index} needs a non-blank string reason")
        clean_slug = slug.strip()
        group = groups.setdefault(clean_slug, {"items": set(), "reasons": set()})
        group["items"].add(item.strip())
        group["reasons"].add(reason.strip())

    deltas: list[ContextDelta] = []
    for slug in sorted(groups):
        group = groups[slug]
        reasons = group["reasons"]
        reason = next(iter(reasons)) if len(reasons) == 1 else MIXED_REASON
        deltas.append(
            ContextDelta(slug, tuple(sorted(group["items"])), reason)
        )
    return tuple(deltas)


def apply_deltas(
    notes: Iterable[WikiNote], deltas: Iterable[ContextDelta]
) -> tuple[WikiNote, ...]:
    """Append captured items to *notes* without rewriting any existing content.

    Existing notes keep their order, slug, title, sources and original content
    as an exact prefix; only ``- <item>`` lines not already present are
    appended. New slugs become notes titled by their slug. Applying the same
    deltas twice returns an identical tuple (idempotent). Validation runs before
    any state is built; the inputs are never mutated.
    """
    rows, by_slug = _validated_notes(notes)
    delta_list = list(deltas)
    for index, delta in enumerate(delta_list):
        if not isinstance(delta, ContextDelta):
            raise ValueError(f"delta {index} must be a ContextDelta")
        if not isinstance(delta.slug, str) or not delta.slug.strip():
            raise ValueError(f"delta {index} needs a non-blank string slug")
        for item in delta.items:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"delta {index} needs non-blank string items")

    order: list[str] = [note.slug for note in rows]
    state: dict[str, list[Any]] = {
        note.slug: [note.title, note.content, note.sources] for note in rows
    }

    for delta in delta_list:
        slug = delta.slug.strip()
        items = [item.strip() for item in delta.items]
        if slug not in state:
            if not items:
                continue
            order.append(slug)
            state[slug] = [slug, "", ()]
        title, content, sources = state[slug]
        seen_lines = set(content.splitlines())
        added: list[str] = []
        for item in items:
            line = f"- {item}"
            if line in seen_lines:
                continue
            seen_lines.add(line)
            added.append(line)
        if not added:
            continue
        block = "\n".join(added)
        if not content:
            updated = block
        elif content.endswith("\n"):
            updated = content + block
        else:
            updated = content + "\n" + block
        state[slug] = [title, updated, sources]

    return tuple(
        WikiNote(slug, state[slug][0], state[slug][1], state[slug][2])
        for slug in order
    )


def digest(
    observations: Iterable[Mapping[str, Any]] = (),
    notes: Iterable[WikiNote] = (),
) -> Digest:
    """``capture(observations)`` and ``lint(notes)``, composed read-only."""
    return Digest(deltas=capture(observations), report=lint(notes))


def index_md(notes: Iterable[WikiNote]) -> str:
    """The Markdown catalog: one line per note, sorted by slug."""
    rows, by_slug = _validated_notes(notes)
    if not rows:
        return "# Wiki Index\n\n(no notes)\n"
    titles = _title_index(by_slug)
    inbound = _inbound_map(rows, by_slug, titles)
    lines = ["# Wiki Index", ""]
    for slug in sorted(by_slug):
        note = by_slug[slug]
        lines.append(
            f"- [[{slug}]] {_EM_DASH} {note.title} "
            f"(sources: {len(note.sources)}, backlinks: {len(inbound[slug])})"
        )
    return "\n".join(lines) + "\n"


def _entry_line(entry: Any) -> str:
    """Validate one log entry and render its single Markdown line."""
    if isinstance(entry, str):
        text = entry
        at = ""
    elif isinstance(entry, Mapping):
        if "text" not in entry:
            raise ValueError("log entry mapping needs a text key")
        text = entry["text"]
        at = entry.get("at", "")
    else:
        raise ValueError("log entry must be a string or a mapping")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("log entry needs a non-blank string text")
    if not isinstance(at, str):
        raise ValueError("log entry at must be a string")
    if "\n" in text or "\r" in text:
        raise ValueError("log entry text must be a single line")
    if "\n" in at or "\r" in at:
        raise ValueError("log entry at must be a single line")
    clean_text = text.strip()
    clean_at = at.strip()
    if clean_at:
        return f"- {clean_at} {_EM_DASH} {clean_text}"
    return f"- {clean_text}"


def log_md(entries: Iterable[Any] = ()) -> str:
    """The append-only log document: entries in caller order, never sorted."""
    lines = [_entry_line(entry) for entry in entries]
    if not lines:
        return "# Wiki Log\n"
    return "# Wiki Log\n\n" + "\n".join(lines) + "\n"


def resolve_wiki_dir(env: Optional[Mapping[str, str]] = None) -> Path:
    """The wiki directory from ``RHIZOMA_WIKI_DIR``, then the legacy
    ``JAI_CTX_WIKI_DIR``, else the default.

    Reads the injectable *env* mapping (the process environment only when
    ``env is None``), expands ``~`` and never creates the directory. Unset or
    blank falls back to ``~/.jai-context/wiki``.
    """
    source = os.environ if env is None else env
    raw = source.get(WIKI_DIR_ENV)
    value = "" if raw is None else str(raw).strip()
    if not value:
        raw = source.get(WIKI_DIR_LEGACY_ENV)
        value = "" if raw is None else str(raw).strip()
    if not value:
        value = DEFAULT_WIKI_DIR
    return Path(os.path.expanduser(value))


def write_index(wiki_dir: Path, notes: Iterable[WikiNote]) -> Path:
    """Write ``<wiki_dir>/index.md``; validates before touching the disk."""
    text = index_md(notes)
    directory = Path(wiki_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / INDEX_FILENAME
    path.write_text(text, encoding="utf-8")
    return path


def append_log(wiki_dir: Path, entry: Any) -> Path:
    """Append one validated entry to ``<wiki_dir>/log.md``; never rewrites it."""
    line = _entry_line(entry)
    directory = Path(wiki_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LOG_FILENAME
    if not path.exists() or path.stat().st_size == 0:
        path.write_text("# Wiki Log\n\n" + line + "\n", encoding="utf-8")
        return path
    existing = path.read_text(encoding="utf-8")
    separator = "" if existing.endswith("\n") else "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(separator + line + "\n")
    return path
