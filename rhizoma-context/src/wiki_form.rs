//! Digest/capture and wiki form as a neutral interchange surface, migrated
//! from the audited `src/rhizoma/context/wiki_form.py` (T5, S3/S4/S5).
//!
//! The wiki is a plain Markdown surface — `[[wikilinks]]` plus backlinks, an
//! index catalog and an append-only log — that any memory system can emit into
//! and read from. It is an *interchange format*: [`WikiNote`]s and
//! [`WikiObservation`]s can be built directly or generated from
//! [`rhizoma_domain::MemoryRecord`]s and [`crate::item::ContextItem`]s, and the
//! read-only surface never touches the filesystem.
//!
//! Rules, preserved head for head (the audited module's own contract):
//!
//! - **Wikilinks.** A link is `[[BODY]]` where BODY is 1–200 characters with no
//!   `[` or `]` inside. Inside BODY, the target is the text before the first
//!   `|` (alias) and before the first `#` (heading), trimmed.
//!   [`extract_wikilinks`] returns unique targets in first-appearance order; an
//!   empty target after trimming (`[[]]`, `[[ ]]`, `[[#only]]`), an unclosed
//!   `[[`, a nested bracket or a body over [`MAX_LINK_BODY`] is ignored, never
//!   guessed. Unicode targets are kept verbatim.
//! - **Emitting.** [`emit_wikilink`] yields `[[target]]` or `[[target|label]]`,
//!   with the target trimmed. A target that could not round-trip — blank,
//!   containing `[`, `]`, `|`, `#`, a newline, or a combined body over
//!   [`MAX_LINK_BODY`] — is refused; so is a blank label or one containing
//!   brackets, `|` or a newline. Every emitted link is read back by
//!   [`extract_wikilinks`] as exactly its target.
//! - **Backlinks.** [`derive_backlinks`] scans each note's `content` only. A
//!   target resolves by exact slug first, then by an exact title that belongs
//!   to exactly one note; unknown targets, ambiguous titles and self-links are
//!   ignored. The result maps every note slug (sorted keys, orphans included
//!   with an empty list) to the sorted list of distinct slugs linking to it.
//!   Duplicate slugs are refused loudly.
//! - **Lint rules** ([`lint`]): `contradictions` pairs an own-line marker
//!   `contradicts: <target>` (case-insensitive, optional indentation and spaces
//!   around the colon) whose target resolves to another note with
//!   `"<slug> contradicts <other>"`, plus `"duplicate title: <title>"` for two
//!   or more notes sharing one title; `stale_claims` renders an own-line
//!   `stale: <claim>` marker as `"<slug>: <claim>"` (blank claims ignored, a
//!   word in a sentence is not a marker); `orphan_pages` lists the sorted slugs
//!   of notes with zero inbound links from another note (self-links ignored).
//! - **Capture.** [`capture`] groups observations by slug, sorts and
//!   deduplicates each group's items, and uses the group's reason when it has
//!   one distinct reason, else `"mixed"`. The result depends only on the
//!   observations' content, never on their input order.
//! - **Append-only deltas.** [`apply_deltas`] returns new notes: existing notes
//!   keep their order, slug, title and sources, and their original content is
//!   an exact prefix of the new content (never rewritten). Each delta item
//!   becomes a `- <item>` line appended only when that exact line is not
//!   already present, so applying the same deltas twice is a no-op. A new slug
//!   gets a note whose title is the slug, with no sources; an empty delta
//!   changes nothing and invents no note.
//! - **Digest.** [`digest`] composes [`capture`] and [`lint`] and touches
//!   nothing else.
//! - **Markdown surfaces.** [`index_md`] is a catalog sorted by slug:
//!   `- [[slug]] — Title (sources: N, backlinks: M)` per note, an empty wiki
//!   renders `# Wiki Index` plus `(no notes)`. [`log_md`] renders `# Wiki Log`
//!   and one `- <at> — <text>` (or `- <text>`) line per entry in the caller's
//!   order (never sorted).
//! - **Paths and writes.** `RHIZOMA_WIKI_DIR` (legacy `JAI_CTX_WIKI_DIR`) is
//!   read only by [`resolve_wiki_dir`], which takes an injectable environment
//!   map and never creates the directory; unset or blank falls back to
//!   `~/.jai-context/wiki`. Write helpers ([`write_index`], [`append_log`]) take
//!   a path, validate and render before touching the filesystem, and leave it
//!   untouched when input is rejected.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use rhizoma_domain::MemoryRecord;

use crate::error::{ContextError, ContextResult};
use crate::item::ContextItem;

/// The wiki directory environment variable, the head of the chain.
pub const WIKI_DIR_ENV: &str = "RHIZOMA_WIKI_DIR";

/// The legacy wiki directory environment variable, the second link.
pub const WIKI_DIR_LEGACY_ENV: &str = "JAI_CTX_WIKI_DIR";

/// The default wiki directory when the environment declares none.
pub const DEFAULT_WIKI_DIR: &str = "~/.jai-context/wiki";

/// The index file name inside the wiki directory.
pub const INDEX_FILENAME: &str = "index.md";

/// The append-only log file name inside the wiki directory.
pub const LOG_FILENAME: &str = "log.md";

/// The link body bound; part of the format's rules, not a knob.
pub const MAX_LINK_BODY: usize = 200;

/// The own-line marker name for contradictions.
pub const CONTRADICTS_MARKER: &str = "contradicts";

/// The own-line marker name for stale claims.
pub const STALE_MARKER: &str = "stale";

/// The default capture reason when an observation carries none.
pub const CAPTURED_REASON: &str = "captured";

/// The reason of a slug group whose observations disagree.
pub const MIXED_REASON: &str = "mixed";

/// One wiki page: a stable slug, a title, its Markdown content and sources.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WikiNote {
    /// Stable page slug.
    pub slug: String,
    /// Display title.
    pub title: String,
    /// Markdown content.
    pub content: String,
    /// Provenance source names.
    pub sources: Vec<String>,
}

impl WikiNote {
    /// A note with no sources.
    #[must_use]
    pub fn new(
        slug: impl Into<String>,
        title: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            slug: slug.into(),
            title: title.into(),
            content: content.into(),
            sources: Vec::new(),
        }
    }

    /// Sets the note's sources.
    #[must_use]
    pub fn with_sources(mut self, sources: Vec<String>) -> Self {
        self.sources = sources;
        self
    }

    /// Generates a wiki note from a canonical memory record: the slug is the
    /// record id, the title is the record's `title` metadata (or the id when
    /// absent), the content is the record content and the sources are empty
    /// (records carry no wiki source paths).
    #[must_use]
    pub fn from_record(record: &MemoryRecord) -> Self {
        let title = record
            .metadata
            .get("title")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_else(|| record.id.as_str())
            .to_string();
        Self {
            slug: record.id.to_string(),
            title,
            content: record.content.clone(),
            sources: Vec::new(),
        }
    }
}

/// Sorted, deduplicated lint findings for one set of notes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LintReport {
    /// `"<slug> contradicts <other>"` and `"duplicate title: <title>"` findings.
    pub contradictions: Vec<String>,
    /// `"<slug>: <claim>"` findings.
    pub stale_claims: Vec<String>,
    /// Sorted slugs of notes with zero inbound links from another note.
    pub orphan_pages: Vec<String>,
}

/// Append-only capture for one slug: items to add and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextDelta {
    /// Target page slug.
    pub slug: String,
    /// Items to append as bullet lines.
    pub items: Vec<String>,
    /// Why the items were captured.
    pub reason: String,
}

impl ContextDelta {
    /// A delta for `slug` carrying `items` and `reason`.
    #[must_use]
    pub fn new(
        slug: impl Into<String>,
        items: Vec<impl Into<String>>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            slug: slug.into(),
            items: items.into_iter().map(Into::into).collect(),
            reason: reason.into(),
        }
    }
}

/// The composed read-only result: captured deltas plus the lint report.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Digest {
    /// Captured deltas sorted by slug.
    pub deltas: Vec<ContextDelta>,
    /// The lint report of the notes.
    pub report: LintReport,
}

/// One capture observation: a slug, the item to append and an optional reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WikiObservation {
    /// Target page slug (required, non-blank).
    pub slug: String,
    /// Item text (required, non-blank).
    pub item: String,
    /// Optional reason; `None` defaults to [`CAPTURED_REASON`].
    pub reason: Option<String>,
}

impl WikiObservation {
    /// An observation with no explicit reason (defaults to `"captured"`).
    #[must_use]
    pub fn new(slug: impl Into<String>, item: impl Into<String>) -> Self {
        Self {
            slug: slug.into(),
            item: item.into(),
            reason: None,
        }
    }

    /// Sets the observation's reason.
    #[must_use]
    pub fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = Some(reason.into());
        self
    }

    /// Generates an observation from a canonical memory record.
    #[must_use]
    pub fn from_record(record: &MemoryRecord) -> Self {
        Self {
            slug: record.id.to_string(),
            item: record.content.clone(),
            reason: None,
        }
    }

    /// Generates an observation from a context item, using the item id or,
    /// when absent, its non-blank title as the slug.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::InvalidConfiguration`] when the item carries
    /// neither an id nor a non-blank title.
    pub fn from_context_item(item: &ContextItem) -> ContextResult<Self> {
        let slug = match &item.id {
            Some(id) => id.to_string(),
            None => item.title.trim().to_string(),
        };
        if slug.is_empty() {
            return Err(invalid(
                "context item needs an id or a non-blank title to form a wiki observation",
            ));
        }
        Ok(Self {
            slug,
            item: item.content.clone(),
            reason: None,
        })
    }
}

/// One append-only log entry: required text and an optional timestamp label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEntry {
    /// The entry text (non-blank, single line).
    pub text: String,
    /// Optional timestamp label (single line; blank renders without it).
    pub at: Option<String>,
}

impl LogEntry {
    /// A log entry with no timestamp.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            at: None,
        }
    }

    /// Sets the entry's timestamp label.
    #[must_use]
    pub fn with_at(mut self, at: impl Into<String>) -> Self {
        self.at = Some(at.into());
        self
    }
}

impl From<&str> for LogEntry {
    fn from(text: &str) -> Self {
        Self::new(text)
    }
}

impl From<String> for LogEntry {
    fn from(text: String) -> Self {
        Self::new(text)
    }
}

fn invalid(message: impl Into<String>) -> ContextError {
    ContextError::InvalidConfiguration(message.into())
}

/// The target identity of a link or marker body: the text before the first
/// `|` (alias) and before the first `#` (heading), trimmed.
fn target_identity(body: &str) -> String {
    let before_alias = body.split('|').next().unwrap_or("");
    let before_heading = before_alias.split('#').next().unwrap_or("");
    before_heading.trim().to_string()
}

/// The unique link targets in `text`, in first-appearance order.
///
/// Target identity is the text before the first `|` (alias) and before the
/// first `#` (heading), trimmed. Malformed link bodies are ignored: the wiki
/// surface never guesses what an unreadable link meant.
#[must_use]
pub fn extract_wikilinks(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut targets: Vec<String> = Vec::new();
    let mut index = 0usize;
    while index + 1 < chars.len() {
        if chars[index] == '[' && chars[index + 1] == '[' {
            let mut cursor = index + 2;
            let mut body = String::new();
            let mut body_len = 0usize;
            let mut too_long = false;
            while cursor < chars.len() && chars[cursor] != '[' && chars[cursor] != ']' {
                if body_len >= MAX_LINK_BODY {
                    too_long = true;
                    break;
                }
                body.push(chars[cursor]);
                body_len += 1;
                cursor += 1;
            }
            if !too_long
                && body_len >= 1
                && cursor + 1 < chars.len()
                && chars[cursor] == ']'
                && chars[cursor + 1] == ']'
            {
                let target = target_identity(&body);
                if !target.is_empty() && seen.insert(target.clone()) {
                    targets.push(target);
                }
                index = cursor + 2;
                continue;
            }
        }
        index += 1;
    }
    targets
}

/// `[[target]]` or `[[target|label]]` for input that can round-trip.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] for a blank target or one
/// containing `[`, `]`, `|`, `#` or a newline, a blank label or one containing
/// brackets, `|` or a newline, or a body over [`MAX_LINK_BODY`] characters.
pub fn emit_wikilink(target: &str, label: Option<&str>) -> ContextResult<String> {
    let clean = target.trim();
    if clean.is_empty() {
        return Err(invalid("wikilink target must not be blank"));
    }
    if clean
        .chars()
        .any(|ch| matches!(ch, '[' | ']' | '|' | '#' | '\n' | '\r'))
    {
        return Err(invalid(format!(
            "wikilink target {target:?} contains a character that cannot round-trip"
        )));
    }
    let body = match label {
        None => clean.to_string(),
        Some(label) => {
            if label.trim().is_empty() {
                return Err(invalid("wikilink label must not be blank"));
            }
            if label
                .chars()
                .any(|ch| matches!(ch, '[' | ']' | '|' | '\n' | '\r'))
            {
                return Err(invalid(format!(
                    "wikilink label {label:?} contains a character that cannot round-trip"
                )));
            }
            format!("{clean}|{label}")
        }
    };
    let length = body.chars().count();
    if length > MAX_LINK_BODY {
        return Err(invalid(format!(
            "wikilink body is {length} characters; the maximum is {MAX_LINK_BODY}"
        )));
    }
    Ok(format!("[[{body}]]"))
}

fn validated_notes(notes: &[WikiNote]) -> ContextResult<BTreeMap<String, &WikiNote>> {
    let mut by_slug: BTreeMap<String, &WikiNote> = BTreeMap::new();
    for (index, note) in notes.iter().enumerate() {
        if note.slug.trim().is_empty() {
            return Err(invalid(format!("note {index} has a blank slug")));
        }
        if by_slug.contains_key(&note.slug) {
            return Err(invalid(format!("duplicate wiki slug: {:?}", note.slug)));
        }
        by_slug.insert(note.slug.clone(), note);
    }
    Ok(by_slug)
}

fn title_index(by_slug: &BTreeMap<String, &WikiNote>) -> BTreeMap<String, Vec<String>> {
    let mut index: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (slug, note) in by_slug {
        index
            .entry(note.title.clone())
            .or_default()
            .push(slug.clone());
    }
    index
}

fn resolve_target(
    target: &str,
    by_slug: &BTreeMap<String, &WikiNote>,
    titles: &BTreeMap<String, Vec<String>>,
) -> Option<String> {
    if by_slug.contains_key(target) {
        return Some(target.to_string());
    }
    match titles.get(target) {
        Some(matches) if matches.len() == 1 => Some(matches[0].clone()),
        _ => None,
    }
}

fn inbound_map(
    notes: &[WikiNote],
    by_slug: &BTreeMap<String, &WikiNote>,
    titles: &BTreeMap<String, Vec<String>>,
) -> BTreeMap<String, BTreeSet<String>> {
    let mut inbound: BTreeMap<String, BTreeSet<String>> = by_slug
        .keys()
        .map(|slug| (slug.clone(), BTreeSet::new()))
        .collect();
    for note in notes {
        for target in extract_wikilinks(&note.content) {
            if let Some(resolved) = resolve_target(&target, by_slug, titles) {
                if resolved != note.slug {
                    if let Some(sources) = inbound.get_mut(&resolved) {
                        sources.insert(note.slug.clone());
                    }
                }
            }
        }
    }
    inbound
}

/// Every note slug mapped to the sorted slugs that link to it.
///
/// Orphan pages are present with an empty list. Self-links, unknown targets
/// and targets that match more than one note's title are ignored.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] on a blank or duplicate slug.
pub fn derive_backlinks(notes: &[WikiNote]) -> ContextResult<BTreeMap<String, Vec<String>>> {
    let by_slug = validated_notes(notes)?;
    let titles = title_index(&by_slug);
    let inbound = inbound_map(notes, &by_slug, &titles);
    Ok(inbound
        .into_iter()
        .map(|(slug, sources)| (slug, sources.into_iter().collect()))
        .collect())
}

/// The captured values of every own-line `marker: <capture>` line.
fn marker_captures(content: &str, marker: &str) -> Vec<String> {
    let mut captures = Vec::new();
    let marker_bytes = marker.as_bytes();
    for line in content.split('\n') {
        let without_indent = line.trim_start_matches([' ', '\t']);
        let bytes = without_indent.as_bytes();
        if bytes.len() < marker_bytes.len()
            || !bytes[..marker_bytes.len()].eq_ignore_ascii_case(marker_bytes)
        {
            continue;
        }
        // Matching ASCII marker bytes guarantees a char boundary at marker.len().
        let after_marker = &without_indent[marker_bytes.len()..];
        let after_marker = after_marker.trim_start_matches([' ', '\t']);
        let Some(after_colon) = after_marker.strip_prefix(':') else {
            continue;
        };
        let captured = after_colon
            .trim_start_matches([' ', '\t'])
            .trim_end_matches([' ', '\t', '\r']);
        if !captured.is_empty() {
            captures.push(captured.to_string());
        }
    }
    captures
}

/// The deterministic lint report for `notes`.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] on a blank or duplicate slug.
pub fn lint(notes: &[WikiNote]) -> ContextResult<LintReport> {
    let by_slug = validated_notes(notes)?;
    let titles = title_index(&by_slug);

    let mut contradictions: BTreeSet<String> = BTreeSet::new();
    for (title, slugs) in &titles {
        if slugs.len() > 1 {
            contradictions.insert(format!("duplicate title: {title}"));
        }
    }

    let mut stale_claims: BTreeSet<String> = BTreeSet::new();
    for note in notes {
        for raw in marker_captures(&note.content, CONTRADICTS_MARKER) {
            let target = target_identity(&raw);
            if target.is_empty() {
                continue;
            }
            if let Some(resolved) = resolve_target(&target, &by_slug, &titles) {
                if resolved != note.slug {
                    contradictions.insert(format!("{} contradicts {resolved}", note.slug));
                }
            }
        }
        for claim in marker_captures(&note.content, STALE_MARKER) {
            stale_claims.insert(format!("{}: {claim}", note.slug));
        }
    }

    let inbound = inbound_map(notes, &by_slug, &titles);
    let orphan_pages: Vec<String> = inbound
        .iter()
        .filter(|(_, sources)| sources.is_empty())
        .map(|(slug, _)| slug.clone())
        .collect();
    Ok(LintReport {
        contradictions: contradictions.into_iter().collect(),
        stale_claims: stale_claims.into_iter().collect(),
        orphan_pages,
    })
}

/// Group observations into one deterministic delta per slug.
///
/// Values are trimmed; items are sorted and deduplicated within a slug; a slug
/// whose observations disagree on the reason gets [`MIXED_REASON`]. Deltas are
/// ordered by slug, so the output depends on content and not on input order.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] on a blank slug, item or
/// explicit reason; validation runs before any group is produced.
pub fn capture(observations: &[WikiObservation]) -> ContextResult<Vec<ContextDelta>> {
    let mut groups: BTreeMap<String, (BTreeSet<String>, BTreeSet<String>)> = BTreeMap::new();
    for (index, observation) in observations.iter().enumerate() {
        let slug = observation.slug.trim();
        if slug.is_empty() {
            return Err(invalid(format!(
                "observation {index} needs a non-blank string slug"
            )));
        }
        let item = observation.item.trim();
        if item.is_empty() {
            return Err(invalid(format!(
                "observation {index} needs a non-blank string item"
            )));
        }
        let reason = observation
            .reason
            .as_deref()
            .unwrap_or(CAPTURED_REASON)
            .trim();
        if reason.is_empty() {
            return Err(invalid(format!(
                "observation {index} needs a non-blank string reason"
            )));
        }
        let group = groups.entry(slug.to_string()).or_default();
        group.0.insert(item.to_string());
        group.1.insert(reason.to_string());
    }
    Ok(groups
        .into_iter()
        .map(|(slug, (items, reasons))| {
            let reason = if reasons.len() == 1 {
                reasons.into_iter().next().unwrap_or_default()
            } else {
                MIXED_REASON.to_string()
            };
            ContextDelta {
                slug,
                items: items.into_iter().collect(),
                reason,
            }
        })
        .collect())
}

/// Append captured items to `notes` without rewriting any existing content.
///
/// Existing notes keep their order, slug, title, sources and original content
/// as an exact prefix; only `- <item>` lines not already present are appended.
/// New slugs become notes titled by their slug. Applying the same deltas twice
/// returns an identical list (idempotent). Validation runs before any state is
/// built; the inputs are never mutated.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] on a blank or duplicate note
/// slug, or a blank delta slug or item.
pub fn apply_deltas(notes: &[WikiNote], deltas: &[ContextDelta]) -> ContextResult<Vec<WikiNote>> {
    validated_notes(notes)?;
    for (index, delta) in deltas.iter().enumerate() {
        if delta.slug.trim().is_empty() {
            return Err(invalid(format!(
                "delta {index} needs a non-blank string slug"
            )));
        }
        for item in &delta.items {
            if item.trim().is_empty() {
                return Err(invalid(format!(
                    "delta {index} needs non-blank string items"
                )));
            }
        }
    }

    let mut order: Vec<String> = notes.iter().map(|note| note.slug.clone()).collect();
    let mut state: BTreeMap<String, (String, String, Vec<String>)> = notes
        .iter()
        .map(|note| {
            (
                note.slug.clone(),
                (
                    note.title.clone(),
                    note.content.clone(),
                    note.sources.clone(),
                ),
            )
        })
        .collect();

    for delta in deltas {
        let slug = delta.slug.trim().to_string();
        let items: Vec<String> = delta
            .items
            .iter()
            .map(|item| item.trim().to_string())
            .collect();
        if !state.contains_key(&slug) {
            if items.is_empty() {
                continue;
            }
            order.push(slug.clone());
            state.insert(slug.clone(), (slug.clone(), String::new(), Vec::new()));
        }
        let Some((title, content, sources)) = state.get(&slug).cloned() else {
            continue;
        };
        let mut seen_lines: BTreeSet<String> = content.lines().map(str::to_string).collect();
        let mut added: Vec<String> = Vec::new();
        for item in &items {
            let line = format!("- {item}");
            if seen_lines.contains(&line) {
                continue;
            }
            seen_lines.insert(line.clone());
            added.push(line);
        }
        if added.is_empty() {
            continue;
        }
        let block = added.join("\n");
        let updated = if content.is_empty() {
            block
        } else if content.ends_with('\n') {
            format!("{content}{block}")
        } else {
            format!("{content}\n{block}")
        };
        state.insert(slug, (title, updated, sources));
    }

    let mut result = Vec::with_capacity(order.len());
    for slug in order {
        let Some((title, content, sources)) = state.remove(&slug) else {
            continue;
        };
        result.push(WikiNote {
            slug,
            title,
            content,
            sources,
        });
    }
    Ok(result)
}

/// [`capture`] and [`lint`], composed read-only.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] from [`capture`] or [`lint`].
pub fn digest(observations: &[WikiObservation], notes: &[WikiNote]) -> ContextResult<Digest> {
    Ok(Digest {
        deltas: capture(observations)?,
        report: lint(notes)?,
    })
}

/// The Markdown catalog: one line per note, sorted by slug.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] on a blank or duplicate slug.
pub fn index_md(notes: &[WikiNote]) -> ContextResult<String> {
    let by_slug = validated_notes(notes)?;
    if notes.is_empty() {
        return Ok("# Wiki Index\n\n(no notes)\n".to_string());
    }
    let titles = title_index(&by_slug);
    let inbound = inbound_map(notes, &by_slug, &titles);
    let mut lines: Vec<String> = vec!["# Wiki Index".to_string(), String::new()];
    for (slug, note) in &by_slug {
        let backlinks = inbound.get(slug).map_or(0, BTreeSet::len);
        lines.push(format!(
            "- [[{slug}]] \u{2014} {} (sources: {}, backlinks: {backlinks})",
            note.title,
            note.sources.len()
        ));
    }
    Ok(format!("{}\n", lines.join("\n")))
}

/// Validate one log entry and render its single Markdown line.
fn entry_line(entry: &LogEntry) -> ContextResult<String> {
    if entry.text.trim().is_empty() {
        return Err(invalid("log entry needs a non-blank string text"));
    }
    if entry.text.contains('\n') || entry.text.contains('\r') {
        return Err(invalid("log entry text must be a single line"));
    }
    let at = entry.at.as_deref().unwrap_or("");
    if at.contains('\n') || at.contains('\r') {
        return Err(invalid("log entry at must be a single line"));
    }
    let clean_text = entry.text.trim();
    let clean_at = at.trim();
    if clean_at.is_empty() {
        Ok(format!("- {clean_text}"))
    } else {
        Ok(format!("- {clean_at} \u{2014} {clean_text}"))
    }
}

/// The append-only log document: entries in caller order, never sorted.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] for a blank or multi-line
/// entry text or a multi-line timestamp.
pub fn log_md(entries: &[LogEntry]) -> ContextResult<String> {
    let mut lines = Vec::with_capacity(entries.len());
    for entry in entries {
        lines.push(entry_line(entry)?);
    }
    if lines.is_empty() {
        return Ok("# Wiki Log\n".to_string());
    }
    Ok(format!("# Wiki Log\n\n{}\n", lines.join("\n")))
}

fn lookup_env(env: Option<&BTreeMap<String, String>>, key: &str) -> Option<String> {
    match env {
        Some(map) => map.get(key).cloned(),
        None => std::env::var(key).ok(),
    }
}

fn expand_tilde(value: &str, env: Option<&BTreeMap<String, String>>) -> PathBuf {
    if value == "~" || value.starts_with("~/") {
        if let Some(home) = lookup_env(env, "HOME") {
            let rest = value.strip_prefix("~/").unwrap_or("");
            if rest.is_empty() {
                return PathBuf::from(home);
            }
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(value)
}

/// The wiki directory from `RHIZOMA_WIKI_DIR`, then the legacy
/// `JAI_CTX_WIKI_DIR`, else [`DEFAULT_WIKI_DIR`].
///
/// Reads the injectable `env` map (the process environment only when `env` is
/// `None`), expands `~` and never creates the directory. Unset or blank falls
/// back to the default.
#[must_use]
pub fn resolve_wiki_dir(env: Option<&BTreeMap<String, String>>) -> PathBuf {
    let head = lookup_env(env, WIKI_DIR_ENV).unwrap_or_default();
    let head = head.trim();
    let value = if head.is_empty() {
        let legacy = lookup_env(env, WIKI_DIR_LEGACY_ENV).unwrap_or_default();
        let legacy = legacy.trim();
        if legacy.is_empty() {
            DEFAULT_WIKI_DIR.to_string()
        } else {
            legacy.to_string()
        }
    } else {
        head.to_string()
    };
    expand_tilde(&value, env)
}

fn io_error(path: &Path, error: &std::io::Error) -> ContextError {
    ContextError::Io {
        path: path.display().to_string(),
        reason: error.to_string(),
    }
}

/// Write `<wiki_dir>/index.md`; validates and renders before touching disk.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] on invalid notes or
/// [`ContextError::Io`] when the directory or file cannot be written.
pub fn write_index(wiki_dir: &Path, notes: &[WikiNote]) -> ContextResult<PathBuf> {
    let text = index_md(notes)?;
    fs::create_dir_all(wiki_dir).map_err(|error| io_error(wiki_dir, &error))?;
    let path = wiki_dir.join(INDEX_FILENAME);
    fs::write(&path, text).map_err(|error| io_error(&path, &error))?;
    Ok(path)
}

/// Append one validated entry to `<wiki_dir>/log.md`; never rewrites it.
///
/// # Errors
///
/// Returns [`ContextError::InvalidConfiguration`] on an invalid entry or
/// [`ContextError::Io`] when the directory or file cannot be written.
pub fn append_log(wiki_dir: &Path, entry: &LogEntry) -> ContextResult<PathBuf> {
    let line = entry_line(entry)?;
    fs::create_dir_all(wiki_dir).map_err(|error| io_error(wiki_dir, &error))?;
    let path = wiki_dir.join(LOG_FILENAME);
    let existing = match fs::metadata(&path) {
        Ok(metadata) if metadata.len() > 0 => {
            Some(fs::read_to_string(&path).map_err(|error| io_error(&path, &error))?)
        }
        Ok(_) => None,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(io_error(&path, &error)),
    };
    match existing {
        None => {
            fs::write(&path, format!("# Wiki Log\n\n{line}\n"))
                .map_err(|error| io_error(&path, &error))?;
        }
        Some(existing) => {
            let separator = if existing.ends_with('\n') { "" } else { "\n" };
            let mut file = OpenOptions::new()
                .append(true)
                .open(&path)
                .map_err(|error| io_error(&path, &error))?;
            file.write_all(format!("{separator}{line}\n").as_bytes())
                .map_err(|error| io_error(&path, &error))?;
        }
    }
    Ok(path)
}
