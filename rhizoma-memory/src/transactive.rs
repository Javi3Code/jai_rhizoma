//! Transactive memory: the who-knows-what index over the existing scopes
//! (T38, S11), migrated from the audited `src/rhizoma/memory/memory_transactive.py`.
//!
//! What this is: the "social/transactive" surface — a deterministic, read-only
//! index that answers "who knows about X" over memory records the caller
//! already curated, grouped by the scope identities the repository already
//! defines. One module of validated values and pure functions; nothing here is
//! called by any default retrieval path and nothing reads the environment.
//!
//! **What it is not.** It is not a permission engine. The index is read-only
//! over the closed scope vocabulary (`agent`, `project`, `user`) and it does
//! not hide or expose anything across scope boundaries by itself:
//! authorisation stays the caller's own scope filter, and the `scope_kind`
//! argument of [`who_knows`] only narrows a question — it never grants access.
//!
//! **The record.** A [`KnowsRecord`] carries a non-empty `id` unique across the
//! index, a non-empty `owner`, a [`ScopeKind`], tuples of non-empty `topics`
//! and `tags`, optional `title`/`content` strings read for keyword overlap and
//! an optional finite `salience` in `[0.0, 1.0]` carried as data — the scoring
//! never reads it. Every violation is a loud [`MemoryError::Configuration`].
//!
//! **The index.** [`build_index`] refuses a duplicated record id, never mutates
//! its input and returns a [`TransactiveIndex`] whose records are sorted by
//! `(owner, id)` and whose topic/tag slug maps hold sorted owner tuples under
//! sorted keys, so the index is one documented total order: two insertion
//! orders cannot disagree. Topic and tag normalization is the documented slug
//! rule: lowercased, every run of non-alphanumeric characters collapsed to `-`
//! and trimmed, so `"Deploy Ops"`, `"deploy ops"` and `"deploy-ops"` share one
//! slug.
//!
//! **The scoring, pinned.** [`who_knows`] ranks owners by the documented
//! evidence of their records: [`TOPIC_EXACT_POINTS`] for each topic exact
//! match, [`TAG_EXACT_POINTS`] for each tag exact match, and
//! [`OVERLAP_POINT_PER_TOKEN`] per distinct overlapping keyword token (the
//! documented tokenizer: lowercase `[a-z0-9_]+` tokens minus the sibling
//! surfaces' stopword list). A record scores its points over
//! [`SCORE_CAP_POINTS`], capped at `1.0`; an owner scores the strongest single
//! record (max aggregation). Only owners with positive evidence are returned,
//! ordered by score descending then owner ascending. An empty or
//! whitespace-only query is the empty result; anything invalid refuses loudly.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{MemoryError, MemoryResult};

/// The closed scope vocabulary: the scope identity fields a normalized scope
/// carries (`agent`, `project`, `user`). Deliberately not the source taxonomy
/// (a different axis) and never the permission axis this index does not read.
pub const SCOPE_KINDS: [&str; 3] = ["agent", "project", "user"];

/// A topic exact match is worth two points (stated prior).
pub const TOPIC_EXACT_POINTS: u32 = 2;

/// A tag exact match is worth one point (stated prior).
pub const TAG_EXACT_POINTS: u32 = 1;

/// Each distinct overlapping keyword token is worth one point (stated prior).
pub const OVERLAP_POINT_PER_TOKEN: u32 = 1;

/// Four points reach the `1.0` cap (stated prior).
pub const SCORE_CAP_POINTS: u32 = 4;

/// The audited tokenisation convention: lowercase alphanumeric tokens (plus
/// `_`) minus the small English/Spanish stopword list.
const STOPWORDS: [&str; 59] = [
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "without", "how",
    "what", "why", "when", "is", "are", "was", "were", "be", "been", "it", "its", "this",
    "that", "these", "those", "from", "by", "as", "at", "de", "la", "el", "los", "las",
    "un", "una", "unos", "unas", "y", "o", "que", "como", "para", "con", "sin", "por",
    "en", "al", "del", "se", "su", "sus", "es", "son", "fue", "era",
];

fn invalid(message: impl Into<String>) -> MemoryError {
    MemoryError::Configuration(message.into())
}

/// The scope identity a knows-record belongs to: the closed vocabulary
/// `agent`, `project`, `user`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ScopeKind {
    /// An agent-owned scope.
    Agent,
    /// A project-owned scope.
    Project,
    /// A user-owned scope.
    User,
}

impl ScopeKind {
    /// Every scope kind, in vocabulary order.
    pub const ALL: [Self; 3] = [Self::Agent, Self::Project, Self::User];

    /// The closed name of the scope kind.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Project => "project",
            Self::User => "user",
        }
    }

    /// Parses a record's `scope_kind`, refusing anything outside the
    /// vocabulary with the audited record message.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] naming the closed vocabulary and
    /// the rejected value.
    pub fn parse(raw: &str) -> MemoryResult<Self> {
        match raw {
            "agent" => Ok(Self::Agent),
            "project" => Ok(Self::Project),
            "user" => Ok(Self::User),
            other => Err(invalid(format!(
                "KnowsRecord scope_kind must be one of 'agent', 'project', 'user', got {other:?}"
            ))),
        }
    }

    /// Parses a required scope-kind argument of a query function, naming the
    /// caller in the refusal.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] naming the closed vocabulary and
    /// the rejected value.
    pub fn parse_arg(context: &str, raw: &str) -> MemoryResult<Self> {
        match raw {
            "agent" => Ok(Self::Agent),
            "project" => Ok(Self::Project),
            "user" => Ok(Self::User),
            other => Err(invalid(format!(
                "{context} scope_kind must be one of 'agent', 'project', 'user', got {other:?}"
            ))),
        }
    }

    /// Parses an optional scope-kind argument of a query function whose
    /// refusal names the `None` alternative too.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] naming the closed vocabulary and
    /// the rejected value.
    pub fn parse_optional_arg(context: &str, raw: &str) -> MemoryResult<Self> {
        match raw {
            "agent" => Ok(Self::Agent),
            "project" => Ok(Self::Project),
            "user" => Ok(Self::User),
            other => Err(invalid(format!(
                "{context} scope_kind must be one of 'agent', 'project', 'user' or None, \
got {other:?}"
            ))),
        }
    }
}

/// The documented tokenizer: lowercase alphanumeric tokens (plus `_`) minus the
/// stopword list, as a set of distinct tokens.
fn tokens(text: &str) -> BTreeSet<String> {
    let lowered = text.to_lowercase();
    let mut out = BTreeSet::new();
    let mut current = String::new();
    for character in lowered.chars() {
        if character.is_ascii_alphanumeric() || character == '_' {
            current.push(character);
        } else if !current.is_empty() {
            let token = std::mem::take(&mut current);
            if !STOPWORDS.contains(&token.as_str()) {
                out.insert(token);
            }
        }
    }
    if !current.is_empty() && !STOPWORDS.contains(&current.as_str()) {
        out.insert(current);
    }
    out
}

/// The normalized slug of one topic, tag or query: lowercased, every run of
/// non-alphanumeric characters collapsed to `-` and trimmed.
#[must_use]
pub fn slug(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut pending_dash = false;
    for character in value.chars() {
        if character.is_ascii_alphanumeric() {
            if pending_dash && !out.is_empty() {
                out.push('-');
            }
            pending_dash = false;
            out.push(character.to_ascii_lowercase());
        } else {
            pending_dash = true;
        }
    }
    out
}

/// One "who knows" fact: an owner, a scope kind, topics, tags and text.
///
/// Fields are private: a validated record is never rewritten behind another
/// caller's back. `salience` is carried as data — the scoring never reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct KnowsRecord {
    id: String,
    owner: String,
    scope_kind: ScopeKind,
    topics: Vec<String>,
    tags: Vec<String>,
    title: String,
    content: String,
    salience: Option<f64>,
}

impl KnowsRecord {
    /// Builds a record with no topics, no tags, empty text and no salience.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `id` or `owner` is blank.
    pub fn new(
        id: impl Into<String>,
        owner: impl Into<String>,
        scope_kind: ScopeKind,
    ) -> MemoryResult<Self> {
        let id = id.into();
        let owner = owner.into();
        if id.trim().is_empty() {
            return Err(invalid(format!(
                "KnowsRecord id must be a non-empty string, got {id:?}"
            )));
        }
        if owner.trim().is_empty() {
            return Err(invalid(format!(
                "KnowsRecord owner must be a non-empty string, got {owner:?}"
            )));
        }
        Ok(Self {
            id,
            owner,
            scope_kind,
            topics: Vec::new(),
            tags: Vec::new(),
            title: String::new(),
            content: String::new(),
            salience: None,
        })
    }

    /// Sets the topics, refusing any blank member.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when any topic is blank.
    pub fn with_topics(self, topics: Vec<String>) -> MemoryResult<Self> {
        if topics.iter().any(|topic| topic.trim().is_empty()) {
            return Err(invalid(format!(
                "KnowsRecord topics must be a tuple of non-empty strings, got {topics:?}"
            )));
        }
        Ok(Self { topics, ..self })
    }

    /// Sets the tags, refusing any blank member.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when any tag is blank.
    pub fn with_tags(self, tags: Vec<String>) -> MemoryResult<Self> {
        if tags.iter().any(|tag| tag.trim().is_empty()) {
            return Err(invalid(format!(
                "KnowsRecord tags must be a tuple of non-empty strings, got {tags:?}"
            )));
        }
        Ok(Self { tags, ..self })
    }

    /// Sets the title and content read for keyword overlap.
    #[must_use]
    pub fn with_text(self, title: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            content: content.into(),
            ..self
        }
    }

    /// Sets the optional salience, insisting on a finite value in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `salience` is not finite or
    /// falls outside `[0.0, 1.0]`.
    pub fn with_salience(self, salience: f64) -> MemoryResult<Self> {
        if !salience.is_finite() {
            return Err(invalid(format!(
                "KnowsRecord salience must be a finite number or None, got {salience:?}"
            )));
        }
        if !(0.0..=1.0).contains(&salience) {
            return Err(invalid(format!(
                "KnowsRecord salience must be within [0.0, 1.0], got {salience:?}"
            )));
        }
        Ok(Self {
            salience: Some(salience),
            ..self
        })
    }

    /// The record identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The owner that knows the topics.
    #[must_use]
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// The scope kind the record belongs to.
    #[must_use]
    pub fn scope_kind(&self) -> ScopeKind {
        self.scope_kind
    }

    /// The topics the owner knows.
    #[must_use]
    pub fn topics(&self) -> &[String] {
        &self.topics
    }

    /// The tags of the record.
    #[must_use]
    pub fn tags(&self) -> &[String] {
        &self.tags
    }

    /// The title read for keyword overlap.
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    /// The content read for keyword overlap.
    #[must_use]
    pub fn content(&self) -> &str {
        &self.content
    }

    /// The carried salience; never read by the scoring.
    #[must_use]
    pub fn salience(&self) -> Option<f64> {
        self.salience
    }
}

/// The read-only who-knows-what index: records plus the two slug maps.
///
/// Built only through [`build_index`]; its fields are reachable read-only, so
/// an index cannot be edited behind a caller's back. `records` is sorted by
/// `(owner, id)`; `topic_owners` and `tag_owners` map each normalized slug to
/// the sorted owners whose records carry it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TransactiveIndex {
    records: Vec<KnowsRecord>,
    topic_owners: BTreeMap<String, Vec<String>>,
    tag_owners: BTreeMap<String, Vec<String>>,
}

impl TransactiveIndex {
    /// The records the index was built from, sorted by `(owner, id)`.
    #[must_use]
    pub fn records(&self) -> &[KnowsRecord] {
        &self.records
    }

    /// The normalized topic slug map: slug to the sorted owners carrying it.
    #[must_use]
    pub fn topic_owners(&self) -> &BTreeMap<String, Vec<String>> {
        &self.topic_owners
    }

    /// The normalized tag slug map: slug to the sorted owners carrying it.
    #[must_use]
    pub fn tag_owners(&self) -> &BTreeMap<String, Vec<String>> {
        &self.tag_owners
    }
}

/// One scope kind's data: the sorted owners and topic slugs recorded under it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeSummaryRow {
    scope_kind: ScopeKind,
    owners: Vec<String>,
    topics: Vec<String>,
}

impl ScopeSummaryRow {
    /// Builds one summary row.
    #[must_use]
    pub fn new(scope_kind: ScopeKind, owners: Vec<String>, topics: Vec<String>) -> Self {
        Self {
            scope_kind,
            owners,
            topics,
        }
    }

    /// The scope kind of the row.
    #[must_use]
    pub fn scope_kind(&self) -> ScopeKind {
        self.scope_kind
    }

    /// The sorted owner ids with at least one record of this kind.
    #[must_use]
    pub fn owners(&self) -> &[String] {
        &self.owners
    }

    /// The sorted topic slugs recorded under this kind.
    #[must_use]
    pub fn topics(&self) -> &[String] {
        &self.topics
    }
}

/// The deterministic build of the who-knows-what index.
///
/// A duplicated record id refuses loudly: the ids must identify distinct facts.
/// The input is never mutated; the records are ordered by `(owner, id)` and the
/// slug maps hold sorted owner tuples under sorted keys, so the index is a
/// function of the data, never of the insertion order. Empty input is the empty
/// index.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when two records share an id.
pub fn build_index(records: &[KnowsRecord]) -> MemoryResult<TransactiveIndex> {
    let mut seen_ids: BTreeSet<&str> = BTreeSet::new();
    for record in records {
        if !seen_ids.insert(record.id.as_str()) {
            return Err(invalid(format!(
                "build_index: duplicate record id {:?}; record ids must be unique",
                record.id
            )));
        }
    }
    let mut ordered = records.to_vec();
    ordered.sort_by(|left, right| {
        left.owner
            .cmp(&right.owner)
            .then_with(|| left.id.cmp(&right.id))
    });

    let mut topic_owners: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut tag_owners: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for record in &ordered {
        for topic in &record.topics {
            let key = slug(topic.trim());
            if key.is_empty() {
                continue;
            }
            topic_owners
                .entry(key)
                .or_default()
                .insert(record.owner.clone());
        }
        for tag in &record.tags {
            let key = slug(tag.trim());
            if key.is_empty() {
                continue;
            }
            tag_owners
                .entry(key)
                .or_default()
                .insert(record.owner.clone());
        }
    }
    let freeze = |map: BTreeMap<String, BTreeSet<String>>| -> BTreeMap<String, Vec<String>> {
        map.into_iter()
            .map(|(key, owners)| (key, owners.into_iter().collect()))
            .collect()
    };
    Ok(TransactiveIndex {
        records: ordered,
        topic_owners: freeze(topic_owners),
        tag_owners: freeze(tag_owners),
    })
}

/// The ranked owners that know about `query`, best evidence first.
///
/// The documented evidence per record: [`TOPIC_EXACT_POINTS`] for a topic whose
/// slug equals the query's slug, [`TAG_EXACT_POINTS`] for a tag whose slug
/// does, and [`OVERLAP_POINT_PER_TOKEN`] per distinct overlapping keyword token
/// of the record's title and content. A record scores its points over
/// [`SCORE_CAP_POINTS`] capped at `1.0`; an owner scores the strongest single
/// record (max aggregation). Only owners with positive evidence are returned,
/// ordered by score descending then owner ascending. An empty or
/// whitespace-only query is the empty result; `scope_kind` narrows the records
/// read and `limit` cuts the ranked order.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when `limit` is zero.
pub fn who_knows(
    index: &TransactiveIndex,
    query: &str,
    scope_kind: Option<ScopeKind>,
    limit: Option<usize>,
) -> MemoryResult<Vec<(String, f64)>> {
    if limit == Some(0) {
        return Err(invalid(
            "who_knows limit must be a positive integer or None, got 0",
        ));
    }
    if query.trim().is_empty() {
        return Ok(Vec::new());
    }
    let query_slug = slug(query);
    let query_tokens = tokens(query);
    let mut scores: BTreeMap<&str, f64> = BTreeMap::new();
    for record in &index.records {
        if scope_kind.is_some_and(|kind| record.scope_kind != kind) {
            continue;
        }
        let mut points = 0u32;
        if !query_slug.is_empty() {
            if record
                .topics
                .iter()
                .any(|topic| slug(topic.trim()) == query_slug)
            {
                points += TOPIC_EXACT_POINTS;
            }
            if record
                .tags
                .iter()
                .any(|tag| slug(tag.trim()) == query_slug)
            {
                points += TAG_EXACT_POINTS;
            }
        }
        let mut record_tokens = tokens(&record.title);
        record_tokens.extend(tokens(&record.content));
        let overlap = query_tokens
            .iter()
            .filter(|token| record_tokens.contains(*token))
            .count();
        points += OVERLAP_POINT_PER_TOKEN * u32::try_from(overlap).unwrap_or(u32::MAX);
        if points == 0 {
            continue;
        }
        let score = f64::from(points) / f64::from(SCORE_CAP_POINTS);
        let score = if score > 1.0 { 1.0 } else { score };
        // Max aggregation: the strongest single record wins for the owner.
        let entry = scores.entry(record.owner.as_str()).or_insert(0.0);
        if score > *entry {
            *entry = score;
        }
    }
    let mut ordered: Vec<(String, f64)> = scores
        .into_iter()
        .map(|(owner, score)| (owner.to_string(), score))
        .collect();
    ordered.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    if let Some(limit) = limit {
        ordered.truncate(limit);
    }
    Ok(ordered)
}

/// The sorted owners of one exact normalized topic; empty when none.
///
/// The topic is normalized by the documented slug rule before the match, so
/// `"DEPLOY-OPS"`, `"deploy ops"` and `"Deploy Ops"` read the same holders. A
/// topic whose slug is empty is no topic: the empty result. The holders cover
/// every scope kind — this index does not hide or expose across scope
/// boundaries by itself.
#[must_use]
pub fn topic_holders(index: &TransactiveIndex, topic: &str) -> Vec<String> {
    let key = slug(topic.trim());
    if key.is_empty() {
        return Vec::new();
    }
    index.topic_owners.get(&key).cloned().unwrap_or_default()
}

/// One deterministic row per scope kind: the owners and topics under it.
///
/// Every kind of [`SCOPE_KINDS`] is present, in vocabulary order, even when
/// empty: `owners` the sorted owner ids with at least one record of that kind,
/// `topics` the sorted topic slugs recorded under that kind. The rows are data
/// about the index — nothing here authorises or hides anything.
#[must_use]
pub fn scope_summary(index: &TransactiveIndex) -> Vec<ScopeSummaryRow> {
    ScopeKind::ALL
        .iter()
        .map(|kind| {
            let mut owners: BTreeSet<&str> = BTreeSet::new();
            let mut topics: BTreeSet<String> = BTreeSet::new();
            for record in &index.records {
                if record.scope_kind != *kind {
                    continue;
                }
                owners.insert(record.owner.as_str());
                for topic in &record.topics {
                    let key = slug(topic.trim());
                    if !key.is_empty() {
                        topics.insert(key);
                    }
                }
            }
            ScopeSummaryRow::new(
                *kind,
                owners.into_iter().map(str::to_string).collect(),
                topics.into_iter().collect(),
            )
        })
        .collect()
}

/// The sorted owner ids recorded under one scope kind; empty when none.
#[must_use]
pub fn owners_for_scope_kind(index: &TransactiveIndex, scope_kind: ScopeKind) -> Vec<String> {
    let owners: BTreeSet<&str> = index
        .records
        .iter()
        .filter(|record| record.scope_kind == scope_kind)
        .map(|record| record.owner.as_str())
        .collect();
    owners.into_iter().map(str::to_string).collect()
}
