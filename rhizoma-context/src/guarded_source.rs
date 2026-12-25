//! Opt-in scope-enforced storage boundary, migrated from the
//! `GuardedCandidateSource` store-wrapper half of the audited
//! `src/rhizoma/memory/memory_scope_guard.py` (T48, S4).
//!
//! The audited module names the leak it closes: scope filtering is
//! caller-owned today, so every caller has to pre-filter or a scope leak is one
//! forgotten call away. This module adds the enforcement the audit named: a
//! wrapper around a [`CandidateSource`] that filters reads through the
//! repository's own [`ScopeGuard`] and refuses out-of-scope writes, so a host
//! that trusts its storage boundary can enforce caller-owned isolation in one
//! place.
//!
//! What it is not, stated loudly (the audited module's own boundaries):
//!
//! - **not an auth or identity system.** The [`ScopeGuard`]'s agent must be
//!   supplied by a trusted host layer — the guard believes what it is told and
//!   cannot verify who is calling;
//! - **not a hide.** It guards the storage boundary it wraps; a caller who
//!   holds the underlying source bypasses it entirely.
//!
//! Policy, preserved head for head:
//!
//! - a row without scope metadata ([`CandidateScope::Unscoped`]) is **denied by
//!   default** — the least-leaky default — and visible to every caller only
//!   when [`GuardedCandidateSource::with_allow_unscoped`] is explicit;
//! - a row whose scope is malformed ([`CandidateScope::Malformed`] or a
//!   [`Scope`] that fails [`Scope::validate`]) is denied and counted, never
//!   leaked and never raised;
//! - `search` performs one underlying read and filters its rows: `top_k` stays
//!   the underlying store's limit, so a filtered search can return fewer than
//!   `top_k` rows — the boundary doing its job, not a quota; `last_error`
//!   mirrors the underlying source's diagnosis;
//! - `add`/`upsert` validate every item before anything reaches the underlying
//!   store (all-or-nothing); an item outside the caller's scope raises
//!   [`CandidateStoreError::ScopeViolation`]; a read-only backing store keeps
//!   raising its own [`CandidateStoreError::ReadOnly`] unchanged;
//! - `delete` is refused outright with [`DELETE_REFUSAL_MESSAGE`]: ids carry no
//!   scope, so ownership cannot be verified at the boundary — a silent
//!   pass-through would be the leak this module exists to prevent.

use rhizoma_domain::{MemoryRecord, Scope, ScopeAction};
use thiserror::Error;

use crate::item::ContextItem;
use crate::scope_guard::{GuardStats, ScopeGuard};

/// The scope identity fields a caller must be identified by; a guard enforces
/// for one agent identity, which is always one of these.
pub const CALLER_IDENTITY_FIELDS: [&str; 3] = ["agent", "project", "user"];

/// The exact refusal for an anonymous caller configuration (a scope carrying
/// no identity field), preserved from the audited contract.
pub const CALLER_SCOPE_ERROR_MESSAGE: &str = "caller_scope must be a non-empty mapping carrying at least one identity field ('agent', 'project' or 'user')";

/// The exact refusal for `delete`: ids carry no scope the guard could check.
pub const DELETE_REFUSAL_MESSAGE: &str = "scope violation: delete refused on a guarded candidate store: ids carry no scope, so ownership cannot be verified at the boundary";

/// The error family of the guarded storage boundary (the audited
/// `CandidateStoreError` family: a scope refusal, a read-only backing store's
/// own refusal, a duplicate id or any other store failure).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CandidateStoreError {
    /// An item the caller's scope does not allow was refused on a write.
    #[error("scope violation: item {id} is not allowed for caller scope; {operation} refused")]
    ScopeViolation {
        /// The refused operation (`add` or `upsert`).
        operation: &'static str,
        /// The refused item's id.
        id: String,
    },
    /// `delete` is refused outright: ids carry no scope to verify ownership.
    #[error(
        "scope violation: delete refused on a guarded candidate store: ids carry no scope, so ownership cannot be verified at the boundary"
    )]
    DeleteRefused,
    /// A read-only backing store refused a write; passed through unchanged.
    #[error("candidate store {name} is read-only; {operation} refused")]
    ReadOnly {
        /// The backing store's own name.
        name: String,
        /// The refused operation.
        operation: &'static str,
    },
    /// `add` was given an id that already exists; `upsert` is the other verb.
    #[error("candidate id {id} already exists; use upsert to replace it")]
    Duplicate {
        /// The colliding id.
        id: String,
    },
    /// Any other backing-store failure.
    #[error("{0}")]
    Other(String),
}

/// The scope declaration of one candidate row at the storage boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CandidateScope {
    /// No scope metadata carried: denied unless `allow_unscoped` is explicit.
    Unscoped,
    /// A valid scope, enforced through [`ScopeGuard`].
    Scoped(Scope),
    /// A scope the guard cannot parse: always denied, never raised on reads.
    Malformed(String),
}

/// One candidate row as the storage boundary sees it: identity, text, score
/// and its scope declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Candidate identifier (unique within one source).
    pub id: String,
    /// Short title.
    pub title: String,
    /// Canonical text content.
    pub content: String,
    /// The store's own score signal.
    pub score: f64,
    /// The row's scope declaration.
    pub scope: CandidateScope,
}

impl Candidate {
    /// A candidate with score `0.0`.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        title: impl Into<String>,
        content: impl Into<String>,
        scope: CandidateScope,
    ) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            content: content.into(),
            score: 0.0,
            scope,
        }
    }

    /// Sets the store's score signal.
    #[must_use]
    pub fn with_score(mut self, score: f64) -> Self {
        self.score = score;
        self
    }

    /// Generates a candidate from a canonical memory record: the id is the
    /// record id, the title is the `title` metadata (empty when absent), the
    /// content and score are the record content and importance, and the scope
    /// is the record's typed [`Scope`].
    #[must_use]
    pub fn from_record(record: &MemoryRecord) -> Self {
        let title = record
            .metadata
            .get("title")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        Self {
            id: record.id.to_string(),
            title,
            content: record.content.clone(),
            score: record.importance,
            scope: CandidateScope::Scoped(record.scope.clone()),
        }
    }

    /// Generates a candidate from a context item; a context item carries no
    /// scope metadata, so the candidate is [`CandidateScope::Unscoped`] and is
    /// denied unless `allow_unscoped` is explicit.
    #[must_use]
    pub fn from_context_item(item: &ContextItem) -> Self {
        let id = item
            .id
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default();
        Self {
            id,
            title: item.title.clone(),
            content: item.content.clone(),
            score: item.relevance(),
            scope: CandidateScope::Unscoped,
        }
    }
}

/// The minimal candidate source contract the guard wraps: identity, mirrored
/// read diagnosis, availability and the read/write verbs.
///
/// `search` returns candidates best first and never raises; `add`/`upsert`/
/// `delete` may return any [`CandidateStoreError`] (a read-only source returns
/// [`CandidateStoreError::ReadOnly`], which the guard passes through
/// unchanged).
pub trait CandidateSource {
    /// The source's own identity (kept by the guard).
    fn name(&self) -> &str;

    /// The source's own read diagnosis, mirrored by the guard.
    fn last_error(&self) -> Option<&str>;

    /// A facts-of-the-source answer; never raises.
    fn is_available(&self) -> bool;

    /// Candidates matching `query`, best first, at most `top_k`.
    fn search(&self, query: &str, top_k: usize) -> Vec<Candidate>;

    /// Insert new candidates, refusing an existing id.
    ///
    /// # Errors
    ///
    /// Returns any [`CandidateStoreError`] the backing store reports.
    fn add(&mut self, candidates: &[Candidate]) -> Result<usize, CandidateStoreError>;

    /// Replace existing ids in place, append new ones.
    ///
    /// # Errors
    ///
    /// Returns any [`CandidateStoreError`] the backing store reports.
    fn upsert(&mut self, candidates: &[Candidate]) -> Result<usize, CandidateStoreError>;

    /// Remove candidates by id.
    ///
    /// # Errors
    ///
    /// Returns any [`CandidateStoreError`] the backing store reports.
    fn delete(&mut self, ids: &[String]) -> Result<usize, CandidateStoreError>;
}

/// One pure scope pass over candidate rows: allowed and denied rows in input
/// order, plus the pass's counts.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateFilter<'a> {
    /// Rows the caller may read, in input order.
    pub allowed: Vec<&'a Candidate>,
    /// Rows the caller may not read, in input order.
    pub denied: Vec<&'a Candidate>,
    /// The counts of the pass.
    pub stats: GuardStats,
}

/// Whether one row passes `guard` for `action`. Never raises, never leaks.
///
/// A malformed scope ([`CandidateScope::Malformed`] or a [`Scope`] that fails
/// [`Scope::validate`]) is denied. A row with no scope metadata follows the
/// documented default: denied unless `allow_unscoped` is explicit.
fn row_allowed(
    candidate: &Candidate,
    guard: &ScopeGuard,
    allow_unscoped: bool,
    action: ScopeAction,
) -> bool {
    match &candidate.scope {
        CandidateScope::Unscoped => allow_unscoped,
        CandidateScope::Malformed(_) => false,
        CandidateScope::Scoped(scope) => {
            if scope.validate().is_err() {
                return false;
            }
            match action {
                ScopeAction::Read => guard.authorize_read(scope, &candidate.id).is_ok(),
                ScopeAction::Write => guard.authorize_write(scope, &candidate.id).is_ok(),
                ScopeAction::Share | ScopeAction::Admin => {
                    guard.authorize(scope, action, &candidate.id).is_ok()
                }
            }
        }
    }
}

/// Split `rows` into allowed and denied for `guard`, pure.
///
/// Order is preserved in both results, the inputs are never mutated and the
/// rows themselves are returned unchanged. Deterministic: the same rows and
/// guard always split the same way.
#[must_use]
pub fn enforce_scope<'a>(
    rows: &'a [Candidate],
    guard: &ScopeGuard,
    allow_unscoped: bool,
) -> CandidateFilter<'a> {
    let mut allowed = Vec::new();
    let mut denied = Vec::new();
    for row in rows {
        if row_allowed(row, guard, allow_unscoped, ScopeAction::Read) {
            allowed.push(row);
        } else {
            denied.push(row);
        }
    }
    let stats = GuardStats {
        returned: allowed.len(),
        denied: denied.len(),
    };
    CandidateFilter {
        allowed,
        denied,
        stats,
    }
}

/// A [`CandidateSource`] wrapper enforcing a [`ScopeGuard`] on every operation.
///
/// Delegates every read to the underlying source once, then filters its rows
/// through the caller's scope ([`enforce_scope`]). The underlying store is
/// never mutated by the guard: it sees one read per `search` and only the
/// writes that passed validation. `name` keeps the underlying store's identity;
/// `last_error` mirrors the underlying source's read diagnosis (and records a
/// scope-violation refusal, the way the shipped read-only adapters record
/// theirs); `stats`/`denied_count` are the cumulative enforcement data.
#[derive(Debug)]
pub struct GuardedCandidateSource<S: CandidateSource> {
    source: S,
    guard: ScopeGuard,
    allow_unscoped: bool,
    returned: usize,
    denied: usize,
    last_error: Option<String>,
}

impl<S: CandidateSource> GuardedCandidateSource<S> {
    /// Builds the guard around `source` for `guard`'s agent; unscoped rows and
    /// writes are denied by default.
    #[must_use]
    pub fn new(source: S, guard: ScopeGuard) -> Self {
        Self {
            source,
            guard,
            allow_unscoped: false,
            returned: 0,
            denied: 0,
            last_error: None,
        }
    }

    /// Makes the `allow_unscoped` policy explicit: when `true`, rows and
    /// writes without scope metadata are visible to the caller.
    #[must_use]
    pub fn with_allow_unscoped(mut self, allow_unscoped: bool) -> Self {
        self.allow_unscoped = allow_unscoped;
        self
    }

    /// The underlying store, for a caller that wants to audit it.
    #[must_use]
    pub fn source(&self) -> &S {
        &self.source
    }

    /// The underlying store's own identity, kept.
    #[must_use]
    pub fn name(&self) -> &str {
        self.source.name()
    }

    /// The mirrored read diagnosis, or the last scope-violation refusal.
    #[must_use]
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Cumulative `(returned, denied)` counts, as read-only data.
    #[must_use]
    pub fn stats(&self) -> GuardStats {
        GuardStats {
            returned: self.returned,
            denied: self.denied,
        }
    }

    /// How many rows the scope has refused so far.
    #[must_use]
    pub fn denied_count(&self) -> usize {
        self.denied
    }

    /// The underlying store's own answer. Never raises.
    #[must_use]
    pub fn is_available(&self) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.source.is_available()))
            .unwrap_or(false)
    }

    /// One underlying read, then the scope filter. Never raises.
    ///
    /// `top_k` stays the underlying store's limit — the guard filters what the
    /// store returned and does not re-decide its query policy — so a filtered
    /// search can return fewer than `top_k` rows; that is the boundary doing
    /// its job, not a quota.
    pub fn search(&mut self, query: &str, top_k: usize) -> Vec<Candidate> {
        let rows = self.source.search(query, top_k);
        // Mirror, not hide: the source's own diagnosis is the only way to tell
        // "no matches" from "broken".
        self.last_error = self.source.last_error().map(str::to_string);
        let filter = enforce_scope(&rows, &self.guard, self.allow_unscoped);
        self.returned += filter.allowed.len();
        self.denied += filter.denied.len();
        filter.allowed.into_iter().cloned().collect()
    }

    /// Every item checked before anything is delegated: all-or-nothing.
    fn validate_write(
        &mut self,
        operation: &'static str,
        candidates: &[Candidate],
    ) -> Result<(), CandidateStoreError> {
        for candidate in candidates {
            if !row_allowed(
                candidate,
                &self.guard,
                self.allow_unscoped,
                ScopeAction::Write,
            ) {
                self.last_error = Some(format!("scope_violation: {operation} refused"));
                let id = if candidate.id.is_empty() {
                    "<unknown>".to_string()
                } else {
                    candidate.id.clone()
                };
                return Err(CandidateStoreError::ScopeViolation { operation, id });
            }
        }
        Ok(())
    }

    /// Validate every item, then delegate the batch to the underlying source.
    ///
    /// # Errors
    ///
    /// Returns [`CandidateStoreError::ScopeViolation`] when any item is outside
    /// the caller's scope (nothing is written), or the backing store's own
    /// error unchanged.
    pub fn add(&mut self, candidates: &[Candidate]) -> Result<usize, CandidateStoreError> {
        self.validate_write("add", candidates)?;
        self.source.add(candidates)
    }

    /// Validate every item, then delegate the batch to the underlying source.
    ///
    /// # Errors
    ///
    /// Returns [`CandidateStoreError::ScopeViolation`] when any item is outside
    /// the caller's scope (nothing is written), or the backing store's own
    /// error unchanged.
    pub fn upsert(&mut self, candidates: &[Candidate]) -> Result<usize, CandidateStoreError> {
        self.validate_write("upsert", candidates)?;
        self.source.upsert(candidates)
    }

    /// Refused outright: an id carries no scope, so the guard cannot verify
    /// ownership at the boundary. A silent pass would be the exact leak this
    /// module exists to prevent.
    ///
    /// # Errors
    ///
    /// Always returns [`CandidateStoreError::DeleteRefused`].
    pub fn delete(&mut self, _ids: &[String]) -> Result<usize, CandidateStoreError> {
        self.last_error = Some("scope_violation: delete refused".to_string());
        Err(CandidateStoreError::DeleteRefused)
    }
}
