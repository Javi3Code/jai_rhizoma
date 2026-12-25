//! Working-memory (kind F) views: session/task-scoped context assembly with
//! TTL and budget, from canonical [`MemoryRecord`]s carrying a
//! [`WorkingBody`](rhizoma_domain::WorkingBody).
//!
//! A view is assembled from the canonical records the caller supplies:
//!
//! 1. only `Working` records that are still `Active` and owned by the requested
//!    session (`WorkingBody::owner_session`) are candidates;
//! 2. a record whose scope the viewing agent may not read is denied (never
//!    leaked) and reported in [`WorkingView::denied`];
//! 3. a record whose TTL elapsed (`now - updated_at >= ttl_ms`, the same rule
//!    the memory engine's retention policy applies) is expired and reported in
//!    [`WorkingView::expired`];
//! 4. a record whose own rendered section costs more than the
//!    `WorkingBody::token_budget` it reserved for its context is excluded and
//!    reported in [`WorkingView::over_share`];
//! 5. the remaining items are packed with the audited packing rules —
//!    importance is the score, confidence the trust and `updated_at` the
//!    recency — against the view budget.

use rhizoma_domain::{
    AgentId, KindBody, MemoryId, MemoryKind, MemoryRecord, MemoryStatus, Timestamp,
};

use crate::error::ContextResult;
use crate::item::ContextItem;
use crate::packing::{PackConfig, build_context_with, item_token_share};
use crate::scope_guard::ScopeGuard;
use crate::tokens::{HeuristicTokenCounter, TokenBudget, TokenCounter};

/// One working-memory view request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingViewRequest<'a> {
    /// The session or task whose working context is requested.
    pub session_id: &'a str,
    /// The agent reading the view; scope authorization runs for it.
    pub agent: &'a AgentId,
    /// The instant the view is assembled at; TTL is measured against it.
    pub now: Timestamp,
    /// The token budget of the view.
    pub budget: TokenBudget,
}

impl<'a> WorkingViewRequest<'a> {
    /// Builds a view request.
    #[must_use]
    pub fn new(
        session_id: &'a str,
        agent: &'a AgentId,
        now: Timestamp,
        budget: TokenBudget,
    ) -> Self {
        Self {
            session_id,
            agent,
            now,
            budget,
        }
    }
}

/// The assembled working-memory view.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkingView {
    /// The session the view belongs to.
    pub session_id: String,
    /// The included items, in packing (priority) order.
    pub items: Vec<ContextItem>,
    /// The assembled text, in packing order.
    pub text: String,
    /// Tokens the included items cost.
    pub tokens_used: usize,
    /// The budget the view was built against.
    pub max_tokens: usize,
    /// Whether the view is not the full candidate set.
    pub truncated: bool,
    /// Ids whose TTL elapsed, ordered by id.
    pub expired: Vec<MemoryId>,
    /// Ids the viewing agent may not read, ordered by id.
    pub denied: Vec<MemoryId>,
    /// Ids whose rendered section exceeded their own reserved token budget,
    /// ordered by id.
    pub over_share: Vec<MemoryId>,
}

/// Builds a working-memory view with the default heuristic counter.
///
/// # Errors
///
/// Returns a [`ContextError`](crate::ContextError) only when a domain invariant
/// fails while converting a record.
pub fn build_working_view(
    records: &[MemoryRecord],
    request: &WorkingViewRequest<'_>,
) -> ContextResult<WorkingView> {
    build_working_view_with(
        records,
        request,
        &HeuristicTokenCounter,
        &PackConfig::default(),
    )
}

/// Builds a working-memory view with an injected token counter and options.
///
/// # Errors
///
/// Returns a [`ContextError`](crate::ContextError) only when a domain invariant
/// fails while converting a record.
pub fn build_working_view_with(
    records: &[MemoryRecord],
    request: &WorkingViewRequest<'_>,
    counter: &dyn TokenCounter,
    config: &PackConfig,
) -> ContextResult<WorkingView> {
    let guard = ScopeGuard::new(request.agent.clone());
    let mut expired: Vec<MemoryId> = Vec::new();
    let mut denied: Vec<MemoryId> = Vec::new();
    let mut over_share: Vec<MemoryId> = Vec::new();
    let mut candidates: Vec<ContextItem> = Vec::new();

    for record in records {
        if record.kind != MemoryKind::Working || record.status != MemoryStatus::Active {
            continue;
        }
        let KindBody::Working(body) = &record.body else {
            continue;
        };
        if body.owner_session != request.session_id {
            continue;
        }
        if !guard.can_read(&record.scope) {
            denied.push(record.id.clone());
            continue;
        }
        let ttl_ms = i64::try_from(body.ttl_ms).unwrap_or(i64::MAX);
        let expires_at = record.updated_at.millis().saturating_add(ttl_ms);
        if request.now.millis() >= expires_at {
            expired.push(record.id.clone());
            continue;
        }
        let item = ContextItem::from_record(record);
        let share = item_token_share(&item, config.include_ids, counter);
        if share > body.token_budget as usize {
            over_share.push(record.id.clone());
            continue;
        }
        candidates.push(item);
    }

    expired.sort();
    denied.sort();
    over_share.sort();

    let bundle = build_context_with(&candidates, request.budget, counter, config);
    Ok(WorkingView {
        session_id: request.session_id.to_string(),
        items: bundle.items,
        text: bundle.text,
        tokens_used: bundle.tokens_used,
        max_tokens: bundle.max_tokens,
        truncated: bundle.truncated,
        expired,
        denied,
        over_share,
    })
}
