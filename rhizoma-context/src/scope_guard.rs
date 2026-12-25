//! Per-agent scope guard over `Scope::authorize`, migrated from the audited
//! `src/rhizoma/memory/memory_scope_guard.py`.
//!
//! Scope semantics are reused, never duplicated: every check delegates to
//! [`rhizoma_domain::Scope::authorize`], so a `Private` scope is owner-only, a
//! `Shared` scope is governed by its member list and a `Global` scope is open to
//! every agent. A denial is a typed [`ContextError::ScopeViolation`] carrying the
//! agent, the refused action and the subject the caller named.
//!
//! What it is not, stated loudly (the audited module's own boundaries):
//!
//! - **not an auth or identity system**: the agent is supplied by a trusted
//!   host layer and the guard believes what it is told;
//! - **not a hide**: it guards the boundary it wraps; a caller that holds the
//!   underlying records bypasses it.

use rhizoma_domain::{AgentId, MemoryRecord, Scope, ScopeAction};

use crate::error::{ContextError, ContextResult};

/// Cumulative enforcement counts of one filter pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GuardStats {
    /// Rows that passed the agent's scope.
    pub returned: usize,
    /// Rows the scope refused.
    pub denied: usize,
}

/// The split of a record set into what the guarded agent may read and what it
/// may not. Order is preserved in both lists and the records are returned
/// unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct ScopeFilter<'a> {
    /// Rows the agent may read, in input order.
    pub allowed: Vec<&'a MemoryRecord>,
    /// Rows the agent may not read, in input order.
    pub denied: Vec<&'a MemoryRecord>,
    /// The counts of the pass.
    pub stats: GuardStats,
}

/// The per-agent scope guard: one agent, every check delegated to
/// [`Scope::authorize`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeGuard {
    agent: AgentId,
}

impl ScopeGuard {
    /// Builds the guard for `agent`.
    #[must_use]
    pub fn new(agent: AgentId) -> Self {
        Self { agent }
    }

    /// The agent the guard enforces for.
    #[must_use]
    pub fn agent(&self) -> &AgentId {
        &self.agent
    }

    /// Whether the guarded agent may read a record in `scope`.
    #[must_use]
    pub fn can_read(&self, scope: &Scope) -> bool {
        scope.can_read(&self.agent)
    }

    /// Whether the guarded agent may write a record in `scope`.
    #[must_use]
    pub fn can_write(&self, scope: &Scope) -> bool {
        scope.can_write(&self.agent)
    }

    /// Enforces `scope.authorize` for the guarded agent.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::ScopeViolation`] naming `agent`, `action` and
    /// `subject` when the domain scope refuses the action.
    pub fn authorize(
        &self,
        scope: &Scope,
        action: ScopeAction,
        subject: &str,
    ) -> ContextResult<()> {
        match scope.authorize(&self.agent, action) {
            Ok(()) => Ok(()),
            Err(_) => Err(ContextError::ScopeViolation {
                agent: self.agent.to_string(),
                action: action.as_str(),
                subject: subject.to_string(),
            }),
        }
    }

    /// Enforces read access on `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::ScopeViolation`] when the agent may not read.
    pub fn authorize_read(&self, scope: &Scope, subject: &str) -> ContextResult<()> {
        self.authorize(scope, ScopeAction::Read, subject)
    }

    /// Enforces write access on `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::ScopeViolation`] when the agent may not write.
    pub fn authorize_write(&self, scope: &Scope, subject: &str) -> ContextResult<()> {
        self.authorize(scope, ScopeAction::Write, subject)
    }

    /// Enforces `action` on a record's scope; the subject names the record.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::ScopeViolation`] when the agent is refused.
    pub fn check_record(&self, record: &MemoryRecord, action: ScopeAction) -> ContextResult<()> {
        self.authorize(&record.scope, action, &format!("record {}", record.id))
    }

    /// Splits `records` into readable and denied rows for the guarded agent.
    #[must_use]
    pub fn filter_readable<'a>(&self, records: &'a [MemoryRecord]) -> ScopeFilter<'a> {
        let mut allowed = Vec::new();
        let mut denied = Vec::new();
        for record in records {
            if self.can_read(&record.scope) {
                allowed.push(record);
            } else {
                denied.push(record);
            }
        }
        let stats = GuardStats {
            returned: allowed.len(),
            denied: denied.len(),
        };
        ScopeFilter {
            allowed,
            denied,
            stats,
        }
    }
}
