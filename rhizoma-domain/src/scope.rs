//! Scope and permission types (ADR-011).
//!
//! Every record has an owner agent and a visibility scope. Ownership and visibility
//! live in the record schema from the first storage phase so no later retrofit is
//! needed: `Private` is owner-only, `Shared` is co-owned by its listed members
//! (the first member is the canonical owner) and `Global` is readable and writable
//! by every agent. Raising visibility beyond the scope is enforced by the memory
//! service, never by relaxing these predicates.

use serde::{Deserialize, Serialize};

use crate::error::{DomainError, DomainResult};
use crate::ids::AgentId;

/// Action checked against a scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeAction {
    /// Read access.
    Read,
    /// Write access.
    Write,
}

impl ScopeAction {
    /// Closed name of the action.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
        }
    }
}

/// Visibility scope of a record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    /// Agent-private: readable and writable only by the owning agent.
    Private(AgentId),
    /// Shared with an explicit member list: every member may read and write;
    /// the first member is the canonical owner.
    Shared(Vec<AgentId>),
    /// Global: readable and writable by every agent.
    Global,
}

impl Scope {
    /// Builds a shared scope from a non-empty member list, removing duplicates
    /// while preserving order so the owner stays the first member.
    pub fn shared(members: Vec<AgentId>) -> DomainResult<Self> {
        let mut unique: Vec<AgentId> = Vec::with_capacity(members.len());
        for member in members {
            if !unique.contains(&member) {
                unique.push(member);
            }
        }
        if unique.is_empty() {
            return Err(DomainError::InvalidId {
                kind: "scope",
                reason: "shared scope requires at least one member".to_string(),
            });
        }
        Ok(Self::Shared(unique))
    }

    /// Rejects an empty shared member list.
    pub fn validate(&self) -> DomainResult<()> {
        if let Self::Shared(members) = self {
            if members.is_empty() {
                return Err(DomainError::InvalidId {
                    kind: "scope",
                    reason: "shared scope requires at least one member".to_string(),
                });
            }
        }
        Ok(())
    }

    /// Owner semantics: the private owner, the first shared member, or `None`
    /// for a global scope.
    pub fn owner(&self) -> Option<&AgentId> {
        match self {
            Self::Private(owner) => Some(owner),
            Self::Shared(members) => members.first(),
            Self::Global => None,
        }
    }

    /// Whether `agent` may read a record in this scope.
    pub fn can_read(&self, agent: &AgentId) -> bool {
        match self {
            Self::Private(owner) => owner == agent,
            Self::Shared(members) => members.contains(agent),
            Self::Global => true,
        }
    }

    /// Whether `agent` may write a record in this scope.
    pub fn can_write(&self, agent: &AgentId) -> bool {
        match self {
            Self::Private(owner) => owner == agent,
            Self::Shared(members) => members.contains(agent),
            Self::Global => true,
        }
    }

    /// Checks an action against this scope and returns a typed [`DomainError::ScopeDenied`].
    pub fn authorize(&self, agent: &AgentId, action: ScopeAction) -> DomainResult<()> {
        let permitted = match action {
            ScopeAction::Read => self.can_read(agent),
            ScopeAction::Write => self.can_write(agent),
        };
        if permitted {
            Ok(())
        } else {
            Err(DomainError::ScopeDenied {
                agent: agent.to_string(),
                action: action.as_str(),
            })
        }
    }
}
