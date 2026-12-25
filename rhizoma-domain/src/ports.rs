//! Port contracts shared across the workspace (ADR-003, ADR-004, ADR-005, ADR-011).
//!
//! This module declares the trait surface only. None of it is a stub: every method
//! names behavior that a consuming crate must implement, and the trait definitions
//! are the contract so those crates can be added without changing this crate.
//! Implementations land in FASE 2 (`rhizoma-storage` provides the SQLite
//! `MemoryRepository`; id minting lives with the storage and surface crates).
//! Tests in `tests/ports.rs` exercise the contracts with in-test implementations.

pub use crate::time::Clock;

use crate::error::DomainResult;
use crate::ids::{AgentId, MemoryId};
use crate::record::MemoryRecord;
use crate::vocab::{MemoryKind, MemoryStatus};

/// Mints globally unique, content-independent record identifiers (ADR-011).
pub trait IdGenerator: Send + Sync {
    /// Returns a fresh identifier that no other replica can mint for different content.
    fn next_id(&self) -> MemoryId;
}

/// Query filter for repository listings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecordQuery {
    /// When non-empty, only records of these kinds match.
    pub kinds: Vec<MemoryKind>,
    /// When set, only records in this status match.
    pub status: Option<MemoryStatus>,
    /// When set, only records readable by this agent match (scope check).
    pub agent: Option<AgentId>,
    /// Maximum number of records to return.
    pub limit: Option<usize>,
}

/// Persistence port for the canonical unified memory record (ADR-004).
///
/// Per ADR-005 writes are append-only versions: `put` closes the open version and
/// appends the next one; `delete` is a logical removal that never erases history.
/// Scope isolation (ADR-011) is enforced by the implementation at the query layer.
pub trait MemoryRepository: Send + Sync {
    /// Loads the current state of a record.
    fn get(&self, id: &MemoryId) -> DomainResult<Option<MemoryRecord>>;

    /// Appends a new version of a record.
    fn put(&self, record: &MemoryRecord) -> DomainResult<()>;

    /// Logically deletes a record, returning whether one was present.
    fn delete(&self, id: &MemoryId) -> DomainResult<bool>;

    /// Lists records matching the query.
    fn list(&self, query: &RecordQuery) -> DomainResult<Vec<MemoryRecord>>;
}
