//! Typed sync errors (ADR-015: `thiserror`, no panics on library paths, no error
//! carries record content).

use rhizoma_domain::DomainError;
use rhizoma_storage::StorageError;
use thiserror::Error;

/// Errors returned by the sync engine.
#[derive(Debug, Error)]
pub enum SyncError {
    /// A payload was malformed or violated a field invariant.
    #[error("invalid sync payload: {0}")]
    InvalidPayload(String),
    /// An op-log encoding was malformed or violated the op-log invariants.
    #[error("invalid op log: {0}")]
    InvalidOpLog(String),
    /// A local operation referenced a record the replica has not seen.
    #[error("unknown record: {0}")]
    UnknownRecord(String),
    /// A tag operation violated the observed-remove contract.
    #[error("invalid tag operation: {0}")]
    InvalidTagOp(String),
    /// A persisted sync table row could not be decoded or disagreed with the store.
    #[error("sync persistence failure: {0}")]
    Persistence(String),
    /// The canonical store reported an error.
    #[error("storage error: {0}")]
    Storage(#[from] StorageError),
    /// A domain constructor or invariant rejected a value.
    #[error("domain error: {0}")]
    Domain(#[from] DomainError),
    /// A JSON encoding or decoding failed.
    #[error("serialization error: {0}")]
    Serialization(String),
}

/// Convenience result alias used across the crate.
pub type SyncResult<T> = Result<T, SyncError>;
