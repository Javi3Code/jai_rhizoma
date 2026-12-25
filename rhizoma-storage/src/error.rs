//! Typed errors of the canonical store (ADR-015: `thiserror`, no panics on
//! library paths, no error ever carries record content).

use thiserror::Error;

/// Errors returned by [`crate::Store`] and its maintenance surface.
#[derive(Debug, Error)]
pub enum StorageError {
    /// The underlying SQLite engine reported an error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// The database declares a schema version this build does not know; the
    /// message shape is the audited refusal (`unsupported schema version: N`).
    #[error("unsupported schema version: {0}")]
    UnsupportedSchemaVersion(u32),
    /// An integrity check failed on a persisted store (corrupt row, fingerprint
    /// drift, missing history, broken foreign key).
    #[error("integrity failure: {0}")]
    Integrity(String),
    /// A write would violate the append-only version contract (duplicate
    /// id/version, record-time regression, re-invalidation).
    #[error("conflict: {0}")]
    Conflict(String),
    /// A filesystem operation failed.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// The caller supplied an invalid record or an unusable configuration.
    #[error("invalid input: {0}")]
    InvalidInput(String),
}

/// Convenience result alias used across the crate.
pub type StorageResult<T> = Result<T, StorageError>;
