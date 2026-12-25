//! Typed errors of the lexical derived index (ADR-015: `thiserror`, no panics on
//! library paths, no error ever carries record content).

use thiserror::Error;

/// Errors returned by the lexical derived structures in this crate.
#[derive(Debug, Error)]
pub enum IndexError {
    /// The underlying SQLite engine reported an error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// BM25 parameters are out of range: `k1` must be finite and `>= 0`,
    /// `b` must be finite and within `[0, 1]`.
    #[error("invalid bm25 parameters: {0}")]
    InvalidBm25Params(String),
}

/// Convenience result alias used across the crate.
pub type IndexResult<T> = Result<T, IndexError>;
