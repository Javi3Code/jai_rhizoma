//! `rhizoma-storage` — the canonical SQLite store (ADR-006).
//!
//! One database file per data directory is the single source of truth: schema
//! migrations driven by `PRAGMA user_version`, bi-temporal append-only history
//! (ADR-005), a single writer actor that serializes every transaction, a bounded
//! pool of read-only WAL connections, and the maintenance surface (`verify`,
//! `backup`, `restore`, `compact`) that derived indexes and the CLI build on.
//!
//! Every derived structure (ADR-007) is disposable: it compares
//! [`Store::content_fingerprint`] — an O(1) write counter — against its own
//! stored fingerprint instead of scanning canonical rows.

#![forbid(unsafe_code)]

mod codec;
mod error;
pub mod import;
mod lexical;
mod schema;
mod store;

pub use error::{StorageError, StorageResult};
pub use lexical::LexicalHealth;
pub use schema::{SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS};
pub use store::{
    AccessDecision, AccessError, AgentRow, ConflictRow, EnvelopeAuditRow, Fingerprint,
    ImportRunRow, IndexMeta, IntegrityProblem, IntegrityProblemKind, IntegrityReport, OplogRow,
    SharePermission, ShareRow, Store, StoreConfig, WorkspaceRow,
};
