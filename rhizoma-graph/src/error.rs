//! Typed errors of the graph layer (ADR-015: `thiserror`, no panics on library
//! paths, no error ever carries record content).

use thiserror::Error;

/// Errors returned by the graph and ontology layer.
#[derive(Debug, Error)]
pub enum GraphError {
    /// The underlying SQLite engine reported an error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// A value could not be serialized or deserialized.
    #[error("serialization error: {0}")]
    Serialization(String),
    /// An entity surface form normalized to an empty key; blank keys are refused
    /// loudly and never registered (resolve-only identity).
    #[error("canonical_key needs a non-blank string")]
    BlankKey,
    /// A node key failed identifier validation (blank, oversized, control chars).
    #[error("invalid {kind} key: {reason}")]
    InvalidKey {
        /// Which node kind was rejected (`record` or `entity`).
        kind: &'static str,
        /// Why the value was refused.
        reason: String,
    },
    /// An edge weight was not finite or outside `[0, 1]`.
    #[error("{field} must be finite and within [0, 1], got {value}")]
    InvalidWeight {
        /// The weight field that failed validation.
        field: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// An edge provenance failed its domain validation.
    #[error("invalid edge provenance: {0}")]
    InvalidProvenance(String),
    /// Traversal bounds fell outside their documented contract.
    #[error("invalid traversal bounds: {0}")]
    InvalidBounds(String),
    /// An ontology name normalized to an empty string.
    #[error("{context} needs a non-blank string")]
    BlankName {
        /// Which ontology name position was blank.
        context: &'static str,
    },
    /// A type declared itself as its own parent.
    #[error("ontology type registration: type {key:?} cannot be its own parent")]
    SelfParent {
        /// The normalized type name.
        key: String,
    },
    /// A parent type was not registered.
    #[error("ontology type registration: unknown parent type {parent:?}")]
    UnknownParent {
        /// The unknown parent name.
        parent: String,
    },
    /// A type name is not part of the schema.
    #[error("{context}: unknown type {key:?}")]
    UnknownType {
        /// The operation that refused the unknown type.
        context: &'static str,
        /// The unknown type name.
        key: String,
    },
    /// Registering or redefining a type would close a cycle.
    #[error("ontology type registration: registering type {key:?} would create a cycle; refusing")]
    Cycle {
        /// The type whose registration was refused.
        key: String,
    },
    /// The derived graph tables are absent; the caller must ensure or rebuild them.
    #[error("graph schema is missing; call ensure_graph_schema or rebuild_from_records")]
    MissingSchema,
    /// A canonical table required by the graph layer does not exist.
    #[error("canonical table {0:?} is missing")]
    MissingCanonicalTable(&'static str),
    /// A canonical row could not be decoded to derive edges.
    #[error("corrupt canonical record: {0}")]
    CorruptCanonical(String),
    /// A stored derived edge row is corrupt.
    #[error("corrupt graph edge: {0}")]
    CorruptEdge(String),
    /// A stored edge kind is not part of the closed relation vocabulary.
    #[error("unknown edge kind {0:?}")]
    UnknownEdgeKind(String),
    /// The derived graph tables declare a different index version.
    #[error("unknown graph index version {found} (expected {expected})")]
    IndexVersionMismatch {
        /// The version found in `graph_meta`.
        found: u32,
        /// The version this build writes.
        expected: u32,
    },
    /// A stored anchor-link row is corrupt (invalid record id, unsorted
    /// endpoint pair or an impossible shared count); a corrupted derived row
    /// is never silently fixed.
    #[error("corrupt anchor-link row: {0}")]
    CorruptAnchorLink(String),
    /// The derived anchor-link tables declare a different index version.
    #[error("unknown anchor-link index version {found} (expected {expected})")]
    AnchorLinkVersionMismatch {
        /// The version found in `anchor_link_meta`.
        found: u32,
        /// The version this build writes.
        expected: u32,
    },
}

/// Convenience result alias used across the crate.
pub type GraphResult<T> = Result<T, GraphError>;
