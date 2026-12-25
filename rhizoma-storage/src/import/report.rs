//! Integrity report contract of the import pipeline (ADR Part 4.4).
//!
//! Deterministic and serializable: the same sources, policy and batch plan
//! always yield the same report bytes. Every row the probe observes lands in
//! exactly one bucket — `imported`, `transformed`, `rejected`, `pending`
//! (rows not yet committed when a run is interrupted) or `skipped` (cache
//! sidecars that are derived data, never canonical truth).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::IndexMeta;
use crate::error::StorageError;

/// Stable identifier of a source shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// Rhizoma `LocalStore` SQLite (`store.sqlite3`, schema v1/v2).
    LocalStore,
    /// Engram-shaped SQLite (`engram.db`, read-only external input).
    Engram,
    /// `memory_graph.sqlite3` relation sidecar.
    MemoryGraph,
    /// Gaia state directory (`state.json` + `quarantine/`).
    GaiaState,
    /// JSON array (or single object) export.
    JsonExport,
    /// JSONL export.
    JsonlExport,
    /// Markdown export with `##` sections.
    MarkdownExport,
    /// Embedding cache snapshot (`embeddings.json`).
    EmbeddingsSidecar,
    /// Rerank cache (`rerank.json`).
    RerankSidecar,
    /// ANN build sidecar (`ann_index.json`).
    AnnIndexSidecar,
}

impl SourceKind {
    /// Closed serialized name, also used as the provenance system label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalStore => "local_store",
            Self::Engram => "engram",
            Self::MemoryGraph => "memory_graph",
            Self::GaiaState => "gaia",
            Self::JsonExport => "json_export",
            Self::JsonlExport => "jsonl_export",
            Self::MarkdownExport => "markdown_export",
            Self::EmbeddingsSidecar => "embeddings_sidecar",
            Self::RerankSidecar => "rerank_sidecar",
            Self::AnnIndexSidecar => "ann_index_sidecar",
        }
    }
}

/// The four required report buckets plus the skipped cache bucket.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counts {
    /// Rows that already carried the canonical shape and were stored verbatim.
    pub imported: u64,
    /// Rows mapped deterministically into the canonical shape.
    pub transformed: u64,
    /// Rows refused individually (never aborting the run).
    pub rejected: u64,
    /// Rows not yet committed (non-zero only on an interrupted run).
    pub pending: u64,
    /// Cache/audit rows that are derived data, not canonical truth.
    pub skipped: u64,
}

impl Counts {
    /// Adds another bucket set into this one.
    pub fn add(&mut self, other: &Self) {
        self.imported += other.imported;
        self.transformed += other.transformed;
        self.rejected += other.rejected;
        self.pending += other.pending;
        self.skipped += other.skipped;
    }
}

/// One refused row: machine reason code plus its stable source key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedRow {
    /// Provenance system of the source (`local_store`, `engram`, ...).
    pub source: String,
    /// Stable key of the row inside its source (`k1`, `line:2`, `[1]`, ...).
    pub source_key: String,
    /// Machine reason code (`missing_content`, `invalid_json`, ...).
    pub reason: String,
    /// Human detail (never carries record content).
    pub detail: String,
}

/// Verify summary embedded in the report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifySummary {
    /// True when [`crate::Store::verify`] reported zero integrity problems.
    pub clean: bool,
    /// Number of current record rows checked.
    pub checked_records: usize,
    /// Number of history rows checked.
    pub checked_history_rows: usize,
    /// The O(1) write counter after the import.
    pub write_counter: u64,
    /// Problem details; empty when clean.
    pub problems: Vec<String>,
}

/// Per-source slice of the report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceReport {
    /// Detected source shape.
    pub kind: SourceKind,
    /// Source path (file, or directory for Gaia state).
    pub path: PathBuf,
    /// Detected schema version, when the source is versioned.
    pub version: Option<i64>,
    /// Stable 128-bit hex fingerprint of the source bytes.
    pub fingerprint: String,
    /// Rows observed by the probe.
    pub rows_total: u64,
    /// Imported rows for this source.
    pub imported: u64,
    /// Transformed rows for this source.
    pub transformed: u64,
    /// Rejected rows for this source.
    pub rejected: u64,
    /// Rows not yet committed for this source.
    pub pending: u64,
    /// Skipped cache/audit rows for this source.
    pub skipped: u64,
    /// Details of every rejected row, in deterministic order.
    pub rejected_rows: Vec<RejectedRow>,
    /// Details of every skipped row (reason code plus source key).
    pub skipped_rows: Vec<RejectedRow>,
}

/// The machine-readable import integrity report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportReport {
    /// Deterministic run id derived from the policy version and source digest.
    pub run_id: String,
    /// Policy version the mapping was produced with.
    pub policy_version: u32,
    /// Backup taken before the first write (deterministic sibling path).
    pub backup_path: Option<PathBuf>,
    /// True when an identical completed run already existed and nothing was written.
    pub already_imported: bool,
    /// Per-source reports in source order.
    pub sources: Vec<SourceReport>,
    /// Total imported rows across sources.
    pub imported: u64,
    /// Total transformed rows across sources.
    pub transformed: u64,
    /// Total rejected rows across sources.
    pub rejected: u64,
    /// Total pending rows across sources.
    pub pending: u64,
    /// Total skipped rows across sources.
    pub skipped: u64,
    /// Details of every rejected row across sources.
    pub rejected_rows: Vec<RejectedRow>,
    /// Details of every skipped row across sources.
    pub skipped_rows: Vec<RejectedRow>,
    /// Derived-index rebuild metadata (`IndexMeta`: fingerprint, duration).
    #[serde(default)]
    pub index_rebuild: Vec<IndexMeta>,
    /// Result of `Store::verify` after the run reached its current state.
    pub verify: VerifySummary,
}

impl ImportReport {
    /// Total rows observed by the probe across every source.
    pub fn rows_total(&self) -> u64 {
        self.imported + self.transformed + self.rejected + self.pending + self.skipped
    }
}

/// Errors of the import pipeline.
///
/// An unknown source version refuses loudly with the audited message shape
/// `unsupported schema version: N` before anything is backed up or written.
#[derive(Debug, Error)]
pub enum ImportError {
    /// The canonical store failed.
    #[error(transparent)]
    Storage(#[from] StorageError),
    /// The source declares a version this build does not read.
    #[error("unsupported schema version: {version}")]
    UnsupportedSchemaVersion {
        /// The version observed in the source.
        version: i64,
        /// Source that declared the unsupported version.
        origin: String,
    },
    /// The source is not one of the audited shapes.
    #[error("unknown import source format: {0}")]
    UnknownFormat(String),
    /// Filesystem failure.
    #[error("import i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// Malformed JSON in a source or journal.
    #[error("import json error: {0}")]
    Json(String),
    /// An injected fault stopped the run at a committed batch boundary; the
    /// report carries the pending count so a caller can resume.
    #[error("import interrupted before completion")]
    Interrupted(Box<ImportReport>),
    /// A record id already exists in the canonical store with different content.
    #[error("import conflict: {0}")]
    Conflict(String),
    /// Post-import integrity verification failed.
    #[error("import integrity failure: {0}")]
    Integrity(String),
    /// The caller supplied an unusable import request.
    #[error("invalid import input: {0}")]
    InvalidInput(String),
}
