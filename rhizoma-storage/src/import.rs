//! Repeatable legacy import pipeline (ADR Part 4).
//!
//! Every audited legacy source shape — Rhizoma `LocalStore` v1/v2,
//! Engram-shaped `engram.db`, `memory_graph.sqlite3`, Gaia state directories,
//! JSON array / JSONL / Markdown exports and the cache sidecars
//! (`embeddings.json`, `rerank.json`, `ann_index.json`) — is read through a
//! read-only source reader and mapped deterministically into canonical
//! [`rhizoma_domain::MemoryRecord`]s.
//!
//! Stages: **probe** (detect shape/version, refuse unknown loudly, fingerprint
//! and count rows before anything is written), **backup** (deterministic
//! sibling backup of the canonical store before the first write), **transform**
//! (pure deterministic mapping with the audited refusal class: a record with no
//! content is rejected, never invented), **write** in committed batches with a
//! **checkpoint** resume journal, **verify** (`Store::verify`) and the
//! machine-readable **report** with the four required buckets
//! (`imported`/`rejected`/`transformed`/`pending`) plus `skipped` for cache
//! sidecars that are never canonical truth.
//!
//! No source file is ever opened for writing: every SQLite source is opened
//! with `mode=ro` and `PRAGMA query_only = ON`, and every other source is read
//! through `std::fs::read`.
//!
//! The module also carries the additive repair path
//! ([`repair_record_timestamps`]): it backfills records whose canonical row
//! still carries the epoch-0 import fingerprint from the same read-only
//! sources, without ever overwriting a non-zero timestamp.

mod dedup;
mod hash;
mod iso8601;
mod journal;
mod pipeline;
mod repair;
mod report;
mod source;
mod transform;
mod zlib;

pub use pipeline::{
    ImportConfig, MigrationPlan, PlanSource, import, plan_import, resume_import,
    stored_import_report,
};
pub use repair::{RepairAction, RepairDetail, RepairReport, repair_record_timestamps};
pub use report::{
    Counts, ImportError, ImportReport, RejectedRow, SourceKind, SourceReport, VerifySummary,
};
pub use source::{ImportSource, Probe, SidecarKind};
