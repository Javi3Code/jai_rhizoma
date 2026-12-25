//! `rhizoma-sync` — FASE 7 sync engine implementing the ADR-017 decision.
//!
//! **Hand-rolled per-field merge, zero new dependencies.** ADR-017 selected a
//! hand-rolled per-field policy over Automerge/Yrs so conflict is data, sync
//! never deletes records, state/op-log compaction is bounded, and the default
//! single-machine SQLite path stays unchanged (ADR-006, ADR-013).
//!
//! ## Design
//!
//! - [`VersionVector`] is the causal checkpoint and op-log compaction boundary;
//!   [`OpStamp`] identifies one operation by `(actor, counter, at)`. Out-of-order
//!   delivery buffers counters above an actor's contiguous floor, so the vector
//!   keeps meaning "every counter up to here was applied" while arbitrary merge
//!   orders still converge.
//! - [`OpLog`] is append-only (`(actor, counter)` unique, canonical order by
//!   `(counter, actor)`), exports/imports canonical JSON, and compacts by
//!   dropping entries a version-vector checkpoint covers. Malformed encodings are
//!   typed errors; [`OpLog::import_bytes`], [`OpLog::import_json`], and
//!   [`ReplicaState::apply`] are deterministic, panic-free fuzz entry points.
//! - [`PerFieldMergePolicy`] implements actor-keyed multi-value registers: a
//!   write causally dominates another when it is later in the same actor's
//!   sequence or when its `seen` vector covers the other stamp. The surviving
//!   maximal set is the field's version set; more than one maximal entry becomes
//!   a [`ConflictRecord`] carrying every competing `(actor, counter, value)`.
//!   Materialisation picks the deterministic `(counter, actor)` winner and marks
//!   conflicted records `Quarantined` in memory; both versions stay recoverable
//!   and no record is ever deleted.
//! - Tags are an observed-remove OR-Set ([`TagOrSet`]): an add is
//!   `(tag, actor, counter)`, a remove op carries the exact observed add element
//!   ids it tombstones (never a bare counter), and live tags are `adds - removes`.
//!   Base tags from a creation payload enter the OR-Set keyed by the create op
//!   stamp so they are removable and reorder-safe.
//! - One apply path serves local and remote operations:
//!   [`ReplicaState::apply`] validates the payload, skips counters the local
//!   version vector covers (idempotent redelivery), registers field versions
//!   through the same per-field algebra, and reports conflict records.
//! - `rhizoma-storage` carries two **additive, version-neutral** tables
//!   (`oplog`, `conflicts`) alongside the untouched schema v1 `meta`, `records`
//!   and `record_history`; `PRAGMA user_version` stays 1. [`Replica::open`]
//!   rebuilds state from the additive `sync_checkpoint` meta snapshot plus
//!   retained op-log rows; [`Replica::compact_store`] persists the snapshot and
//!   prunes covered oplog rows while records and conflicts survive.
//!
//! ## Measured numbers (own scenario — quote with caveats)
//!
//! Command: `cargo run -q -p rhizoma-sync --example sync_measure --release`
//!
//! Observed on this machine (`aarch64-apple-darwin`, release build, single run):
//!
//! | Metric | n = 1 000 (20 samples) | n = 10 000 (5 samples) |
//! | --- | --- | --- |
//! | merge p50 / p95 (one-direction delta) | 0.280 / 0.305 ms | 3.800 / 4.171 ms |
//! | delta / transfer bytes | 30 537 | 307 938 |
//! | records after merge (expected) | 1 040 (1 040) | 10 400 (10 400) |
//! | conflict records after merge | 40 | 400 |
//! | op-log entries before -> after compaction | 1 200 -> 0 | 12 000 -> 0 |
//! | op-log JSON bytes before -> after compaction | 937 915 -> 2 | 9 405 419 -> 2 |
//! | compaction time | 0.271 ms | 3.972 ms |
//! | converged / idempotent | true / true | true / true |
//!
//! **Caveats and limits** (the numbers above must not be quoted as a product
//! benchmark): own synthetic fixed workload (the ADR-017 spike scenario shape:
//! base records with ~110 B content and tags `t0,t1,t2`, `m = n / 10` mutations
//! per replica mixing concurrent content/importance writes, tag adds, independent
//! inserts and distinct tag removes), **single run**, **2 replicas**,
//! single-threaded, **in-process payloads with no disk I/O**, uncompressed JSON
//! codec, release build, p50/p95 nearest-rank over the listed sample counts (20
//! at n = 1 000, 5 at n = 10 000; the fixed test workload uses 20 samples at
//! n = 1 000 in the debug test profile and prints slower numbers).
//! These figures are **not** like-for-like with the ADR-017 spike table: this
//! implementation validates every entry and every payload against domain
//! invariants and serialises full `MemoryRecord` creation payloads, so at
//! n = 10 000 its merge p50 (3.800 ms) is slower than the spike's minimal-harness
//! 0.530 ms and its delta (307 938 B) is larger than the spike's 62 716 B; the
//! spike numbers came from a stripped harness with simplified op records and a
//! different op-log encoding. The compaction test also only measures the
//! `OpLog` checkpoint path, not `Replica::compact_store` with SQLite I/O.
//!
//! ## Scope
//!
//! This crate covers FASE 7 T2 (`odd/tasks/rhizoma-2-fase7.md` **S1**, **S4**):
//! `rhizoma-sync` op-log/compaction/export, version-vector merge, conflict
//! records, replica transport over files, merge property tests, conflict-record
//! tests, compaction/boundedness tests, and a two-replica file-driven scenario.
//! It does not cover the local multi-agent API/CLI/MCP surface or isolation
//! matrix (T3), nor the fuzz targets and workspace benchmark record (T4).

#![forbid(unsafe_code)]

pub mod error;
pub mod measure;
pub mod oplog;
pub mod register;
pub mod replica;
pub mod state;
pub mod tags;
pub mod version;

pub use error::{SyncError, SyncResult};
pub use measure::{DEFAULT_WORKLOAD, MeasurementReport, Workload};
pub use oplog::{CompactionReport, OpEntry, OpLog, OpPayload};
pub use register::{
    ConflictRecord, ConflictVersion, FieldName, FieldRegister, MergeOutcome, MergePolicy,
    PerFieldMergePolicy, RecordVersion, RegisterVersion,
};
pub use replica::{META_CHECKPOINT_KEY, MergeReport, Replica};
pub use state::{ApplyOutcome, ApplyStatus, RecordState, ReplicaState};
pub use tags::{TagElementId, TagOrSet};
pub use version::{OpStamp, VersionVector};
