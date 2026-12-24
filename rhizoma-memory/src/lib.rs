//! `rhizoma-memory` — the unified memory engine (ADR-004, ADR-005, ADR-011, ADR-015).
//!
//! One lifecycle over the canonical SQLite store for all eight memory kinds
//! A–H: the write path, append-only versions, provenance attribution,
//! scope/permission enforcement on every read and write, bi-temporal
//! invalidation and logical purge with non-mutating history, controlled
//! forgetting (6.4, off by default), working-memory TTL, metamemory facts
//! (kind H), the [`MemoryRepository`](rhizoma_domain::MemoryRepository)
//! persistence port and the derived-index rebuild coordinator.
//!
//! **Boundaries (ADR-003).** This crate depends on `domain`, `observability`,
//! `storage`, `temporal` and `intelligence` only. It never depends on
//! `retrieval`, `index`, `vector` or `graph`: derived structures rebuild from
//! canonical data through the injected [`DerivedIndexHook`] callbacks.
//!
//! **Purity and determinism (ADR-015).** The engine is synchronous and
//! `Send + Sync`; every write funnels through the store's single writer actor.
//! No function reads the system clock: instants come from the injected
//! [`Clock`](rhizoma_domain::Clock). Every failure is a typed [`MemoryError`]
//! and no library path panics.

#![forbid(unsafe_code)]

pub mod engine;
pub mod error;
pub mod lifecycle;
pub mod metamemory;
pub mod rebuild;
pub mod repository;
pub mod retention;

pub use engine::MemoryEngine;
pub use error::{MemoryError, MemoryResult};
pub use metamemory::{MetamemoryReadback, readback as metamemory_readback};
pub use rebuild::{DerivedIndexHook, RebuildContext, RebuildReport};
pub use repository::StoreRepository;
pub use retention::{
    DEFAULT_IMPORTANCE_FLOOR, RetentionConfig, RetentionDecision, RetentionEntry,
    RetentionPolicyEngine, RetentionReport,
};
pub use rhizoma_domain::RetentionClass;
