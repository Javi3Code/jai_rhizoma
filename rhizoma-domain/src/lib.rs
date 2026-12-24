//! `rhizoma-domain` — shared vocabulary and contracts for Rhizoma 2.0 (FASE 1).
//!
//! This crate is the single place every shared type is declared (ADR-003): ids,
//! time and bi-temporal validity (ADR-005), scope and permissions (ADR-011), the
//! closed vocabularies, the canonical unified [`MemoryRecord`] for kinds A–H
//! (ADR-004), typed errors (ADR-015) and the port traits whose implementations
//! land in FASE 2.
//!
//! The crate is pure: no I/O, no spawning, no wall-clock reads outside
//! [`SystemClock`], and every invariant is enforced by a validating constructor
//! or `validate()` returning a typed [`DomainError`] (no panics).

#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod ids;
pub mod ports;
pub mod record;
pub mod scope;
pub mod time;
pub mod vocab;

pub use config::{
    ConfigError, DiskFs, Env, Fs, ProcessEnv, RhizomaSettings, resolve_settings,
};
pub use error::{DomainError, DomainResult};
pub use ids::{AgentId, EntityKey, MAX_ENTITY_KEY_LEN, MAX_ID_LEN, MemoryId};
pub use ports::{Clock, IdGenerator, MemoryRepository, RecordQuery};
pub use record::{
    Contribution, EpisodicBody, KIND_BODY_VERSION, KindBody, MemoryRecord, MetamemoryBody, OpKind,
    ProceduralBody, ProspectiveBody, Provenance, Relation, RelationalBody, RetentionPolicy,
    SemanticBody, SourceRef, TemporalBody, TemporalState, WorkingBody,
};
pub use scope::{Scope, ScopeAction};
pub use time::{
    BiTemporal, FixedClock, Granularity, MAX_TIMESTAMP_MILLIS, MIN_TIMESTAMP_MILLIS, SystemClock,
    TimeRange, Timestamp,
};
pub use vocab::{
    CapabilityState, ConflictVerdict, DegradedReason, MemoryKind, MemoryStatus, RelationKind,
    RetentionClass,
};
