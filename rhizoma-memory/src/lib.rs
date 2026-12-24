//! `rhizoma-memory` — the unified memory engine (ADR-004, ADR-005, ADR-011, ADR-015).
//!
//! One lifecycle over the canonical SQLite store for all eight memory kinds
//! A–H: the write path, append-only versions, provenance attribution,
//! scope/permission enforcement on every read and write, bi-temporal
//! invalidation and logical purge with non-mutating history, controlled
//! forgetting (6.4, off by default), working-memory TTL, metamemory facts
//! (kind H), the [`MemoryRepository`](rhizoma_domain::MemoryRepository)
//! persistence port, the derived-index rebuild coordinator, the opt-in
//! spreading-activation/priming surface (inert by default) and the procedural,
//! prospective and transactive memory surfaces (explicit curation only).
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

pub mod activation;
pub mod engine;
pub mod error;
pub mod lifecycle;
pub mod metamemory;
pub mod procedural_feedback;
pub mod prospective;
pub mod rebuild;
pub mod repository;
pub mod retention;
pub mod transactive;

pub use activation::{
    ActivationConfig, ActivationEdge, ActivationParams, DEFAULT_DECAY_PER_HOP,
    DEFAULT_HALF_LIFE_DAYS, DEFAULT_HOPS, DEFAULT_MIN_WEIGHT, DEFAULT_PER_FACT,
    DEFAULT_TOTAL_FACTOR, NodeId, parse_aware_instant, prime_working_context, spread_activation,
    top_activated,
};
pub use engine::MemoryEngine;
pub use error::{MemoryError, MemoryResult};
pub use metamemory::{MetamemoryReadback, readback as metamemory_readback};
pub use procedural_feedback::{
    DEFAULT_CONFIDENCE_STEP, DEFAULT_IMPORTANCE_STEP, DEFAULT_REVISION_MIN_SUCCESS_RATE,
    DEFAULT_REVISION_MIN_TRIALS, OutcomeConfig, OutcomeProposal, Procedure, ProcedureMemory,
    RevisionConfig, RevisionReason, RevisionSuggestion, Step, propose_record_outcome,
    rank_procedures, record_outcome, suggest_revisions, success_rate,
};
pub use rebuild::{DerivedIndexHook, RebuildContext, RebuildReport};
pub use repository::StoreRepository;
pub use prospective::{
    Intention, IntentionDraft, IntentionStatus, ProspectiveMemory, STATUSES, TRIGGER_KINDS,
    TriggerKind, cancel_intention, complete_intention, due_intentions, pending_intentions,
    trigger_event, upcoming_intentions,
};
pub use retention::{
    DEFAULT_IMPORTANCE_FLOOR, RetentionConfig, RetentionDecision, RetentionEntry,
    RetentionPolicyEngine, RetentionReport,
};
pub use rhizoma_domain::RetentionClass;
pub use transactive::{
    KnowsRecord, OVERLAP_POINT_PER_TOKEN, SCOPE_KINDS, SCORE_CAP_POINTS, ScopeKind, ScopeSummaryRow,
    TAG_EXACT_POINTS, TOPIC_EXACT_POINTS, TransactiveIndex, build_index, owners_for_scope_kind,
    scope_summary, topic_holders, who_knows,
};
