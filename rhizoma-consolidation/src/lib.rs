//! `rhizoma-consolidation` — write-side cognitive orchestration (FASE 5,
//! ADR-003 §2.12, ADR §6.1 and §6.2).
//!
//! One crate for the cognitive capabilities that write to memory:
//!
//! - **6.1 Automatic consolidation** — related-memory clustering ([`relation`]:
//!   lexical, entity and temporal signals over injected domain records and the
//!   retrieval crate's lexical layer), duplicate fusion proposals
//!   ([`merge`]: audited dedup rule, fusion preserving every source's content,
//!   references and provenance), episode→gist/semantic promotion ([`promotion`]:
//!   the deterministic `schema_derive` rule with explicit source references),
//!   repeated-pattern extraction ([`patterns`]) and structured summaries with
//!   explicit source links ([`summary`]).
//! - **6.2 Contradiction detection workflow** — [`contradiction`]: the
//!   lexical rules (`rhizoma_intelligence::classify_texts`) composed with the
//!   bi-temporal change rules (the `rhizoma-temporal::classify_change` contract,
//!   implemented here because ADR-003 forbids that dependency edge), a closed
//!   verdict vocabulary (`succession` / `contradiction` / `consistent` /
//!   `unknown`), a deterministic confidence table, both sources kept and window
//!   evidence recorded.
//! - **Orchestration** — [`engine`]: [`engine::Consolidator`] `propose` (a
//!   deterministic, content-addressed [`plan::ConsolidationPlan`]), `apply`
//!   (journaled, invalidate-never-delete, partial application reported) and
//!   `revert(plan_id)` (exact previous versions restored from the
//!   [`journal::PlanJournal`]), under a per-scope single-flight lock and with an
//!   optional injected AI completer that falls back deterministically.
//! - **6.3 Caretaker (Gaia, FASE 5)** — [`gaia`]: the opt-in symbolic memory
//!   caretaker: [`gaia::GaiaConfig`] (explicit defaults, `gaia_enabled` off),
//!   [`gaia::GaiaService`] with `provision`, `run`, `review`, `cure`, `reorder`,
//!   `purge`, `restore`, `expire`, `undo`, `status`, `trace`, `cron --print`,
//!   `apply_plan`/`revert_plan` over the [`engine::Consolidator`], its own state
//!   directory (versioned checkpoint, `O_EXCL` single-flight lock with PID/TTL
//!   reclaim, ephemeral scratch, bounded rotating trace, quarantine with
//!   `{key, content, reason, created_at, expires_at}`, backups, bounded undo
//!   journal, placement ledger, invalidation sidecar), hard disk caps with loud
//!   refusal and footprint reporting, the optional injected model hook with a
//!   deterministic fallback and `localOnly`, the audit action timeline and the
//!   six audit metrics plus the 30-day validation instrument.
//! - **Product-health metrics (T5, S6)** — [`health`]: a pure, deterministic
//!   [`health::HealthPanel`] composed from caller-hand-in sources (the usage
//!   ledger snapshot, the memory-health counts, the Gaia caretaker state and
//!   the doctor report); absent sources are reported absent, never as zero.
//! - **Structural-fidelity drift metric (M1, absorption-promotion-2027-01)**
//!   — [`drift`]: a pure, deterministic [`drift::score_plan_drift`] scoring
//!   the cluster-transition drift a consolidation plan introduces over the
//!   input cluster structure (reassignments, merges, splits, promotions and
//!   removals); additive and reporting-only — no default `propose`, `apply`,
//!   `revert`, journal or CLI/MCP contract reads it.
//!
//! **Allowed dependencies (ADR-003).** `rhizoma-domain`,
//! `rhizoma-observability`, `rhizoma-memory`, `rhizoma-retrieval`,
//! `rhizoma-intelligence`, `rhizoma-ai` (plus `serde`, `serde_json`, `thiserror`).
//! `rhizoma-temporal` and `rhizoma-context` are deliberately **not** imported:
//! their contracts are composed in-crate where needed so no forbidden edge is
//! added.
//!
//! **Determinism (ADR §6.1).** No randomness, no wall-clock reads: instants come
//! from the injected clock, every algorithm sorts its input, and the plan id is a
//! stable digest over the canonical JSON of the plan.
//!
//! **Defaults keep shipped behaviour.** [`ConsolidationPolicy::default`] has
//! `enabled = false`; without an explicit policy `propose`/`apply` refuse loudly.
//! [`gaia::GaiaConfig::default`] has `gaia_enabled = false`; every caretaker
//! write refuses loudly until the opt-in is approved.

#![forbid(unsafe_code)]

pub mod contradiction;
pub mod drift;
pub mod engine;
pub mod error;
pub mod gaia;
pub mod health;
pub mod journal;
pub mod merge;
pub mod patterns;
pub mod plan;
pub mod policy;
pub mod promotion;
pub mod relation;
pub mod summary;

pub use contradiction::{
    ClaimSnapshot, ContradictionCase, ContradictionRecord, TemporalClass, Verdict, WindowEvidence,
    classify_records, classify_temporal_change, detect_claims, window_evidence,
};
pub use drift::{DriftReport, score_plan_drift};
pub use engine::{
    AgentPrincipal, ConsolidationCounts, ConsolidationReport, Consolidator, Principal,
    ProposalRefusal, ScopeGuard,
};
pub use error::{
    ConsolidationError, ConsolidationResult, REASON_BELOW_CONFIDENCE_FLOOR, REASON_BELOW_SUPPORT,
    REASON_BELOW_THRESHOLD, REASON_MISSING_EVIDENCE, REASON_MISSING_JUSTIFICATION,
    REASON_MISSING_RECORD, REASON_RECORD_ALREADY_TOUCHED, REASON_RECORD_CLOSED,
    REASON_RECORD_EXISTS, REASON_SELF_SUPERSEDE,
};
pub use gaia::{
    ARCHIVED_TAG, AgentSummary, BackupReport, BackupRestoreReport, CapsReport, ContradictionRow,
    CronReport, CureActionRow, CureCounts, CureReport, DuplicateRow, ExpireCounts, ExpireReport,
    FALLBACK_INVALID_PLAN, FALLBACK_LOCAL_ONLY, FALLBACK_PROVIDER_ERROR,
    FALLBACK_UNPARSEABLE_OUTPUT, Footprint, GAIA_DEFAULT_SCHEDULE, GaiaAction, GaiaAuditCounters,
    GaiaConfig, GaiaCounters, GaiaCursor, GaiaError, GaiaLayout, GaiaMetricsReport, GaiaOp,
    GaiaReport, GaiaResult, GaiaService, GaiaState, GaiaValidationMetrics, InvalidationEntry,
    LockPayload, LockStatus, LowRetentionRow, MetadataGapRow, PROMOTED_TAG, PlacementAction,
    PlacementEntry, PlacementPlan, ProvisionReport, PurgeCounts, PurgeReport, PurgeRow,
    QuarantineEntry, QuarantineStatus, QuarantinedRow, RUN_OPS, RankingRow, ReorderEntry,
    ReorderReport, RestoreReport, ReviewCounts, ReviewReport, RunOps, RunReport,
    STATE_SCHEMA_VERSION, SUPERSEDED_TAG, ScoreRow, StatusReport, StoredQuarantine, TimelineReport,
    TraceBytes, TraceReport, UndoEntry, UndoKind, UndoReport, UndoRevertedRow, WindowReport,
};
pub use health::{
    GaiaHealth, GaiaHealthInput, HEALTH_DISCLOSURE, HEALTH_SCHEMA_ID, HealthInputs, HealthPanel,
    HealthSource, MemoryHealth, MemoryHealthCounts, ProductCheck, ProductChecks, RetrievalQuality,
};
pub use journal::{AppliedPlan, JournalAction, PlanJournal, SupersededSnapshot};
pub use merge::{
    CONSOLIDATED_TAG, DERIVES_FROM_KEY, MergeEvidence, MergeProposal, fuse_records, propose_merges,
};
pub use patterns::{PatternEvidence, PatternKind, PatternProposal, extract_patterns};
pub use plan::{ConsolidationPlan, PLAN_VERSION, PlanId, Proposal, SupersedeProposal};
pub use policy::{
    ConsolidationPolicy, ContradictionPolicy, DEFAULT_CONFIDENCE_FLOOR, DEFAULT_MAX_GIST_TOKENS,
    DEFAULT_MAX_PAIRS_PER_QUERY, DEFAULT_MAX_WRITES_PER_RUN, DEFAULT_MIN_CLUSTER,
    DEFAULT_MIN_PATTERN_SUPPORT, DEFAULT_SHINGLE_SIZE, DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TEMPORAL_PROXIMITY_MS,
};
pub use promotion::{
    CONSOLIDATED_DOMAIN, CONSOLIDATION_SOURCE, PromotionEvidence, PromotionProposal, SCHEMA_PREFIX,
    derive_gists, derive_gists_with, slug, tokenize,
};
pub use relation::{
    PairEvidence, RelatedCluster, RelatedSignalKind, cluster_related, lexical_similarity,
    temporal_proximity,
};
pub use summary::{
    DETERMINISTIC_PROVIDER, StructuredSummary, SummaryEntry, UNTAGGED_TOPIC, summarize,
    summarize_with,
};
