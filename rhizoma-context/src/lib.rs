//! `rhizoma-context` — agent-facing context assembly (FASE 3, task T4,
//! ADR §2.13 and §6.6).
//!
//! One crate for everything that turns ranked memories into the packet an agent
//! consumes:
//!
//! - **Token-budgeted packing** ([`build_context`], [`TokenBudget`]): the
//!   audited `context_builder` contract — deterministic priority packing (score
//!   desc, trust desc, recency desc, input index asc), duplicate-id and
//!   duplicate-normalized-content dedup, strict budget, injectable
//!   [`TokenCounter`] — from ranked [`rhizoma_retrieval::SearchHit`]s or typed
//!   [`ContextItem`]s, with **pinned items never dropped** and explicit budget
//!   accounting (`used`, `dropped`, `truncated`).
//! - **Structure-aware compaction** ([`compact_context`]): two modes. The
//!   deterministic mode is byte-identical to plain packing; the structure-aware
//!   mode runs the documented `TAU_SOFT`/`TAU_HARD` ladder — gist replacement
//!   through the deterministic episode->gist derivation ([`gist`]), then
//!   deterministic pruning — preserving pinned/canonical/protected items,
//!   recording the three named mechanisms (`summarised`, `pruned`, `retracted`)
//!   and recording bi-temporal invalidation without ever deleting.
//! - **Working-memory views** ([`build_working_view`]): session/task-scoped
//!   views over kind-F [`rhizoma_domain::MemoryRecord`]s with the record's TTL,
//!   the agent's scope and the view budget enforced, reusing the same packing.
//! - **Scope and envelope guards** ([`ScopeGuard`], [`Envelope`]): per-agent
//!   enforcement of `Scope::authorize`; A2A portable envelopes that export,
//!   parse, inspect, serialize and merge with provenance preserved and a loud
//!   refusal on a scope crossing.
//! - **Predictive warm-up (6.6)** ([`PredictiveWarmup`], [`ContextPredictor`]):
//!   a measured, deterministic candidate-stage predictor that is disabled by
//!   default, reads a bounded candidate window, writes only `Working` records
//!   under a TTL, and reports hit rate and wasted warm-up ratio through
//!   [`PredictionMetrics`].
//!
//! **Allowed dependencies (ADR-003).** `rhizoma-domain`,
//! `rhizoma-observability`, `rhizoma-retrieval`, `rhizoma-memory`,
//! `rhizoma-intelligence` (plus `serde`, `serde_json`, `thiserror`). Retrieval
//! and memory never depend on this crate.
//!
//! **Determinism.** Every assembly, compaction, derivation and prediction path
//! is byte-reproducible for identical input: clocks, budgets and predicates are
//! parameters, nothing reads the environment, and the only I/O in the crate is
//! the explicit [`write_envelope`] call.

#![forbid(unsafe_code)]

pub mod compaction;
pub mod envelope;
pub mod error;
pub mod gist;
pub mod guarded_source;
pub mod iso8601;
pub mod item;
pub mod packing;
pub mod schema_metrics;
pub mod scope_guard;
pub mod tokens;
pub mod warmup;
pub mod wiki_form;
pub mod working;

pub use compaction::{
    CompactionConfig, CompactionMode, CompactionRecord, CompactionResult,
    DEFAULT_COMPACTABLE_KINDS, GIST_KIND, PrunedEntry, RetractedEntry, SummaryRecord, TAU_HARD,
    TAU_SOFT, compact_context, compact_context_with,
};
pub use envelope::{
    ConflictEntry, ConflictKind, DEFAULT_WEIGHT, ENVELOPE_VERSION, Envelope, EnvelopeHeader,
    EnvelopeInspection, EnvelopeRecord, EnvelopeRelation, EnvelopeScope, MergeReport, SOURCE_KINDS,
    VISIBILITY_LEVELS, derived_relation_id, envelope_to_json, export_envelope, inspect_envelope,
    merge_envelopes, parse_envelope, write_envelope,
};
pub use error::{ContextError, ContextResult};
pub use gist::{
    DEFAULT_MAX_GIST_TOKENS, DEFAULT_MIN_SUPPORT, EpisodeRow, SchemaRecord, derive_schemas,
    derive_schemas_with, slug, tokenize,
};
pub use guarded_source::{
    CALLER_IDENTITY_FIELDS, CALLER_SCOPE_ERROR_MESSAGE, Candidate, CandidateFilter, CandidateScope,
    CandidateSource, CandidateStoreError, DELETE_REFUSAL_MESSAGE, GuardedCandidateSource,
    enforce_scope,
};
pub use iso8601::parse_millis as parse_iso8601_millis;
pub use item::{
    CANONICAL_SCHEMA_PREFIX, CANONICAL_SOURCES, ContextItem, normalized_content, render_section,
};
pub use packing::{
    BudgetAccounting, ContextBundle, DropReason, DroppedItem, PackConfig, build_context,
    build_context_from_hits, build_context_with, build_context_with_usage,
    build_context_with_usage_and_config, item_token_share, pinned_floor,
};
pub use rhizoma_retrieval::UsageEmission;
pub use schema_metrics::{compression_ratio, gist_coverage, gist_coverage_all};
pub use scope_guard::{GuardStats, ScopeFilter, ScopeGuard};
pub use tokens::{
    CHARS_PER_TOKEN, HeuristicTokenCounter, TokenBudget, TokenCounter, estimate_tokens,
};
pub use warmup::{
    ContextPredictor, DEFAULT_CONTEXT_WINDOW, DEFAULT_DECAY, DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_RECORDS, DEFAULT_MAX_TOKENS, DEFAULT_MIN_SCORE, DEFAULT_TOP_K, DEFAULT_TTL_MS,
    MetricsSnapshot, PredictionMetrics, PredictiveWarmup, TaskContext, WARM_ADJACENCY_WEIGHT,
    WARM_IMPORTANCE_WEIGHT, WARM_RECENCY_WEIGHT, WARM_SOURCE_SYSTEM, WarmBudget, WarmReport,
    WarmupConfig, WarmupMetrics, WarmupSnapshot, predictive_score, predictive_warmup,
};
pub use wiki_form::{
    CAPTURED_REASON, CONTRADICTS_MARKER, ContextDelta, DEFAULT_WIKI_DIR, Digest, INDEX_FILENAME,
    LOG_FILENAME, LintReport, LogEntry, MAX_LINK_BODY, MIXED_REASON, STALE_MARKER, WIKI_DIR_ENV,
    WIKI_DIR_LEGACY_ENV, WikiNote, WikiObservation, append_log, apply_deltas, capture,
    derive_backlinks, digest, emit_wikilink, extract_wikilinks, index_md, lint, log_md,
    resolve_wiki_dir, write_index,
};
pub use working::{WorkingView, WorkingViewRequest, build_working_view, build_working_view_with};
