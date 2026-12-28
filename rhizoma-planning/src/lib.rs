//! `rhizoma-planning` — the opt-in planning and optimization engine
//! (T1–T5: skeleton, typed plan model, memory→problem bridge, solver floor
//! and the experience-informed persistence loop).
//!
//! Spec: `odd/tasks/planning.md` — S1 (a separate engine that consumes Rhizoma
//! memory as its source of knowledge, never another internal memory engine),
//! S2 (two engines, not mixed: Rhizoma stays the knowledge base and the
//! planner stays the solver; the `Intention` shape and the `RelationKind`
//! vocabulary stay untouched — the plan dependency edge lives inside this
//! crate), S7 (agent-task planning with dependencies, priorities, costs and a
//! budget), S8 (a decoupled module and a proof of concept before any
//! official architecture: inert, opt-in, and with no MCP/CLI/server exposure)
//! and S9 (the experience-informed cycle: a content-addressed plan record and
//! a typed outcome record).
//!
//! **Purity (ADR-003 rule 3).** No system clock, no randomness, no filesystem
//! access, no network: this crate is pure and byte-reproducible. Timestamps
//! are injected as data (`Plan::created_at`, `PlanOutcome::observed_at`),
//! never read from a clock (`rhizoma-temporal/src/lib.rs:1-5`).
//!
//! **Opt-in gate.** [`PlanningConfig::default`] carries `enabled = false`: the
//! engine ships off and every action entry point refuses loudly with
//! [`PlanningError::Disabled`] until the opt-in is approved
//! ([`PlanningConfig::enabled_default`]), mirroring the `gaia_enabled`
//! precedent in `rhizoma-consolidation`.
//!
//! **What is gated vs what is pure.** Gated (refuse while the opt-in is off):
//! [`PlanningEngine::run`], the engine's action entry point, and
//! [`PlanningConfig::require_enabled`]. Pure and never gated: value
//! construction and validation — [`PlanId::new`], [`Plan::new`],
//! [`Plan::validate`], [`Plan::verify_id`], [`Plan::total_cost`] and
//! [`PlanOutcome`] records — they touch no engine state and no external
//! world.
//!
//! **Scope of T2.** The typed planning model only: [`Plan`]/[`PlanStep`] with
//! the in-crate dependency edge (S2), the content-addressed [`PlanId`] with
//! `verify_id`, the [`PlanOutcome`] record (S9) and pure validation that
//! refuses before any write or acceptance.
//!
//! **Scope of T3.** The memory→problem bridge ([`bridge::build_problem`]): a
//! pure function turning prospective `Intention`s, the event-time window,
//! the `Precedes` ordering edges and the importance/feedback weight signals
//! into a validated [`PlanningProblem`], with typed refusals (duplicate task
//! id, unknown ordering task, malformed window) and `now` injected as data.
//! The solver trait (T4) and persistence through the memory boundary (T5)
//! are implemented; their scopes are described below.
//!
//! **Scope of T4.** The [`Solver`] trait and the deterministic greedy floor
//! ([`GreedyFloor`]): the floor always answers and reports degradation
//! instead of erroring, with the seed injected as data and no system
//! randomness.
//!
//! **Scope of T4 (preview).** [`preview::preview_plan`]: a gated, pure,
//! dependency-first preview of a caller-authorized, single-scope pending
//! slice — no execution, no store, no clock; omissions and degradation are
//! reported honestly and intention content never leaks.
//!
//! **Scope of T5.** The experience loop closes through the memory boundary:
//! [`ledger::PlanLedger`] is the port where a host plugs storage for `Plan`
//! and `PlanOutcome` records (the crate itself performs no I/O),
//! [`ledger::InMemoryLedger`] is the deterministic in-memory adapter, and
//! [`experience::experience_signals`] derives the weight adjustments a
//! recorded outcome carries into the NEXT problem through the bridge's weight
//! inputs (S9: the same memory surface yields different weights once an
//! outcome is recorded).

#![forbid(unsafe_code)]

pub mod bridge;
pub mod config;
pub mod engine;
pub mod error;
pub mod experience;
pub mod ledger;
pub mod plan;
pub mod preview;
pub mod solver;

pub use bridge::{MemorySurface, OrderingEdge, PlanningProblem, PlanningTask, build_problem};
pub use config::PlanningConfig;
pub use engine::PlanningEngine;
pub use error::{PlanningError, PlanningResult};
pub use experience::{OUTCOME_ADJUSTMENT, experience_signals};
pub use ledger::{InMemoryLedger, LedgerEntry, PlanLedger};
pub use plan::{PLAN_VERSION, Plan, PlanId, PlanOutcome, PlanStep};
pub use preview::{PlanPreview, PreviewError, PreviewRequest, preview_plan};
pub use solver::{
    Degradation, DegradationReason, GreedyFloor, STEP_COST, Solver, WEIGHT_TO_PRIORITY_SCALE,
};
