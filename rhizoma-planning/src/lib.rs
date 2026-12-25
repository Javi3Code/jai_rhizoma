//! `rhizoma-planning` — the opt-in planning and optimization engine (T1
//! skeleton).
//!
//! Spec: `odd/tasks/planning.md` — S1 (a separate engine that consumes Rhizoma
//! memory as its source of knowledge, never another internal memory engine),
//! S2 (two engines, not mixed: Rhizoma stays the knowledge base and the
//! planner stays the solver; the `Intention` shape and the `RelationKind`
//! vocabulary stay untouched) and S8 (a decoupled module and a proof of
//! concept before any official architecture: inert, opt-in, and with no
//! MCP/CLI/server exposure).
//!
//! **Purity (ADR-003 rule 3).** No system clock, no randomness, no filesystem
//! access, no network: this crate is pure and byte-reproducible.
//!
//! **Opt-in gate.** [`PlanningConfig::default`] carries `enabled = false`: the
//! engine ships off and every entry point refuses loudly with
//! [`PlanningError::Disabled`] until the opt-in is approved
//! ([`PlanningConfig::enabled_default`]), mirroring the `gaia_enabled`
//! precedent in `rhizoma-consolidation`.
//!
//! **Scope of T1.** The skeleton and the gate only: the plan model, the
//! memory→problem bridge, the solver trait and persistence are T2+.

#![forbid(unsafe_code)]

pub mod config;
pub mod engine;
pub mod error;

pub use config::PlanningConfig;
pub use engine::PlanningEngine;
pub use error::{PlanningError, PlanningResult};
