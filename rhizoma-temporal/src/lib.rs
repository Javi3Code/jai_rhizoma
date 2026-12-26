//! `rhizoma-temporal` — bi-temporal validity algebra (ADR-005).
//!
//! Pure crate (ADR-003 rule 3): no filesystem, no network, no thread spawning,
//! no wall-clock reads. Clocks and seeds are injected by callers.
//!
//! - [`validity`]: event-time window algebra (`contains`, `overlaps`),
//!   record-time validity (`valid_at`), as-of reconstruction over append-only
//!   version histories and succession ordering.
//! - [`change`]: deterministic succession vs contradiction vs late-correction
//!   classification built on the domain `ConflictVerdict`.
//! - [`mod@decay`]: bounded exponential recency/forgetting factors.

#![forbid(unsafe_code)]

pub mod change;
pub mod decay;
pub mod validity;

pub use change::{ChangeClass, classify_change};
pub use decay::{DEFAULT_HALF_LIFE_MS, decay, decay_by_age, decay_factor};
pub use validity::{
    AsOf, TemporalVersion, as_of_reconstruct, contains, overlaps, succession_chain, valid_at,
    world_valid_at,
};
