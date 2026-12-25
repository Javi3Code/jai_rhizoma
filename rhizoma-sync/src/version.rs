//! Version vectors and operation stamps (ADR-017, §2.15).

use std::collections::BTreeMap;

use rhizoma_domain::{AgentId, Timestamp};
use serde::{Deserialize, Serialize};

/// Per-actor causal checkpoint: the highest contiguous counter observed for
/// every actor. A version vector is the op-log compaction boundary and the
/// idempotence filter for remote deltas: a counter it covers is never re-applied.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionVector(pub BTreeMap<AgentId, u64>);

impl VersionVector {
    /// An empty vector (nothing observed).
    pub fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// The highest covered counter for `actor`, or `0` when the actor is unknown.
    pub fn get(&self, actor: &AgentId) -> u64 {
        self.0.get(actor).copied().unwrap_or(0)
    }

    /// Sets the covered counter for `actor` (monotone: never lowers it).
    pub fn set(&mut self, actor: &AgentId, counter: u64) {
        let current = self.get(actor);
        if counter > current {
            self.0.insert(actor.clone(), counter);
        }
    }

    /// Returns the next counter for `actor` and advances the vector to it.
    pub fn increment(&mut self, actor: &AgentId) -> u64 {
        let next = self.get(actor) + 1;
        self.0.insert(actor.clone(), next);
        next
    }

    /// Whether this vector already covers `(actor, counter)`.
    pub fn covers_counter(&self, actor: &AgentId, counter: u64) -> bool {
        self.get(actor) >= counter
    }

    /// Whether this vector covers every `(actor, counter)` of `other`
    /// (component-wise `>=`).
    pub fn covers(&self, other: &VersionVector) -> bool {
        other
            .0
            .iter()
            .all(|(actor, counter)| self.get(actor) >= *counter)
    }

    /// Pointwise maximum merge (commutative, associative, idempotent).
    pub fn merge_assign(&mut self, other: &VersionVector) {
        for (actor, counter) in &other.0 {
            self.set(actor, *counter);
        }
    }

    /// Whether no actor has been observed yet.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Identity and position of one operation in the global causal history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpStamp {
    /// Actor that authored the operation.
    pub actor: AgentId,
    /// Per-actor monotonically increasing counter (starts at 1).
    pub counter: u64,
    /// Timestamp of the operation (injected clock).
    pub at: Timestamp,
}
