//! Derived-index rebuild coordinator hook (ADR-003 rule 1, ADR-007).
//!
//! Every derived structure (`rhizoma-index`, `rhizoma-vector`, `rhizoma-graph`)
//! is disposable and rebuildable from canonical data. To keep the memory crate
//! free of any dependency on those crates, the engine exposes a coordinator
//! that verifies the canonical store first and then invokes the injected
//! rebuild hooks with a [`RebuildContext`] holding the canonical repository,
//! the O(1) content fingerprint and the injected clock instant.

use rhizoma_domain::{MemoryRepository, Timestamp};
use rhizoma_storage::Fingerprint;

use crate::error::MemoryResult;

/// What one rebuild hook receives: the canonical read port, the store
/// fingerprint to record as its `source_fingerprint`, and the clock instant.
pub struct RebuildContext<'a> {
    /// Canonical record port the hook rebuilds from.
    pub repository: &'a dyn MemoryRepository,
    /// The store's O(1) write-counter fingerprint at rebuild time.
    pub fingerprint: Fingerprint,
    /// The injected clock instant of the rebuild.
    pub now: Timestamp,
}

/// One derived-index rebuild callback.
pub trait DerivedIndexHook: Send + Sync {
    /// Stable name of the derived index (e.g. `keyword`, `vector`, `graph`).
    fn name(&self) -> &str;

    /// Rebuilds the derived structure from the canonical context.
    fn rebuild(&self, context: &RebuildContext<'_>) -> MemoryResult<()>;
}

/// Outcome of one coordinator run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebuildReport {
    /// The integrity report the run verified before any hook ran.
    pub integrity: rhizoma_storage::IntegrityReport,
    /// The store fingerprint every hook observed.
    pub fingerprint: Fingerprint,
    /// Names of the hooks invoked, in invocation order.
    pub rebuilt: Vec<String>,
}
