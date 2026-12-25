//! Bounded local metrics registry (FASE 8): counts and digests only.
//!
//! The registry never stores record content, query text or a secret: metric
//! names are validated to a small safe alphabet and rejected when they look
//! secret-shaped, and the only textual value it stores is a fixed-width hex
//! digest computed from caller bytes. It has no exporter and no network path
//! (`export_enabled = false`, `local_only = true`).

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use serde::Serialize;

use crate::redact::RedactionPolicy;

/// Canonical schema id of a metrics export document.
pub const METRICS_SCHEMA_ID: &str = "rhizoma-metrics/1";

/// Default maximum number of distinct metric entries retained.
pub const DEFAULT_MAX_METRICS: usize = 64;

/// Maximum length of a metric name in bytes.
pub const MAX_METRIC_NAME_BYTES: usize = 96;

/// Plain-language disclosure repeated in every export.
pub const METRICS_DISCLOSURE: &str = "bounded local metrics registry: counts and fixed-width \
digests only; this registry never stores record content or query text, never exports telemetry \
off-process and never opens a network path";

/// Longest accepted metric name and name alphabet: ASCII alphanumerics plus
/// `_`, `.`, `:` and `-`, never secret-shaped.
pub fn is_valid_name(name: &str) -> bool {
    if name.is_empty() || name.len() > MAX_METRIC_NAME_BYTES {
        return false;
    }
    if !name
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b':' | b'-'))
    {
        return false;
    }
    RedactionPolicy::new().redact(name) == name
}

/// Deterministic std-only digest of `input`: FNV-1a 64-bit, 16 hex chars.
///
/// The digest is the only representation of caller input the registry stores.
pub fn digest_hex(input: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

#[derive(Debug, Clone)]
enum MetricSlot {
    Count(u64),
    Digest(String),
}

#[derive(Debug, Default)]
struct RegistryState {
    slots: BTreeMap<String, MetricSlot>,
    dropped: u64,
}

/// One bounded, thread-safe metrics export document (counts and digests only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MetricsExport {
    /// Canonical schema id.
    pub schema: &'static str,
    /// Configured maximum number of distinct entries.
    pub capacity: usize,
    /// Number of entries currently retained.
    pub entries: usize,
    /// Number of updates dropped because the registry was full or the name
    /// was refused.
    pub dropped: u64,
    /// Counters by validated metric name, in canonical key order.
    pub counts: BTreeMap<String, u64>,
    /// Hex digests by validated metric name, in canonical key order.
    pub digests: BTreeMap<String, String>,
    /// Local-only invariant (always `true`).
    pub local_only: bool,
    /// Telemetry export invariant (always `false` in this phase).
    pub export_enabled: bool,
    /// Plain-language disclosure of what the registry holds.
    pub disclosure: &'static str,
}

/// Bounded, thread-safe metrics registry: counts and digests only.
#[derive(Debug)]
pub struct MetricsRegistry {
    capacity: usize,
    state: Mutex<RegistryState>,
}

impl MetricsRegistry {
    /// Creates a registry that keeps at most `capacity` distinct entries.
    ///
    /// A capacity of zero keeps nothing and reports every accepted name as
    /// dropped.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(RegistryState::default()),
        }
    }

    /// Configured maximum number of distinct entries.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of entries currently retained.
    pub fn len(&self) -> usize {
        self.lock().slots.len()
    }

    /// Returns `true` when no entry is retained.
    pub fn is_empty(&self) -> bool {
        self.lock().slots.is_empty()
    }

    /// Number of refused or dropped updates.
    pub fn dropped(&self) -> u64 {
        self.lock().dropped
    }

    /// Adds `delta` to the counter `name`, saturating at `u64::MAX`.
    ///
    /// Returns `false` when the name is refused or the registry is full of
    /// other keys.
    pub fn increment(&self, name: &str, delta: u64) -> bool {
        if !is_valid_name(name) {
            return false;
        }
        let mut state = self.lock();
        match state.slots.get_mut(name) {
            Some(MetricSlot::Count(count)) => {
                *count = count.saturating_add(delta);
                true
            }
            Some(MetricSlot::Digest(_)) => {
                state.dropped += 1;
                false
            }
            None => {
                if state.slots.len() >= self.capacity {
                    state.dropped += 1;
                    return false;
                }
                state
                    .slots
                    .insert(name.to_string(), MetricSlot::Count(delta));
                true
            }
        }
    }

    /// Records the hex digest of `data` under `name`; `data` itself is never
    /// stored.
    ///
    /// Returns `false` when the name is refused or the registry is full of
    /// other keys.
    pub fn record_digest(&self, name: &str, data: &str) -> bool {
        if !is_valid_name(name) {
            return false;
        }
        let digest = digest_hex(data);
        let mut state = self.lock();
        match state.slots.get(name) {
            Some(MetricSlot::Count(_)) => {
                state.dropped += 1;
                false
            }
            Some(MetricSlot::Digest(_)) => {
                state
                    .slots
                    .insert(name.to_string(), MetricSlot::Digest(digest));
                true
            }
            None => {
                if state.slots.len() >= self.capacity {
                    state.dropped += 1;
                    return false;
                }
                state
                    .slots
                    .insert(name.to_string(), MetricSlot::Digest(digest));
                true
            }
        }
    }

    /// The current counter value of `name`, when it is a counter.
    pub fn count_of(&self, name: &str) -> Option<u64> {
        match self.lock().slots.get(name) {
            Some(MetricSlot::Count(count)) => Some(*count),
            _ => None,
        }
    }

    /// The current hex digest of `name`, when it is a digest.
    pub fn digest_of(&self, name: &str) -> Option<String> {
        match self.lock().slots.get(name) {
            Some(MetricSlot::Digest(digest)) => Some(digest.clone()),
            _ => None,
        }
    }

    /// The bounded export document: counts and digests only.
    pub fn export(&self) -> MetricsExport {
        let state = self.lock();
        let mut counts = BTreeMap::new();
        let mut digests = BTreeMap::new();
        for (name, slot) in &state.slots {
            match slot {
                MetricSlot::Count(count) => {
                    counts.insert(name.clone(), *count);
                }
                MetricSlot::Digest(digest) => {
                    digests.insert(name.clone(), digest.clone());
                }
            }
        }
        MetricsExport {
            schema: METRICS_SCHEMA_ID,
            capacity: self.capacity,
            entries: counts.len() + digests.len(),
            dropped: state.dropped,
            counts,
            digests,
            local_only: true,
            export_enabled: false,
            disclosure: METRICS_DISCLOSURE,
        }
    }

    fn lock(&self) -> MutexGuard<'_, RegistryState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_METRICS)
    }
}
