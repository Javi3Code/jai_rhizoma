//! `rhizoma-observability` — tracing/logging facade with redaction by construction.
//!
//! Zero internal dependencies (ADR-003): every crate may depend on it without
//! creating a hub cycle. No telemetry exporter and no network path exists in this
//! phase; content is redacted before it is stored or emitted.

#![forbid(unsafe_code)]

pub mod config;
pub mod event;
pub mod redact;
pub mod sinks;

pub use config::{
    DEFAULT_MAX_FIELD_BYTES, DEFAULT_MAX_MESSAGE_BYTES, MAX_BOUND_BYTES, ObservabilityConfig,
    ObservabilityError, ObservabilityResult, ObserverHandle, truncate_utf8,
};
pub use event::{Event, EventSink, Level, Observer};
pub use redact::{REDACTED, RedactionPolicy, SENSITIVE_KEY_TOKENS};
pub use sinks::{DEFAULT_IN_MEMORY_CAPACITY, InMemorySink, NoopSink, TracingSink};
