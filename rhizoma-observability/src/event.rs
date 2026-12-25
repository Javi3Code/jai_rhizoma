//! Structured observability events and the observer/sink contracts.
//!
//! [`Event`] applies redaction in its constructor and in its `Deserialize`
//! implementation, so a value of this type never carries raw secret-shaped
//! content regardless of how it was produced (redaction by construction).

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};

use crate::redact::RedactionPolicy;

/// Severity of an observability event, ordered from least to most severe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    /// Diagnostic detail, usually disabled in production.
    Debug,
    /// Normal operational information.
    Info,
    /// Something unexpected that does not stop the system.
    Warn,
    /// A failure that needs attention.
    Error,
}

impl Level {
    /// Lowercase name used by serialization and display.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }
}

impl fmt::Display for Level {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A redacted, structured observability event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Event {
    level: Level,
    target: String,
    message: String,
    fields: BTreeMap<String, String>,
    timestamp_ms: u64,
}

impl Event {
    /// Creates an event, redacting both the message and the fields.
    pub fn new(
        level: Level,
        target: impl Into<String>,
        message: impl Into<String>,
        fields: BTreeMap<String, String>,
        timestamp_ms: u64,
    ) -> Self {
        let policy = RedactionPolicy::new();
        let message: String = message.into();
        let message = policy.redact(&message);
        let fields = policy.redact_fields(&fields);
        Self::from_redacted_parts(level, target.into(), message, fields, timestamp_ms)
    }

    /// Builds an event from already-redacted parts (used after bounded redaction).
    pub(crate) fn from_redacted_parts(
        level: Level,
        target: String,
        message: String,
        fields: BTreeMap<String, String>,
        timestamp_ms: u64,
    ) -> Self {
        Self {
            level,
            target,
            message,
            fields,
            timestamp_ms,
        }
    }

    /// Severity of the event.
    pub fn level(&self) -> Level {
        self.level
    }

    /// Logical target (usually a module path).
    pub fn target(&self) -> &str {
        &self.target
    }

    /// Redacted message body.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Redacted structured fields.
    pub fn fields(&self) -> &BTreeMap<String, String> {
        &self.fields
    }

    /// Event timestamp in milliseconds since the Unix epoch (caller supplied).
    pub fn timestamp_ms(&self) -> u64 {
        self.timestamp_ms
    }

    /// Returns a redacted copy of this event; idempotent.
    pub fn redacted(&self) -> Self {
        let policy = RedactionPolicy::new();
        Self {
            level: self.level,
            target: self.target.clone(),
            message: policy.redact(&self.message),
            fields: policy.redact_fields(&self.fields),
            timestamp_ms: self.timestamp_ms,
        }
    }

    /// Returns `true` when applying [`Self::redacted`] leaves the event unchanged.
    pub fn is_redacted(&self) -> bool {
        self.redacted() == *self
    }
}

#[derive(Deserialize)]
struct EventRepr {
    level: Level,
    target: String,
    message: String,
    #[serde(default)]
    fields: BTreeMap<String, String>,
    #[serde(default)]
    timestamp_ms: u64,
}

impl<'de> Deserialize<'de> for Event {
    fn deserialize<DeserializerType>(
        deserializer: DeserializerType,
    ) -> Result<Self, DeserializerType::Error>
    where
        DeserializerType: Deserializer<'de>,
    {
        let raw = EventRepr::deserialize(deserializer)?;
        Ok(Self::new(
            raw.level,
            raw.target,
            raw.message,
            raw.fields,
            raw.timestamp_ms,
        ))
    }
}

/// Receives events from a producer; the facade exposed to the domain crates.
pub trait Observer: Send + Sync {
    /// Records one event; implementations must never emit raw secrets.
    fn record(&self, event: &Event);
}

/// Destination for already-redacted events (in-memory, tracing, or no-op).
pub trait EventSink: Send + Sync {
    /// Writes one event to the sink.
    fn write(&self, event: &Event);
}
