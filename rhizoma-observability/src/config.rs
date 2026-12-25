//! Observability configuration, typed errors and the bounded observer handle.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::event::{Event, EventSink, Observer};
use crate::redact::{RedactionPolicy, REDACTED};

/// Default per-field value bound, in bytes.
pub const DEFAULT_MAX_FIELD_BYTES: usize = 512;
/// Default message bound, in bytes.
pub const DEFAULT_MAX_MESSAGE_BYTES: usize = 2048;
/// Hard upper bound accepted for any configured limit (1 MiB).
pub const MAX_BOUND_BYTES: usize = 1_048_576;

/// Configuration of the observability facade.
///
/// In this phase telemetry export does not exist: `export_enabled` must stay
/// `false` and `local_only` must stay `true`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ObservabilityConfig {
    /// Whether events are confined to the local process (must be `true`).
    pub local_only: bool,
    /// Maximum size in bytes of each redacted field value.
    pub max_field_bytes: usize,
    /// Maximum size in bytes of each redacted message.
    pub max_message_bytes: usize,
    /// Whether a telemetry exporter is enabled (always `false` in this phase).
    pub export_enabled: bool,
}

impl Default for ObservabilityConfig {
    fn default() -> Self {
        Self {
            local_only: true,
            max_field_bytes: DEFAULT_MAX_FIELD_BYTES,
            max_message_bytes: DEFAULT_MAX_MESSAGE_BYTES,
            export_enabled: false,
        }
    }
}

impl ObservabilityConfig {
    /// Validates the local-only invariant, the export invariant and the bounds.
    pub fn validate(&self) -> ObservabilityResult<()> {
        if !self.local_only {
            return Err(ObservabilityError::LocalOnlyRequired);
        }
        if self.export_enabled {
            return Err(ObservabilityError::ExportUnsupported);
        }
        validate_bound("max_field_bytes", self.max_field_bytes)?;
        validate_bound("max_message_bytes", self.max_message_bytes)?;
        Ok(())
    }

    /// Serializes the configuration to JSON.
    pub fn to_json(&self) -> ObservabilityResult<String> {
        serde_json::to_string(self)
            .map_err(|error| ObservabilityError::ConfigEncoding(error.to_string()))
    }

    /// Parses a configuration from JSON and validates it.
    pub fn from_json(json: &str) -> ObservabilityResult<Self> {
        let config: Self = serde_json::from_str(json)
            .map_err(|error| ObservabilityError::ConfigEncoding(error.to_string()))?;
        config.validate()?;
        Ok(config)
    }
}

fn validate_bound(field: &'static str, value: usize) -> ObservabilityResult<()> {
    if value == 0 || value > MAX_BOUND_BYTES {
        return Err(ObservabilityError::InvalidBound {
            field,
            value,
            max: MAX_BOUND_BYTES,
        });
    }
    Ok(())
}

/// Typed errors returned by configuration validation and handle construction.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ObservabilityError {
    /// The local-only invariant was violated.
    #[error("observability must stay local-only: local_only=false is not allowed")]
    LocalOnlyRequired,
    /// Telemetry export is not available in this phase.
    #[error("telemetry export is unavailable in this phase: export_enabled must be false")]
    ExportUnsupported,
    /// The configuration could not be encoded or decoded as JSON.
    #[error("invalid observability config encoding: {0}")]
    ConfigEncoding(String),
    /// A configured bound is outside the accepted range.
    #[error("invalid bound for {field}: {value} (must be within 1..={max})")]
    InvalidBound {
        /// The bound field that failed validation.
        field: &'static str,
        /// The rejected value.
        value: usize,
        /// The largest accepted value.
        max: usize,
    },
}

/// Convenience result alias used across the crate.
pub type ObservabilityResult<T> = Result<T, ObservabilityError>;

/// Returns the longest prefix of `value` no longer than `max_bytes`, ending on
/// a UTF-8 character boundary.
pub fn truncate_utf8(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_owned()
}

/// Bounded, local-only observer facade dispatching to an [`EventSink`].
pub struct ObserverHandle {
    config: ObservabilityConfig,
    sink: Arc<dyn EventSink>,
}

impl fmt::Debug for ObserverHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ObserverHandle")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl ObserverHandle {
    /// Builds a handle, rejecting any configuration that violates the
    /// local-only invariant, enables export, or has invalid bounds.
    pub fn new(
        config: ObservabilityConfig,
        sink: Arc<dyn EventSink>,
    ) -> ObservabilityResult<Self> {
        config.validate()?;
        Ok(Self { config, sink })
    }

    /// Builds a handle from an owned sink.
    pub fn from_sink<S>(config: ObservabilityConfig, sink: S) -> ObservabilityResult<Self>
    where
        S: EventSink + 'static,
    {
        Self::new(config, Arc::new(sink))
    }

    /// Active configuration of this handle.
    pub fn config(&self) -> &ObservabilityConfig {
        &self.config
    }

    /// Local-only invariant (always `true` after successful construction).
    pub fn is_local_only(&self) -> bool {
        self.config.local_only
    }

    /// Whether telemetry export is enabled (always `false` in this phase).
    pub fn export_enabled(&self) -> bool {
        self.config.export_enabled
    }

    /// Redacts and bounds an event according to the configured limits.
    pub fn sanitize(&self, event: &Event) -> Event {
        let policy = RedactionPolicy::new();
        let message = truncate_utf8(
            &policy.redact(event.message()),
            self.config.max_message_bytes,
        );
        let fields: BTreeMap<String, String> = event
            .fields()
            .iter()
            .map(|(key, value)| {
                let redacted = if policy.is_sensitive_key(key) {
                    REDACTED.to_owned()
                } else {
                    policy.redact(value)
                };
                (
                    key.clone(),
                    truncate_utf8(&redacted, self.config.max_field_bytes),
                )
            })
            .collect();
        Event::from_redacted_parts(
            event.level(),
            event.target().to_owned(),
            message,
            fields,
            event.timestamp_ms(),
        )
    }
}

impl Observer for ObserverHandle {
    fn record(&self, event: &Event) {
        let sanitized = self.sanitize(event);
        self.sink.write(&sanitized);
    }
}
