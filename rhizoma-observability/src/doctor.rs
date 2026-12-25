//! Observability doctor diagnostics (FASE 8): local-only, export-disabled,
//! bounded and redaction-by-construction checks. Diagnostics carry
//! configuration values only — never record content, tokens or secrets.

use serde::Serialize;

use crate::config::{MAX_BOUND_BYTES, ObservabilityConfig};

/// Canonical schema id of a doctor diagnostics report.
pub const DOCTOR_SCHEMA_ID: &str = "rhizoma-doctor/1";

/// Plain-language disclosure of what doctor diagnostics never include.
pub const DOCTOR_DISCLOSURE: &str = "observability doctor diagnostics carry configuration values \
and closed checks only: no record content, credential, token or environment variable is ever \
included and no telemetry exporter or network path exists";

/// One named doctor check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DoctorCheck {
    /// Stable check name.
    pub name: &'static str,
    /// Whether the invariant holds.
    pub ok: bool,
    /// Bounded plain-language detail of the observed configuration.
    pub detail: String,
}

/// Observability doctor diagnostics report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ObservabilityDoctorReport {
    /// Canonical schema id.
    pub schema: &'static str,
    /// Whether every check passed.
    pub ok: bool,
    /// Local-only invariant.
    pub local_only: bool,
    /// Telemetry export invariant (always `false` in this phase).
    pub export_enabled: bool,
    /// Configured per-field byte bound.
    pub max_field_bytes: usize,
    /// Configured message byte bound.
    pub max_message_bytes: usize,
    /// Redaction model (`by-construction`).
    pub redaction: &'static str,
    /// Exporter model (`none`).
    pub exporter: &'static str,
    /// Network path model (`none`).
    pub network: &'static str,
    /// Closed checks in declaration order.
    pub checks: Vec<DoctorCheck>,
    /// Plain-language disclosure of the report limits.
    pub disclosure: &'static str,
}

fn bound_ok(value: usize) -> bool {
    (1..=MAX_BOUND_BYTES).contains(&value)
}

impl ObservabilityDoctorReport {
    /// Builds the diagnostics report for one configuration snapshot.
    pub fn from_config(config: &ObservabilityConfig) -> Self {
        let checks = vec![
            DoctorCheck {
                name: "local_only",
                ok: config.local_only,
                detail: if config.local_only {
                    "local_only=true: observability stays inside the local process".to_string()
                } else {
                    "local_only=false violates the local-only invariant".to_string()
                },
            },
            DoctorCheck {
                name: "export_disabled",
                ok: !config.export_enabled,
                detail: if config.export_enabled {
                    "export_enabled=true violates the no-exporter invariant".to_string()
                } else {
                    "export_enabled=false: no telemetry exporter is configured".to_string()
                },
            },
            DoctorCheck {
                name: "field_bound",
                ok: bound_ok(config.max_field_bytes),
                detail: format!(
                    "max_field_bytes={} must be within 1..={MAX_BOUND_BYTES}",
                    config.max_field_bytes
                ),
            },
            DoctorCheck {
                name: "message_bound",
                ok: bound_ok(config.max_message_bytes),
                detail: format!(
                    "max_message_bytes={} must be within 1..={MAX_BOUND_BYTES}",
                    config.max_message_bytes
                ),
            },
            DoctorCheck {
                name: "redaction",
                ok: true,
                detail: "redaction is applied by construction before storage or emission"
                    .to_string(),
            },
            DoctorCheck {
                name: "exporter",
                ok: true,
                detail: "no telemetry exporter exists: export_enabled=false".to_string(),
            },
            DoctorCheck {
                name: "network",
                ok: true,
                detail: "no network path exists: the facade stays local_only inside the process"
                    .to_string(),
            },
        ];
        let ok = checks.iter().all(|check| check.ok);
        Self {
            schema: DOCTOR_SCHEMA_ID,
            ok,
            local_only: config.local_only,
            export_enabled: config.export_enabled,
            max_field_bytes: config.max_field_bytes,
            max_message_bytes: config.max_message_bytes,
            redaction: "by-construction",
            exporter: "none",
            network: "none",
            checks,
            disclosure: DOCTOR_DISCLOSURE,
        }
    }
}
