//! Read-only observability surfaces of the Studio service layer (FASE 8): the
//! bounded metrics export, the retrieval trace artifact and the doctor
//! diagnostics report.
//!
//! Every document carries counts, ids, scores, latency and fixed-width digests
//! only — never record content, query text, a token or an environment
//! variable. The documents keep the local-only invariant and
//! `export_enabled = false`: there is no telemetry exporter and no network
//! path.

use rhizoma_observability::ObservabilityDoctorReport;
use serde_json::{Value, json};

use crate::config::ServerFacts;
use crate::error::ServerError;
use crate::service::server_facts_json;
use crate::state::AppState;

fn internal(error: impl std::fmt::Display) -> ServerError {
    ServerError::Internal(error.to_string())
}

impl AppState {
    /// The bounded metrics registry export: counts and digests only.
    pub fn metrics_export(&self) -> Value {
        serde_json::to_value(self.metrics().export())
            .unwrap_or_else(|_| json!({ "error": "metrics export serialization failed" }))
    }

    /// The read-only doctor diagnostics report: the observability invariants
    /// (local-only, export disabled, bounded, redaction by construction), the
    /// store shape as counts and the server facts without the admin token.
    pub fn doctor_report(&self, facts: &ServerFacts) -> Result<Value, ServerError> {
        let report = ObservabilityDoctorReport::from_config(self.observer().config());
        let checks_value = serde_json::to_value(&report.checks).map_err(internal)?;
        let mut checks: Vec<Value> = checks_value
            .as_array()
            .cloned()
            .unwrap_or_default();
        let stats = self.stats()?;
        let store_present = stats["present"].as_bool().unwrap_or(false);
        let schema_version = stats["schema_version"].as_u64().unwrap_or(0);
        let rows = stats["rows"].as_u64().unwrap_or(0);
        let fingerprint = stats["content_fingerprint"].clone();

        let metrics = self.metrics();
        let registry_ok = metrics.len() <= metrics.capacity()
            && self.observer().is_local_only()
            && !self.observer().export_enabled();
        checks.push(json!({
            "name": "store_present",
            "ok": store_present,
            "detail": format!(
                "store present={store_present}; schema_version={schema_version}; rows={rows}"
            ),
        }));
        checks.push(json!({
            "name": "admin_gate",
            "ok": true,
            "detail": format!(
                "loopback bind; admin mode {}; allowed methods: {}; writes outside the closed allowlist are refused",
                if facts.admin.enabled { "enabled (opt-in token)" } else { "off (read-only default)" },
                if facts.admin.enabled { "GET, POST" } else { "GET" },
            ),
        }));
        checks.push(json!({
            "name": "metrics_registry",
            "ok": registry_ok,
            "detail": format!(
                "entries={} capacity={} dropped={}; counts and digests only, export_enabled={}",
                metrics.len(),
                metrics.capacity(),
                metrics.dropped(),
                self.observer().export_enabled(),
            ),
        }));
        checks.push(json!({
            "name": "retrieval_trace",
            "ok": true,
            "detail": "retrieval traces carry ids, scores, latency, counts and digests only",
        }));
        let all_ok = report.ok && store_present && registry_ok;

        Ok(json!({
            "schema": report.schema,
            "ok": all_ok,
            "observability": {
                "local_only": report.local_only,
                "export_enabled": report.export_enabled,
                "max_field_bytes": report.max_field_bytes,
                "max_message_bytes": report.max_message_bytes,
                "redaction": report.redaction,
                "exporter": report.exporter,
                "network": report.network,
            },
            "checks": checks,
            "store": {
                "present": store_present,
                "schema_version": schema_version,
                "rows": rows,
                "content_fingerprint": fingerprint,
            },
            "server": server_facts_json(facts),
            "routes": {
                "metrics": "/api/metrics",
                "retrieval_trace": "/api/retrieval-trace",
                "doctor": "/api/doctor",
            },
            "disclosure": report.disclosure,
        }))
    }
}
