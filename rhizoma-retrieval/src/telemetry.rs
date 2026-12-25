//! Optional usage emission seam (usage-telemetry task T3, specs S3 and S6).
//!
//! The retrieval and context paths stay inert by default: emission happens
//! only when the caller hands them a [`UsageEmission`] handle. The handle
//! carries the caller-supplied instant (`now_ms` — no system clock read ever
//! happens here) and optional agent/workspace scopes, and appends one
//! best-effort record per call through the durable usage ledger
//! ([`rhizoma_observability::UsageLedger`]).
//!
//! Redaction is by construction: content enters only as the ledger's own
//! [`digest_hex`](rhizoma_observability::digest_hex) digest and the raw
//! payload carries latencies, the instant and scopes — never query or record
//! text. Every ledger refusal (disabled opt-in, no open epoch, storage
//! failure, encoding failure) is swallowed: telemetry never fails a search or
//! a context assembly.

use std::sync::Arc;

use rhizoma_observability::{RecordKind, RecordOutcome, UsageLedger};

/// Caller-supplied usage emission handle: the ledger, the instant and the
/// scopes one usage event is recorded with.
///
/// Two handles are equal when they share the same ledger (pointer identity),
/// instant and scopes, so a request carrying one stays `PartialEq` comparable.
#[derive(Debug, Clone)]
pub struct UsageEmission {
    ledger: Arc<UsageLedger>,
    now_ms: i64,
    agent_scope: Option<String>,
    workspace_scope: Option<String>,
}

impl PartialEq for UsageEmission {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ledger, &other.ledger)
            && self.now_ms == other.now_ms
            && self.agent_scope == other.agent_scope
            && self.workspace_scope == other.workspace_scope
    }
}

impl UsageEmission {
    /// Builds a handle over `ledger`, stamped with the caller-supplied
    /// instant `now_ms`. Instants arrive as data: nothing here reads a clock.
    pub fn new(ledger: Arc<UsageLedger>, now_ms: i64) -> Self {
        Self {
            ledger,
            now_ms,
            agent_scope: None,
            workspace_scope: None,
        }
    }

    /// Attaches the agent scope recorded with each event.
    #[must_use]
    pub fn with_agent_scope(mut self, agent: impl Into<String>) -> Self {
        self.agent_scope = Some(agent.into());
        self
    }

    /// Attaches the workspace scope recorded with each event.
    #[must_use]
    pub fn with_workspace_scope(mut self, workspace: impl Into<String>) -> Self {
        self.workspace_scope = Some(workspace.into());
        self
    }

    /// The ledger this handle records into.
    #[must_use]
    pub fn ledger(&self) -> &UsageLedger {
        &self.ledger
    }

    /// The caller-supplied instant carried by each event.
    #[must_use]
    pub fn now_ms(&self) -> i64 {
        self.now_ms
    }

    /// The agent scope, when the caller has one.
    #[must_use]
    pub fn agent_scope(&self) -> Option<&str> {
        self.agent_scope.as_deref()
    }

    /// The workspace scope, when the caller has one.
    #[must_use]
    pub fn workspace_scope(&self) -> Option<&str> {
        self.workspace_scope.as_deref()
    }

    /// Appends one best-effort usage record of `kind`/`outcome`. `content`
    /// is kept only as the ledger's digest; the raw payload carries the
    /// caller-supplied instant, the per-stage latencies in execution order
    /// and the scopes — never `content` itself.
    ///
    /// Every ledger refusal (disabled, no open epoch, storage, encoding) is
    /// swallowed and reported as `false`; this never panics and never fails
    /// the caller's operation. The boolean lets a host count refusals if it
    /// wants to.
    pub fn emit(
        &self,
        kind: RecordKind,
        outcome: RecordOutcome,
        content: &str,
        stage_latencies: &[(String, f64)],
        total_ms: f64,
    ) -> bool {
        let payload = self.payload(stage_latencies, total_ms);
        self.ledger
            .record(kind, outcome, content, Some(&payload))
            .is_ok()
    }

    /// The raw payload: a deterministic JSON object with the instant, the
    /// total latency, the per-stage latencies and the scopes. Scope text is
    /// JSON-escaped; the ledger redacts and bounds it on its side.
    fn payload(&self, stage_latencies: &[(String, f64)], total_ms: f64) -> String {
        let mut out = String::from("{\"now_ms\":");
        out.push_str(&self.now_ms.to_string());
        out.push_str(",\"total_ms\":");
        out.push_str(&sanitize_latency(total_ms).to_string());
        out.push_str(",\"stage_latency_ms\":{");
        for (index, (stage, latency)) in stage_latencies.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&json_escape(stage));
            out.push_str("\":");
            out.push_str(&sanitize_latency(*latency).to_string());
        }
        out.push('}');
        if let Some(agent) = &self.agent_scope {
            out.push_str(",\"agent_scope\":\"");
            out.push_str(&json_escape(agent));
            out.push('"');
        }
        if let Some(workspace) = &self.workspace_scope {
            out.push_str(",\"workspace_scope\":\"");
            out.push_str(&json_escape(workspace));
            out.push('"');
        }
        out.push('}');
        out
    }
}

/// Finite non-negative latency; anything else (including NaN/inf) becomes 0.
fn sanitize_latency(latency_ms: f64) -> f64 {
    if latency_ms.is_finite() {
        latency_ms.max(0.0)
    } else {
        0.0
    }
}

/// Minimal JSON string escaping for the scope and stage text.
fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if control <= '\u{1f}' => {
                out.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => out.push(other),
        }
    }
    out
}
