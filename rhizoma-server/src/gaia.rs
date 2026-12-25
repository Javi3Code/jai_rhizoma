//! The server's Gaia caretaker seam (FASE 5, T3b): composes the shipped
//! [`rhizoma_consolidation::gaia::GaiaService`] over the canonical store, the
//! resolved settings and the injected clock, and exposes the caretaker's real
//! operations to the Studio routes and the `rhiz gaia` verb.
//!
//! **Opt-in.** `GaiaConfig::gaia_enabled` mirrors the audited `gaiaEnabled` /
//! `RHIZOMA_GAIA_ENABLED` approval. Read views (`status`, `trace`,
//! `quarantine`, `decisions`, `comparison`) create nothing; every operation
//! that writes requires the approval and `GaiaError::Disabled` surfaces as the
//! engine's own loud refusal naming the remedy (`rhiz gaia provision`).
//!
//! **No stub, no simulation.** Every call runs the engine's own guards: the
//! single-flight lock, the disk caps, the atomic writes, the quarantine and
//! the bounded trace. The seam adds no behaviour of its own beyond the scope
//! (`private` scope of the local agent, the same scope `rhiz remember` writes
//! by default) and the JSON serialization of the typed reports.

use std::path::Path;
use std::sync::Arc;

use rhizoma_consolidation::gaia::{
    DEFAULT_STATE_DIR, GaiaConfig, GaiaError, GaiaReport, GaiaService,
};
use rhizoma_domain::{
    AgentId, Clock, DomainError, DomainResult, MemoryId, MemoryRecord, RecordQuery,
    RhizomaSettings, Scope, SystemClock,
};
use rhizoma_memory::StoreRepository;
use rhizoma_storage::Store;
use serde_json::{Value, json};

use crate::config::{ADMIN_APPLY_OPS, GAIA_UNAVAILABLE_ADMIN_ERROR, GaiaSettings};
use crate::error::ServerError;
use crate::state::AppState;

/// The note the quarantine readout carries: record metadata only, never the
/// quarantine record's content copy.
pub const QUARANTINE_NOTE: &str = "the listing carries the record metadata only; the \
quarantine record's content copies stay inside the caretaker state, and the store view \
already serves what the store holds";

/// The note the decision readout carries.
pub const DECISIONS_NOTE: &str = "decision reasons from the caretaker's bounded trace: \
why each item was flagged, purged or restored. Bounded history only -- trace records \
never carry memory content.";

/// The note the read-only plan preview carries.
pub const PREVIEW_NOTE: &str = "read-only plan preview: the caretaker's findings pass \
over the bounded window shows what the selected op would act on; applying it is a \
separate confirmed admin POST behind the opt-in token";

/// The comparison explanation (audited wording).
pub const COMPARISON_EXPLANATION: &str = "before is the state the caretaker recorded \
when it acted; after is the row as stored now (read-only store view); no content copies \
beyond what the store already serves";

/// The local agent identity the store-free caretaker operations act as.
const OFFLINE_AGENT: &str = "local";

/// A null repository for the caretaker operations that never read or write the
/// store (`cron --print` and `provision`): the engine's own pure functions run
/// untouched and a print never opens (or creates) the canonical store.
struct NullRepository;

impl rhizoma_domain::MemoryRepository for NullRepository {
    fn get(&self, _id: &MemoryId) -> DomainResult<Option<MemoryRecord>> {
        Ok(None)
    }

    fn put(&self, _record: &MemoryRecord) -> DomainResult<()> {
        Err(DomainError::InvalidInvalidation(
            "the store-free caretaker operation never writes the store".to_string(),
        ))
    }

    fn delete(&self, _id: &MemoryId) -> DomainResult<bool> {
        Ok(false)
    }

    fn list(&self, _query: &RecordQuery) -> DomainResult<Vec<MemoryRecord>> {
        Ok(Vec::new())
    }
}

fn offline_service<'a>(
    repository: &'a NullRepository,
    clock: &'a SystemClock,
    gaia: &GaiaSettings,
    store_path: &Path,
    agent: &AgentId,
) -> Result<GaiaService<'a>, ServerError> {
    let config = gaia_config_from_settings(&RhizomaSettings::default(), gaia, store_path);
    GaiaService::new(
        repository,
        clock,
        Scope::Private(agent.clone()),
        agent.clone(),
        config,
    )
    .map_err(map_gaia_error)
}

/// `cron --print` over the resolved settings without opening the store: the
/// engine's own pure scheduler-line function runs, and the user's crontab is
/// never touched (the report always carries `installed: false`).
pub fn gaia_cron_for(
    gaia: &GaiaSettings,
    store_path: &Path,
    schedule: Option<&str>,
) -> Result<Value, ServerError> {
    let repository = NullRepository;
    let clock = SystemClock;
    let agent = AgentId::new(OFFLINE_AGENT).map_err(ServerError::Domain)?;
    let service = offline_service(&repository, &clock, gaia, store_path, &agent)?;
    to_value(&service.cron(schedule))
}

/// `provision` over the resolved settings without opening the store: the
/// engine's own provision approves the opt-in and ensures the state directory
/// layout (an existing checkpoint is kept as is).
pub fn gaia_provision_for(gaia: &GaiaSettings, store_path: &Path) -> Result<Value, ServerError> {
    let repository = NullRepository;
    let clock = SystemClock;
    let agent = AgentId::new(OFFLINE_AGENT).map_err(ServerError::Domain)?;
    let service = offline_service(&repository, &clock, gaia, store_path, &agent)?;
    report_value(service.provision().map_err(map_gaia_error)?)
}

/// Maps one caretaker refusal onto the closed server error shapes: the
/// disabled gate is `503`, the single-flight lock is `409`, an invalid
/// argument is `400`, a configuration refusal is `500`; everything else is a
/// bounded `500` naming the refusal (a caretaker refusal is data, never a
/// crash).
#[must_use]
pub fn map_gaia_error(error: GaiaError) -> ServerError {
    let message = error.to_string();
    match error {
        GaiaError::Disabled => ServerError::Unavailable(message),
        GaiaError::Lock(_) => ServerError::Conflict(message),
        GaiaError::InvalidArgument(_) => ServerError::BadRequest(message),
        GaiaError::InvalidConfig(_) => ServerError::Configuration(message),
        GaiaError::Budget(_)
        | GaiaError::StateCorrupt(_)
        | GaiaError::Io { .. }
        | GaiaError::Consolidation(_)
        | GaiaError::Domain(_) => ServerError::Internal(message),
    }
}

/// The caretaker configuration derived from the resolved settings, the store
/// path and the explicit Gaia settings (the documented defaults decide every
/// knob the host did not state).
#[must_use]
pub fn gaia_config_from_settings(
    settings: &RhizomaSettings,
    gaia: &GaiaSettings,
    store_path: &Path,
) -> GaiaConfig {
    let defaults = GaiaConfig::default();
    GaiaConfig {
        gaia_enabled: gaia.enabled,
        state_dir: gaia.state_dir.as_ref().map_or_else(
            || DEFAULT_STATE_DIR.to_string(),
            |dir| dir.display().to_string(),
        ),
        store_path: gaia.store_path.as_ref().map_or_else(
            || store_path.display().to_string(),
            |path| path.display().to_string(),
        ),
        batch_size: gaia.batch_size.unwrap_or(defaults.batch_size),
        max_actions_per_run: gaia
            .max_actions_per_run
            .unwrap_or(defaults.max_actions_per_run),
        max_state_bytes: gaia.max_state_bytes.unwrap_or(defaults.max_state_bytes),
        local_only: settings.local_only,
        model: gaia.agent_model.clone(),
        ..defaults
    }
}

/// The composed caretaker runtime: the repository port, the clock, the scope
/// and agent the caretaker acts as, and the validated configuration.
pub struct GaiaRuntime {
    repository: StoreRepository,
    clock: Arc<dyn Clock>,
    agent: AgentId,
    scope: Scope,
    config: GaiaConfig,
}

impl std::fmt::Debug for GaiaRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GaiaRuntime")
            .field("config", &self.config)
            .field("scope", &self.scope)
            .finish_non_exhaustive()
    }
}

impl GaiaRuntime {
    /// Composes the caretaker for one session; `Ok(None)` when the session
    /// carries no caretaker at all (no opt-in approval and no state dir).
    pub fn compose(
        store: Arc<Store>,
        clock: Arc<dyn Clock>,
        settings: &RhizomaSettings,
        gaia: &GaiaSettings,
        store_path: &Path,
        agent: &AgentId,
    ) -> Result<Option<Self>, ServerError> {
        if !gaia.is_configured() {
            return Ok(None);
        }
        let config = gaia_config_from_settings(settings, gaia, store_path);
        config.validate().map_err(map_gaia_error)?;
        let repository = StoreRepository::new(store, Arc::clone(&clock));
        Ok(Some(Self {
            repository,
            clock,
            agent: agent.clone(),
            scope: Scope::Private(agent.clone()),
            config,
        }))
    }

    /// The validated configuration the caretaker runs under.
    #[must_use]
    pub fn config(&self) -> &GaiaConfig {
        &self.config
    }

    /// The acting agent of the caretaker.
    #[must_use]
    pub fn agent(&self) -> &AgentId {
        &self.agent
    }

    /// The scope the caretaker maintains.
    #[must_use]
    pub fn scope(&self) -> &Scope {
        &self.scope
    }

    /// Builds one service handle over the borrowed repository and clock.
    pub fn service(&self) -> Result<GaiaService<'_>, ServerError> {
        GaiaService::new(
            &self.repository,
            self.clock.as_ref(),
            self.scope.clone(),
            self.agent.clone(),
            self.config.clone(),
        )
        .map_err(map_gaia_error)
    }

    /// Whether the caretaker state directory exists yet.
    #[must_use]
    pub fn state_dir_exists(&self) -> bool {
        self.service()
            .is_ok_and(|service| service.layout().root().is_dir())
    }
}

fn to_value<T: serde::Serialize>(value: &T) -> Result<Value, ServerError> {
    serde_json::to_value(value).map_err(|error| ServerError::Internal(error.to_string()))
}

fn report_value(report: GaiaReport) -> Result<Value, ServerError> {
    report.to_json().map_err(map_gaia_error)
}

fn quarantine_row(entry: &rhizoma_consolidation::gaia::QuarantineEntry) -> Value {
    json!({
        "key": entry.key,
        "reason": entry.reason,
        "created_at": entry.created_at,
        "expires_at": entry.expires_at,
        "restored_at": entry.restored_at,
        "undone_at": entry.undone_at,
        "backup": entry.backup,
        "run_id": entry.run_id,
    })
}

impl AppState {
    /// The composed caretaker runtime, when this session carries one.
    #[must_use]
    pub fn gaia(&self) -> Option<&GaiaRuntime> {
        self.gaia_runtime.as_ref()
    }

    /// Whether a caretaker is configured for this session (an opt-in approval
    /// or an explicit state directory).
    #[must_use]
    pub fn gaia_configured(&self) -> bool {
        self.gaia_runtime.is_some()
    }

    /// The resolved caretaker configuration, when one is configured.
    #[must_use]
    pub fn gaia_config(&self) -> Option<&GaiaConfig> {
        self.gaia_runtime.as_ref().map(GaiaRuntime::config)
    }

    /// Whether the caretaker state directory exists yet.
    #[must_use]
    pub fn gaia_state_exists(&self) -> bool {
        self.gaia_runtime
            .as_ref()
            .is_some_and(GaiaRuntime::state_dir_exists)
    }

    fn require_gaia_runtime(&self) -> Result<&GaiaRuntime, ServerError> {
        self.gaia_runtime
            .as_ref()
            .ok_or_else(|| ServerError::Unavailable(GAIA_UNAVAILABLE_ADMIN_ERROR.to_string()))
    }

    fn gaia_service(&self) -> Result<GaiaService<'_>, ServerError> {
        self.require_gaia_runtime()?.service()
    }

    /// The caretaker state readout (`status()` creates nothing).
    pub fn gaia_status(&self) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        report_value(service.status().map_err(map_gaia_error)?)
    }

    /// The read-only findings pass over the bounded window.
    pub fn gaia_review(&self) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        report_value(service.review().map_err(map_gaia_error)?)
    }

    /// One bounded incremental cycle (`review` -> `cure` -> `reorder` ->
    /// `purge` as configured), resuming from the durable cursor.
    pub fn gaia_run(&self) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        report_value(service.run().map_err(map_gaia_error)?)
    }

    /// One allowlisted mutating operation (`cure`, `reorder`, `purge`) through
    /// the caretaker's own guards.
    pub fn gaia_apply(&self, op: &str) -> Result<Value, ServerError> {
        if !ADMIN_APPLY_OPS.contains(&op) {
            return Err(ServerError::BadRequest(format!(
                "op must be one of {}, got '{op}'",
                ADMIN_APPLY_OPS.join(", ")
            )));
        }
        let service = self.gaia_service()?;
        let report = match op {
            "cure" => service.cure(),
            "reorder" => service.reorder(),
            _ => service.purge(),
        }
        .map_err(map_gaia_error)?;
        report_value(report)
    }

    /// Restores quarantined entries (and an optional backup file) back into
    /// the store, atomically and idempotently.
    pub fn gaia_restore(
        &self,
        keys: Option<&[String]>,
        backup_path: Option<&str>,
    ) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        report_value(
            service
                .restore(keys, backup_path)
                .map_err(map_gaia_error)?,
        )
    }

    /// Explicitly deletes expired quarantine entries only.
    pub fn gaia_expire(&self) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        report_value(service.expire().map_err(map_gaia_error)?)
    }

    /// Approves the opt-in and ensures the state directory layout (an
    /// existing checkpoint is kept as is).
    pub fn gaia_provision(&self) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        report_value(service.provision().map_err(map_gaia_error)?)
    }

    /// The printed scheduler line (`cron --print`); nothing is installed.
    pub fn gaia_cron(&self, schedule: Option<&str>) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        to_value(&service.cron(schedule))
    }

    /// The quarantine listing: record metadata only, never the content copy.
    pub fn gaia_quarantine(&self) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        let entries = service.quarantine_records().map_err(map_gaia_error)?;
        let records: Vec<Value> = entries.iter().map(quarantine_row).collect();
        Ok(json!({
            "count": records.len(),
            "records": records,
            "note": QUARANTINE_NOTE,
        }))
    }

    /// The bounded recent trace plus the bounded audit action timeline and the
    /// six audit metrics with the 30-day validation instrument. Trace records
    /// carry ids, counts and closed reasons — never memory content.
    pub fn gaia_trace(&self, limit: usize) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        let report = service.trace_readout(limit).map_err(map_gaia_error)?;
        let timeline = service.timeline(limit).map_err(map_gaia_error)?;
        let metrics = service.metrics().map_err(map_gaia_error)?;
        let mut document = report_value(report)?;
        document["timeline"] = to_value(&timeline)?;
        document["metrics"] = to_value(&metrics)?;
        Ok(document)
    }

    /// The bounded audit action timeline over the active file and segments.
    pub fn gaia_timeline(&self, limit: usize) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        to_value(&service.timeline(limit).map_err(map_gaia_error)?)
    }

    /// The six audit metrics plus the 30-day validation instrument.
    pub fn gaia_metrics(&self) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        to_value(&service.metrics().map_err(map_gaia_error)?)
    }

    /// The decision visualization payload: why each item was acted on, from
    /// the caretaker's bounded trace.
    pub fn gaia_decisions(&self, limit: usize) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        let report = service.trace_readout(limit).map_err(map_gaia_error)?;
        let GaiaReport::Trace(trace) = report else {
            return Err(ServerError::Internal(
                "the caretaker trace readout did not return a trace report".to_string(),
            ));
        };
        let summary = to_value(&trace.summary)?;
        let entries: Vec<Value> = trace
            .entries
            .iter()
            .map(|entry| {
                json!({
                    "ts": entry.ts,
                    "run_id": entry.run_id,
                    "op": entry.op,
                    "target": entry.target,
                    "outcome": entry.outcome,
                    "detail": entry.detail,
                })
            })
            .collect();
        Ok(json!({
            "note": DECISIONS_NOTE,
            "entries": entries,
            "summary": summary,
        }))
    }

    /// The before/after comparison for one key: the state the caretaker
    /// recorded when it acted (`before`, the quarantine observation) and the
    /// row as stored now (`after`, the read-only store view).
    pub fn gaia_comparison(&self, key: &str) -> Result<Value, ServerError> {
        let service = self.gaia_service()?;
        let entries = service.quarantine_records().map_err(map_gaia_error)?;
        let mut before: Option<Value> = None;
        let mut quarantine: Option<Value> = None;
        let mut found = false;
        for entry in &entries {
            if entry.key != key {
                continue;
            }
            found = true;
            before = Some(match &entry.observation {
                Some(record) => to_value(record)?,
                None => json!({ "content": entry.content }),
            });
            quarantine = Some(json!({
                "reason": entry.reason,
                "created_at": entry.created_at,
                "expires_at": entry.expires_at,
                "restored_at": entry.restored_at,
                "undone_at": entry.undone_at,
                "backup": entry.backup,
                "run_id": entry.run_id,
            }));
            break;
        }
        let after = match MemoryId::new(key.to_string()) {
            Ok(id) => self.store().get(&id, None)?,
            Err(_) => None,
        };
        let after_value = match &after {
            Some(record) => to_value(record)?,
            None => Value::Null,
        };
        let status = if !found {
            if after.is_some() {
                "in-store"
            } else {
                "no-record"
            }
        } else {
            let restored = quarantine
                .as_ref()
                .and_then(|value| value.get("restored_at"))
                .is_some_and(Value::is_string);
            let undone = quarantine
                .as_ref()
                .and_then(|value| value.get("undone_at"))
                .is_some_and(Value::is_string);
            if undone {
                "undone"
            } else if restored {
                "restored"
            } else {
                "quarantined"
            }
        };
        Ok(json!({
            "key": key,
            "found": found,
            "status": status,
            "before": before,
            "after": after_value,
            "quarantine": quarantine,
            "explanation": COMPARISON_EXPLANATION,
        }))
    }
}
