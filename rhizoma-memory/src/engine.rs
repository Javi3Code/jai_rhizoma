//! The unified memory engine (ADR-004, ADR-005, ADR-011, ADR-015).
//!
//! One lifecycle over the canonical [`Store`] for all eight memory kinds A–H:
//! the write path (create, version append, attribution), scope and permission
//! enforcement on every read and write, bi-temporal invalidation and purge with
//! non-mutating history, retention policy application (off by default),
//! metamemory readback (kind H) and the derived-index rebuild coordinator.
//!
//! The engine is synchronous and `Send + Sync`: the store serialises writes
//! through its single writer actor (ADR-015), every clock read goes through the
//! injected [`Clock`], and the resolved [`RhizomaSettings`] snapshot is carried
//! as the one configuration the composition root passes in.

use std::fmt;
use std::sync::{Arc, Mutex};

use rhizoma_domain::{
    AgentId, Clock, MemoryId, MemoryRecord, MemoryStatus, OpKind, RecordQuery, RhizomaSettings,
    ScopeAction, Timestamp,
};
use rhizoma_storage::{Fingerprint, IntegrityReport, Store, StoreConfig};

use crate::error::{MemoryError, MemoryResult};
use crate::lifecycle::{
    attribute_closing, authorize, closing_version, prepare_create, prepare_update,
};
use crate::metamemory::{self, MetamemoryReadback};
use crate::rebuild::{DerivedIndexHook, RebuildContext, RebuildReport};
use crate::repository::StoreRepository;
use crate::retention::{
    RetentionDecision, RetentionEntry, RetentionPolicyEngine, RetentionReport,
};

/// The unified memory engine: canonical store + injected clock + resolved
/// settings, plus the retention policy engine.
pub struct MemoryEngine {
    store: Arc<Store>,
    clock: Arc<dyn Clock>,
    settings: RhizomaSettings,
    retention: RetentionPolicyEngine,
    /// Serialises the engine's read-modify-write mutations (load current version
    /// -> build the appended version -> append) so two concurrent writers of the
    /// same record cannot drop each other's provenance chain. The store still
    /// owns durability and its single writer actor; this guard only widens that
    /// critical section to include the read.
    write_lock: Mutex<()>,
}

impl fmt::Debug for MemoryEngine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryEngine")
            .field("store", &self.store)
            .field("settings", &self.settings)
            .field("retention", &self.retention)
            .finish_non_exhaustive()
    }
}

impl MemoryEngine {
    /// Composes the engine over an already open canonical store.
    pub fn new(store: Arc<Store>, clock: Arc<dyn Clock>, settings: RhizomaSettings) -> Self {
        Self {
            store,
            clock,
            settings,
            retention: RetentionPolicyEngine::neutral(),
            write_lock: Mutex::new(()),
        }
    }

    /// Opens the canonical store named by `settings.local_store_path` and
    /// composes the engine over it. A missing path is a loud
    /// [`MemoryError::Configuration`], never a silent default location.
    pub fn open(settings: RhizomaSettings, clock: Arc<dyn Clock>) -> MemoryResult<Self> {
        let path = settings.local_store_path.clone().ok_or_else(|| {
            MemoryError::Configuration("local_store_path is not configured".to_string())
        })?;
        let store = Store::open(path, StoreConfig::default())?;
        Ok(Self::new(Arc::new(store), clock, settings))
    }

    /// Installs an explicit retention policy engine (the default is inert).
    pub fn with_retention(mut self, retention: RetentionPolicyEngine) -> Self {
        self.retention = retention;
        self
    }

    /// The resolved settings snapshot the engine was composed with.
    pub fn settings(&self) -> &RhizomaSettings {
        &self.settings
    }

    /// The canonical store behind the engine.
    pub fn store(&self) -> &Arc<Store> {
        &self.store
    }

    /// The injected clock.
    pub fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    /// The current instant from the injected clock.
    pub fn now(&self) -> Timestamp {
        self.clock.now()
    }

    /// The retention policy engine.
    pub fn retention(&self) -> &RetentionPolicyEngine {
        &self.retention
    }

    /// A [`MemoryRepository`](rhizoma_domain::MemoryRepository) port over the same
    /// canonical store and clock.
    pub fn repository(&self) -> StoreRepository {
        StoreRepository::new(Arc::clone(&self.store), Arc::clone(&self.clock))
    }

    /// Writes `record`: creates it when the id is new, appends the next open
    /// version when it already exists. The injected clock stamps the version
    /// and the provenance chain attributes the write to `actor`.
    pub fn write(&self, actor: &AgentId, record: MemoryRecord) -> MemoryResult<MemoryRecord> {
        let _guard = self.lock_writes();
        self.write_locked(actor, record)
    }

    /// Creates a brand-new record. An existing id is a conflict: use
    /// [`MemoryEngine::write`] or [`MemoryEngine::update`] to append a version.
    pub fn create(&self, actor: &AgentId, record: MemoryRecord) -> MemoryResult<MemoryRecord> {
        let _guard = self.lock_writes();
        self.create_locked(actor, record)
    }

    /// Appends the next open version of an existing record.
    pub fn update(&self, actor: &AgentId, record: MemoryRecord) -> MemoryResult<MemoryRecord> {
        let _guard = self.lock_writes();
        self.update_locked(actor, record)
    }

    fn lock_writes(&self) -> std::sync::MutexGuard<'_, ()> {
        self.write_lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn write_locked(&self, actor: &AgentId, record: MemoryRecord) -> MemoryResult<MemoryRecord> {
        match self.store.get(&record.id, None)? {
            Some(current) => {
                let now = self.clock.now();
                let prepared = prepare_update(&current, &record, actor, now)?;
                self.store.put(&prepared)?;
                Ok(prepared)
            }
            None => self.create_locked(actor, record),
        }
    }

    fn create_locked(&self, actor: &AgentId, record: MemoryRecord) -> MemoryResult<MemoryRecord> {
        let now = self.clock.now();
        if self.store.get(&record.id, None)?.is_some() {
            return Err(MemoryError::Conflict(format!(
                "record {} already exists",
                record.id
            )));
        }
        let prepared = prepare_create(&record, actor, now)?;
        self.store.put(&prepared)?;
        Ok(prepared)
    }

    fn update_locked(&self, actor: &AgentId, record: MemoryRecord) -> MemoryResult<MemoryRecord> {
        let Some(current) = self.store.get(&record.id, None)? else {
            return Err(MemoryError::NotFound(record.id.to_string()));
        };
        let now = self.clock.now();
        let prepared = prepare_update(&current, &record, actor, now)?;
        self.store.put(&prepared)?;
        Ok(prepared)
    }

    /// Loads the current version of `id`, enforcing the read scope for `agent`.
    pub fn get(&self, agent: &AgentId, id: &MemoryId) -> MemoryResult<Option<MemoryRecord>> {
        let Some(record) = self.store.get(id, None)? else {
            return Ok(None);
        };
        authorize(&record.scope, agent, ScopeAction::Read)?;
        Ok(Some(record))
    }

    /// Reconstructs the version known at `as_of` on the record-time axis,
    /// enforcing the read scope of that version for `agent`.
    pub fn get_as_of(
        &self,
        agent: &AgentId,
        id: &MemoryId,
        as_of: Timestamp,
    ) -> MemoryResult<Option<MemoryRecord>> {
        let Some(record) = self.store.get(id, Some(as_of.millis()))? else {
            return Ok(None);
        };
        authorize(&record.scope, agent, ScopeAction::Read)?;
        Ok(Some(record))
    }

    /// Lists records matching `query` that `agent` may read. The caller's
    /// identity always wins: any `agent` field the query carries is replaced by
    /// `agent`, so a scope filter can never be widened by a caller.
    pub fn list(&self, agent: &AgentId, query: &RecordQuery) -> MemoryResult<Vec<MemoryRecord>> {
        let mut enforced = query.clone();
        enforced.agent = Some(agent.clone());
        Ok(self.store.list(&enforced)?)
    }

    /// Closes the current version of `id` at `at` (status `Superseded`),
    /// appending the attributed closing version. History is never erased.
    pub fn invalidate(
        &self,
        actor: &AgentId,
        id: &MemoryId,
        at: Timestamp,
    ) -> MemoryResult<bool> {
        let _guard = self.lock_writes();
        let Some(current) = self.store.get(id, None)? else {
            return Ok(false);
        };
        authorize(&current.scope, actor, ScopeAction::Write)?;
        let closing = closing_version(&current, at)?;
        let closing = attribute_closing(closing, actor, at, OpKind::Invalidate)?;
        self.store.put(&closing)?;
        Ok(true)
    }

    /// Logically purges `id` at `at` (status `Purged`), appending the attributed
    /// closing version. The history stays reconstructable.
    pub fn delete(&self, actor: &AgentId, id: &MemoryId, at: Timestamp) -> MemoryResult<bool> {
        let _guard = self.lock_writes();
        let Some(current) = self.store.get(id, None)? else {
            return Ok(false);
        };
        authorize(&current.scope, actor, ScopeAction::Write)?;
        let mut closing = closing_version(&current, at)?;
        closing.status = MemoryStatus::Purged;
        let closing = attribute_closing(closing, actor, at, OpKind::Purge)?;
        self.store.put(&closing)?;
        Ok(true)
    }

    /// Runs the canonical store integrity check.
    pub fn verify(&self) -> MemoryResult<IntegrityReport> {
        Ok(self.store.verify()?)
    }

    /// The O(1) write-counter fingerprint derived indexes compare against.
    pub fn content_fingerprint(&self) -> Fingerprint {
        self.store.content_fingerprint()
    }

    /// Reads metamemory facts (kind H) back from the stored records `agent` may
    /// read, matching `query`. Nothing is invented: see
    /// [`crate::metamemory::readback`].
    pub fn metamemory(
        &self,
        agent: &AgentId,
        query: &RecordQuery,
    ) -> MemoryResult<MetamemoryReadback> {
        let records = self.list(agent, query)?;
        Ok(metamemory::readback(&records))
    }

    /// Applies the configured retention policy across the records `actor` may
    /// write (6.4).
    ///
    /// With automation disabled (the default) this is a no-op returning the
    /// inert report: nothing is read and nothing is written. When enabled,
    /// canonical and important records are never forgotten, `Summarize`/
    /// `Archive` decisions are returned for the caller to apply, and a `Delete`
    /// decision logically purges the record through an attributed, append-only
    /// version (history preserved).
    pub fn apply_retention(&self, actor: &AgentId) -> MemoryResult<RetentionReport> {
        if !self.retention.enabled() {
            return Ok(RetentionReport::disabled());
        }
        let _guard = self.lock_writes();
        let now = self.clock.now();
        let records = self.store.list(&RecordQuery::default())?;
        let mut decisions = Vec::new();
        let mut deleted = Vec::new();
        let mut evaluated = 0usize;
        for record in &records {
            if is_closed(record.status) {
                continue;
            }
            if !record.scope.can_write(actor) {
                continue;
            }
            evaluated += 1;
            let decision = self.retention.evaluate(record, now);
            decisions.push(RetentionEntry {
                id: record.id.clone(),
                decision,
            });
            if decision == RetentionDecision::Delete {
                let mut closing = closing_version(record, now)?;
                closing.status = MemoryStatus::Purged;
                let closing = attribute_closing(closing, actor, now, OpKind::Purge)?;
                self.store.put(&closing)?;
                deleted.push(record.id.clone());
            }
        }
        Ok(RetentionReport {
            enabled: true,
            evaluated,
            decisions,
            deleted,
        })
    }

    /// Verifies the canonical store and then invokes every injected
    /// derived-index rebuild hook in order, passing the canonical repository,
    /// the store fingerprint and the injected clock instant (ADR-003/ADR-007).
    ///
    /// An unclean store refuses the rebuild before any hook runs; a failing
    /// hook surfaces as [`MemoryError::IndexRebuild`] naming the index.
    pub fn rebuild_derived_indexes(
        &self,
        hooks: &[&dyn DerivedIndexHook],
    ) -> MemoryResult<RebuildReport> {
        let integrity = self.store.verify()?;
        if !integrity.is_clean() {
            return Err(MemoryError::Integrity(format!(
                "refusing to rebuild derived indexes: {} integrity problem(s)",
                integrity.problems.len()
            )));
        }
        let fingerprint = self.store.content_fingerprint();
        let now = self.clock.now();
        let repository = self.repository();
        let context = RebuildContext {
            repository: &repository,
            fingerprint,
            now,
        };
        let mut rebuilt = Vec::with_capacity(hooks.len());
        for hook in hooks {
            hook.rebuild(&context).map_err(|error| MemoryError::IndexRebuild {
                index: hook.name().to_string(),
                reason: error.to_string(),
            })?;
            rebuilt.push(hook.name().to_string());
        }
        Ok(RebuildReport {
            integrity,
            fingerprint,
            rebuilt,
        })
    }
}

fn is_closed(status: MemoryStatus) -> bool {
    matches!(status, MemoryStatus::Superseded | MemoryStatus::Purged)
}
