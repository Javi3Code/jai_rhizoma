//! The [`MemoryRepository`] persistence port implemented over the canonical
//! [`Store`], with bi-temporal invalidation and non-mutating history.

use std::fmt;
use std::sync::Arc;

use rhizoma_domain::{
    Clock, DomainError, DomainResult, MemoryId, MemoryRecord, MemoryRepository, RecordQuery,
    Timestamp,
};
use rhizoma_storage::Store;

use crate::error::{MemoryError, MemoryResult};
use crate::lifecycle::closing_version;

/// Adapter exposing the canonical store through the domain [`MemoryRepository`]
/// port (ADR-004/ADR-005). Writes are append-only versions: [`Store::put`]
/// closes the open version and appends the next one, refusing a duplicate
/// id/version or a record-time regression as a conflict.
pub struct StoreRepository {
    store: Arc<Store>,
    clock: Arc<dyn Clock>,
}

impl fmt::Debug for StoreRepository {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StoreRepository")
            .field("store", &self.store)
            .finish_non_exhaustive()
    }
}

impl StoreRepository {
    /// Builds the port over a shared canonical store and an injected clock.
    pub fn new(store: Arc<Store>, clock: Arc<dyn Clock>) -> Self {
        Self { store, clock }
    }

    /// The canonical store behind the port.
    pub fn store(&self) -> &Arc<Store> {
        &self.store
    }

    /// Logically closes the open version of `id` at `at` by appending a
    /// `Superseded` version built through [`MemoryRecord::with_invalidation`].
    ///
    /// The previous version is never mutated: it stays in history and remains
    /// reconstructable with [`StoreRepository::get_as_of`]. Returns `false`
    /// when the record does not exist; a repeated or regressive `at` is refused
    /// as a conflict.
    pub fn invalidate(&self, id: &MemoryId, at: Timestamp) -> MemoryResult<bool> {
        let Some(current) = self.store.get(id, None)? else {
            return Ok(false);
        };
        let next = closing_version(&current, at)?;
        self.store.put(&next)?;
        Ok(true)
    }

    /// Reconstructs the version that was the known state at `as_of` on the
    /// record-time axis (ADR-005).
    pub fn get_as_of(
        &self,
        id: &MemoryId,
        as_of: Timestamp,
    ) -> MemoryResult<Option<MemoryRecord>> {
        Ok(self.store.get(id, Some(as_of.millis()))?)
    }
}

impl MemoryRepository for StoreRepository {
    fn get(&self, id: &MemoryId) -> DomainResult<Option<MemoryRecord>> {
        self.store.get(id, None).map_err(port_error)
    }

    fn put(&self, record: &MemoryRecord) -> DomainResult<()> {
        self.store.put(record).map_err(port_error)
    }

    fn delete(&self, id: &MemoryId) -> DomainResult<bool> {
        self.store
            .delete(id, self.clock.now())
            .map_err(port_error)
    }

    fn list(&self, query: &RecordQuery) -> DomainResult<Vec<MemoryRecord>> {
        self.store.list(query).map_err(port_error)
    }
}

/// Maps an engine/storage failure onto the port's [`DomainError`] surface: a
/// version conflict surfaces as [`DomainError::InvalidInvalidation`], the
/// append-only contract the port declares.
fn port_error(error: impl Into<MemoryError>) -> DomainError {
    match error.into() {
        MemoryError::Domain(error) => error,
        MemoryError::Conflict(message) | MemoryError::Integrity(message) => {
            DomainError::InvalidInvalidation(message)
        }
        other => DomainError::Serialization(other.to_string()),
    }
}
