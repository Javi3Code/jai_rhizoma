//! The canonical SQLite store (ADR-006): one database file, one writer actor
//! thread owning the write connection, a bounded pool of read-only WAL
//! connections, bi-temporal version rows (ADR-005) and online maintenance
//! (verify, backup, restore, compact).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use rhizoma_domain::{MemoryId, MemoryRecord, MemoryStatus, RecordQuery, Timestamp};
use rusqlite::types::Value;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params, params_from_iter};

use crate::codec::{self, RECORD_COLUMNS, RecordRow};
use crate::error::{StorageError, StorageResult};
use crate::schema;

/// Store configuration: bounded read pool size and SQLite busy timeout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreConfig {
    /// Number of read-only connections in the WAL read pool (clamped to >= 1).
    pub read_pool_size: usize,
    /// `busy_timeout` in milliseconds applied to every connection.
    pub busy_timeout_ms: u64,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            read_pool_size: 4,
            busy_timeout_ms: 5_000,
        }
    }
}

/// O(1) write-counter fingerprint: the invalidation signal a derived index
/// compares against its own `source_fingerprint` (ADR-007).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fingerprint(u64);

impl Fingerprint {
    /// Builds a fingerprint from a raw counter value.
    pub fn from_value(value: u64) -> Self {
        Self(value)
    }

    /// The raw counter value.
    pub fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for Fingerprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Structured kind of an integrity problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityProblemKind {
    /// SQLite reported physical corruption.
    CorruptStore,
    /// The schema version is not supported by this build.
    SchemaVersion,
    /// A persisted row could not be decoded.
    CorruptRow,
    /// A record's content fingerprint does not match its persisted content.
    FingerprintMismatch,
    /// A record has no matching history row.
    MissingHistory,
    /// The current row differs from its history snapshot or the version chain is broken.
    HistoryMismatch,
    /// A foreign key constraint is violated.
    ForeignKey,
    /// A persisted record violates a domain invariant.
    InvalidRecord,
}

impl IntegrityProblemKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::CorruptStore => "corrupt_store",
            Self::SchemaVersion => "schema_version",
            Self::CorruptRow => "corrupt_row",
            Self::FingerprintMismatch => "fingerprint_mismatch",
            Self::MissingHistory => "missing_history",
            Self::HistoryMismatch => "history_mismatch",
            Self::ForeignKey => "foreign_key",
            Self::InvalidRecord => "invalid_record",
        }
    }
}

/// One integrity problem found by [`Store::verify`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegrityProblem {
    /// Record the problem belongs to, when it is record-scoped.
    pub record_id: Option<String>,
    /// Structured kind of the problem.
    pub kind: IntegrityProblemKind,
    /// Human-readable detail (never carries record content).
    pub detail: String,
}

/// One persisted op-log row, as stored in the additive `oplog` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OplogRow {
    /// Actor that authored the operation.
    pub actor: String,
    /// Per-actor monotonically increasing counter.
    pub counter: u64,
    /// Operation timestamp in Unix milliseconds.
    pub at_ms: i64,
    /// JSON version vector the author had observed before the operation.
    pub seen_json: String,
    /// JSON operation payload.
    pub payload_json: String,
}

/// One persisted conflict row, as stored in the additive `conflicts` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConflictRow {
    /// Record the conflict belongs to.
    pub record_id: String,
    /// Field whose concurrent versions conflict.
    pub field: String,
    /// JSON array of every competing version (actor, counter, value).
    pub versions_json: String,
    /// When the conflict row was last written, in Unix milliseconds.
    pub recorded_at_ms: i64,
}

/// Report returned by [`Store::verify`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegrityReport {
    /// Schema version read from `PRAGMA user_version`.
    pub schema_version: u32,
    /// Number of current record rows checked.
    pub checked_records: usize,
    /// Number of history rows checked.
    pub checked_history_rows: usize,
    /// The O(1) write counter read from `meta`.
    pub write_counter: u64,
    /// Every problem found; empty means the store is clean.
    pub problems: Vec<IntegrityProblem>,
}

impl IntegrityReport {
    /// True when no integrity problem was found.
    pub fn is_clean(&self) -> bool {
        self.problems.is_empty()
    }
}

/// Kind of a write recorded in `record_history.change_kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChangeKind {
    Create,
    Update,
    Invalidate,
    Purge,
}

impl ChangeKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Create => "create",
            Self::Update => "update",
            Self::Invalidate => "invalidate",
            Self::Purge => "purge",
        }
    }
}

type Job = Box<dyn FnOnce(&mut Connection, &AtomicU64) + Send + 'static>;

/// Serializes every write through one actor thread that owns the write connection.
struct WriterHandle {
    sender: Mutex<Option<mpsc::Sender<Job>>>,
    join: Mutex<Option<JoinHandle<()>>>,
}

impl WriterHandle {
    fn spawn(conn: Connection, counter: Arc<AtomicU64>) -> StorageResult<Self> {
        let (sender, receiver) = mpsc::channel::<Job>();
        let join = thread::Builder::new()
            .name("rhizoma-writer".to_string())
            .spawn(move || {
                let mut conn = conn;
                while let Ok(job) = receiver.recv() {
                    job(&mut conn, &counter);
                }
                // Dropping `conn` here closes the write connection.
            })
            .map_err(StorageError::Io)?;
        Ok(Self {
            sender: Mutex::new(Some(sender)),
            join: Mutex::new(Some(join)),
        })
    }

    fn run<T, F>(&self, job: F) -> StorageResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection, &AtomicU64) -> StorageResult<T> + Send + 'static,
    {
        let (reply_tx, reply_rx) = mpsc::sync_channel::<StorageResult<T>>(1);
        let sender = {
            let guard = self
                .sender
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            guard.clone().ok_or_else(writer_unavailable)?
        };
        let payload: Job = Box::new(move |conn, counter| {
            let result = job(conn, counter);
            let _ = reply_tx.send(result);
        });
        sender.send(payload).map_err(|_| writer_unavailable())?;
        drop(sender);
        reply_rx.recv().map_err(|_| writer_unavailable())?
    }
}

impl Drop for WriterHandle {
    fn drop(&mut self) {
        {
            let mut guard = self
                .sender
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let _ = guard.take();
        }
        let mut guard = self
            .join
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(handle) = guard.take() {
            let _ = handle.join();
        }
    }
}

fn writer_unavailable() -> StorageError {
    StorageError::Io(io::Error::other("the writer actor is unavailable"))
}

/// Bounded pool of read-only WAL connections (`mode=ro`, `query_only=ON`).
struct ReadPool {
    connections: Mutex<Vec<Connection>>,
    available: Condvar,
}

struct PooledConnection<'a> {
    pool: &'a ReadPool,
    connection: Option<Connection>,
}

impl Drop for PooledConnection<'_> {
    fn drop(&mut self) {
        if let Some(connection) = self.connection.take() {
            let mut guard = self
                .pool
                .connections
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            guard.push(connection);
            drop(guard);
            self.pool.available.notify_one();
        }
    }
}

impl ReadPool {
    fn new(path: &Path, size: usize, busy_timeout_ms: u64) -> StorageResult<Self> {
        let size = size.max(1);
        let mut connections = Vec::with_capacity(size);
        for _ in 0..size {
            connections.push(open_read_only(path, busy_timeout_ms)?);
        }
        Ok(Self {
            connections: Mutex::new(connections),
            available: Condvar::new(),
        })
    }

    fn with_conn<T>(&self, run: impl FnOnce(&Connection) -> StorageResult<T>) -> StorageResult<T> {
        let connection = {
            let mut guard = self
                .connections
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            loop {
                if let Some(connection) = guard.pop() {
                    break connection;
                }
                guard = self
                    .available
                    .wait(guard)
                    .unwrap_or_else(|poison| poison.into_inner());
            }
        };
        let pooled = PooledConnection {
            pool: self,
            connection: Some(connection),
        };
        run(pooled
            .connection
            .as_ref()
            .expect("the pooled connection is held until the guard drops"))
    }
}

/// The canonical SQLite store: the single source of truth (ADR-006).
pub struct Store {
    path: PathBuf,
    schema_version: u32,
    writer: WriterHandle,
    readers: ReadPool,
    write_counter: Arc<AtomicU64>,
}

impl fmt::Debug for Store {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Store")
            .field("path", &self.path)
            .field("schema_version", &self.schema_version)
            .field("write_counter", &self.write_counter.load(Ordering::SeqCst))
            .finish()
    }
}

impl Store {
    /// Opens (creating it when absent) the canonical store at `path`.
    ///
    /// The open path creates missing directories, enables WAL, `foreign_keys=ON`
    /// and `synchronous=NORMAL`, applies the `PRAGMA user_version` migration
    /// chain (refusing an unknown version loudly), runs [`Store::verify`] and
    /// only then starts the writer actor and the read pool.
    pub fn open(path: impl AsRef<Path>, config: StoreConfig) -> StorageResult<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let mut conn = Connection::open(&path)?;
        configure_write_connection(&conn, &config)?;
        let schema_version = migrate(&mut conn)?;
        ensure_additive_tables(&conn)?;

        let report = verify_connection(&conn)?;
        if !report.is_clean() {
            return Err(StorageError::Integrity(summarize_problems(&report.problems)));
        }

        let write_counter = Arc::new(AtomicU64::new(report.write_counter));
        let writer = WriterHandle::spawn(conn, Arc::clone(&write_counter))?;
        let readers = ReadPool::new(&path, config.read_pool_size, config.busy_timeout_ms)?;

        Ok(Self {
            path,
            schema_version,
            writer,
            readers,
            write_counter,
        })
    }

    /// The filesystem path of the canonical database.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The schema version this store is open at.
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// The O(1) write counter: derived indexes compare it against their own
    /// stored `source_fingerprint` to detect staleness without scanning rows.
    pub fn content_fingerprint(&self) -> Fingerprint {
        Fingerprint(self.write_counter.load(Ordering::SeqCst))
    }

    /// Persists a record as a new append-only version.
    ///
    /// Refuses a duplicate id/version (the same record time twice) and a record
    /// time that precedes the current version, both with [`StorageError::Conflict`].
    /// A new version closes the previous open history row at the new record time
    /// in the same transaction, so `records` and `record_history` never disagree.
    pub fn put(&self, record: &MemoryRecord) -> StorageResult<()> {
        record
            .validate()
            .map_err(|error| StorageError::InvalidInput(format!("invalid record: {error}")))?;
        let record = record.clone();

        self.writer.run(move |conn, counter| {
            let fingerprint = codec::record_fingerprint(&record)?;
            let snapshot = codec::record_snapshot(&record)?;
            let record_id = record.id.as_str();
            let recorded_at_ms = record.bi_temporal.record_time.millis();

            let tx = conn.transaction()?;
            let existing: Option<(i64, i64)> = tx
                .query_row(
                    "SELECT r.version, h.recorded_at_ms FROM records r \
                     JOIN record_history h ON h.record_id = r.id AND h.version_no = r.version \
                     WHERE r.id = ?1",
                    params![record_id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;

            let (version_no, change_kind, previous_version) = match existing {
                None => (1_i64, ChangeKind::Create, None),
                Some((current_version, current_recorded_at)) => {
                    if recorded_at_ms == current_recorded_at {
                        return Err(StorageError::Conflict(format!(
                            "duplicate record id/version: {record_id} at record time {recorded_at_ms} ms"
                        )));
                    }
                    if recorded_at_ms < current_recorded_at {
                        return Err(StorageError::Conflict(format!(
                            "record time {recorded_at_ms} ms precedes the current version of \
                             {record_id} recorded at {current_recorded_at} ms"
                        )));
                    }
                    (
                        current_version + 1,
                        ChangeKind::Update,
                        Some(current_version),
                    )
                }
            };

            let duplicate: Option<i64> = tx
                .query_row(
                    "SELECT version_no FROM record_history \
                     WHERE record_id = ?1 AND recorded_at_ms = ?2",
                    params![record_id, recorded_at_ms],
                    |row| row.get(0),
                )
                .optional()?;
            if let Some(duplicate_version) = duplicate {
                return Err(StorageError::Conflict(format!(
                    "duplicate record id/version: {record_id} version {duplicate_version} \
                     at record time {recorded_at_ms} ms"
                )));
            }

            if let Some(previous_version) = previous_version {
                tx.execute(
                    "UPDATE record_history SET superseded_at_ms = ?1 \
                     WHERE record_id = ?2 AND version_no = ?3 AND superseded_at_ms IS NULL",
                    params![recorded_at_ms, record_id, previous_version],
                )?;
            }

            let row = RecordRow::from_record(&record, version_no, fingerprint)?;
            upsert_record(&tx, &row)?;
            tx.execute(
                "INSERT INTO record_history \
                 (record_id, version_no, recorded_at_ms, superseded_at_ms, change_kind, \
                  content_fingerprint, snapshot) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    record_id,
                    version_no,
                    recorded_at_ms,
                    record.bi_temporal.invalidated_at.map(Timestamp::millis),
                    change_kind.as_str(),
                    fingerprint,
                    snapshot
                ],
            )?;
            bump_write_counter(&tx)?;
            tx.commit()?;
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
    }

    /// Loads a record: the current row when `as_of_ms` is `None`, or the version
    /// that was the known state at `as_of_ms` on the record-time axis (ADR-005).
    pub fn get(&self, id: &MemoryId, as_of_ms: Option<i64>) -> StorageResult<Option<MemoryRecord>> {
        let record_id = id.as_str().to_string();
        self.readers.with_conn(move |conn| match as_of_ms {
            None => {
                let row = conn
                    .query_row(&select_current_sql(), params![record_id], RecordRow::from_row)
                    .optional()?;
                match row {
                    None => Ok(None),
                    Some(row) => Ok(Some(row.to_record()?)),
                }
            }
            Some(at_ms) => {
                let snapshot: Option<String> = conn
                    .query_row(
                        "SELECT snapshot FROM record_history \
                         WHERE record_id = ?1 AND recorded_at_ms <= ?2 \
                         ORDER BY (CASE WHEN superseded_at_ms IS NULL OR superseded_at_ms > ?2 \
                                        THEN 0 ELSE 1 END), version_no DESC \
                         LIMIT 1",
                        params![record_id, at_ms],
                        |row| row.get(0),
                    )
                    .optional()?;
                match snapshot {
                    None => Ok(None),
                    Some(snapshot) => Ok(Some(codec::record_from_snapshot(&snapshot)?)),
                }
            }
        })
    }

    /// Lists records matching the query, applying the scope read check and the
    /// limit in a deterministic order (`created_at_ms`, then `id`).
    pub fn list(&self, query: &RecordQuery) -> StorageResult<Vec<MemoryRecord>> {
        let query = query.clone();
        self.readers.with_conn(move |conn| {
            let mut sql = format!("SELECT {} FROM records", RECORD_COLUMNS.join(", "));
            let mut clauses: Vec<String> = Vec::new();
            let mut bindings: Vec<Value> = Vec::new();

            if !query.kinds.is_empty() {
                let placeholders = (0..query.kinds.len())
                    .map(|offset| format!("?{}", bindings.len() + offset + 1))
                    .collect::<Vec<_>>()
                    .join(", ");
                clauses.push(format!("kind IN ({placeholders})"));
                for kind in &query.kinds {
                    bindings.push(Value::Text(kind.as_str().to_string()));
                }
            }
            if let Some(status) = query.status {
                clauses.push(format!("status = ?{}", bindings.len() + 1));
                bindings.push(Value::Text(status.as_str().to_string()));
            }
            if !clauses.is_empty() {
                sql.push_str(" WHERE ");
                sql.push_str(&clauses.join(" AND "));
            }
            sql.push_str(" ORDER BY created_at_ms ASC, id ASC");

            let mut statement = conn.prepare(&sql)?;
            let rows = statement
                .query_map(params_from_iter(bindings), RecordRow::from_row)?
                .collect::<Result<Vec<_>, _>>()?;

            let mut records = Vec::with_capacity(rows.len());
            for row in rows {
                records.push(row.to_record()?);
            }
            if let Some(agent) = &query.agent {
                records.retain(|record| record.scope.can_read(agent));
            }
            if let Some(limit) = query.limit {
                records.truncate(limit);
            }
            Ok(records)
        })
    }

    /// Closes the current version at `at`, marking it `Superseded`. History is
    /// never erased. Returns `false` when the record does not exist.
    pub fn invalidate(&self, id: &MemoryId, at: Timestamp) -> StorageResult<bool> {
        self.close_version(id, at, MemoryStatus::Superseded, ChangeKind::Invalidate)
    }

    /// Logically purges the record at `at` (status `Purged`, history kept).
    /// Returns `false` when the record does not exist.
    pub fn delete(&self, id: &MemoryId, at: Timestamp) -> StorageResult<bool> {
        self.close_version(id, at, MemoryStatus::Purged, ChangeKind::Purge)
    }

    fn close_version(
        &self,
        id: &MemoryId,
        at: Timestamp,
        status: MemoryStatus,
        kind: ChangeKind,
    ) -> StorageResult<bool> {
        let record_id = id.as_str().to_string();
        self.writer.run(move |conn, counter| {
            let at_ms = at.millis();
            let tx = conn.transaction()?;
            let current: Option<(String, i64, Option<i64>)> = tx
                .query_row(
                    "SELECT h.snapshot, h.version_no, h.superseded_at_ms FROM record_history h \
                     JOIN records r ON r.id = h.record_id AND r.version = h.version_no \
                     WHERE r.id = ?1",
                    params![record_id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()?;
            let Some((snapshot, version_no, superseded_at)) = current else {
                return Ok(false);
            };
            if superseded_at.is_some() {
                return Err(StorageError::Conflict(format!(
                    "record {record_id} is already closed at {} ms",
                    superseded_at.unwrap_or_default()
                )));
            }

            let current_record = codec::record_from_snapshot(&snapshot)?;
            let mut next = current_record.with_invalidation(at).map_err(|error| {
                StorageError::Conflict(format!("cannot close record {record_id}: {error}"))
            })?;
            next.status = status;
            next.validate().map_err(|error| {
                StorageError::Conflict(format!("cannot close record {record_id}: {error}"))
            })?;

            let next_version = version_no + 1;
            let fingerprint = codec::record_fingerprint(&next)?;
            let next_snapshot = codec::record_snapshot(&next)?;

            tx.execute(
                "UPDATE record_history SET superseded_at_ms = ?1 \
                 WHERE record_id = ?2 AND version_no = ?3",
                params![at_ms, record_id, version_no],
            )?;
            let row = RecordRow::from_record(&next, next_version, fingerprint)?;
            upsert_record(&tx, &row)?;
            tx.execute(
                "INSERT INTO record_history \
                 (record_id, version_no, recorded_at_ms, superseded_at_ms, change_kind, \
                  content_fingerprint, snapshot) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    record_id,
                    next_version,
                    at_ms,
                    at_ms,
                    kind.as_str(),
                    fingerprint,
                    next_snapshot
                ],
            )?;
            bump_write_counter(&tx)?;
            tx.commit()?;
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        })
    }

    /// Runs the full integrity check over a read snapshot and returns a
    /// structured report (never panics on a corrupted store).
    pub fn verify(&self) -> StorageResult<IntegrityReport> {
        self.readers.with_conn(verify_connection)
    }

    /// Online backup to `dest` (atomic: written to a sibling temp file, fsynced
    /// and renamed over `dest`). The store stays usable during backup.
    pub fn backup(&self, dest: impl AsRef<Path>) -> StorageResult<()> {
        let dest = dest.as_ref().to_path_buf();
        self.writer.run(move |conn, _| {
            if let Some(parent) = dest.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let temp = temp_sibling(&dest);
            remove_file_if_exists(&temp)?;
            let escaped = temp.to_string_lossy().replace('\'', "''");
            conn.execute_batch(&format!("VACUUM INTO '{escaped}'"))?;
            sync_file(&temp)?;
            fs::rename(&temp, &dest)?;
            Ok(())
        })
    }

    /// Version-gated atomic restore: verifies that `src` is a supported schema
    /// version and passes its own integrity check, then replaces `dest` through a
    /// fsynced sibling temp file and an atomic rename. `dest` must not be open.
    pub fn restore(src: impl AsRef<Path>, dest: impl AsRef<Path>) -> StorageResult<()> {
        let src = src.as_ref().to_path_buf();
        let dest = dest.as_ref().to_path_buf();

        let source_conn = open_read_only(&src, StoreConfig::default().busy_timeout_ms)?;
        let version_raw: i64 = source_conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        let version = u32::try_from(version_raw).unwrap_or(0);
        if version_raw <= 0 || !schema::SUPPORTED_SCHEMA_VERSIONS.contains(&version) {
            return Err(StorageError::UnsupportedSchemaVersion(version));
        }
        let report = verify_connection(&source_conn)?;
        drop(source_conn);
        if !report.is_clean() {
            return Err(StorageError::Integrity(summarize_problems(&report.problems)));
        }

        if let Some(parent) = dest.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let temp = temp_sibling(&dest);
        remove_file_if_exists(&temp)?;
        fs::copy(&src, &temp)?;
        sync_file(&temp)?;
        // The old WAL/SHM sidecars belong to the file being replaced.
        remove_file_if_exists(&sidecar_path(&dest, "-wal"))?;
        remove_file_if_exists(&sidecar_path(&dest, "-shm"))?;
        fs::rename(&temp, &dest)?;
        Ok(())
    }

    // ---- Additive sync persistence (FASE 7 T2, ADR-017) ----

    /// Appends one op-log entry to the additive `oplog` table.
    ///
    /// Returns `true` when the row was inserted and `false` when an identical
    /// row already existed (idempotent append). Identity is the full row: a
    /// conflicting timestamp, seen vector or payload for the same
    /// `(actor, counter)` is refused with [`StorageError::Conflict`].
    pub fn append_oplog_entry(
        &self,
        actor: &str,
        counter: u64,
        at_ms: i64,
        seen_json: &str,
        payload_json: &str,
    ) -> StorageResult<bool> {
        validate_sync_token(actor, "oplog.actor")?;
        if counter == 0 {
            return Err(StorageError::InvalidInput(
                "oplog.counter must be at least 1".to_string(),
            ));
        }
        let counter_i64 = i64::try_from(counter).map_err(|_| {
            StorageError::InvalidInput(format!("oplog.counter {counter} exceeds i64"))
        })?;
        validate_timestamp(at_ms)?;
        validate_json_text(seen_json, "oplog.seen")?;
        validate_json_text(payload_json, "oplog.payload")?;

        let actor = actor.to_string();
        let seen_json = seen_json.to_string();
        let payload_json = payload_json.to_string();
        self.writer.run(move |conn, _| {
            let existing: Option<(i64, String, String)> = conn
                .query_row(
                    "SELECT at_ms, seen, payload FROM oplog WHERE actor = ?1 AND counter = ?2",
                    params![actor, counter_i64],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()?;
            match existing {
                Some((existing_at, seen, payload)) => {
                    if existing_at == at_ms && seen == seen_json && payload == payload_json {
                        Ok(false)
                    } else {
                        Err(StorageError::Conflict(format!(
                            "oplog stamp {actor}:{counter_i64} already exists with a different timestamp, seen vector or payload"
                        )))
                    }
                }
                None => {
                    conn.execute(
                        "INSERT INTO oplog (actor, counter, at_ms, seen, payload) VALUES (?1, ?2, ?3, ?4, ?5)",
                        params![actor, counter_i64, at_ms, seen_json, payload_json],
                    )?;
                    Ok(true)
                }
            }
        })
    }

    /// Reads every persisted op-log row in canonical order `(counter, actor)`.
    pub fn oplog_entries(&self) -> StorageResult<Vec<OplogRow>> {
        self.readers.with_conn(|conn| {
            let mut statement = conn.prepare(
                "SELECT actor, counter, at_ms, seen, payload FROM oplog ORDER BY counter ASC, actor ASC",
            )?;
            let rows = statement
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, i64>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                    ))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            let mut out = Vec::with_capacity(rows.len());
            for (actor, counter, at_ms, seen_json, payload_json) in rows {
                let counter = u64::try_from(counter).map_err(|_| {
                    StorageError::Integrity(format!(
                        "oplog row for {actor} has a negative counter {counter}"
                    ))
                })?;
                out.push(OplogRow {
                    actor,
                    counter,
                    at_ms,
                    seen_json,
                    payload_json,
                });
            }
            Ok(out)
        })
    }

    /// Number of persisted op-log rows.
    pub fn oplog_len(&self) -> StorageResult<usize> {
        self.readers.with_conn(|conn| {
            let count: i64 = conn.query_row("SELECT COUNT(*) FROM oplog", [], |row| row.get(0))?;
            usize::try_from(count).map_err(|_| {
                StorageError::Integrity(format!("oplog row count {count} is invalid"))
            })
        })
    }

    /// Deletes every op-log row covered by the given `(actor, through counter)`
    /// checkpoint pairs and returns how many rows were removed.
    pub fn compact_oplog_through(&self, checkpoint: &[(String, u64)]) -> StorageResult<usize> {
        let mut pairs: Vec<(String, i64)> = Vec::with_capacity(checkpoint.len());
        for (actor, counter) in checkpoint {
            validate_sync_token(actor, "oplog.actor")?;
            let counter_i64 = i64::try_from(*counter).map_err(|_| {
                StorageError::InvalidInput(format!("oplog.counter {counter} exceeds i64"))
            })?;
            pairs.push((actor.clone(), counter_i64));
        }
        self.writer.run(move |conn, _| {
            let tx = conn.transaction()?;
            let mut removed = 0usize;
            for (actor, counter) in &pairs {
                let changes = tx.execute(
                    "DELETE FROM oplog WHERE actor = ?1 AND counter <= ?2",
                    params![actor, counter],
                )?;
                removed += changes;
            }
            tx.commit()?;
            Ok(removed)
        })
    }

    /// Inserts or replaces one row in the additive `conflicts` table.
    pub fn upsert_conflict(
        &self,
        record_id: &str,
        field: &str,
        versions_json: &str,
        recorded_at_ms: i64,
    ) -> StorageResult<()> {
        validate_sync_token(record_id, "conflicts.record_id")?;
        validate_sync_token(field, "conflicts.field")?;
        serde_json::from_str::<Vec<serde_json::Value>>(versions_json).map_err(|error| {
            StorageError::InvalidInput(format!(
                "conflicts.versions must be a JSON array: {error}"
            ))
        })?;
        validate_timestamp(recorded_at_ms)?;
        let record_id = record_id.to_string();
        let field = field.to_string();
        let versions_json = versions_json.to_string();
        self.writer.run(move |conn, _| {
            conn.execute(
                "INSERT INTO conflicts (record_id, field, versions, recorded_at_ms) VALUES (?1, ?2, ?3, ?4) ON CONFLICT(record_id, field) DO UPDATE SET versions = excluded.versions, recorded_at_ms = excluded.recorded_at_ms",
                params![record_id, field, versions_json, recorded_at_ms],
            )?;
            Ok(())
        })
    }

    /// Lists persisted conflict rows, optionally filtered by `record_id`.
    pub fn conflicts(&self, record_id: Option<&str>) -> StorageResult<Vec<ConflictRow>> {
        if let Some(raw) = record_id {
            validate_sync_token(raw, "conflicts.record_id")?;
        }
        let filter = record_id.map(str::to_string);
        self.readers.with_conn(move |conn| {
            let mapper = |row: &rusqlite::Row<'_>| {
                Ok(ConflictRow {
                    record_id: row.get(0)?,
                    field: row.get(1)?,
                    versions_json: row.get(2)?,
                    recorded_at_ms: row.get(3)?,
                })
            };
            match filter {
                Some(record_id) => {
                    let mut statement = conn.prepare(
                        "SELECT record_id, field, versions, recorded_at_ms FROM conflicts WHERE record_id = ?1 ORDER BY record_id ASC, field ASC",
                    )?;
                    statement
                        .query_map(params![record_id], mapper)?
                        .collect::<Result<Vec<_>, _>>()
                }
                None => {
                    let mut statement = conn.prepare(
                        "SELECT record_id, field, versions, recorded_at_ms FROM conflicts ORDER BY record_id ASC, field ASC",
                    )?;
                    statement
                        .query_map([], mapper)?
                        .collect::<Result<Vec<_>, _>>()
                }
            }
            .map_err(StorageError::from)
        })
    }

    /// Removes one conflict row (conflict resolved). Returns whether a row was removed.
    pub fn clear_conflict(&self, record_id: &str, field: &str) -> StorageResult<bool> {
        validate_sync_token(record_id, "conflicts.record_id")?;
        validate_sync_token(field, "conflicts.field")?;
        let record_id = record_id.to_string();
        let field = field.to_string();
        self.writer.run(move |conn, _| {
            let changes = conn.execute(
                "DELETE FROM conflicts WHERE record_id = ?1 AND field = ?2",
                params![record_id, field],
            )?;
            Ok(changes > 0)
        })
    }

    /// Reads an additive meta value (a key that is not part of the canonical
    /// migration bookkeeping); returns `None` when absent.
    pub fn meta_value(&self, key: &str) -> StorageResult<Option<String>> {
        validate_sync_token(key, "meta.key")?;
        let key = key.to_string();
        self.readers.with_conn(move |conn| {
            conn.query_row(
                "SELECT value FROM meta WHERE key = ?1",
                params![key],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .map_err(StorageError::from)
        })
    }

    /// Writes an additive meta value, refusing the reserved canonical keys.
    pub fn set_meta_value(&self, key: &str, value: &str) -> StorageResult<()> {
        validate_sync_token(key, "meta.key")?;
        if matches!(
            key,
            schema::META_SCHEMA_VERSION | schema::META_WRITE_COUNTER | schema::META_MIGRATION_JOURNAL
        ) {
            return Err(StorageError::InvalidInput(format!(
                "meta key `{key}` is reserved for canonical store bookkeeping"
            )));
        }
        let key = key.to_string();
        let value = value.to_string();
        self.writer.run(move |conn, _| {
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, value],
            )?;
            Ok(())
        })
    }

    /// Compacts the database file (`VACUUM`) and truncates the WAL.
    pub fn compact(&self) -> StorageResult<()> {
        self.writer.run(|conn, _| {
            conn.execute_batch("VACUUM")?;
            conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")?;
            Ok(())
        })
    }
}

/// Creates the additive, version-neutral sync tables on every open; existing
/// schema v1 tables and rows are never touched (no `PRAGMA user_version` bump).
fn ensure_additive_tables(conn: &Connection) -> StorageResult<()> {
    conn.execute_batch(schema::ADDITIVE_SYNC_DDL)?;
    Ok(())
}

fn validate_sync_token(raw: &str, field: &str) -> StorageResult<()> {
    if raw.trim().is_empty() {
        return Err(StorageError::InvalidInput(format!(
            "{field} must not be empty"
        )));
    }
    if raw.len() > rhizoma_domain::MAX_ID_LEN {
        return Err(StorageError::InvalidInput(format!(
            "{field} is longer than {} bytes",
            rhizoma_domain::MAX_ID_LEN
        )));
    }
    if raw.chars().any(char::is_control) {
        return Err(StorageError::InvalidInput(format!(
            "{field} must not contain control characters"
        )));
    }
    Ok(())
}

fn validate_json_text(raw: &str, field: &str) -> StorageResult<()> {
    serde_json::from_str::<serde_json::Value>(raw).map_err(|error| {
        StorageError::InvalidInput(format!("{field} is not valid JSON: {error}"))
    })?;
    Ok(())
}

fn validate_timestamp(at_ms: i64) -> StorageResult<i64> {
    Timestamp::from_millis(at_ms)
        .map_err(|error| StorageError::InvalidInput(format!("invalid timestamp: {error}")))?;
    Ok(at_ms)
}

fn configure_write_connection(conn: &Connection, config: &StoreConfig) -> StorageResult<()> {
    conn.busy_timeout(Duration::from_millis(config.busy_timeout_ms))?;
    let mode: String = conn.query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))?;
    if !mode.eq_ignore_ascii_case("wal") {
        return Err(StorageError::InvalidInput(format!(
            "cannot enable the WAL journal mode, sqlite reported {mode:?}"
        )));
    }
    conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA synchronous = NORMAL;")?;
    Ok(())
}

fn open_read_only(path: &Path, busy_timeout_ms: u64) -> StorageResult<Connection> {
    let conn = Connection::open_with_flags(
        read_only_uri(path),
        OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(Duration::from_millis(busy_timeout_ms))?;
    conn.execute_batch("PRAGMA query_only = ON;")?;
    Ok(conn)
}

fn read_only_uri(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut escaped = String::with_capacity(raw.len() + 16);
    for character in raw.chars() {
        match character {
            '%' => escaped.push_str("%25"),
            '?' => escaped.push_str("%3F"),
            '#' => escaped.push_str("%23"),
            other => escaped.push(other),
        }
    }
    format!("file:{escaped}?mode=ro")
}

/// Applies the `PRAGMA user_version` migration chain; refuses unknown versions
/// loudly with `unsupported schema version: N`.
fn migrate(conn: &mut Connection) -> StorageResult<u32> {
    let raw: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if raw < 0 {
        return Err(StorageError::UnsupportedSchemaVersion(0));
    }
    let current = u32::try_from(raw).map_err(|_| StorageError::UnsupportedSchemaVersion(u32::MAX))?;

    if current == 0 {
        apply_migrations(conn, 0)?;
        return Ok(schema::SCHEMA_VERSION);
    }
    if !schema::SUPPORTED_SCHEMA_VERSIONS.contains(&current) {
        return Err(StorageError::UnsupportedSchemaVersion(current));
    }
    if current < schema::SCHEMA_VERSION {
        apply_migrations(conn, current)?;
    }
    Ok(current.max(schema::SCHEMA_VERSION))
}

fn apply_migrations(conn: &mut Connection, from: u32) -> StorageResult<()> {
    let tx = conn.transaction()?;
    let mut applied: Vec<u32> = Vec::new();
    for (target, sql) in schema::MIGRATIONS {
        if *target > from {
            tx.execute_batch(sql)?;
            applied.push(*target);
        }
    }
    tx.execute_batch(schema::SEED_META)?;

    let existing: Option<String> = tx
        .query_row(
            "SELECT value FROM meta WHERE key = ?1",
            params![schema::META_MIGRATION_JOURNAL],
            |row| row.get(0),
        )
        .optional()?;
    let mut journal: Vec<serde_json::Value> = existing
        .and_then(|raw| serde_json::from_str::<Vec<serde_json::Value>>(&raw).ok())
        .unwrap_or_default();
    for version in applied {
        journal.push(serde_json::json!({ "version": version }));
    }
    let journal_json = serde_json::to_string(&journal).unwrap_or_else(|_| "[]".to_string());
    tx.execute(
        "INSERT INTO meta (key, value) VALUES (?1, ?2) \
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![schema::META_MIGRATION_JOURNAL, journal_json],
    )?;
    tx.execute(
        "INSERT INTO meta (key, value) VALUES (?1, ?2) \
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![schema::META_SCHEMA_VERSION, schema::SCHEMA_VERSION.to_string()],
    )?;
    tx.execute_batch(&format!(
        "PRAGMA user_version = {};",
        schema::SCHEMA_VERSION
    ))?;
    tx.commit()?;
    Ok(())
}

fn select_current_sql() -> String {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| format!("SELECT {} FROM records WHERE id = ?1", RECORD_COLUMNS.join(", ")))
        .clone()
}

fn upsert_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| {
        let columns = RECORD_COLUMNS.join(", ");
        let placeholders = (1..=RECORD_COLUMNS.len())
            .map(|index| format!("?{index}"))
            .collect::<Vec<_>>()
            .join(", ");
        let assignments = RECORD_COLUMNS
            .iter()
            .filter(|column| **column != "id")
            .map(|column| format!("{column} = excluded.{column}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "INSERT INTO records ({columns}) VALUES ({placeholders}) \
             ON CONFLICT(id) DO UPDATE SET {assignments}"
        )
    })
    .as_str()
}

fn upsert_record(tx: &rusqlite::Transaction<'_>, row: &RecordRow) -> StorageResult<()> {
    tx.execute(upsert_sql(), params_from_iter(row.sql_values()))?;
    Ok(())
}

fn bump_write_counter(tx: &rusqlite::Transaction<'_>) -> StorageResult<()> {
    let updated = tx.execute(
        "UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key = ?1",
        params![schema::META_WRITE_COUNTER],
    )?;
    if updated != 1 {
        return Err(StorageError::Integrity(format!(
            "meta row `{}` is missing",
            schema::META_WRITE_COUNTER
        )));
    }
    Ok(())
}

fn verify_connection(conn: &Connection) -> StorageResult<IntegrityReport> {
    let mut problems: Vec<IntegrityProblem> = Vec::new();

    let version_raw: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    let schema_version = u32::try_from(version_raw.max(0)).unwrap_or(0);
    if version_raw < 0 || !schema::SUPPORTED_SCHEMA_VERSIONS.contains(&schema_version) {
        problems.push(IntegrityProblem {
            record_id: None,
            kind: IntegrityProblemKind::SchemaVersion,
            detail: format!("unsupported schema version: {version_raw}"),
        });
    }

    let mut statement = conn.prepare("PRAGMA integrity_check")?;
    let messages = statement
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<Result<Vec<_>, _>>()?;
    for message in messages {
        if message != "ok" {
            problems.push(IntegrityProblem {
                record_id: None,
                kind: IntegrityProblemKind::CorruptStore,
                detail: message,
            });
        }
    }
    drop(statement);

    let mut statement = conn.prepare("PRAGMA foreign_key_check")?;
    let violations = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<i64>>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, i64>(3)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(statement);
    for (table, rowid, parent, constraint) in violations {
        problems.push(IntegrityProblem {
            record_id: None,
            kind: IntegrityProblemKind::ForeignKey,
            detail: format!(
                "foreign key violation in `{table}` row {rowid:?} referencing `{parent}` \
                 (constraint {constraint})"
            ),
        });
    }

    let write_counter = read_write_counter(conn)?;

    // Current rows: decode, re-validate, fingerprint, history agreement.
    let mut statement = conn.prepare(&format!(
        "SELECT {} FROM records ORDER BY id ASC",
        RECORD_COLUMNS.join(", ")
    ))?;
    let rows = statement
        .query_map([], RecordRow::from_row)?
        .collect::<Result<Vec<_>, _>>()?;
    drop(statement);
    let checked_records = rows.len();

    for row in &rows {
        let record = match row.to_record() {
            Ok(record) => record,
            Err(StorageError::Integrity(detail)) => {
                problems.push(IntegrityProblem {
                    record_id: Some(row.id.clone()),
                    kind: IntegrityProblemKind::CorruptRow,
                    detail: format!("record {} is corrupt: {detail}", row.id),
                });
                continue;
            }
            Err(other) => return Err(other),
        };
        if let Err(error) = record.validate() {
            problems.push(IntegrityProblem {
                record_id: Some(row.id.clone()),
                kind: IntegrityProblemKind::InvalidRecord,
                detail: format!("record {} violates its invariants: {error}", row.id),
            });
        }
        let expected_fingerprint = match codec::record_fingerprint(&record) {
            Ok(fingerprint) => fingerprint,
            Err(error) => {
                problems.push(IntegrityProblem {
                    record_id: Some(row.id.clone()),
                    kind: IntegrityProblemKind::CorruptRow,
                    detail: format!("record {} cannot be fingerprinted: {error}", row.id),
                });
                continue;
            }
        };
        if expected_fingerprint != row.content_fingerprint {
            problems.push(IntegrityProblem {
                record_id: Some(row.id.clone()),
                kind: IntegrityProblemKind::FingerprintMismatch,
                detail: format!(
                    "record {} content fingerprint {} does not match the persisted \
                     content fingerprint {}",
                    row.id, expected_fingerprint, row.content_fingerprint
                ),
            });
        }

        let history: Option<(String, i64)> = conn
            .query_row(
                "SELECT snapshot, content_fingerprint FROM record_history \
                 WHERE record_id = ?1 AND version_no = ?2",
                params![row.id, row.version],
                |history_row| Ok((history_row.get(0)?, history_row.get(1)?)),
            )
            .optional()?;
        match history {
            None => problems.push(IntegrityProblem {
                record_id: Some(row.id.clone()),
                kind: IntegrityProblemKind::MissingHistory,
                detail: format!(
                    "record {} version {} is missing history row",
                    row.id, row.version
                ),
            }),
            Some((snapshot, history_fingerprint)) => match codec::record_from_snapshot(&snapshot) {
                Err(StorageError::Integrity(detail)) => problems.push(IntegrityProblem {
                    record_id: Some(row.id.clone()),
                    kind: IntegrityProblemKind::CorruptRow,
                    detail: format!("record {} history snapshot is corrupt: {detail}", row.id),
                }),
                Err(other) => return Err(other),
                Ok(history_record) => {
                    if history_record != record {
                        problems.push(IntegrityProblem {
                            record_id: Some(row.id.clone()),
                            kind: IntegrityProblemKind::HistoryMismatch,
                            detail: format!(
                                "record {} current row differs from its version {} snapshot",
                                row.id, row.version
                            ),
                        });
                    }
                    if history_fingerprint != row.content_fingerprint {
                        problems.push(IntegrityProblem {
                            record_id: Some(row.id.clone()),
                            kind: IntegrityProblemKind::FingerprintMismatch,
                            detail: format!(
                                "record {} history fingerprint {} differs from the current \
                                 fingerprint {}",
                                row.id, history_fingerprint, row.content_fingerprint
                            ),
                        });
                    }
                }
            },
        }
    }

    // History chain: contiguous versions, strictly increasing record times,
    // decodable snapshots, at most one open version per record.
    let mut statement = conn.prepare(
        "SELECT record_id, version_no, recorded_at_ms, superseded_at_ms, snapshot \
         FROM record_history ORDER BY record_id ASC, version_no ASC",
    )?;
    let history_rows = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, Option<i64>>(3)?,
                row.get::<_, String>(4)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(statement);
    let checked_history_rows = history_rows.len();

    let mut open_versions: BTreeMap<String, usize> = BTreeMap::new();
    let mut previous: Option<(String, i64, i64)> = None;
    for (record_id, version_no, recorded_at_ms, superseded_at_ms, snapshot) in &history_rows {
        let expected_version = match &previous {
            Some((previous_id, previous_version, previous_recorded_at))
                if previous_id == record_id =>
            {
                if recorded_at_ms <= previous_recorded_at {
                    problems.push(IntegrityProblem {
                        record_id: Some(record_id.clone()),
                        kind: IntegrityProblemKind::HistoryMismatch,
                        detail: format!(
                            "record {record_id} version {version_no} is recorded at \
                             {recorded_at_ms} ms, not after {previous_recorded_at} ms"
                        ),
                    });
                }
                previous_version + 1
            }
            _ => 1,
        };
        if *version_no != expected_version {
            problems.push(IntegrityProblem {
                record_id: Some(record_id.clone()),
                kind: IntegrityProblemKind::HistoryMismatch,
                detail: format!(
                    "record {record_id} version chain expected version {expected_version}, \
                     found {version_no}"
                ),
            });
        }
        if let Some(superseded_at_ms) = superseded_at_ms {
            if superseded_at_ms < recorded_at_ms {
                problems.push(IntegrityProblem {
                    record_id: Some(record_id.clone()),
                    kind: IntegrityProblemKind::HistoryMismatch,
                    detail: format!(
                        "record {record_id} version {version_no} is superseded at \
                         {superseded_at_ms} ms before it was recorded at {recorded_at_ms} ms"
                    ),
                });
            }
        } else {
            *open_versions.entry(record_id.clone()).or_insert(0) += 1;
        }
        if let Err(StorageError::Integrity(detail)) = codec::record_from_snapshot(snapshot) {
            problems.push(IntegrityProblem {
                record_id: Some(record_id.clone()),
                kind: IntegrityProblemKind::CorruptRow,
                detail: format!(
                    "record {record_id} version {version_no} snapshot is corrupt: {detail}"
                ),
            });
        }
        previous = Some((record_id.clone(), *version_no, *recorded_at_ms));
    }
    for (record_id, open_count) in open_versions {
        if open_count > 1 {
            problems.push(IntegrityProblem {
                record_id: Some(record_id.clone()),
                kind: IntegrityProblemKind::HistoryMismatch,
                detail: format!(
                    "record {record_id} has {open_count} open versions; at most one is allowed"
                ),
            });
        }
    }

    Ok(IntegrityReport {
        schema_version,
        checked_records,
        checked_history_rows,
        write_counter,
        problems,
    })
}

fn read_write_counter(conn: &Connection) -> StorageResult<u64> {
    let raw: Option<String> = conn
        .query_row(
            "SELECT value FROM meta WHERE key = ?1",
            params![schema::META_WRITE_COUNTER],
            |row| row.get(0),
        )
        .optional()?;
    match raw {
        None => Ok(0),
        Some(raw) => raw.trim().parse::<u64>().map_err(|error| {
            StorageError::Integrity(format!(
                "meta row `{}` is not a counter: {error}",
                schema::META_WRITE_COUNTER
            ))
        }),
    }
}

fn summarize_problems(problems: &[IntegrityProblem]) -> String {
    let first = problems
        .first()
        .map(|problem| match &problem.record_id {
            Some(record_id) => format!(
                "{} (record {record_id}): {}",
                problem.kind.as_str(),
                problem.detail
            ),
            None => format!("{}: {}", problem.kind.as_str(), problem.detail),
        })
        .unwrap_or_default();
    format!(
        "{} integrity problem(s) found; first: {first}",
        problems.len()
    )
}

static TEMP_SERIAL: AtomicU64 = AtomicU64::new(0);

fn temp_sibling(dest: &Path) -> PathBuf {
    let serial = TEMP_SERIAL.fetch_add(1, Ordering::Relaxed);
    let name = dest
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "rhizoma.sqlite3".to_string());
    let temp_name = format!(".{name}.tmp-{}-{serial}", std::process::id());
    match dest.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(temp_name),
        _ => PathBuf::from(temp_name),
    }
}

fn sidecar_path(path: &Path, suffix: &str) -> PathBuf {
    let mut raw = path.as_os_str().to_os_string();
    raw.push(suffix);
    PathBuf::from(raw)
}

fn remove_file_if_exists(path: &Path) -> StorageResult<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(StorageError::Io(error)),
    }
}

fn sync_file(path: &Path) -> StorageResult<()> {
    let file = fs::OpenOptions::new().write(true).open(path)?;
    file.sync_all()?;
    Ok(())
}
