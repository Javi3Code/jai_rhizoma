//! The canonical SQLite store (ADR-006): one database file, one writer actor
//! thread owning the write connection, a bounded pool of read-only WAL
//! connections, bi-temporal version rows (ADR-005) and online maintenance
//! (verify, backup, restore, compact).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use rhizoma_domain::{
    AgentId, MemoryId, MemoryRecord, MemoryStatus, RecordQuery, Scope, ScopeAction, Timestamp,
};
use rusqlite::types::Value;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params, params_from_iter};
use serde::{Deserialize, Serialize};
use thiserror::Error;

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

/// One registered agent identity, as stored in the additive `agents` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AgentRow {
    /// Stable agent identifier (an [`AgentId`] token).
    pub id: String,
    /// When the agent was registered, in Unix milliseconds.
    pub created_at_ms: i64,
}

/// One workspace, as stored in the additive `workspaces` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WorkspaceRow {
    /// Workspace identifier token.
    pub id: String,
    /// When the workspace was created, in Unix milliseconds.
    pub created_at_ms: i64,
}

/// One explicit share grant, as stored in the additive `shares` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ShareRow {
    /// Record the grant applies to.
    pub record_id: String,
    /// Agent the grant is issued to.
    pub grantee: String,
    /// Closed permission name (`read`, `write`, `share`, `admin`).
    pub permission: String,
    /// Agent that issued the grant.
    pub granted_by: String,
    /// When the grant was issued, in Unix milliseconds.
    pub granted_at_ms: i64,
}

/// One persisted import run row, as stored in the additive `import_runs`
/// resume journal (FASE 9 T1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportRunRow {
    /// Deterministic run id derived from the policy version and source digest.
    pub run_id: String,
    /// Policy version the mapping was produced with.
    pub policy_version: u32,
    /// Combined source digest of the run.
    pub source_fingerprint: String,
    /// Number of rows committed per checkpointed batch.
    pub batch_size: usize,
    /// Backup path taken before the first write, when one was configured.
    pub backup_path: Option<String>,
    /// JSON array with the per-source cursor (`committed_rows` / `rows_total`).
    pub cursor_json: String,
    /// JSON object with the run totals (`imported`/`transformed`/`rejected`/...).
    pub counts_json: String,
    /// True when the run completed every source and passed verify.
    pub completed: bool,
    /// Number of committed checkpointed batches.
    pub committed_batches: u64,
    /// Full resumable journal state (JSON), owned by the import pipeline.
    pub state_json: String,
}

/// One derived-index metadata record (`IndexMeta`, ADR-007) returned by a
/// rebuild: the fingerprint stamp of the canonical data it was built from and
/// its build duration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexMeta {
    /// Stable index family label (`canonical_sqlite_indexes`).
    pub kind: String,
    /// Layout/version stamp of the derived index.
    pub index_version: u32,
    /// Canonical store fingerprint (the O(1) write counter) stamped after the
    /// rebuild.
    pub source_fingerprint: String,
    /// Measured build duration in milliseconds.
    pub build_duration_ms: u64,
    /// Always true: every derived index is disposable and rebuildable.
    pub rebuildable: bool,
}

/// One audited cross-agent envelope, as stored in the additive `envelope_audit` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EnvelopeAuditRow {
    /// Stable audit identifier of the envelope.
    pub audit_id: String,
    /// Sending agent id.
    pub sender: String,
    /// Receiving agent id.
    pub receiver: String,
    /// Closed envelope action (e.g. `share`, `transfer`).
    pub action: String,
    /// JSON payload of the envelope.
    pub payload_json: String,
    /// JSON provenance chain of the envelope.
    pub provenance_json: String,
    /// When the envelope was created, in Unix milliseconds.
    pub created_at_ms: i64,
}

/// The closed multi-agent permission vocabulary (ADR-011 `Permission`).
///
/// A grant is cumulative: `Admin` covers every action, `Share` covers `Share`
/// and everything below it, `Write` covers write and read, and `Read` covers
/// only reading. The ranking is the documented permission lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharePermission {
    /// Read access.
    Read,
    /// Read and write access.
    Write,
    /// Read, write and share-grant management.
    Share,
    /// Every action, including destructive administration.
    Admin,
}

impl SharePermission {
    /// Every permission, in ascending privilege order.
    pub const ALL: [Self; 4] = [Self::Read, Self::Write, Self::Share, Self::Admin];

    /// Closed serialized name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::Share => "share",
            Self::Admin => "admin",
        }
    }

    /// Parses a closed permission name; an unknown name is `None`.
    pub fn parse(raw: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|permission| permission.as_str() == raw)
    }

    /// The rank of the permission in the cumulative lattice (`read` = 1 .. `admin` = 4).
    pub fn rank(self) -> u8 {
        match self {
            Self::Read => 1,
            Self::Write => 2,
            Self::Share => 3,
            Self::Admin => 4,
        }
    }

    /// The minimum permission a [`ScopeAction`] requires.
    pub fn required_for(action: ScopeAction) -> Self {
        match action {
            ScopeAction::Read => Self::Read,
            ScopeAction::Write => Self::Write,
            ScopeAction::Share => Self::Share,
            ScopeAction::Admin => Self::Admin,
        }
    }

    /// Whether this grant covers `action` under the cumulative lattice.
    pub fn covers(self, action: ScopeAction) -> bool {
        self.rank() >= Self::required_for(action).rank()
    }
}

/// One storage-layer authorization decision for a record and an action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessDecision {
    /// The agent may perform the action.
    Allowed,
    /// The agent may not perform the action; the closed action name is carried.
    Denied {
        /// Closed action name (`read`, `write`, `share`, `admin`).
        action: &'static str,
    },
}

/// Typed error of the storage-layer authorization path.
///
/// The denial message matches [`rhizoma_domain::DomainError::ScopeDenied`]
/// head for head, so every surface reports the same closed vocabulary.
#[derive(Debug, Error)]
pub enum AccessError {
    /// The acting agent is not permitted to perform the requested action.
    #[error("scope denied: agent {agent} may not {action}")]
    Denied {
        /// The agent that was denied.
        agent: String,
        /// The denied action.
        action: &'static str,
    },
    /// Any store failure of the authorized path.
    #[error(transparent)]
    Storage(#[from] StorageError),
}

impl From<rusqlite::Error> for AccessError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Storage(StorageError::from(error))
    }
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
    page_pending: Arc<AtomicBool>,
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
            page_pending: Arc::new(AtomicBool::new(false)),
            join: Mutex::new(Some(join)),
        })
    }

    // At most one outstanding page per writer. A failed page never changes
    // search results: the next stale lookup can resume the last checkpoint.
    fn request_page(&self) {
        if self.page_pending.swap(true, Ordering::AcqRel) {
            return;
        }
        let pending = Arc::clone(&self.page_pending);
        let job: Job = Box::new(move |conn, _| {
            let _ = crate::lexical::advance(conn);
            pending.store(false, Ordering::Release);
        });
        let sender = self.sender.lock().unwrap_or_else(|e| e.into_inner());
        if !sender.as_ref().is_some_and(|s| s.send(job).is_ok()) {
            self.page_pending.store(false, Ordering::Release);
        }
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
    // Fields drop in declaration order. The writer must close last so SQLite
    // can checkpoint and retire the WAL when no other handle is using it.
    readers: ReadPool,
    writer: WriterHandle,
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

        // Verify current rows and history in one read snapshot. Release it
        // before any index work so each page starts with a fresh view.
        let report = {
            let tx = conn.transaction()?;
            verify_connection(&tx)?
        };
        if !report.is_clean() {
            return Err(StorageError::Integrity(summarize_problems(
                &report.problems,
            )));
        }

        crate::lexical::ensure(&mut conn)?;
        crate::lexical::catch_up(&mut conn, report.checked_records);
        let readers = ReadPool::new(&path, config.read_pool_size, config.busy_timeout_ms)?;
        // Another handle can commit between rebuild pages. Initialize from
        // the reader's current snapshot, not the pre-rebuild integrity report.
        let write_counter = Arc::new(AtomicU64::new(readers.with_conn(read_write_counter)?));
        let writer = WriterHandle::spawn(conn, Arc::clone(&write_counter))?;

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
        let record = record.clone();
        self.writer
            .run(move |conn, counter| put_record(conn, counter, &record))
    }

    /// Persists a batch of records inside **one** transaction: either every
    /// record is written or none is (batched transactional migration write).
    /// Returns the number of records written.
    pub fn put_batch(&self, records: &[MemoryRecord]) -> StorageResult<usize> {
        let records = records.to_vec();
        let written = records.len();
        self.writer.run(move |conn, counter| {
            if records.is_empty() {
                return Ok(0);
            }
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            for record in &records {
                put_record_in_tx(&tx, record)?;
            }
            tx.commit()?;
            counter.fetch_add(written as u64, Ordering::SeqCst);
            Ok(written)
        })
    }

    /// Loads a record: the current row when `as_of_ms` is `None`, or the version
    /// that was the known state at `as_of_ms` on the record-time axis (ADR-005).
    pub fn get(&self, id: &MemoryId, as_of_ms: Option<i64>) -> StorageResult<Option<MemoryRecord>> {
        let record_id = id.as_str().to_string();
        self.readers.with_conn(move |conn| match as_of_ms {
            None => {
                let row = conn
                    .query_row(
                        &select_current_sql(),
                        params![record_id],
                        RecordRow::from_row,
                    )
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

    /// Rebuilds the derived SQLite indexes from the canonical rows (`REINDEX`)
    /// and returns their [`IndexMeta`] stamp. The write counter (and therefore
    /// the canonical content fingerprint) is unchanged: indexes are disposable
    /// derived data (ADR-007).
    pub fn rebuild_indexes(&self) -> StorageResult<IndexMeta> {
        let started = std::time::Instant::now();
        let fingerprint = self.writer.run(|conn, _| {
            conn.execute_batch("REINDEX")?;
            read_write_counter(conn)
        })?;
        let build_duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(IndexMeta {
            kind: "canonical_sqlite_indexes".to_string(),
            index_version: 1,
            source_fingerprint: fingerprint.to_string(),
            build_duration_ms,
            rebuildable: true,
        })
    }

    /// Persists one import-run resume journal row in the additive `import_runs`
    /// table (upsert by `run_id`, idempotent).
    pub fn save_import_run(&self, row: &ImportRunRow) -> StorageResult<()> {
        validate_sync_token(&row.run_id, "import_runs.run_id")?;
        validate_json_text(&row.cursor_json, "import_runs.cursor_json")?;
        validate_json_text(&row.counts_json, "import_runs.counts_json")?;
        validate_json_text(&row.state_json, "import_runs.state_json")?;
        let row = row.clone();
        self.writer.run(move |conn, _| {
            conn.execute(
                "INSERT INTO import_runs \
                 (run_id, policy_version, source_fingerprint, batch_size, backup_path, \
                  cursor_json, counts_json, completed, committed_batches, state_json) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) \
                 ON CONFLICT(run_id) DO UPDATE SET \
                  policy_version = excluded.policy_version, \
                  source_fingerprint = excluded.source_fingerprint, \
                  batch_size = excluded.batch_size, \
                  backup_path = excluded.backup_path, \
                  cursor_json = excluded.cursor_json, \
                  counts_json = excluded.counts_json, \
                  completed = excluded.completed, \
                  committed_batches = excluded.committed_batches, \
                  state_json = excluded.state_json",
                params![
                    row.run_id,
                    i64::from(row.policy_version),
                    row.source_fingerprint,
                    row.batch_size as i64,
                    row.backup_path,
                    row.cursor_json,
                    row.counts_json,
                    row.completed as i64,
                    row.committed_batches as i64,
                    row.state_json,
                ],
            )?;
            Ok(())
        })
    }

    /// One persisted import run by id, or `None` when unknown.
    pub fn import_run(&self, run_id: &str) -> StorageResult<Option<ImportRunRow>> {
        validate_sync_token(run_id, "import_runs.run_id")?;
        let run_id = run_id.to_string();
        self.readers.with_conn(move |conn| {
            conn.query_row(
                "SELECT run_id, policy_version, source_fingerprint, batch_size, backup_path, \
                 cursor_json, counts_json, completed, committed_batches, state_json \
                 FROM import_runs WHERE run_id = ?1",
                params![run_id],
                import_run_from_row,
            )
            .optional()
            .map_err(StorageError::from)
        })
    }

    /// Every persisted import run, ordered by `run_id`.
    pub fn import_runs(&self) -> StorageResult<Vec<ImportRunRow>> {
        self.readers.with_conn(|conn| {
            let mut statement = conn.prepare(
                "SELECT run_id, policy_version, source_fingerprint, batch_size, backup_path, \
                 cursor_json, counts_json, completed, committed_batches, state_json \
                 FROM import_runs ORDER BY run_id ASC",
            )?;
            statement
                .query_map([], import_run_from_row)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(StorageError::from)
        })
    }

    /// Reads import runs in insertion order from a closed, stable snapshot.
    /// Even a read-only SQLite connection may write to an existing WAL index.
    /// Refuse sidecars rather than touching them or ignoring uncheckpointed data.
    pub fn read_import_runs_read_only(path: &Path) -> StorageResult<Vec<ImportRunRow>> {
        if !path.is_file() {
            return Err(StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("store file does not exist: {}", path.display()),
            )));
        }
        let path = path.canonicalize()?;
        let journal = sidecar_path(&path, "-journal").try_exists()?;
        let wal = sidecar_path(&path, "-wal").try_exists()?;
        let shm = sidecar_path(&path, "-shm").try_exists()?;
        let reason = match (journal, wal, shm) {
            (true, _, _) => "active rollback journal",
            (_, true, false) => "WAL without its -shm index",
            (_, true, true) => "WAL and shared-memory index",
            (_, false, true) => "shared-memory index without a WAL",
            _ => return query_import_runs(&open_immutable(&path)?),
        };
        Err(StorageError::InvalidInput(format!(
            "the store carries a {reason}; drift requires a closed snapshot"
        )))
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
            close_version_on(conn, counter, &record_id, at.millis(), status, kind)
        })
    }

    /// Inspect canonical integrity and lexical readiness without opening a
    /// writer, creating derived tables, or advancing a rebuild.
    pub fn diagnose(path: &Path) -> StorageResult<(IntegrityReport, crate::LexicalHealth)> {
        let path = path.canonicalize()?;
        let inspect = |conn: Connection| -> StorageResult<_> {
            let tx = conn.unchecked_transaction()?;
            Ok((verify_connection(&tx)?, crate::lexical::health(&tx)))
        };
        // SQLite mode=ro can leave WAL/SHM files on a cleanly closed store.
        // Discard the optimistic report if a writer was observed during it.
        let closed_stamp = || -> io::Result<_> {
            let meta = fs::metadata(&path)?;
            for suffix in ["-wal", "-shm", "-journal"] {
                if sidecar_path(&path, suffix).try_exists()? {
                    return Ok(None);
                }
            }
            Ok(Some((meta.len(), meta.modified()?)))
        };
        if let Some(before) = closed_stamp()? {
            let result = inspect(open_immutable(&path)?);
            if closed_stamp()? == Some(before) {
                return result;
            }
        }
        inspect(open_read_only(
            &path,
            StoreConfig::default().busy_timeout_ms,
        )?)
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
        let version_raw: i64 =
            source_conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        let version = u32::try_from(version_raw).unwrap_or(0);
        if version_raw <= 0 || !schema::SUPPORTED_SCHEMA_VERSIONS.contains(&version) {
            return Err(StorageError::UnsupportedSchemaVersion(version));
        }
        let report = verify_connection(&source_conn)?;
        drop(source_conn);
        if !report.is_clean() {
            return Err(StorageError::Integrity(summarize_problems(
                &report.problems,
            )));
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
        let row = OplogRow {
            actor: actor.to_owned(),
            counter,
            at_ms,
            seen_json: seen_json.to_owned(),
            payload_json: payload_json.to_owned(),
        };
        self.writer.run(move |conn, _| insert_sync_row(conn, &row))
    }

    /// Commit remote operations and the final conflict projection for each
    /// touched (record, field) together. None clears a resolved conflict.
    pub fn commit_sync_batch(
        &self,
        rows: Vec<OplogRow>,
        projections: Vec<(String, String, Option<String>, i64)>,
    ) -> StorageResult<()> {
        self.writer.run(move |conn, _| {
            let tx = conn.transaction()?;
            for row in &rows { insert_sync_row(&tx, row)?; }
            for (record_id, field, versions, at) in projections {
                validate_sync_token(&record_id, "conflicts.record_id")?;
                validate_sync_token(&field, "conflicts.field")?;
                validate_timestamp(at)?;
                if let Some(json) = versions {
                    serde_json::from_str::<Vec<serde_json::Value>>(&json).map_err(|error| StorageError::InvalidInput(format!("conflicts.versions must be a JSON array: {error}")))?;
                    tx.execute("INSERT INTO conflicts (record_id, field, versions, recorded_at_ms) VALUES (?1, ?2, ?3, ?4) ON CONFLICT(record_id, field) DO UPDATE SET versions = excluded.versions, recorded_at_ms = excluded.recorded_at_ms",params![record_id,field,json,at])?;
                } else {
                    tx.execute("DELETE FROM conflicts WHERE record_id = ?1 AND field = ?2",params![record_id,field])?;
                }
            }
            tx.commit()?;
            Ok(())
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
            usize::try_from(count)
                .map_err(|_| StorageError::Integrity(format!("oplog row count {count} is invalid")))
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
            StorageError::InvalidInput(format!("conflicts.versions must be a JSON array: {error}"))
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
            schema::META_SCHEMA_VERSION
                | schema::META_WRITE_COUNTER
                | schema::META_MIGRATION_JOURNAL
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

    // ---- Additive multi-agent persistence (FASE 7 T3, ADR-011) ----

    /// Registers an agent identity in the additive `agents` table. Returns
    /// `false` when the agent was already registered (idempotent).
    pub fn register_agent(&self, agent: &AgentId, at_ms: i64) -> StorageResult<bool> {
        let id = agent.as_str().to_string();
        validate_sync_token(&id, "agents.id")?;
        validate_timestamp(at_ms)?;
        self.writer.run(move |conn, _| {
            let changes = conn.execute(
                "INSERT INTO agents (id, created_at_ms) VALUES (?1, ?2) \
                 ON CONFLICT(id) DO NOTHING",
                params![id, at_ms],
            )?;
            Ok(changes > 0)
        })
    }

    /// Every registered agent, ordered by id.
    pub fn agents(&self) -> StorageResult<Vec<AgentRow>> {
        self.readers.with_conn(|conn| {
            let mut statement =
                conn.prepare("SELECT id, created_at_ms FROM agents ORDER BY id ASC")?;
            statement
                .query_map([], |row| {
                    Ok(AgentRow {
                        id: row.get(0)?,
                        created_at_ms: row.get(1)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()
                .map_err(StorageError::from)
        })
    }

    /// One registered agent by id, or `None` when unknown.
    pub fn agent(&self, id: &str) -> StorageResult<Option<AgentRow>> {
        validate_sync_token(id, "agents.id")?;
        let id = id.to_string();
        self.readers.with_conn(move |conn| {
            conn.query_row(
                "SELECT id, created_at_ms FROM agents WHERE id = ?1",
                params![id],
                |row| {
                    Ok(AgentRow {
                        id: row.get(0)?,
                        created_at_ms: row.get(1)?,
                    })
                },
            )
            .optional()
            .map_err(StorageError::from)
        })
    }

    /// Creates a workspace in the additive `workspaces` table. Returns `false`
    /// when the workspace already existed (idempotent).
    pub fn create_workspace(&self, workspace_id: &str, at_ms: i64) -> StorageResult<bool> {
        validate_sync_token(workspace_id, "workspaces.id")?;
        validate_timestamp(at_ms)?;
        let workspace_id = workspace_id.to_string();
        self.writer.run(move |conn, _| {
            let changes = conn.execute(
                "INSERT INTO workspaces (id, created_at_ms) VALUES (?1, ?2) \
                 ON CONFLICT(id) DO NOTHING",
                params![workspace_id, at_ms],
            )?;
            Ok(changes > 0)
        })
    }

    /// Every workspace, ordered by id.
    pub fn workspaces(&self) -> StorageResult<Vec<WorkspaceRow>> {
        self.readers.with_conn(|conn| {
            let mut statement =
                conn.prepare("SELECT id, created_at_ms FROM workspaces ORDER BY id ASC")?;
            statement
                .query_map([], |row| {
                    Ok(WorkspaceRow {
                        id: row.get(0)?,
                        created_at_ms: row.get(1)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()
                .map_err(StorageError::from)
        })
    }

    /// One workspace by id, or `None` when unknown.
    pub fn workspace(&self, id: &str) -> StorageResult<Option<WorkspaceRow>> {
        validate_sync_token(id, "workspaces.id")?;
        let id = id.to_string();
        self.readers.with_conn(move |conn| {
            conn.query_row(
                "SELECT id, created_at_ms FROM workspaces WHERE id = ?1",
                params![id],
                |row| {
                    Ok(WorkspaceRow {
                        id: row.get(0)?,
                        created_at_ms: row.get(1)?,
                    })
                },
            )
            .optional()
            .map_err(StorageError::from)
        })
    }

    /// Adds a registered agent to an existing workspace (idempotent).
    pub fn add_workspace_member(
        &self,
        workspace_id: &str,
        agent: &AgentId,
        at_ms: i64,
    ) -> StorageResult<bool> {
        validate_sync_token(workspace_id, "workspaces.id")?;
        validate_sync_token(agent.as_str(), "agents.id")?;
        validate_timestamp(at_ms)?;
        let workspace_id = workspace_id.to_string();
        let agent_id = agent.as_str().to_string();
        self.writer.run(move |conn, _| {
            require_row(conn, "workspaces", "id", &workspace_id, "workspace")?;
            require_row(conn, "agents", "id", &agent_id, "agent")?;
            let changes = conn.execute(
                "INSERT INTO workspace_members (workspace_id, agent_id, added_at_ms) \
                 VALUES (?1, ?2, ?3) ON CONFLICT(workspace_id, agent_id) DO NOTHING",
                params![workspace_id, agent_id, at_ms],
            )?;
            Ok(changes > 0)
        })
    }

    /// Member agent ids of one workspace, ordered by id.
    pub fn workspace_members(&self, workspace_id: &str) -> StorageResult<Vec<String>> {
        validate_sync_token(workspace_id, "workspaces.id")?;
        let workspace_id = workspace_id.to_string();
        self.readers.with_conn(move |conn| {
            let mut statement = conn.prepare(
                "SELECT agent_id FROM workspace_members WHERE workspace_id = ?1 \
                 ORDER BY agent_id ASC",
            )?;
            statement
                .query_map(params![workspace_id], |row| row.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(StorageError::from)
        })
    }

    /// Assigns an existing record to an existing workspace (idempotent).
    pub fn assign_record_to_workspace(
        &self,
        workspace_id: &str,
        record_id: &str,
        at_ms: i64,
    ) -> StorageResult<bool> {
        validate_sync_token(workspace_id, "workspaces.id")?;
        validate_sync_token(record_id, "workspace_records.record_id")?;
        validate_timestamp(at_ms)?;
        let workspace_id = workspace_id.to_string();
        let record_id = record_id.to_string();
        self.writer.run(move |conn, _| {
            require_row(conn, "workspaces", "id", &workspace_id, "workspace")?;
            require_row(conn, "records", "id", &record_id, "record")?;
            let changes = conn.execute(
                "INSERT INTO workspace_records (workspace_id, record_id, assigned_at_ms) \
                 VALUES (?1, ?2, ?3) ON CONFLICT(workspace_id, record_id) DO NOTHING",
                params![workspace_id, record_id, at_ms],
            )?;
            Ok(changes > 0)
        })
    }

    /// Record ids assigned to one workspace, ordered by id.
    pub fn workspace_records(&self, workspace_id: &str) -> StorageResult<Vec<String>> {
        validate_sync_token(workspace_id, "workspaces.id")?;
        let workspace_id = workspace_id.to_string();
        self.readers.with_conn(move |conn| {
            let mut statement = conn.prepare(
                "SELECT record_id FROM workspace_records WHERE workspace_id = ?1 \
                 ORDER BY record_id ASC",
            )?;
            statement
                .query_map(params![workspace_id], |row| row.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(StorageError::from)
        })
    }

    /// Removes one record assignment from a workspace (used when a transfer
    /// moves a record to another workspace). Returns whether a row was removed.
    pub fn remove_record_from_workspace(
        &self,
        workspace_id: &str,
        record_id: &str,
    ) -> StorageResult<bool> {
        validate_sync_token(workspace_id, "workspaces.id")?;
        validate_sync_token(record_id, "workspace_records.record_id")?;
        let workspace_id = workspace_id.to_string();
        let record_id = record_id.to_string();
        self.writer.run(move |conn, _| {
            let changes = conn.execute(
                "DELETE FROM workspace_records WHERE workspace_id = ?1 AND record_id = ?2",
                params![workspace_id, record_id],
            )?;
            Ok(changes > 0)
        })
    }

    /// Issues an explicit share grant on an existing record to a registered
    /// agent. The granting agent must hold the `Share` permission on the record
    /// (baseline scope predicate or an existing `share`/`admin` grant).
    ///
    /// Returns `true` when the grant row was inserted and `false` when the
    /// identical grant already existed (idempotent).
    pub fn grant_share(
        &self,
        record_id: &str,
        grantee: &AgentId,
        permission: SharePermission,
        granted_by: &AgentId,
        at_ms: i64,
    ) -> Result<bool, AccessError> {
        validate_sync_token(record_id, "shares.record_id").map_err(AccessError::Storage)?;
        validate_timestamp(at_ms).map_err(AccessError::Storage)?;
        let record_id = record_id.to_string();
        let grantee_raw = grantee.as_str().to_string();
        let granted_by_raw = granted_by.as_str().to_string();
        let actor = granted_by.clone();
        self.writer.run(move |conn, _| {
            Ok(grant_share_on(
                conn,
                &record_id,
                &grantee_raw,
                permission,
                &granted_by_raw,
                &actor,
                at_ms,
            ))
        })?
    }

    /// Revokes one explicit share grant. The revoking agent must hold the
    /// `Share` permission on the record. Returns whether a grant row was removed.
    pub fn revoke_share(
        &self,
        record_id: &str,
        grantee: &AgentId,
        permission: SharePermission,
        revoked_by: &AgentId,
    ) -> Result<bool, AccessError> {
        validate_sync_token(record_id, "shares.record_id").map_err(AccessError::Storage)?;
        let record_id = record_id.to_string();
        let grantee_raw = grantee.as_str().to_string();
        let actor = revoked_by.clone();
        self.writer.run(move |conn, _| {
            Ok(revoke_share_on(
                conn,
                &record_id,
                &grantee_raw,
                permission,
                &actor,
            ))
        })?
    }

    /// Explicit share grants, ordered by `(record_id, grantee, permission)`,
    /// optionally filtered by `record_id`.
    pub fn shares(&self, record_id: Option<&str>) -> StorageResult<Vec<ShareRow>> {
        if let Some(raw) = record_id {
            validate_sync_token(raw, "shares.record_id")?;
        }
        let filter = record_id.map(str::to_string);
        self.readers.with_conn(move |conn| {
            let mapper = |row: &rusqlite::Row<'_>| {
                Ok(ShareRow {
                    record_id: row.get(0)?,
                    grantee: row.get(1)?,
                    permission: row.get(2)?,
                    granted_by: row.get(3)?,
                    granted_at_ms: row.get(4)?,
                })
            };
            match filter {
                Some(record_id) => {
                    let mut statement = conn.prepare(
                        "SELECT record_id, grantee, permission, granted_by, granted_at_ms \
                         FROM shares WHERE record_id = ?1 \
                         ORDER BY record_id ASC, grantee ASC, permission ASC",
                    )?;
                    statement
                        .query_map(params![record_id], mapper)?
                        .collect::<Result<Vec<_>, _>>()
                }
                None => {
                    let mut statement = conn.prepare(
                        "SELECT record_id, grantee, permission, granted_by, granted_at_ms \
                         FROM shares ORDER BY record_id ASC, grantee ASC, permission ASC",
                    )?;
                    statement
                        .query_map([], mapper)?
                        .collect::<Result<Vec<_>, _>>()
                }
            }
            .map_err(StorageError::from)
        })
    }

    /// The storage-layer authorization decision for one record and one action:
    /// the baseline scope predicate widened only by explicit share grants.
    /// Returns `None` when the record does not exist.
    pub fn authorize_action(
        &self,
        agent: &AgentId,
        record_id: &str,
        action: ScopeAction,
    ) -> StorageResult<Option<AccessDecision>> {
        validate_sync_token(record_id, "records.id")?;
        let record_id = record_id.to_string();
        let agent = agent.clone();
        self.readers
            .with_conn(move |conn| authorize_on_conn(conn, &agent, &record_id, action))
    }

    /// Reads a record only when the acting agent is authorized (visibility x
    /// explicit share grants) — the predicate runs in the SQL query itself, so
    /// an unauthorized record is indistinguishable from a missing one.
    pub fn get_authorized(
        &self,
        agent: &AgentId,
        id: &MemoryId,
        as_of_ms: Option<i64>,
    ) -> StorageResult<Option<MemoryRecord>> {
        let record_id = id.as_str().to_string();
        let agent_raw = agent.as_str().to_string();
        self.readers.with_conn(move |conn| match as_of_ms {
            None => {
                let row = conn
                    .query_row(
                        &select_authorized_current_sql(),
                        params![record_id, agent_raw],
                        RecordRow::from_row,
                    )
                    .optional()?;
                match row {
                    None => Ok(None),
                    Some(row) => Ok(Some(row.to_record()?)),
                }
            }
            Some(at_ms) => read_history_authorized(conn, &record_id, &agent_raw, at_ms),
        })
    }

    /// Local candidate superset for the ordinary keyword provider. As with
    /// unscoped list(), callers must apply their own visibility and scoring.
    /// No query, tokenless input or stale postings select all rows.
    pub fn lexical_candidates(&self, query: Option<&str>) -> StorageResult<Vec<MemoryRecord>> {
        let mut records = Vec::new();
        self.visit_candidates(None, query, |row| records.push(row))?;
        Ok(records)
    }

    /// Visit possible content matches under the same authorization as expanded search.
    /// Score and filter the returned superset before use. Do not reenter the store.
    pub fn visit_lexical_search_records(
        &self,
        agent: &AgentId,
        scope: Option<&Scope>,
        query: &str,
        visit: impl FnMut(MemoryRecord),
    ) -> StorageResult<()> {
        self.visit_candidates(Some((agent, scope)), Some(query), visit)
    }

    /// Visit authorized search rows in one SQLite snapshot, without collecting
    /// or sorting the store. Scope is an additional exact filter, not a grant.
    /// The callback holds a reader: do not reenter the store or run inference.
    /// On error discard any previously visited rows.
    pub fn visit_search_records(
        &self,
        agent: &AgentId,
        scope: Option<&Scope>,
        visit: impl FnMut(MemoryRecord),
    ) -> StorageResult<()> {
        self.visit_candidates(Some((agent, scope)), None, visit)
    }

    fn visit_candidates(
        &self,
        authorized: Option<(&AgentId, Option<&Scope>)>,
        query: Option<&str>,
        mut visit: impl FnMut(MemoryRecord),
    ) -> StorageResult<()> {
        self.readers.with_conn(|conn| {
            let tx = conn.unchecked_transaction()?;
            let mut sql = format!(
                "SELECT {} FROM records r WHERE 1",
                RECORD_COLUMNS.join(", ")
            );
            let mut bindings = Vec::new();
            if let Some((agent, scope)) = authorized {
                let scope = scope
                    .map(serde_json::to_string)
                    .transpose()
                    .map_err(|error| StorageError::InvalidInput(error.to_string()))?;
                sql.push_str(" AND r.status NOT IN (?2, ?3) AND (?4 IS NULL OR r.scope = ?4) AND ");
                sql.push_str(&authorized_predicate(1, "r"));
                bindings.extend([
                    Value::Text(agent.as_str().to_owned()),
                    Value::Text(MemoryStatus::Purged.as_str().to_owned()),
                    Value::Text(MemoryStatus::Quarantined.as_str().to_owned()),
                    scope.map_or(Value::Null, Value::Text),
                ]);
            }
            if let Some(terms) = crate::lexical::filter(query) {
                // Check the marker in the same snapshot as the result set.
                // Never narrow this read with another transaction's new page.
                if crate::lexical::current(&tx).unwrap_or(false) {
                    sql.push_str(" AND ");
                    sql.push_str(crate::lexical::MATCH_IDS);
                    bindings.push(Value::Text(terms));
                } else {
                    self.writer.request_page();
                }
            }
            let mut statement = tx.prepare_cached(&sql)?;
            let mut rows = statement.query(params_from_iter(bindings))?;
            while let Some(row) = rows.next()? {
                visit(RecordRow::from_row(row)?.to_record()?);
            }
            Ok(())
        })
    }

    /// Lists records matching the query whose visibility (or explicit share
    /// grant) authorizes the acting agent; the visibility x permission filter
    /// runs in the SQL query itself. Order is `(created_at_ms, id)` and the
    /// limit is applied after filtering.
    pub fn list_authorized(
        &self,
        agent: &AgentId,
        query: &RecordQuery,
    ) -> StorageResult<Vec<MemoryRecord>> {
        let query = query.clone();
        let agent_raw = agent.as_str().to_string();
        self.readers.with_conn(move |conn| {
            let prefixed: Vec<String> = RECORD_COLUMNS
                .iter()
                .map(|column| format!("r.{column}"))
                .collect();
            let mut sql = format!("SELECT {} FROM records r", prefixed.join(", "));
            let mut clauses: Vec<String> = Vec::new();
            let mut bindings: Vec<Value> = Vec::new();

            if !query.kinds.is_empty() {
                let placeholders = (0..query.kinds.len())
                    .map(|offset| format!("?{}", bindings.len() + offset + 1))
                    .collect::<Vec<_>>()
                    .join(", ");
                clauses.push(format!("r.kind IN ({placeholders})"));
                for kind in &query.kinds {
                    bindings.push(Value::Text(kind.as_str().to_string()));
                }
            }
            if let Some(status) = query.status {
                clauses.push(format!("r.status = ?{}", bindings.len() + 1));
                bindings.push(Value::Text(status.as_str().to_string()));
            }
            let agent_placeholder = bindings.len() + 1;
            clauses.push(authorized_predicate(agent_placeholder, "r"));
            bindings.push(Value::Text(agent_raw));
            sql.push_str(" WHERE ");
            sql.push_str(&clauses.join(" AND "));
            sql.push_str(" ORDER BY r.created_at_ms ASC, r.id ASC");

            let mut statement = conn.prepare(&sql)?;
            let rows = statement
                .query_map(params_from_iter(bindings), RecordRow::from_row)?
                .collect::<Result<Vec<_>, _>>()?;
            let mut records = Vec::with_capacity(rows.len());
            for row in rows {
                records.push(row.to_record()?);
            }
            if let Some(limit) = query.limit {
                records.truncate(limit);
            }
            Ok(records)
        })
    }

    /// Authorized record write: the acting agent must be permitted to perform
    /// `action` on the existing record (baseline scope or an explicit share
    /// grant), or — for a brand-new record — to write the record's own scope and
    /// own the record. Authorization and the version append run on the single
    /// writer connection, so no other write can interleave.
    pub fn put_authorized(
        &self,
        agent: &AgentId,
        record: &MemoryRecord,
        action: ScopeAction,
    ) -> Result<(), AccessError> {
        record.validate().map_err(|error| {
            AccessError::Storage(StorageError::InvalidInput(format!(
                "invalid record: {error}"
            )))
        })?;
        let record = record.clone();
        let actor = agent.clone();
        self.writer.run(move |conn, counter| {
            Ok(put_authorized_on(conn, counter, &actor, &record, action))
        })?
    }

    /// Authorized logical delete: the acting agent must hold the `Admin`
    /// permission on the record (baseline scope or an explicit share grant).
    /// Returns `false` when the record does not exist.
    pub fn delete_authorized(
        &self,
        agent: &AgentId,
        id: &MemoryId,
        at: Timestamp,
    ) -> Result<bool, AccessError> {
        let record_id = id.as_str().to_string();
        let actor = agent.clone();
        self.writer.run(move |conn, counter| {
            Ok(delete_authorized_on(
                conn,
                counter,
                &actor,
                &record_id,
                at.millis(),
            ))
        })?
    }

    /// The current persisted version number of a record, or `None` when absent.
    pub fn record_version(&self, id: &MemoryId) -> StorageResult<Option<i64>> {
        let record_id = id.as_str().to_string();
        self.readers.with_conn(move |conn| {
            conn.query_row(
                "SELECT version FROM records WHERE id = ?1",
                params![record_id],
                |row| row.get::<_, i64>(0),
            )
            .optional()
            .map_err(StorageError::from)
        })
    }

    /// Persists one audited cross-agent envelope row. Returns `false` when the
    /// identical row already existed (idempotent) and refuses a conflicting row
    /// for the same `audit_id` with [`StorageError::Conflict`].
    pub fn record_envelope_audit(&self, row: &EnvelopeAuditRow) -> StorageResult<bool> {
        validate_sync_token(&row.audit_id, "envelope_audit.audit_id")?;
        validate_sync_token(&row.sender, "envelope_audit.sender")?;
        validate_sync_token(&row.receiver, "envelope_audit.receiver")?;
        validate_sync_token(&row.action, "envelope_audit.action")?;
        validate_json_text(&row.payload_json, "envelope_audit.payload")?;
        validate_json_text(&row.provenance_json, "envelope_audit.provenance")?;
        validate_timestamp(row.created_at_ms)?;
        let row = row.clone();
        self.writer.run(move |conn, _| {
            let existing: Option<(String, String, String, String, String, i64)> = conn
                .query_row(
                    "SELECT sender, receiver, action, payload, provenance, created_at_ms \
                     FROM envelope_audit WHERE audit_id = ?1",
                    params![row.audit_id],
                    |result| {
                        Ok((
                            result.get(0)?,
                            result.get(1)?,
                            result.get(2)?,
                            result.get(3)?,
                            result.get(4)?,
                            result.get(5)?,
                        ))
                    },
                )
                .optional()?;
            match existing {
                Some((sender, receiver, action, payload, provenance, created_at_ms)) => {
                    if sender == row.sender
                        && receiver == row.receiver
                        && action == row.action
                        && payload == row.payload_json
                        && provenance == row.provenance_json
                        && created_at_ms == row.created_at_ms
                    {
                        Ok(false)
                    } else {
                        Err(StorageError::Conflict(format!(
                            "envelope audit {} already exists with different content",
                            row.audit_id
                        )))
                    }
                }
                None => {
                    conn.execute(
                        "INSERT INTO envelope_audit \
                         (audit_id, sender, receiver, action, payload, provenance, created_at_ms) \
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                        params![
                            row.audit_id,
                            row.sender,
                            row.receiver,
                            row.action,
                            row.payload_json,
                            row.provenance_json,
                            row.created_at_ms
                        ],
                    )?;
                    Ok(true)
                }
            }
        })
    }

    /// Every audited envelope row, ordered by `audit_id`.
    pub fn envelope_audits(&self) -> StorageResult<Vec<EnvelopeAuditRow>> {
        self.readers.with_conn(|conn| {
            let mut statement = conn.prepare(
                "SELECT audit_id, sender, receiver, action, payload, provenance, created_at_ms \
                 FROM envelope_audit ORDER BY audit_id ASC",
            )?;
            statement
                .query_map([], |row| {
                    Ok(EnvelopeAuditRow {
                        audit_id: row.get(0)?,
                        sender: row.get(1)?,
                        receiver: row.get(2)?,
                        action: row.get(3)?,
                        payload_json: row.get(4)?,
                        provenance_json: row.get(5)?,
                        created_at_ms: row.get(6)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()
                .map_err(StorageError::from)
        })
    }

    /// One audited envelope row by audit id, or `None` when unknown.
    pub fn envelope_audit(&self, audit_id: &str) -> StorageResult<Option<EnvelopeAuditRow>> {
        validate_sync_token(audit_id, "envelope_audit.audit_id")?;
        let audit_id = audit_id.to_string();
        self.readers.with_conn(move |conn| {
            conn.query_row(
                "SELECT audit_id, sender, receiver, action, payload, provenance, created_at_ms \
                 FROM envelope_audit WHERE audit_id = ?1",
                params![audit_id],
                |row| {
                    Ok(EnvelopeAuditRow {
                        audit_id: row.get(0)?,
                        sender: row.get(1)?,
                        receiver: row.get(2)?,
                        action: row.get(3)?,
                        payload_json: row.get(4)?,
                        provenance_json: row.get(5)?,
                        created_at_ms: row.get(6)?,
                    })
                },
            )
            .optional()
            .map_err(StorageError::from)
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

/// Creates the additive, version-neutral sync and multi-agent tables on every
/// open; existing schema v1 tables and rows are never touched (no
/// `PRAGMA user_version` bump).
fn ensure_additive_tables(conn: &Connection) -> StorageResult<()> {
    conn.execute_batch(schema::ADDITIVE_SYNC_DDL)?;
    conn.execute_batch(schema::ADDITIVE_MULTI_AGENT_DDL)?;
    conn.execute_batch(schema::ADDITIVE_IMPORT_DDL)?;
    Ok(())
}

/// SQL predicate enforcing visibility x explicit share grants for one acting
/// agent bound at `?{agent_placeholder}`: a private scope names the agent, a
/// global scope is open, a shared scope lists the agent, or the `shares` table
/// carries an explicit grant for the record and the agent. The predicate runs
/// inside the query so no caller can read around it.
fn authorized_predicate(agent_placeholder: usize, alias: &str) -> String {
    format!(
        "((json_type({alias}.scope) = 'object' \
          AND json_extract({alias}.scope, '$.private') = ?{agent_placeholder}) \
         OR {alias}.scope = '\"global\"' \
         OR (json_type({alias}.scope) = 'object' \
             AND EXISTS (SELECT 1 FROM json_each(json_extract({alias}.scope, '$.shared')) AS j \
                         WHERE j.value = ?{agent_placeholder})) \
         OR EXISTS (SELECT 1 FROM shares s \
                    WHERE s.record_id = {alias}.id AND s.grantee = ?{agent_placeholder}))"
    )
}

fn grant_share_on(
    conn: &Connection,
    record_id: &str,
    grantee_raw: &str,
    permission: SharePermission,
    granted_by_raw: &str,
    actor: &AgentId,
    at_ms: i64,
) -> Result<bool, AccessError> {
    require_row(conn, "records", "id", record_id, "record")?;
    require_row(conn, "agents", "id", grantee_raw, "agent")?;
    require_row(conn, "agents", "id", granted_by_raw, "agent")?;
    match authorize_on_conn(conn, actor, record_id, ScopeAction::Share)? {
        Some(AccessDecision::Allowed) => {}
        Some(AccessDecision::Denied { action }) => {
            return Err(AccessError::Denied {
                agent: actor.as_str().to_string(),
                action,
            });
        }
        None => {
            return Err(AccessError::Storage(StorageError::InvalidInput(format!(
                "unknown record: {record_id}"
            ))));
        }
    }
    let changes = conn.execute(
        "INSERT INTO shares (record_id, grantee, permission, granted_by, granted_at_ms) \
         VALUES (?1, ?2, ?3, ?4, ?5) \
         ON CONFLICT(record_id, grantee, permission) DO NOTHING",
        params![
            record_id,
            grantee_raw,
            permission.as_str(),
            granted_by_raw,
            at_ms
        ],
    )?;
    Ok(changes > 0)
}

fn revoke_share_on(
    conn: &Connection,
    record_id: &str,
    grantee_raw: &str,
    permission: SharePermission,
    actor: &AgentId,
) -> Result<bool, AccessError> {
    match authorize_on_conn(conn, actor, record_id, ScopeAction::Share)? {
        Some(AccessDecision::Allowed) => {}
        Some(AccessDecision::Denied { action }) => {
            return Err(AccessError::Denied {
                agent: actor.as_str().to_string(),
                action,
            });
        }
        None => {
            return Err(AccessError::Storage(StorageError::InvalidInput(format!(
                "unknown record: {record_id}"
            ))));
        }
    }
    let changes = conn.execute(
        "DELETE FROM shares WHERE record_id = ?1 AND grantee = ?2 AND permission = ?3",
        params![record_id, grantee_raw, permission.as_str()],
    )?;
    Ok(changes > 0)
}

fn put_authorized_on(
    conn: &mut Connection,
    counter: &AtomicU64,
    actor: &AgentId,
    record: &MemoryRecord,
    action: ScopeAction,
) -> Result<(), AccessError> {
    let record_id = record.id.as_str().to_string();
    let existing: Option<String> = conn
        .query_row(
            "SELECT owner FROM records WHERE id = ?1",
            params![record_id],
            |row| row.get(0),
        )
        .optional()?;
    match existing {
        Some(owner) => {
            match authorize_on_conn(conn, actor, &record_id, action)? {
                Some(AccessDecision::Allowed) => {}
                Some(AccessDecision::Denied { action }) => {
                    return Err(AccessError::Denied {
                        agent: actor.as_str().to_string(),
                        action,
                    });
                }
                None => {
                    return Err(AccessError::Storage(StorageError::InvalidInput(format!(
                        "unknown record: {record_id}"
                    ))));
                }
            }
            if owner != record.owner.as_str() {
                return Err(AccessError::Storage(StorageError::Conflict(format!(
                    "record {record_id} owner may not change on a version append"
                ))));
            }
        }
        None => {
            if record.owner != *actor {
                return Err(AccessError::Denied {
                    agent: actor.as_str().to_string(),
                    action: "create a record owned by another agent",
                });
            }
            if record.scope.authorize(actor, ScopeAction::Write).is_err() {
                return Err(AccessError::Denied {
                    agent: actor.as_str().to_string(),
                    action: "write",
                });
            }
        }
    }
    put_record(conn, counter, record)?;
    Ok(())
}

fn delete_authorized_on(
    conn: &mut Connection,
    counter: &AtomicU64,
    actor: &AgentId,
    record_id: &str,
    at_ms: i64,
) -> Result<bool, AccessError> {
    match authorize_on_conn(conn, actor, record_id, ScopeAction::Admin)? {
        Some(AccessDecision::Allowed) => {}
        Some(AccessDecision::Denied { action }) => {
            return Err(AccessError::Denied {
                agent: actor.as_str().to_string(),
                action,
            });
        }
        None => return Ok(false),
    }
    close_version_on(
        conn,
        counter,
        record_id,
        at_ms,
        MemoryStatus::Purged,
        ChangeKind::Purge,
    )
    .map_err(AccessError::Storage)
}

fn select_authorized_current_sql() -> String {
    let columns = RECORD_COLUMNS.join(", ");
    format!(
        "SELECT {columns} FROM records r WHERE r.id = ?1 AND {}",
        authorized_predicate(2, "r")
    )
}

fn read_history_authorized(
    conn: &Connection,
    record_id: &str,
    agent_raw: &str,
    at_ms: i64,
) -> StorageResult<Option<MemoryRecord>> {
    let visible_sql = format!(
        "SELECT 1 FROM records r WHERE r.id = ?1 AND {}",
        authorized_predicate(2, "r")
    );
    let visible: Option<i64> = conn
        .query_row(&visible_sql, params![record_id, agent_raw], |row| {
            row.get(0)
        })
        .optional()?;
    if visible.is_none() {
        return Ok(None);
    }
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

/// Storage-layer authorization: baseline scope predicate, widened only by an
/// explicit share grant whose permission covers the action. `None` when the
/// record does not exist.
fn authorize_on_conn(
    conn: &Connection,
    agent: &AgentId,
    record_id: &str,
    action: ScopeAction,
) -> StorageResult<Option<AccessDecision>> {
    let scope_json: Option<String> = conn
        .query_row(
            "SELECT scope FROM records WHERE id = ?1",
            params![record_id],
            |row| row.get(0),
        )
        .optional()?;
    let Some(scope_json) = scope_json else {
        return Ok(None);
    };
    let scope: Scope = serde_json::from_str(&scope_json)
        .map_err(|error| StorageError::Integrity(format!("corrupt scope column: {error}")))?;
    let baseline = match action {
        ScopeAction::Read => scope.can_read(agent),
        ScopeAction::Write => scope.can_write(agent),
        ScopeAction::Share => scope.can_share(agent),
        ScopeAction::Admin => scope.can_admin(agent),
    };
    if baseline {
        return Ok(Some(AccessDecision::Allowed));
    }
    let mut statement = conn.prepare(
        "SELECT permission FROM shares WHERE record_id = ?1 AND grantee = ?2 \
         ORDER BY permission ASC",
    )?;
    let raw_permissions = statement
        .query_map(params![record_id, agent.as_str()], |row| {
            row.get::<_, String>(0)
        })?
        .collect::<Result<Vec<_>, _>>()?;
    let mut allowed = false;
    for raw in raw_permissions {
        let permission = SharePermission::parse(&raw)
            .ok_or_else(|| StorageError::Integrity(format!("unknown share permission {raw:?}")))?;
        if permission.covers(action) {
            allowed = true;
            break;
        }
    }
    Ok(Some(if allowed {
        AccessDecision::Allowed
    } else {
        AccessDecision::Denied {
            action: action.as_str(),
        }
    }))
}

fn require_row(
    conn: &Connection,
    table: &str,
    column: &str,
    value: &str,
    kind: &str,
) -> StorageResult<()> {
    let sql = format!("SELECT 1 FROM {table} WHERE {column} = ?1");
    let found: Option<i64> = conn
        .query_row(&sql, params![value], |row| row.get(0))
        .optional()?;
    if found.is_none() {
        return Err(StorageError::InvalidInput(format!(
            "unknown {kind}: {value}"
        )));
    }
    Ok(())
}

fn import_run_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ImportRunRow> {
    let policy_version: i64 = row.get(1)?;
    let batch_size: i64 = row.get(3)?;
    let completed: i64 = row.get(7)?;
    let committed_batches: i64 = row.get(8)?;
    Ok(ImportRunRow {
        run_id: row.get(0)?,
        policy_version: u32::try_from(policy_version).unwrap_or(0),
        source_fingerprint: row.get(2)?,
        batch_size: usize::try_from(batch_size).unwrap_or(0),
        backup_path: row.get(4)?,
        cursor_json: row.get(5)?,
        counts_json: row.get(6)?,
        completed: completed != 0,
        committed_batches: committed_batches.max(0) as u64,
        state_json: row.get(9)?,
    })
}

/// The canonical append-only record write, shared by `put` and the authorized
/// write path so both enforce exactly the same version contract.
fn put_record(
    conn: &mut Connection,
    counter: &AtomicU64,
    record: &MemoryRecord,
) -> StorageResult<()> {
    // Reserve the writer before reading version history. A concurrent index
    // page can otherwise invalidate a deferred read-to-write upgrade.
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    put_record_in_tx(&tx, record)?;
    tx.commit()?;
    counter.fetch_add(1, Ordering::SeqCst);
    Ok(())
}

/// The version-contract write inside a caller-owned transaction (shared by
/// `put`, `put_batch` and the authorized write path).
fn put_record_in_tx(tx: &rusqlite::Transaction<'_>, record: &MemoryRecord) -> StorageResult<()> {
    record
        .validate()
        .map_err(|error| StorageError::InvalidInput(format!("invalid record: {error}")))?;
    let fingerprint = codec::record_fingerprint(record)?;
    let snapshot = codec::record_snapshot(record)?;
    let record_id = record.id.as_str();
    let recorded_at_ms = record.bi_temporal.record_time.millis();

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

    let row = RecordRow::from_record(record, version_no, fingerprint)?;
    upsert_record(tx, &row)?;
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
    bump_write_counter(tx)?;
    Ok(())
}

/// The canonical version-closing write, shared by `invalidate`, `delete` and
/// the authorized delete path.
fn close_version_on(
    conn: &mut Connection,
    counter: &AtomicU64,
    record_id: &str,
    at_ms: i64,
    status: MemoryStatus,
    kind: ChangeKind,
) -> StorageResult<bool> {
    let at = Timestamp::from_millis(at_ms)
        .map_err(|error| StorageError::InvalidInput(format!("invalid timestamp: {error}")))?;
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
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
    format!("file:{}?mode=ro", escape_sqlite_uri_path(path))
}

/// Escapes a filesystem path for use in a SQLite URI filename.
fn escape_sqlite_uri_path(path: &Path) -> String {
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
    escaped
}

/// The closed-snapshot immutable URI: `immutable=1` tells SQLite the file is a
/// stable snapshot that never changes, so it reads the main database directly
/// and never creates `-wal`/`-shm` sidecars or takes any lock.
fn immutable_uri(path: &Path) -> String {
    format!("file:{}?immutable=1", escape_sqlite_uri_path(path))
}

/// Opens a cleanly closed store snapshot read-only and immutable (no sidecar
/// creation, no locks). Never use for a known live WAL.
fn open_immutable(path: &Path) -> StorageResult<Connection> {
    let conn = Connection::open_with_flags(
        immutable_uri(path),
        OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(Duration::from_millis(
        StoreConfig::default().busy_timeout_ms,
    ))?;
    conn.execute_batch("PRAGMA query_only = ON;")?;
    Ok(conn)
}

/// Reads every `import_runs` row in insertion order (`rowid`).
fn query_import_runs(conn: &Connection) -> StorageResult<Vec<ImportRunRow>> {
    let mut statement = conn.prepare(
        "SELECT run_id, policy_version, source_fingerprint, batch_size, backup_path, \
         cursor_json, counts_json, completed, committed_batches, state_json \
         FROM import_runs ORDER BY rowid ASC",
    )?;
    let rows = statement
        .query_map([], import_run_from_row)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

/// Applies the `PRAGMA user_version` migration chain; refuses unknown versions
/// loudly with `unsupported schema version: N`.
fn migrate(conn: &mut Connection) -> StorageResult<u32> {
    let raw: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if raw < 0 {
        return Err(StorageError::UnsupportedSchemaVersion(0));
    }
    let current =
        u32::try_from(raw).map_err(|_| StorageError::UnsupportedSchemaVersion(u32::MAX))?;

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
        params![
            schema::META_SCHEMA_VERSION,
            schema::SCHEMA_VERSION.to_string()
        ],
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
    SQL.get_or_init(|| {
        format!(
            "SELECT {} FROM records WHERE id = ?1",
            RECORD_COLUMNS.join(", ")
        )
    })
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
    tx.prepare_cached(upsert_sql())?
        .execute(params_from_iter(row.sql_values()))?;
    crate::lexical::replace(tx, row)
}

fn bump_write_counter(tx: &rusqlite::Transaction<'_>) -> StorageResult<()> {
    let updated = tx
        .prepare_cached(
            "UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key = ?1",
        )?
        .execute(params![schema::META_WRITE_COUNTER])?;
    if updated != 1 {
        return Err(StorageError::Integrity(format!(
            "meta row `{}` is missing",
            schema::META_WRITE_COUNTER
        )));
    }
    Ok(())
}

struct HistoryEntry {
    record_id: String,
    version_no: i64,
    recorded_at_ms: i64,
    superseded_at_ms: Option<i64>,
    snapshot: String,
    history_fingerprint: Result<i64, rusqlite::types::Type>,
    decoded: bool,
}

/// Merge by primary key within a disjoint range. This phase only touches
/// owned row data: the SQLite connection stays on the calling thread.
fn verify_current_rows(
    rows: &[RecordRow],
    history_rows: &mut [HistoryEntry],
) -> StorageResult<Vec<IntegrityProblem>> {
    let mut problems = Vec::new();
    let mut next = 0;
    for row in rows {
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

        while history_rows.get(next).is_some_and(|entry| {
            (entry.record_id.as_str(), entry.version_no) < (row.id.as_str(), row.version)
        }) {
            next += 1;
        }
        let history = history_rows
            .get_mut(next)
            .filter(|entry| entry.record_id == row.id && entry.version_no == row.version);
        match history {
            None => problems.push(IntegrityProblem {
                record_id: Some(row.id.clone()),
                kind: IntegrityProblemKind::MissingHistory,
                detail: format!(
                    "record {} version {} is missing history row",
                    row.id, row.version
                ),
            }),
            Some(entry) => {
                // There is at most one current record per primary key.
                // Preserve the public error from the old two-column lookup
                // (snapshot, content_fingerprint), not this scan's column 5.
                let history_fingerprint = entry.history_fingerprint.map_err(|kind| {
                    rusqlite::Error::InvalidColumnType(1, "content_fingerprint".into(), kind)
                })?;
                match codec::record_from_snapshot(&entry.snapshot) {
                    Err(StorageError::Integrity(detail)) => problems.push(IntegrityProblem {
                        record_id: Some(row.id.clone()),
                        kind: IntegrityProblemKind::CorruptRow,
                        detail: format!("record {} history snapshot is corrupt: {detail}", row.id),
                    }),
                    Err(other) => return Err(other),
                    Ok(history_record) => {
                        // The chain check must still report malformed snapshots separately.
                        // Only a successful decode of this exact row can be reused.
                        entry.decoded = true;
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
                }
            }
        }
    }
    Ok(problems)
}

/// Split on record IDs, never through an individual version chain. Join in
/// input order so the first reported problem is independent of scheduling.
fn check_current(
    rows: &[RecordRow],
    history: &mut [HistoryEntry],
    problems: &mut Vec<IntegrityProblem>,
) -> StorageResult<()> {
    const MIN_ROWS: usize = 1024;
    let workers = if rows.len() < 2 * MIN_ROWS {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(4)
            .min(rows.len() / MIN_ROWS)
    };
    if workers == 1 {
        problems.extend(verify_current_rows(rows, history)?);
        return Ok(());
    }
    // Each partition is owned by one computation. The mutex only lets
    // the caller take over a slice if the OS cannot create its helper.
    let mut parts = Vec::new();
    let mut rest = history;
    for chunk in rows.chunks(rows.len().div_ceil(workers)) {
        let last = &chunk[chunk.len() - 1].id;
        let split = rest.partition_point(|entry| entry.record_id <= *last);
        let (part, remaining) = rest.split_at_mut(split);
        rest = remaining;
        parts.push((chunk, Mutex::new(part)));
    }
    std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for (chunk, part) in &parts[1..] {
            let job = std::thread::Builder::new().spawn_scoped(scope, move || {
                verify_current_rows(chunk, &mut part.lock().unwrap_or_else(|e| e.into_inner()))
            });
            jobs.push(job);
        }
        let (first, part) = &parts[0];
        problems.extend(verify_current_rows(
            first,
            &mut part.lock().unwrap_or_else(|e| e.into_inner()),
        )?);
        for (job, (chunk, part)) in jobs.into_iter().zip(&parts[1..]) {
            let result = match job {
                Ok(job) => job
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
                Err(_) => {
                    verify_current_rows(chunk, &mut part.lock().unwrap_or_else(|e| e.into_inner()))
                }
            };
            problems.extend(result?);
        }
        Ok(())
    })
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

    let mut statement = conn.prepare(
        "SELECT record_id, version_no, recorded_at_ms, superseded_at_ms, snapshot, content_fingerprint \
         FROM record_history ORDER BY record_id ASC, version_no ASC",
    )?;
    let mut history_rows = statement
        .query_map([], |row| {
            Ok(HistoryEntry {
                record_id: row.get(0)?,
                version_no: row.get(1)?,
                recorded_at_ms: row.get(2)?,
                superseded_at_ms: row.get(3)?,
                snapshot: row.get(4)?,
                // Only current rows historically checked this field.
                history_fingerprint: match row.get(5) {
                    Ok(value) => Ok(value),
                    Err(rusqlite::Error::InvalidColumnType(_, _, kind)) => Err(kind),
                    Err(other) => return Err(other),
                },
                decoded: false,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(statement);
    let checked_history_rows = history_rows.len();
    check_current(&rows, &mut history_rows, &mut problems)?;

    let mut open_versions: BTreeMap<String, usize> = BTreeMap::new();
    let mut previous: Option<(String, i64, i64)> = None;
    for HistoryEntry {
        record_id,
        version_no,
        recorded_at_ms,
        superseded_at_ms,
        snapshot,
        decoded,
        ..
    } in &history_rows
    {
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
        if !decoded {
            if let Err(StorageError::Integrity(detail)) = codec::record_from_snapshot(snapshot) {
                problems.push(IntegrityProblem {
                    record_id: Some(record_id.clone()),
                    kind: IntegrityProblemKind::CorruptRow,
                    detail: format!(
                        "record {record_id} version {version_no} snapshot is corrupt: {detail}"
                    ),
                });
            }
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

fn insert_sync_row(conn: &Connection, row: &OplogRow) -> StorageResult<bool> {
    let (actor, counter, at_ms, seen_json, payload_json) = (
        row.actor.as_str(),
        row.counter,
        row.at_ms,
        row.seen_json.as_str(),
        row.payload_json.as_str(),
    );
    validate_sync_token(actor, "oplog.actor")?;
    if counter == 0 {
        return Err(StorageError::InvalidInput(
            "oplog.counter must be at least 1".to_string(),
        ));
    }
    let counter_i64 = i64::try_from(counter)
        .map_err(|_| StorageError::InvalidInput(format!("oplog.counter {counter} exceeds i64")))?;
    validate_timestamp(at_ms)?;
    validate_json_text(seen_json, "oplog.seen")?;
    validate_json_text(payload_json, "oplog.payload")?;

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
}
