//! Canonical schema (ADR-006): `PRAGMA user_version` migration chain.
//!
//! `meta` holds the schema version, the O(1) write counter used as the derived
//! index invalidation signal (ADR-007) and the migration journal. `records`
//! holds exactly one row per current record (the decomposed, queryable
//! projection of [`rhizoma_domain::MemoryRecord`]) and `record_history` holds
//! the append-only version chain that answers as-of reconstruction (ADR-005).

/// Current canonical schema version.
///
/// The FASE 7 T2 sync tables and the FASE 7 T3 multi-agent tables are
/// **additive and version-neutral**: they are created with
/// `CREATE TABLE IF NOT EXISTS` on every open through [`ADDITIVE_SYNC_DDL`]
/// and [`ADDITIVE_MULTI_AGENT_DDL`] without bumping `PRAGMA user_version`, so no
/// schema v breaking change is introduced and every schema v1 database keeps
/// its exact `meta`, `records` and `record_history` definition and rows.
/// Reverting the additive tables (`DROP TABLE oplog; DROP TABLE conflicts;` or
/// `DROP TABLE agents; DROP TABLE workspaces; DROP TABLE workspace_members;
/// DROP TABLE workspace_records; DROP TABLE shares; DROP TABLE envelope_audit;`)
/// loses only sync and multi-agent metadata and never touches canonical record
/// data.
pub const SCHEMA_VERSION: u32 = 1;

/// Every schema version this build can open or restore.
pub const SUPPORTED_SCHEMA_VERSIONS: &[u32] = &[1];

/// Meta key holding the applied schema version (duplicated as `PRAGMA user_version`).
pub(crate) const META_SCHEMA_VERSION: &str = "schema_version";
/// Meta key holding the O(1) write counter (the derived-index fingerprint).
pub(crate) const META_WRITE_COUNTER: &str = "write_counter";
/// Meta key holding the migration journal (JSON array of applied versions).
pub(crate) const META_MIGRATION_JOURNAL: &str = "migration_journal";

/// Migration 1: initial canonical schema (meta, records, record_history).
pub(crate) const MIGRATION_V1: &str = r#"
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY NOT NULL,
    content TEXT NOT NULL,
    kind TEXT NOT NULL,
    scope TEXT NOT NULL,
    owner TEXT NOT NULL,
    provenance TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    record_time_ms INTEGER NOT NULL,
    event_start_ms INTEGER,
    event_end_ms INTEGER,
    event_granularity TEXT,
    valid_from_ms INTEGER,
    valid_until_ms INTEGER,
    invalidated_at_ms INTEGER,
    confidence REAL NOT NULL,
    importance REAL NOT NULL,
    tags TEXT NOT NULL,
    entities TEXT NOT NULL,
    relations TEXT NOT NULL,
    references_json TEXT NOT NULL,
    status TEXT NOT NULL,
    metadata TEXT NOT NULL,
    retention TEXT NOT NULL,
    body TEXT NOT NULL,
    version INTEGER NOT NULL,
    content_fingerprint INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_records_kind ON records (kind);
CREATE INDEX IF NOT EXISTS idx_records_status ON records (status);
CREATE INDEX IF NOT EXISTS idx_records_owner ON records (owner);

CREATE TABLE IF NOT EXISTS record_history (
    record_id TEXT NOT NULL,
    version_no INTEGER NOT NULL,
    recorded_at_ms INTEGER NOT NULL,
    superseded_at_ms INTEGER,
    change_kind TEXT NOT NULL,
    content_fingerprint INTEGER NOT NULL,
    snapshot TEXT NOT NULL,
    PRIMARY KEY (record_id, version_no),
    FOREIGN KEY (record_id) REFERENCES records (id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_history_recorded_at
    ON record_history (record_id, recorded_at_ms);
"#;

/// The ordered migration chain: `(target version, SQL)`.
pub(crate) const MIGRATIONS: &[(u32, &str)] = &[(1, MIGRATION_V1)];

/// Additive sync tables (FASE 7 T2, ADR-017, §2.15): `oplog` holds append-only
/// operation-log rows keyed by `(actor, counter)` and `conflicts` holds one
/// conflict-as-data row per `(record_id, field)` carrying every competing
/// version. Neither table is referenced by the schema v1 record tables.
pub(crate) const ADDITIVE_SYNC_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS oplog (
    actor TEXT NOT NULL,
    counter INTEGER NOT NULL,
    at_ms INTEGER NOT NULL,
    seen TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (actor, counter)
);

CREATE INDEX IF NOT EXISTS idx_oplog_counter ON oplog (counter, actor);

CREATE TABLE IF NOT EXISTS conflicts (
    record_id TEXT NOT NULL,
    field TEXT NOT NULL,
    versions TEXT NOT NULL,
    recorded_at_ms INTEGER NOT NULL,
    PRIMARY KEY (record_id, field)
);
"#;

/// Additive multi-agent tables (FASE 7 T3, ADR-011): `agents` registers the
/// stable identities, `workspaces` plus `workspace_members` and
/// `workspace_records` scope collaboration, `shares` holds the explicit share
/// grants (record x grantee x permission), and `envelope_audit` persists every
/// audited cross-agent envelope with its sender, receiver, action, payload and
/// provenance. None of them is referenced by the schema v1 record tables and no
/// foreign keys cross into them: referential checks are validated in the store,
/// so `PRAGMA foreign_key_check` and the integrity report of a legacy database
/// stay clean.
pub(crate) const ADDITIVE_MULTI_AGENT_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY NOT NULL,
    created_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY NOT NULL,
    created_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS workspace_members (
    workspace_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    added_at_ms INTEGER NOT NULL,
    PRIMARY KEY (workspace_id, agent_id)
);

CREATE TABLE IF NOT EXISTS workspace_records (
    workspace_id TEXT NOT NULL,
    record_id TEXT NOT NULL,
    assigned_at_ms INTEGER NOT NULL,
    PRIMARY KEY (workspace_id, record_id)
);

CREATE TABLE IF NOT EXISTS shares (
    record_id TEXT NOT NULL,
    grantee TEXT NOT NULL,
    permission TEXT NOT NULL,
    granted_by TEXT NOT NULL,
    granted_at_ms INTEGER NOT NULL,
    PRIMARY KEY (record_id, grantee, permission)
);

CREATE INDEX IF NOT EXISTS idx_shares_grantee ON shares (grantee);

CREATE TABLE IF NOT EXISTS envelope_audit (
    audit_id TEXT PRIMARY KEY NOT NULL,
    sender TEXT NOT NULL,
    receiver TEXT NOT NULL,
    action TEXT NOT NULL,
    payload TEXT NOT NULL,
    provenance TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL
);
"#;

/// Additive import-run journal table (FASE 9 T1, ADR Part 4.2 stage 4): one
/// row per migration run carrying its source digest, policy version, batch
/// size, per-source cursor, counts and completion flag. Version-neutral
/// (`CREATE TABLE IF NOT EXISTS` on every open, no `PRAGMA user_version` bump)
/// and never referenced by the schema v1 record tables.
pub(crate) const ADDITIVE_IMPORT_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS import_runs (
    run_id TEXT PRIMARY KEY NOT NULL,
    policy_version INTEGER NOT NULL,
    source_fingerprint TEXT NOT NULL,
    batch_size INTEGER NOT NULL,
    backup_path TEXT,
    cursor_json TEXT NOT NULL,
    counts_json TEXT NOT NULL,
    completed INTEGER NOT NULL,
    committed_batches INTEGER NOT NULL,
    state_json TEXT NOT NULL
);
"#;

/// Seeding statements executed after migration 1 creates `meta`.
pub(crate) const SEED_META: &str = r#"
INSERT OR IGNORE INTO meta (key, value) VALUES ('write_counter', '0');
"#;
