//! Source readers for every audited legacy shape (ADR Part 4.1).
//!
//! Every SQLite source is opened read-only (`mode=ro` plus
//! `PRAGMA query_only = ON`) and every other source is read through
//! `std::fs::read`; nothing in this module ever writes to a source.
//!
//! `probe_source` detects the shape and version, counts the rows and computes
//! the stable source fingerprint *before* any backup or write. An unknown
//! version refuses loudly with the audited `unsupported schema version: N`
//! message shape.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::hash::fingerprint_bytes;
use super::report::{ImportError, SourceKind};
use super::transform::{CanonicalInput, RawPayload, RawRow};

const LOCAL_STORE_VERSIONS: [i64; 2] = [1, 2];
const MEMORY_GRAPH_VERSION: i64 = 1;
const GAIA_STATE_VERSION: i64 = 1;
const EMBED_SIDECAR_VERSION: i64 = 1;
const RERANK_CACHE_VERSION: i64 = 2;
const ANN_SIDECAR_VERSION: i64 = 1;
const CONTENT_COMPRESSION_MAGIC: &[u8] = b"RZC1";

/// Filters re-evaluated to avoid allocating new names.
const GAIA_AUDIT_ARTIFACTS: [&str; 4] = [
    "trace.jsonl",
    "undo.jsonl",
    "placement_ledger.jsonl",
    "invalidations.json",
];

/// Sidecar kind discriminated by the source shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarKind {
    /// Embedding cache snapshot (`embeddings.json`).
    Embeddings,
    /// Rerank cache (`rerank.json`).
    Rerank,
    /// ANN build sidecar (`ann_index.json`).
    AnnIndex,
}

/// One configured import source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportSource {
    /// Rhizoma `LocalStore` SQLite (`store.sqlite3`, schema v1/v2).
    LocalStore {
        /// Path to the store database.
        path: PathBuf,
    },
    /// Engram-shaped SQLite (`engram.db`), always read-only.
    Engram {
        /// Path to the Engram database.
        path: PathBuf,
    },
    /// `memory_graph.sqlite3` relation sidecar.
    MemoryGraph {
        /// Path to the graph database.
        path: PathBuf,
    },
    /// Gaia state directory (`state.json` plus `quarantine/`).
    GaiaState {
        /// Path to the Gaia state directory.
        dir: PathBuf,
    },
    /// JSON array (or single object) export.
    JsonArray {
        /// Path to the export file.
        path: PathBuf,
    },
    /// JSONL export.
    Jsonl {
        /// Path to the export file.
        path: PathBuf,
    },
    /// Markdown export with `##` sections.
    Markdown {
        /// Path to the export file.
        path: PathBuf,
    },
    /// Derived cache sidecar JSON shape.
    Sidecar {
        /// Which sidecar shape the file carries.
        kind: SidecarKind,
        /// Path to the sidecar file.
        path: PathBuf,
    },
}

impl ImportSource {
    /// The stable kind of this source.
    pub fn kind(&self) -> SourceKind {
        match self {
            Self::LocalStore { .. } => SourceKind::LocalStore,
            Self::Engram { .. } => SourceKind::Engram,
            Self::MemoryGraph { .. } => SourceKind::MemoryGraph,
            Self::GaiaState { .. } => SourceKind::GaiaState,
            Self::JsonArray { .. } => SourceKind::JsonExport,
            Self::Jsonl { .. } => SourceKind::JsonlExport,
            Self::Markdown { .. } => SourceKind::MarkdownExport,
            Self::Sidecar {
                kind: SidecarKind::Embeddings,
                ..
            } => SourceKind::EmbeddingsSidecar,
            Self::Sidecar {
                kind: SidecarKind::Rerank,
                ..
            } => SourceKind::RerankSidecar,
            Self::Sidecar {
                kind: SidecarKind::AnnIndex,
                ..
            } => SourceKind::AnnIndexSidecar,
        }
    }

    /// The filesystem path of this source.
    pub fn path(&self) -> &Path {
        match self {
            Self::LocalStore { path }
            | Self::Engram { path }
            | Self::MemoryGraph { path }
            | Self::JsonArray { path }
            | Self::Jsonl { path }
            | Self::Markdown { path }
            | Self::Sidecar { path, .. } => path,
            Self::GaiaState { dir } => dir,
        }
    }

    /// Detects the source shape and version, counts its rows and fingerprints it.
    ///
    /// Never writes to the source; an unknown version refuses loudly.
    pub fn probe(&self) -> Result<Probe, ImportError> {
        probe_source(self)
    }
}

/// What the probe observed about one source before any write.
#[derive(Debug, Clone)]
pub struct Probe {
    /// Detected source shape.
    pub kind: SourceKind,
    /// Source path (directory for Gaia state).
    pub path: PathBuf,
    /// Detected schema version, when versioned.
    pub version: Option<i64>,
    /// Stable 128-bit hex fingerprint of the source bytes.
    pub fingerprint: String,
    /// Rows expected from the source.
    pub rows_expected: u64,
    /// Provenance store label (file name or `gaia`).
    pub(crate) store_label: String,
}

fn sqlite_error(error: rusqlite::Error) -> ImportError {
    ImportError::Storage(crate::StorageError::Sqlite(error))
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

/// Opens a SQLite source read-only (`mode=ro` plus `PRAGMA query_only = ON`).
fn open_read_only(path: &Path) -> Result<Connection, ImportError> {
    if !path.is_file() {
        return Err(ImportError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("source file does not exist: {}", path.display()),
        )));
    }
    let conn = Connection::open_with_flags(
        read_only_uri(path),
        OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(sqlite_error)?;
    conn.busy_timeout(Duration::from_millis(5_000))
        .map_err(sqlite_error)?;
    conn.execute_batch("PRAGMA query_only = ON;")
        .map_err(sqlite_error)?;
    Ok(conn)
}

fn table_exists(conn: &Connection, table: &str) -> Result<bool, ImportError> {
    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
            [table],
            |row| row.get(0),
        )
        .map_err(sqlite_error)?;
    Ok(count > 0)
}

fn table_columns(conn: &Connection, table: &str) -> Result<Vec<String>, ImportError> {
    let mut statement = conn
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(sqlite_error)?;
    let columns = statement
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(sqlite_error)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(sqlite_error)?;
    Ok(columns)
}

fn pragma_version(conn: &Connection) -> Result<i64, ImportError> {
    conn.query_row("PRAGMA user_version", [], |row| row.get(0))
        .map_err(sqlite_error)
}

fn wal_path(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_string_lossy().into_owned();
    Some(path.with_file_name(format!("{name}-wal")))
}

/// Fingerprints the source file bytes (including a WAL sibling when present).
fn fingerprint_file(path: &Path) -> Result<String, ImportError> {
    let mut bytes = fs::read(path)?;
    if let Some(wal) = wal_path(path) {
        if wal.is_file()
            && path
                .extension()
                .is_some_and(|ext| ext == "sqlite3" || ext == "db")
        {
            bytes.push(0);
            bytes.extend_from_slice(&fs::read(wal)?);
        }
    }
    Ok(fingerprint_bytes(&bytes))
}

fn file_label(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

fn unsupported(version: i64, source: &Path) -> ImportError {
    ImportError::UnsupportedSchemaVersion {
        version,
        origin: source.display().to_string(),
    }
}

/// Probes one configured source (dry run, no writes).
pub(crate) fn probe_source(source: &ImportSource) -> Result<Probe, ImportError> {
    match source {
        ImportSource::LocalStore { path } => probe_local_store(path, SourceKind::LocalStore),
        ImportSource::Engram { path } => probe_engram(path),
        ImportSource::MemoryGraph { path } => probe_memory_graph(path),
        ImportSource::GaiaState { dir } => probe_gaia(dir),
        ImportSource::JsonArray { path } => probe_json_array(path),
        ImportSource::Jsonl { path } => probe_jsonl(path),
        ImportSource::Markdown { path } => probe_markdown(path),
        ImportSource::Sidecar { kind, path } => probe_sidecar(*kind, path),
    }
}

fn probe_local_store(path: &Path, kind: SourceKind) -> Result<Probe, ImportError> {
    let conn = open_read_only(path)?;
    let version = pragma_version(&conn)?;
    if !LOCAL_STORE_VERSIONS.contains(&version) {
        return Err(unsupported(version, path));
    }
    if !table_exists(&conn, "observations")? {
        return Err(ImportError::UnknownFormat(format!(
            "{}: file has no observations table",
            path.display()
        )));
    }
    let rows: i64 = conn
        .query_row("SELECT COUNT(*) FROM observations", [], |row| row.get(0))
        .map_err(sqlite_error)?;
    Ok(Probe {
        kind,
        path: path.to_path_buf(),
        version: Some(version),
        fingerprint: fingerprint_file(path)?,
        rows_expected: rows.max(0) as u64,
        store_label: file_label(path),
    })
}

fn probe_engram(path: &Path) -> Result<Probe, ImportError> {
    let conn = open_read_only(path)?;
    if !table_exists(&conn, "observations")? {
        return Err(ImportError::UnknownFormat(format!(
            "{}: Engram database has no observations table",
            path.display()
        )));
    }
    let version = pragma_version(&conn)?;
    if version != 0 && version != 1 {
        return Err(unsupported(version, path));
    }
    let rows: i64 = conn
        .query_row("SELECT COUNT(*) FROM observations", [], |row| row.get(0))
        .map_err(sqlite_error)?;
    Ok(Probe {
        kind: SourceKind::Engram,
        path: path.to_path_buf(),
        version: None,
        fingerprint: fingerprint_file(path)?,
        rows_expected: rows.max(0) as u64,
        store_label: file_label(path),
    })
}

fn probe_memory_graph(path: &Path) -> Result<Probe, ImportError> {
    let conn = open_read_only(path)?;
    if !table_exists(&conn, "memory_graph_meta")? || !table_exists(&conn, "relations")? {
        return Err(ImportError::UnknownFormat(format!(
            "{}: not a memory_graph.sqlite3 sidecar",
            path.display()
        )));
    }
    let raw_version: Option<String> = conn
        .query_row(
            "SELECT value FROM memory_graph_meta WHERE key = 'version'",
            [],
            |row| row.get(0),
        )
        .map(Some)
        .or_else(|error| match error {
            rusqlite::Error::QueryReturnedNoRows => Ok(None),
            other => Err(sqlite_error(other)),
        })?;
    let Some(raw_version) = raw_version else {
        return Err(ImportError::UnknownFormat(format!(
            "{}: memory_graph_meta carries no version row",
            path.display()
        )));
    };
    let version: i64 = raw_version.trim().parse().map_err(|_| {
        ImportError::UnknownFormat(format!(
            "{}: memory_graph version {raw_version:?} is not an integer",
            path.display()
        ))
    })?;
    if version != MEMORY_GRAPH_VERSION {
        return Err(unsupported(version, path));
    }
    let rows: i64 = conn
        .query_row("SELECT COUNT(*) FROM relations", [], |row| row.get(0))
        .map_err(sqlite_error)?;
    Ok(Probe {
        kind: SourceKind::MemoryGraph,
        path: path.to_path_buf(),
        version: Some(version),
        fingerprint: fingerprint_file(path)?,
        rows_expected: rows.max(0) as u64,
        store_label: file_label(path),
    })
}

fn gaia_quarantine_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir.join("quarantine")) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    files.sort();
    files
}

fn gaia_artifacts(dir: &Path) -> Vec<PathBuf> {
    GAIA_AUDIT_ARTIFACTS
        .iter()
        .map(|name| dir.join(name))
        .filter(|path| path.is_file())
        .collect()
}

fn gaia_fingerprint(dir: &Path) -> Result<String, ImportError> {
    let mut data = Vec::new();
    let state = dir.join("state.json");
    data.extend_from_slice(b"state.json");
    data.push(0);
    data.extend_from_slice(&fs::read(&state)?);
    for file in gaia_quarantine_files(dir)
        .into_iter()
        .chain(gaia_artifacts(dir))
    {
        data.extend_from_slice(file.file_name().unwrap_or_default().as_encoded_bytes());
        data.push(0);
        data.extend_from_slice(&fs::read(&file)?);
        data.push(0);
    }
    Ok(fingerprint_bytes(&data))
}

fn probe_gaia(dir: &Path) -> Result<Probe, ImportError> {
    if !dir.is_dir() {
        return Err(ImportError::UnknownFormat(format!(
            "{}: Gaia state directory does not exist",
            dir.display()
        )));
    }
    let state_path = dir.join("state.json");
    if !state_path.is_file() {
        return Err(ImportError::UnknownFormat(format!(
            "{}: Gaia state directory has no state.json",
            dir.display()
        )));
    }
    let text = fs::read_to_string(&state_path)?;
    let document: Value = serde_json::from_str(&text)
        .map_err(|error| ImportError::Json(format!("state.json: {error}")))?;
    let Some(object) = document.as_object() else {
        return Err(ImportError::UnknownFormat(
            "state.json is not a JSON object".to_string(),
        ));
    };
    let version = object
        .get("schema_version")
        .and_then(Value::as_i64)
        .ok_or_else(|| {
            ImportError::UnknownFormat("state.json carries no schema_version".to_string())
        })?;
    if version != GAIA_STATE_VERSION {
        return Err(unsupported(version, &state_path));
    }
    let rows = (gaia_quarantine_files(dir).len() + gaia_artifacts(dir).len()) as u64;
    Ok(Probe {
        kind: SourceKind::GaiaState,
        path: dir.to_path_buf(),
        version: Some(version),
        fingerprint: gaia_fingerprint(dir)?,
        rows_expected: rows,
        store_label: "gaia".to_string(),
    })
}

fn probe_json_array(path: &Path) -> Result<Probe, ImportError> {
    let text = fs::read_to_string(path)?;
    let document: Value =
        serde_json::from_str(&text).map_err(|error| ImportError::Json(format!("{error}")))?;
    let rows = match &document {
        Value::Array(items) => items.len() as u64,
        Value::Object(_) => 1,
        _ => {
            return Err(ImportError::UnknownFormat(format!(
                "{}: JSON export must be an array of records or an object",
                path.display()
            )));
        }
    };
    Ok(Probe {
        kind: SourceKind::JsonExport,
        path: path.to_path_buf(),
        version: None,
        fingerprint: fingerprint_file(path)?,
        rows_expected: rows,
        store_label: file_label(path),
    })
}

fn probe_jsonl(path: &Path) -> Result<Probe, ImportError> {
    let text = fs::read_to_string(path)?;
    let rows = text.lines().filter(|line| !line.trim().is_empty()).count() as u64;
    Ok(Probe {
        kind: SourceKind::JsonlExport,
        path: path.to_path_buf(),
        version: None,
        fingerprint: fingerprint_file(path)?,
        rows_expected: rows,
        store_label: file_label(path),
    })
}

/// One Markdown `## ` section as `(title, body)`.
pub(crate) fn markdown_sections(text: &str) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut title: Option<String> = None;
    let mut body: Vec<&str> = Vec::new();
    for line in text.lines() {
        if let Some(heading) = line.strip_prefix("## ") {
            if let Some(current) = title.take() {
                sections.push((current, body.join("\n").trim().to_string()));
            }
            title = Some(heading.trim().to_string());
            body = Vec::new();
        } else if title.is_some() {
            body.push(line);
        }
    }
    if let Some(current) = title {
        sections.push((current, body.join("\n").trim().to_string()));
    }
    sections
}

fn probe_markdown(path: &Path) -> Result<Probe, ImportError> {
    let text = fs::read_to_string(path)?;
    let rows = markdown_sections(&text).len() as u64;
    Ok(Probe {
        kind: SourceKind::MarkdownExport,
        path: path.to_path_buf(),
        version: None,
        fingerprint: fingerprint_file(path)?,
        rows_expected: rows,
        store_label: file_label(path),
    })
}

fn sidecar_kind(kind: SidecarKind) -> SourceKind {
    match kind {
        SidecarKind::Embeddings => SourceKind::EmbeddingsSidecar,
        SidecarKind::Rerank => SourceKind::RerankSidecar,
        SidecarKind::AnnIndex => SourceKind::AnnIndexSidecar,
    }
}

fn probe_sidecar(kind: SidecarKind, path: &Path) -> Result<Probe, ImportError> {
    let text = fs::read_to_string(path)?;
    let document: Value =
        serde_json::from_str(&text).map_err(|error| ImportError::Json(format!("{error}")))?;
    let Some(object) = document.as_object() else {
        return Err(ImportError::UnknownFormat(format!(
            "{}: sidecar is not a JSON object",
            path.display()
        )));
    };
    let (version, rows) = match kind {
        SidecarKind::Embeddings => {
            let version = match object.get("sidecar_version") {
                Some(value) => {
                    let version = value.as_i64().ok_or_else(|| {
                        ImportError::Json("sidecar_version is not an integer".to_string())
                    })?;
                    if version != EMBED_SIDECAR_VERSION {
                        return Err(unsupported(version, path));
                    }
                    version
                }
                None => EMBED_SIDECAR_VERSION,
            };
            let entries = object
                .keys()
                .filter(|key| key.as_str() != "sidecar_version")
                .count() as u64;
            (Some(version), entries)
        }
        SidecarKind::Rerank => {
            let Some(value) = object.get("version") else {
                return Err(ImportError::UnknownFormat(format!(
                    "{}: rerank sidecar has no version envelope",
                    path.display()
                )));
            };
            let version = value
                .as_i64()
                .ok_or_else(|| ImportError::Json("rerank version is not an integer".to_string()))?;
            if version != RERANK_CACHE_VERSION {
                return Err(unsupported(version, path));
            }
            let entries = object
                .get("entries")
                .and_then(Value::as_object)
                .map(|entries| entries.len() as u64)
                .ok_or_else(|| {
                    ImportError::UnknownFormat(format!(
                        "{}: rerank sidecar has no entries object",
                        path.display()
                    ))
                })?;
            (Some(version), entries)
        }
        SidecarKind::AnnIndex => {
            let Some(value) = object.get("sidecar_version") else {
                return Err(ImportError::UnknownFormat(format!(
                    "{}: ANN sidecar has no sidecar_version",
                    path.display()
                )));
            };
            let version = value.as_i64().ok_or_else(|| {
                ImportError::Json("sidecar_version is not an integer".to_string())
            })?;
            if version != ANN_SIDECAR_VERSION {
                return Err(unsupported(version, path));
            }
            (Some(version), 1)
        }
    };
    Ok(Probe {
        kind: sidecar_kind(kind),
        path: path.to_path_buf(),
        version,
        fingerprint: fingerprint_file(path)?,
        rows_expected: rows,
        store_label: file_label(path),
    })
}

fn sql_text(value: &SqlValue) -> Option<String> {
    match value {
        SqlValue::Text(text) => Some(text.clone()),
        SqlValue::Integer(number) => Some(number.to_string()),
        SqlValue::Real(number) => Some(number.to_string()),
        _ => None,
    }
}

fn sql_json_number(value: &SqlValue) -> Option<Value> {
    match value {
        SqlValue::Real(number) if number.is_finite() => {
            serde_json::Number::from_f64(*number).map(Value::Number)
        }
        SqlValue::Integer(number) => {
            serde_json::Number::from_f64(*number as f64).map(Value::Number)
        }
        SqlValue::Text(text) => Some(Value::String(text.clone())),
        _ => None,
    }
}

fn json_to_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        Value::Bool(flag) => flag.to_string(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn parse_object(raw: &str) -> Result<BTreeMap<String, Value>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(BTreeMap::new());
    }
    let parsed: Value = serde_json::from_str(trimmed).map_err(|error| error.to_string())?;
    match parsed {
        Value::Object(map) => Ok(map.into_iter().collect()),
        _ => Err("value is not a JSON object".to_string()),
    }
}

fn parse_tags(raw: &str) -> Result<Vec<String>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let parsed: Value = serde_json::from_str(trimmed).map_err(|error| error.to_string())?;
    match parsed {
        Value::Array(items) => Ok(items
            .iter()
            .filter(|item| !item.is_null())
            .map(json_to_string)
            .collect()),
        _ => Err("tags column is not a JSON array".to_string()),
    }
}

/// Reads every row of a source in deterministic order.
pub(crate) fn read_rows(source: &ImportSource, probe: &Probe) -> Result<Vec<RawRow>, ImportError> {
    match source {
        ImportSource::LocalStore { path } => read_local_store(path, probe),
        ImportSource::Engram { path } => read_engram(path),
        ImportSource::MemoryGraph { path } => read_memory_graph(path),
        ImportSource::GaiaState { dir } => read_gaia(dir),
        ImportSource::JsonArray { path } => read_json_array(path),
        ImportSource::Jsonl { path } => read_jsonl(path),
        ImportSource::Markdown { path } => read_markdown(path),
        ImportSource::Sidecar { kind, path } => read_sidecar(*kind, path),
    }
}

fn read_local_store(path: &Path, probe: &Probe) -> Result<Vec<RawRow>, ImportError> {
    let conn = open_read_only(path)?;
    let version = probe.version.unwrap_or(1);
    let mut statement = conn
        .prepare(
            "SELECT key, id, title, content, source, tags, valid_from, salience, valence, \
             metadata, created_at, updated_at FROM observations ORDER BY key ASC",
        )
        .map_err(sqlite_error)?;
    let mut rows_iter = statement.query([]).map_err(sqlite_error)?;
    let mut rows = Vec::new();
    while let Some(row) = rows_iter.next().map_err(sqlite_error)? {
        let key = sql_text(&row.get::<_, SqlValue>(0).map_err(sqlite_error)?).unwrap_or_default();
        let id = sql_text(&row.get::<_, SqlValue>(1).map_err(sqlite_error)?).unwrap_or_default();
        let title = sql_text(&row.get::<_, SqlValue>(2).map_err(sqlite_error)?).unwrap_or_default();
        let content_value = row.get::<_, SqlValue>(3).map_err(sqlite_error)?;
        let source_label =
            sql_text(&row.get::<_, SqlValue>(4).map_err(sqlite_error)?).unwrap_or_default();
        let tags_raw =
            sql_text(&row.get::<_, SqlValue>(5).map_err(sqlite_error)?).unwrap_or_default();
        let valid_from = sql_text(&row.get::<_, SqlValue>(6).map_err(sqlite_error)?);
        let salience = sql_json_number(&row.get::<_, SqlValue>(7).map_err(sqlite_error)?);
        let valence = sql_json_number(&row.get::<_, SqlValue>(8).map_err(sqlite_error)?);
        let metadata_raw =
            sql_text(&row.get::<_, SqlValue>(9).map_err(sqlite_error)?).unwrap_or_default();
        let created_at = sql_text(&row.get::<_, SqlValue>(10).map_err(sqlite_error)?);
        let updated_at = sql_text(&row.get::<_, SqlValue>(11).map_err(sqlite_error)?);

        let (content, decoded) = match content_value {
            SqlValue::Text(text) => (text, false),
            SqlValue::Blob(blob) if version == 2 && blob.starts_with(CONTENT_COMPRESSION_MAGIC) => {
                let inflated =
                    match super::zlib::inflate_zlib(&blob[CONTENT_COMPRESSION_MAGIC.len()..]) {
                        Ok(bytes) => bytes,
                        Err(error) => {
                            rows.push(RawRow {
                                key,
                                payload: RawPayload::Rejected {
                                    reason: "undecodable_content".to_string(),
                                    detail: error,
                                },
                            });
                            continue;
                        }
                    };
                match String::from_utf8(inflated) {
                    Ok(text) => (text, true),
                    Err(error) => {
                        rows.push(RawRow {
                            key,
                            payload: RawPayload::Rejected {
                                reason: "undecodable_content".to_string(),
                                detail: error.to_string(),
                            },
                        });
                        continue;
                    }
                }
            }
            _ => {
                rows.push(RawRow {
                    key,
                    payload: RawPayload::Rejected {
                        reason: "undecodable_content".to_string(),
                        detail: "content is neither text nor a v2 compressed blob".to_string(),
                    },
                });
                continue;
            }
        };

        let tags = match parse_tags(&tags_raw) {
            Ok(tags) => tags,
            Err(error) => {
                rows.push(RawRow {
                    key,
                    payload: RawPayload::Rejected {
                        reason: "invalid_tags".to_string(),
                        detail: error,
                    },
                });
                continue;
            }
        };
        let mut metadata = match parse_object(&metadata_raw) {
            Ok(metadata) => metadata,
            Err(error) => {
                rows.push(RawRow {
                    key,
                    payload: RawPayload::Rejected {
                        reason: "invalid_metadata".to_string(),
                        detail: error,
                    },
                });
                continue;
            }
        };
        if !source_label.is_empty() {
            metadata
                .entry("source".to_string())
                .or_insert_with(|| Value::String(source_label.clone()));
        }

        let mut input = CanonicalInput::new(content);
        input.id = if id.is_empty() {
            (!key.is_empty()).then(|| key.clone())
        } else {
            Some(id)
        };
        input.title = (!title.is_empty()).then_some(title);
        input.tags = tags;
        input.valid_from = valid_from;
        input.created_at = created_at;
        input.updated_at = updated_at;
        input.salience = salience;
        input.valence = valence;
        input.metadata = metadata;
        input.extra_transformed = decoded;
        rows.push(RawRow {
            key,
            payload: RawPayload::Canonical(Box::new(input)),
        });
    }
    Ok(rows)
}

fn read_engram(path: &Path) -> Result<Vec<RawRow>, ImportError> {
    let conn = open_read_only(path)?;
    let columns = table_columns(&conn, "observations")?;
    const CORE: [&str; 5] = ["id", "title", "content", "tags", "metadata"];
    const OPTIONAL: [&str; 11] = [
        "type",
        "project",
        "scope",
        "session_id",
        "topic_key",
        "created_at",
        "updated_at",
        "deleted_at",
        "expires_at",
        "normalized_hash",
        "revision_count",
    ];
    let wanted: Vec<&str> = CORE
        .iter()
        .copied()
        .chain(OPTIONAL.iter().copied())
        .collect();
    let projection: Vec<String> = wanted
        .iter()
        .map(|column| {
            if columns.iter().any(|existing| existing == column) {
                (*column).to_string()
            } else {
                "NULL".to_string()
            }
        })
        .collect();
    let query = format!(
        "SELECT {} FROM observations ORDER BY rowid ASC",
        projection.join(", ")
    );
    let mut statement = conn.prepare(&query).map_err(sqlite_error)?;
    let mut rows_iter = statement.query([]).map_err(sqlite_error)?;
    let mut rows = Vec::new();
    let mut index = 0usize;
    while let Some(row) = rows_iter.next().map_err(sqlite_error)? {
        index += 1;
        let id = sql_text(&row.get::<_, SqlValue>(0).map_err(sqlite_error)?).unwrap_or_default();
        let key = if id.is_empty() {
            format!("row:{index}")
        } else {
            id.clone()
        };
        let title = sql_text(&row.get::<_, SqlValue>(1).map_err(sqlite_error)?).unwrap_or_default();
        let content_value = row.get::<_, SqlValue>(2).map_err(sqlite_error)?;
        let content = match content_value {
            SqlValue::Text(text) => text,
            _ => {
                rows.push(RawRow {
                    key,
                    payload: RawPayload::Rejected {
                        reason: "undecodable_content".to_string(),
                        detail: "Engram content is not text".to_string(),
                    },
                });
                continue;
            }
        };
        let tags_raw =
            sql_text(&row.get::<_, SqlValue>(3).map_err(sqlite_error)?).unwrap_or_default();
        let tags = match parse_tags(&tags_raw) {
            Ok(tags) => tags,
            Err(_) => tags_raw
                .split(',')
                .map(|part| part.trim().to_string())
                .filter(|part| !part.is_empty())
                .collect(),
        };
        let metadata_raw =
            sql_text(&row.get::<_, SqlValue>(4).map_err(sqlite_error)?).unwrap_or_default();
        let mut metadata = match parse_object(&metadata_raw) {
            Ok(metadata) => metadata,
            Err(error) => {
                rows.push(RawRow {
                    key,
                    payload: RawPayload::Rejected {
                        reason: "invalid_metadata".to_string(),
                        detail: error,
                    },
                });
                continue;
            }
        };
        let mut created_at: Option<String> = None;
        let mut updated_at: Option<String> = None;
        for (offset, column) in OPTIONAL.iter().enumerate() {
            let value = sql_text(
                &row.get::<_, SqlValue>(CORE.len() + offset)
                    .map_err(sqlite_error)?,
            )
            .unwrap_or_default();
            if value.trim().is_empty() {
                continue;
            }
            match *column {
                "created_at" => created_at = Some(value),
                "updated_at" => updated_at = Some(value),
                other => {
                    metadata
                        .entry(other.to_string())
                        .or_insert(Value::String(value));
                }
            }
        }

        let mut input = CanonicalInput::new(content);
        input.id = (!id.is_empty()).then_some(id);
        input.title = (!title.is_empty()).then_some(title);
        input.tags = tags;
        input.created_at = created_at;
        input.updated_at = updated_at;
        input.metadata = metadata;
        rows.push(RawRow {
            key,
            payload: RawPayload::Canonical(Box::new(input)),
        });
    }
    Ok(rows)
}

fn read_memory_graph(path: &Path) -> Result<Vec<RawRow>, ImportError> {
    let conn = open_read_only(path)?;
    let mut statement = conn
        .prepare(
            "SELECT src_id, dst_id, kind, weight, valid_from, invalid_at FROM relations \
             ORDER BY src_id ASC, dst_id ASC, kind ASC",
        )
        .map_err(sqlite_error)?;
    let mut rows_iter = statement.query([]).map_err(sqlite_error)?;
    let mut rows = Vec::new();
    while let Some(row) = rows_iter.next().map_err(sqlite_error)? {
        let src_id =
            sql_text(&row.get::<_, SqlValue>(0).map_err(sqlite_error)?).unwrap_or_default();
        let dst_id =
            sql_text(&row.get::<_, SqlValue>(1).map_err(sqlite_error)?).unwrap_or_default();
        let relation_kind =
            sql_text(&row.get::<_, SqlValue>(2).map_err(sqlite_error)?).unwrap_or_default();
        let weight = sql_json_number(&row.get::<_, SqlValue>(3).map_err(sqlite_error)?);
        let valid_from = sql_text(&row.get::<_, SqlValue>(4).map_err(sqlite_error)?);
        let invalid_at = sql_text(&row.get::<_, SqlValue>(5).map_err(sqlite_error)?);

        let key = format!("{src_id}|{dst_id}|{relation_kind}");
        let content = format!("{src_id} {relation_kind} {dst_id}");

        let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
        metadata.insert("src_id".to_string(), Value::String(src_id));
        metadata.insert("dst_id".to_string(), Value::String(dst_id));
        metadata.insert("kind".to_string(), Value::String(relation_kind.clone()));
        metadata.insert("weight".to_string(), weight.unwrap_or(Value::Null));
        metadata.insert(
            "valid_from".to_string(),
            valid_from.clone().map(Value::String).unwrap_or(Value::Null),
        );
        metadata.insert(
            "invalid_at".to_string(),
            invalid_at.map(Value::String).unwrap_or(Value::Null),
        );

        let mut input = CanonicalInput::new(content.clone());
        input.title = Some(content);
        input.tags = vec![relation_kind];
        input.valid_from = valid_from.clone();
        input.created_at = valid_from;
        input.metadata = metadata;
        input.extra_transformed = true;
        rows.push(RawRow {
            key,
            payload: RawPayload::Canonical(Box::new(input)),
        });
    }
    Ok(rows)
}

fn read_gaia(dir: &Path) -> Result<Vec<RawRow>, ImportError> {
    let mut rows = Vec::new();
    for file in gaia_quarantine_files(dir) {
        let file_label = file_label(&file);
        let text = fs::read_to_string(&file)?;
        let document: Value = match serde_json::from_str(&text) {
            Ok(document) => document,
            Err(error) => {
                rows.push(RawRow {
                    key: file_label,
                    payload: RawPayload::Rejected {
                        reason: "invalid_json".to_string(),
                        detail: error.to_string(),
                    },
                });
                continue;
            }
        };
        let Some(object) = document.as_object() else {
            rows.push(RawRow {
                key: file_label,
                payload: RawPayload::Rejected {
                    reason: "invalid_quarantine_record".to_string(),
                    detail: "quarantine record is not a JSON object".to_string(),
                },
            });
            continue;
        };
        let key = object
            .get("key")
            .and_then(Value::as_str)
            .filter(|key| !key.is_empty())
            .map(|key| key.to_string())
            .unwrap_or_else(|| file_label.clone());
        let observation = object.get("observation").and_then(Value::as_object);
        let content = object
            .get("content")
            .and_then(Value::as_str)
            .filter(|content| !content.trim().is_empty())
            .or_else(|| {
                observation
                    .and_then(|observation| observation.get("content"))
                    .and_then(Value::as_str)
                    .filter(|content| !content.trim().is_empty())
            })
            .map(|content| content.to_string());
        let Some(content) = content else {
            rows.push(RawRow {
                key,
                payload: RawPayload::Rejected {
                    reason: "missing_content".to_string(),
                    detail: "quarantine record carries no content".to_string(),
                },
            });
            continue;
        };

        let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
        if let Some(reason) = object.get("reason").and_then(Value::as_str) {
            metadata.insert(
                "quarantine_reason".to_string(),
                Value::String(reason.to_string()),
            );
        }
        if let Some(expires_at) = object.get("expires_at").and_then(Value::as_str) {
            metadata.insert(
                "expires_at".to_string(),
                Value::String(expires_at.to_string()),
            );
        }
        metadata.insert("quarantine_key".to_string(), Value::String(key.clone()));
        if let Some(map) = observation
            .and_then(|observation| observation.get("metadata"))
            .and_then(Value::as_object)
        {
            for (metadata_key, metadata_value) in map {
                metadata
                    .entry(metadata_key.clone())
                    .or_insert_with(|| metadata_value.clone());
            }
        }

        let mut input = CanonicalInput::new(content);
        input.id = Some(key.clone());
        input.title = observation
            .and_then(|observation| observation.get("title"))
            .and_then(Value::as_str)
            .filter(|title| !title.trim().is_empty())
            .map(|title| title.to_string());
        input.tags = observation
            .and_then(|observation| observation.get("tags"))
            .map(|tags| match tags {
                Value::Array(items) => items
                    .iter()
                    .filter(|item| !item.is_null())
                    .map(json_to_string)
                    .collect(),
                Value::String(single) => vec![single.clone()],
                _ => Vec::new(),
            })
            .unwrap_or_default();
        input.created_at = object
            .get("created_at")
            .and_then(Value::as_str)
            .map(|created| created.to_string());
        input.valid_from = input.created_at.clone();
        input.metadata = metadata;
        input.status = rhizoma_domain::MemoryStatus::Quarantined;
        input.extra_transformed = true;
        rows.push(RawRow {
            key,
            payload: RawPayload::Canonical(Box::new(input)),
        });
    }

    for artifact in gaia_artifacts(dir) {
        let name = file_label(&artifact);
        let reason = if name == "trace.jsonl" {
            "trace_no_content"
        } else {
            "audit_not_imported"
        };
        rows.push(RawRow {
            key: name,
            payload: RawPayload::Skipped {
                reason: reason.to_string(),
            },
        });
    }
    Ok(rows)
}

fn read_json_array(path: &Path) -> Result<Vec<RawRow>, ImportError> {
    let text = fs::read_to_string(path)?;
    let document: Value =
        serde_json::from_str(&text).map_err(|error| ImportError::Json(format!("{error}")))?;
    let mut rows = Vec::new();
    match document {
        Value::Array(items) => {
            for (index, item) in items.into_iter().enumerate() {
                rows.push(RawRow {
                    key: format!("[{index}]"),
                    payload: RawPayload::External(item),
                });
            }
        }
        Value::Object(_) => rows.push(RawRow {
            key: "[0]".to_string(),
            payload: RawPayload::External(document),
        }),
        _ => {
            return Err(ImportError::UnknownFormat(format!(
                "{}: JSON export is not an array or object",
                path.display()
            )));
        }
    }
    Ok(rows)
}

fn read_jsonl(path: &Path) -> Result<Vec<RawRow>, ImportError> {
    let text = fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let key = format!("line:{}", index + 1);
        match serde_json::from_str::<Value>(line) {
            Ok(value) => rows.push(RawRow {
                key,
                payload: RawPayload::External(value),
            }),
            Err(error) => rows.push(RawRow {
                key,
                payload: RawPayload::Rejected {
                    reason: "invalid_json".to_string(),
                    detail: format!("line {}: {error}", index + 1),
                },
            }),
        }
    }
    Ok(rows)
}

fn read_markdown(path: &Path) -> Result<Vec<RawRow>, ImportError> {
    let text = fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for (index, (title, body)) in markdown_sections(&text).into_iter().enumerate() {
        rows.push(RawRow {
            key: format!("section:{}", index + 1),
            payload: RawPayload::External(json!({ "title": title, "content": body })),
        });
    }
    Ok(rows)
}

fn read_sidecar(kind: SidecarKind, path: &Path) -> Result<Vec<RawRow>, ImportError> {
    let text = fs::read_to_string(path)?;
    let document: Value =
        serde_json::from_str(&text).map_err(|error| ImportError::Json(format!("{error}")))?;
    let Some(object) = document.as_object() else {
        return Err(ImportError::UnknownFormat(format!(
            "{}: sidecar is not a JSON object",
            path.display()
        )));
    };
    let mut rows = Vec::new();
    match kind {
        SidecarKind::Embeddings => {
            for (key, value) in object {
                if key == "sidecar_version" {
                    continue;
                }
                let valid = value
                    .as_array()
                    .is_some_and(|items| items.iter().all(Value::is_number));
                if valid {
                    rows.push(RawRow {
                        key: key.clone(),
                        payload: RawPayload::Skipped {
                            reason: "cache_not_canonical".to_string(),
                        },
                    });
                } else {
                    rows.push(RawRow {
                        key: key.clone(),
                        payload: RawPayload::Rejected {
                            reason: "invalid_sidecar_entry".to_string(),
                            detail: "embedding cache entry is not a vector of numbers".to_string(),
                        },
                    });
                }
            }
        }
        SidecarKind::Rerank => {
            if let Some(entries) = object.get("entries").and_then(Value::as_object) {
                for key in entries.keys() {
                    rows.push(RawRow {
                        key: key.clone(),
                        payload: RawPayload::Skipped {
                            reason: "cache_not_canonical".to_string(),
                        },
                    });
                }
            }
        }
        SidecarKind::AnnIndex => {
            rows.push(RawRow {
                key: "ann_index".to_string(),
                payload: RawPayload::Skipped {
                    reason: "cache_not_canonical".to_string(),
                },
            });
        }
    }
    Ok(rows)
}
