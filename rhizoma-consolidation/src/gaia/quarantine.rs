//! The quarantine: `{key, content, reason, created_at, expires_at}` records
//! bounded by `max_quarantine_bytes`, with TTL expiry, undo and restore.
//!
//! A quarantine record keeps the full pre-state payload (`observation`) so a
//! restore rewrites the exact previous version — content, tags, provenance,
//! validity and metadata — never a lossy copy. Deletion happens only through
//! the explicit `expire()`, and only for entries whose `expires_at` reached
//! the injected clock.

use std::path::PathBuf;

use rhizoma_domain::MemoryRecord;
use serde::{Deserialize, Serialize};

use crate::gaia::error::{GaiaError, GaiaResult};
use crate::gaia::instant::parse_iso;
use crate::gaia::layout::GaiaLayout;

/// One quarantine record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuarantineEntry {
    /// Key (record id) of the quarantined row.
    pub key: String,
    /// Content copy of the quarantined row.
    pub content: String,
    /// Closed reason (`retention-low`, `superseded`).
    pub reason: String,
    /// ISO-8601 instant the record entered the quarantine.
    pub created_at: String,
    /// ISO-8601 instant the record expires at.
    pub expires_at: String,
    /// The exact pre-state record, when the entry carries one.
    #[serde(default)]
    pub observation: Option<MemoryRecord>,
    /// ISO-8601 instant the record was restored, when it was.
    #[serde(default)]
    pub restored_at: Option<String>,
    /// ISO-8601 instant the purge was undone, when it was.
    #[serde(default)]
    pub undone_at: Option<String>,
    /// Pre-purge backup path, when one was created.
    #[serde(default)]
    pub backup: Option<String>,
    /// Run that produced the entry.
    #[serde(default)]
    pub run_id: Option<String>,
}

/// One quarantine record file: its path and its parsed entry.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredQuarantine {
    /// Path of the quarantine record file.
    pub path: PathBuf,
    /// The parsed record.
    pub entry: QuarantineEntry,
}

impl QuarantineEntry {
    /// Whether the entry reached its expiry at `now_ms` (inclusive).
    #[must_use]
    pub fn is_expired(&self, now_ms: i64) -> bool {
        parse_iso(&self.expires_at).is_some_and(|expires| expires <= now_ms)
    }

    /// Whether the entry was already restored.
    #[must_use]
    pub fn is_restored(&self) -> bool {
        self.restored_at.is_some()
    }

    /// Whether the purge that created the entry was undone.
    #[must_use]
    pub fn is_undone(&self) -> bool {
        self.undone_at.is_some()
    }
}

/// Lists every readable quarantine record, sorted by key.
#[must_use]
pub fn records(layout: &GaiaLayout) -> Vec<StoredQuarantine> {
    let dir = layout.quarantine_dir();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        })
        .collect();
    paths.sort();
    let mut stored = Vec::new();
    for path in paths {
        let Ok(Some(text)) = GaiaLayout::read_text_if_present(&path) else {
            continue;
        };
        let Ok(entry) = serde_json::from_str::<QuarantineEntry>(&text) else {
            continue;
        };
        if entry.key.trim().is_empty() {
            continue;
        }
        stored.push(StoredQuarantine { path, entry });
    }
    stored.sort_by(|left, right| left.entry.key.cmp(&right.entry.key));
    stored
}

/// The observed bytes of the quarantine records.
#[must_use]
pub fn bytes(layout: &GaiaLayout) -> u64 {
    records(layout)
        .iter()
        .filter_map(|stored| std::fs::metadata(&stored.path).ok())
        .map(|metadata| metadata.len())
        .sum()
}

/// Writes one quarantine record atomically.
pub fn write_entry(layout: &GaiaLayout, entry: &QuarantineEntry) -> GaiaResult<()> {
    let data = serde_json::to_vec(entry)
        .map_err(|error| GaiaError::invalid(format!("quarantine record: {error}")))?;
    layout.atomic_write(&layout.quarantine_path(&entry.key), &data)
}

/// Serializes one quarantine record to the exact bytes the cap counts.
pub fn encoded(entry: &QuarantineEntry) -> GaiaResult<Vec<u8>> {
    serde_json::to_vec(entry)
        .map_err(|error| GaiaError::invalid(format!("quarantine record: {error}")))
}

/// Deletes ONLY expired quarantine entries (the documented cap policy) and
/// returns the keys that were deleted.
pub fn prune_expired(layout: &GaiaLayout, now_ms: i64) -> GaiaResult<Vec<String>> {
    let mut expired = Vec::new();
    for stored in records(layout) {
        if stored.entry.is_expired(now_ms) {
            GaiaLayout::remove_file_if_present(&stored.path)?;
            expired.push(stored.entry.key);
        }
    }
    Ok(expired)
}

/// Counts the quarantine entries whose expiry reached `now_ms`.
#[must_use]
pub fn expired_count(layout: &GaiaLayout, now_ms: i64) -> usize {
    records(layout)
        .iter()
        .filter(|stored| stored.entry.is_expired(now_ms))
        .count()
}
