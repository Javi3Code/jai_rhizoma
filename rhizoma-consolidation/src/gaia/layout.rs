//! The caretaker's own state directory: paths, atomic writes, footprint and
//! the total disk budget (S4/S5).
//!
//! Layout under the state directory (every write is a temp sibling plus a
//! rename, so no reader ever sees a half-written artifact):
//!
//! * `state.json` — the versioned checkpoint (cursor, last run, counters);
//! * `run.lock` — the single-flight lock;
//! * `ephemeral/<run_id>/` — per-run scratch, cleaned at run end and TTL-pruned
//!   when a run crashed;
//! * `trace.jsonl` plus rotated `trace.<n>.jsonl` segments bounded by
//!   `trace_segments` / `max_trace_bytes`, the oldest segment compacted into
//!   the bounded `trace-summary.json`;
//! * `quarantine/` — `{key, content, reason, created_at, expires_at, ...}`
//!   records bounded by `max_quarantine_bytes`;
//! * `backups/` — pre-purge snapshots with a retention cap;
//! * `undo.jsonl` — the bounded undo journal;
//! * `placement_ledger.jsonl` — the placement ledger of applied actions;
//! * `invalidations.json` — the contradiction invalidation sidecar.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::gaia::config::GaiaConfig;
use crate::gaia::error::{GaiaError, GaiaResult};

/// Schema version of every caretaker document this build reads and writes.
pub const STATE_SCHEMA_VERSION: u32 = 1;

/// The observed footprint of the whole state directory, by area and total.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Footprint {
    /// Bytes per area (`state`, `lock`, `trace`, `undo`, `ledger`, `sidecar`,
    /// `quarantine`, `backups`, `ephemeral`, `restored-backups`, `other`).
    pub by_area: BTreeMap<String, u64>,
    /// Total observed bytes.
    pub total_bytes: u64,
}

impl Footprint {
    /// Bytes of one area (zero when the area is absent).
    #[must_use]
    pub fn area(&self, area: &str) -> u64 {
        self.by_area.get(area).copied().unwrap_or(0)
    }
}

/// The caretaker's state directory paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GaiaLayout {
    root: PathBuf,
}

impl GaiaLayout {
    /// Builds the layout for `state_dir`, expanding a leading `~`.
    #[must_use]
    pub fn new(state_dir: &str) -> Self {
        Self {
            root: expand_home(state_dir.trim()),
        }
    }

    /// The state directory root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// `state.json` — the versioned checkpoint.
    #[must_use]
    pub fn state_file(&self) -> PathBuf {
        self.root.join("state.json")
    }

    /// `run.lock` — the single-flight lock.
    #[must_use]
    pub fn lock_file(&self) -> PathBuf {
        self.root.join("run.lock")
    }

    /// `ephemeral/` — per-run scratch.
    #[must_use]
    pub fn ephemeral_dir(&self) -> PathBuf {
        self.root.join("ephemeral")
    }

    /// One run's scratch directory.
    #[must_use]
    pub fn scratch_dir(&self, run_id: &str) -> PathBuf {
        self.ephemeral_dir().join(run_id)
    }

    /// `trace.jsonl` — the active trace.
    #[must_use]
    pub fn trace_file(&self) -> PathBuf {
        self.root.join("trace.jsonl")
    }

    /// `trace-summary.json` — the compaction summary.
    #[must_use]
    pub fn trace_summary_file(&self) -> PathBuf {
        self.root.join("trace-summary.json")
    }

    /// One rotated trace segment.
    #[must_use]
    pub fn trace_segment(&self, index: usize) -> PathBuf {
        self.root.join(format!("trace.{index}.jsonl"))
    }

    /// `quarantine/` — the quarantine records.
    #[must_use]
    pub fn quarantine_dir(&self) -> PathBuf {
        self.root.join("quarantine")
    }

    /// One quarantine record path for `key` (a deterministic content-free name).
    #[must_use]
    pub fn quarantine_path(&self, key: &str) -> PathBuf {
        self.quarantine_dir()
            .join(format!("{:016x}.json", fnv1a64(key.as_bytes())))
    }

    /// `backups/` — the pre-purge backups.
    #[must_use]
    pub fn backups_dir(&self) -> PathBuf {
        self.root.join("backups")
    }

    /// `undo.jsonl` — the bounded undo journal.
    #[must_use]
    pub fn undo_file(&self) -> PathBuf {
        self.root.join("undo.jsonl")
    }

    /// `placement_ledger.jsonl` — the placement ledger.
    #[must_use]
    pub fn ledger_file(&self) -> PathBuf {
        self.root.join("placement_ledger.jsonl")
    }

    /// `invalidations.json` — the contradiction sidecar.
    #[must_use]
    pub fn invalidations_file(&self) -> PathBuf {
        self.root.join("invalidations.json")
    }

    /// Whether the state directory exists.
    #[must_use]
    pub fn exists(&self) -> bool {
        self.root.is_dir()
    }

    /// The observed footprint of the whole state directory.
    #[must_use]
    pub fn footprint(&self) -> Footprint {
        let mut footprint = Footprint::default();
        if !self.root.is_dir() {
            return footprint;
        }
        let mut files: Vec<PathBuf> = Vec::new();
        collect_files(&self.root, &mut files);
        files.sort();
        for path in files {
            let Ok(metadata) = fs::metadata(&path) else {
                continue;
            };
            let size = metadata.len();
            footprint.total_bytes += size;
            *footprint.by_area.entry(area_of(&path)).or_insert(0) += size;
        }
        footprint
    }

    /// Refuses loudly before any write would grow past `max_state_bytes`.
    pub fn reserve(&self, config: &GaiaConfig, delta: u64, what: &str) -> GaiaResult<()> {
        let total = self.footprint().total_bytes;
        let cap = config.max_state_bytes;
        if total.saturating_add(delta) > cap {
            return Err(GaiaError::budget(format!(
                "gaia {what} ({delta} bytes) would grow the state footprint from {total} bytes \
                 past max_state_bytes {cap}; refusing to grow (run 'status' for the observed \
                 footprint)"
            )));
        }
        Ok(())
    }

    /// Writes `data` to `path` atomically: a temp sibling, then a rename.
    pub fn atomic_write(&self, path: &Path, data: &[u8]) -> GaiaResult<()> {
        let parent = path.parent().ok_or_else(|| {
            GaiaError::invalid(format!(
                "gaia artifact {} has no parent directory",
                path.display()
            ))
        })?;
        fs::create_dir_all(parent).map_err(|error| GaiaError::io(parent, &error))?;
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("artifact");
        let temp = parent.join(format!(".{name}.{}.tmp", std::process::id()));
        if let Err(error) = fs::write(&temp, data) {
            let _ = fs::remove_file(&temp);
            return Err(GaiaError::io(&temp, &error));
        }
        if let Err(error) = fs::rename(&temp, path) {
            let _ = fs::remove_file(&temp);
            return Err(GaiaError::io(path, &error));
        }
        Ok(())
    }

    /// Reads a file as UTF-8 text; `Ok(None)` when it does not exist.
    pub fn read_text_if_present(path: &Path) -> GaiaResult<Option<String>> {
        match fs::read_to_string(path) {
            Ok(text) => Ok(Some(text)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(GaiaError::io(path, &error)),
        }
    }

    /// Removes one artifact; a missing file is not an error.
    pub fn remove_file_if_present(path: &Path) -> GaiaResult<()> {
        match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(GaiaError::io(path, &error)),
        }
    }
}

/// The footprint area of one artifact.
fn area_of(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_string();
    if name == "state.json" {
        return "state".to_string();
    }
    if name == "run.lock" {
        return "lock".to_string();
    }
    if name.starts_with("trace") {
        return "trace".to_string();
    }
    if name == "undo.jsonl" {
        return "undo".to_string();
    }
    if name == "placement_ledger.jsonl" {
        return "ledger".to_string();
    }
    if name == "invalidations.json" {
        return "sidecar".to_string();
    }
    let top = path
        .parent()
        .and_then(|parent| parent.file_name())
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    match top {
        "quarantine" | "backups" | "ephemeral" | "restored-backups" => top.to_string(),
        _ => "other".to_string(),
    }
}

fn collect_files(dir: &Path, collected: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_files(&path, collected);
        } else {
            collected.push(path);
        }
    }
}

/// Expands a leading `~` with `HOME` (no symlink resolution).
#[must_use]
pub fn expand_home(path: &str) -> PathBuf {
    if path == "~" || path.starts_with("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            let mut expanded = PathBuf::from(home);
            let rest = path.trim_start_matches('~').trim_start_matches('/');
            if !rest.is_empty() {
                expanded.push(rest);
            }
            return expanded;
        }
    }
    PathBuf::from(path)
}

/// Absolute path for the printed scheduler line (no symlink resolution).
#[must_use]
pub fn absolute_path(path: &str) -> String {
    let expanded = expand_home(path);
    if expanded.is_absolute() {
        return expanded.display().to_string();
    }
    match std::env::current_dir() {
        Ok(cwd) => cwd.join(expanded).display().to_string(),
        Err(_) => expanded.display().to_string(),
    }
}

/// FNV-1a 64-bit digest: stable across processes and releases.
#[must_use]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
