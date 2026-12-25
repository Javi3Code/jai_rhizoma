//! Resume journal of the import pipeline (ADR Part 4.2 stage 4).
//!
//! The journal is a deterministic sibling file of the canonical store
//! (`<store-file>.import-journal.json`). It stores the source fingerprint, the
//! policy version, the last committed batch and the per-source cursor and
//! counts, so an interrupted run resumes at the last committed batch and a
//! completed run is an idempotent no-op. It never carries record content.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{ImportRunRow, IndexMeta};

use super::report::{Counts, ImportError, ImportReport, RejectedRow, SourceKind};

/// Journal record of one source.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct JournalSource {
    pub kind: SourceKind,
    pub path: PathBuf,
    pub version: Option<i64>,
    pub fingerprint: String,
    pub rows_total: u64,
    pub committed_rows: u64,
    pub counts: Counts,
    pub rejected_rows: Vec<RejectedRow>,
    pub skipped_rows: Vec<RejectedRow>,
}

/// Checkpoint of one import run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ImportJournal {
    pub run_id: String,
    pub source_fingerprint: String,
    pub policy_version: u32,
    pub batch_size: usize,
    pub backup_path: Option<PathBuf>,
    pub completed: bool,
    pub committed_batches: u64,
    pub emitted_ids: BTreeSet<String>,
    pub sources: Vec<JournalSource>,
    #[serde(default)]
    pub index_rebuild: Vec<IndexMeta>,
    #[serde(default)]
    pub final_report: Option<ImportReport>,
}

impl ImportJournal {
    /// Loads a journal when present; a missing journal is `None`.
    pub(crate) fn load(path: &Path) -> Result<Option<Self>, ImportError> {
        if !path.is_file() {
            return Ok(None);
        }
        let text = fs::read_to_string(path)?;
        let journal: Self = serde_json::from_str(&text)
            .map_err(|error| ImportError::Json(format!("import journal: {error}")))?;
        Ok(Some(journal))
    }

    /// Persists the journal atomically (sibling temp file plus rename).
    pub(crate) fn persist(&self, path: &Path) -> Result<(), ImportError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let body = serde_json::to_string(self)
            .map_err(|error| ImportError::Json(format!("import journal: {error}")))?;
        let temp = path.with_extension("json.tmp");
        fs::write(&temp, body)?;
        fs::rename(&temp, path)?;
        Ok(())
    }

    /// Parses a journal serialized inside an `import_runs` state row.
    pub(crate) fn from_state_json(state_json: &str) -> Result<Self, ImportError> {
        serde_json::from_str(state_json)
            .map_err(|error| ImportError::Json(format!("import_runs state: {error}")))
    }

    /// The `import_runs` row facing representation of this journal.
    pub(crate) fn to_run_row(&self) -> Result<ImportRunRow, ImportError> {
        let cursor: Vec<serde_json::Value> = self
            .sources
            .iter()
            .map(|source| {
                serde_json::json!({
                    "kind": source.kind,
                    "path": source.path,
                    "version": source.version,
                    "fingerprint": source.fingerprint,
                    "rows_total": source.rows_total,
                    "committed_rows": source.committed_rows,
                    "counts": source.counts,
                })
            })
            .collect();
        let mut totals = Counts::default();
        for source in &self.sources {
            let mut counts = source.counts;
            counts.pending = source.rows_total.saturating_sub(source.committed_rows);
            totals.add(&counts);
        }
        let cursor_json = serde_json::to_string(&cursor)
            .map_err(|error| ImportError::Json(format!("import cursor: {error}")))?;
        let counts_json = serde_json::to_string(&totals)
            .map_err(|error| ImportError::Json(format!("import counts: {error}")))?;
        let state_json = serde_json::to_string(self)
            .map_err(|error| ImportError::Json(format!("import state: {error}")))?;
        Ok(ImportRunRow {
            run_id: self.run_id.clone(),
            policy_version: self.policy_version,
            source_fingerprint: self.source_fingerprint.clone(),
            batch_size: self.batch_size,
            backup_path: self
                .backup_path
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
            cursor_json,
            counts_json,
            completed: self.completed,
            committed_batches: self.committed_batches,
            state_json,
        })
    }
}
