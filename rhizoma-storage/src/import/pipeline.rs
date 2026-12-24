//! The staged import pipeline: probe, backup, transform, write in committed
//! batches, checkpoint, verify, report (ADR Part 4.2).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use rhizoma_domain::MemoryId;
use serde_json::Value;

use super::hash::fingerprint_bytes;
use super::journal::{ImportJournal, JournalSource};
use super::report::{
    Counts, ImportError, ImportReport, RejectedRow, SourceReport, VerifySummary,
};
use super::source::{ImportSource, Probe};
use super::transform::{truncate_token, transform, Outcome, SourceContext};
use crate::store::Store;

/// Configuration of one import run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportConfig {
    /// Number of rows committed per checkpointed batch (clamped to >= 1).
    pub batch_size: usize,
    /// Policy version the mapping was produced with; part of the run id.
    pub policy_version: u32,
    /// Backup destination; defaults to `<store-file>.import-backup.sqlite3`.
    pub backup_path: Option<PathBuf>,
    /// Resume journal path; defaults to `<store-file>.import-journal.json`.
    pub journal_path: Option<PathBuf>,
    /// Injected fault: stop after committing this many batches (for resume
    /// tests and interrupted-run drills). `None` never interrupts.
    pub interrupt_after_batches: Option<usize>,
}

impl Default for ImportConfig {
    fn default() -> Self {
        Self {
            batch_size: 100,
            policy_version: 1,
            backup_path: None,
            journal_path: None,
            interrupt_after_batches: None,
        }
    }
}

/// Runs the full import pipeline over the configured sources.
///
/// Probing refuses an unknown source version loudly before any backup or write.
/// A completed identical run is a no-op returning the previous counts with
/// `already_imported = true`; a journal left by an interrupted run resumes at
/// the last committed batch.
pub fn import(
    store: &Store,
    sources: &[ImportSource],
    config: &ImportConfig,
) -> Result<ImportReport, ImportError> {
    run(store, sources, config, false)
}

/// Resumes an interrupted import run at its last committed batch.
///
/// Fails with [`ImportError::InvalidInput`] when no matching journal exists.
pub fn resume_import(
    store: &Store,
    sources: &[ImportSource],
    config: &ImportConfig,
) -> Result<ImportReport, ImportError> {
    run(store, sources, config, true)
}

fn sibling_path(store_path: &Path, suffix: &str) -> PathBuf {
    let name = store_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "rhizoma.sqlite3".to_string());
    store_path.with_file_name(format!("{name}.{suffix}"))
}

fn combined_fingerprint(probes: &[Probe]) -> String {
    let mut data = Vec::new();
    for probe in probes {
        data.extend_from_slice(probe.kind.as_str().as_bytes());
        data.push(0);
        data.extend_from_slice(probe.fingerprint.as_bytes());
        data.push(0);
    }
    fingerprint_bytes(&data)
}

fn verify_summary(store: &Store) -> Result<VerifySummary, ImportError> {
    let report = store.verify()?;
    Ok(VerifySummary {
        clean: report.is_clean(),
        checked_records: report.checked_records,
        checked_history_rows: report.checked_history_rows,
        write_counter: report.write_counter,
        problems: report
            .problems
            .iter()
            .map(|problem| problem.detail.clone())
            .collect(),
    })
}

fn build_report(
    journal: &ImportJournal,
    already_imported: bool,
    verify: VerifySummary,
) -> ImportReport {
    let mut sources = Vec::with_capacity(journal.sources.len());
    let mut totals = Counts::default();
    let mut rejected_rows = Vec::new();
    let mut skipped_rows = Vec::new();
    for source in &journal.sources {
        let mut counts = source.counts;
        counts.pending = source.rows_total.saturating_sub(source.committed_rows);
        totals.add(&counts);
        rejected_rows.extend(source.rejected_rows.iter().cloned());
        skipped_rows.extend(source.skipped_rows.iter().cloned());
        sources.push(SourceReport {
            kind: source.kind,
            path: source.path.clone(),
            version: source.version,
            fingerprint: source.fingerprint.clone(),
            rows_total: source.rows_total,
            imported: counts.imported,
            transformed: counts.transformed,
            rejected: counts.rejected,
            pending: counts.pending,
            skipped: counts.skipped,
            rejected_rows: source.rejected_rows.clone(),
            skipped_rows: source.skipped_rows.clone(),
        });
    }
    ImportReport {
        run_id: journal.run_id.clone(),
        policy_version: journal.policy_version,
        backup_path: journal.backup_path.clone(),
        already_imported,
        sources,
        imported: totals.imported,
        transformed: totals.transformed,
        rejected: totals.rejected,
        pending: totals.pending,
        skipped: totals.skipped,
        rejected_rows,
        skipped_rows,
        verify,
    }
}

fn run(
    store: &Store,
    sources: &[ImportSource],
    config: &ImportConfig,
    require_journal: bool,
) -> Result<ImportReport, ImportError> {
    if sources.is_empty() {
        return Err(ImportError::InvalidInput(
            "no import sources configured".to_string(),
        ));
    }
    let batch_size = config.batch_size.max(1);

    // 1. Probe: detect every shape/version and fingerprint before any write.
    let probes: Vec<Probe> = sources
        .iter()
        .map(|source| source.probe())
        .collect::<Result<_, _>>()?;
    let combined = combined_fingerprint(&probes);
    let run_id = format!(
        "import-{}-{}",
        config.policy_version,
        &combined[..16.min(combined.len())]
    );

    let store_path = store.path().to_path_buf();
    let backup_path = config
        .backup_path
        .clone()
        .unwrap_or_else(|| sibling_path(&store_path, "import-backup.sqlite3"));
    let journal_path = config
        .journal_path
        .clone()
        .unwrap_or_else(|| sibling_path(&store_path, "import-journal.json"));

    let existing = ImportJournal::load(&journal_path)?;
    let matching = existing
        .as_ref()
        .filter(|journal| {
            journal.run_id == run_id
                && journal.policy_version == config.policy_version
                && journal.sources.len() == probes.len()
        })
        .cloned();

    if require_journal && matching.is_none() {
        return Err(ImportError::InvalidInput(format!(
            "no import journal for run {run_id} to resume"
        )));
    }
    if let Some(journal) = &matching {
        if journal.completed {
            let verify = verify_summary(store)?;
            return Ok(build_report(journal, true, verify));
        }
    }

    // 2. Backup before the first write (always, including on resume).
    store.backup(&backup_path)?;

    let mut journal = match matching {
        Some(journal) => journal,
        None => ImportJournal {
            run_id: run_id.clone(),
            source_fingerprint: combined,
            policy_version: config.policy_version,
            batch_size,
            backup_path: Some(backup_path.clone()),
            completed: false,
            committed_batches: 0,
            emitted_ids: BTreeSet::new(),
            sources: probes
                .iter()
                .map(|probe| JournalSource {
                    kind: probe.kind,
                    path: probe.path.clone(),
                    version: probe.version,
                    fingerprint: probe.fingerprint.clone(),
                    rows_total: probe.rows_expected,
                    committed_rows: 0,
                    counts: Counts::default(),
                    rejected_rows: Vec::new(),
                    skipped_rows: Vec::new(),
                })
                .collect(),
        },
    };
    journal.batch_size = batch_size;
    journal.backup_path = Some(backup_path.clone());
    journal.persist(&journal_path)?;

    // 3 + 4. Transform and write in committed, checkpointed batches.
    for (index, source) in sources.iter().enumerate() {
        let probe = &probes[index];
        let rows = super::source::read_rows(source, probe)?;
        if rows.len() as u64 != journal.sources[index].rows_total {
            return Err(ImportError::Integrity(format!(
                "source {} changed between probe and read",
                probe.path.display()
            )));
        }
        let context = SourceContext {
            system: probe.kind.as_str(),
            store: probe.store_label.clone(),
        };
        let mut cursor = journal.sources[index].committed_rows as usize;
        while cursor < rows.len() {
            let end = (cursor + batch_size).min(rows.len());
            for row in rows[cursor..end].iter().cloned() {
                let source_key = row.key.clone();
                match transform(row, &context) {
                    Outcome::Record {
                        record,
                        mut transformed,
                    } => {
                        let mut record = *record;
                        let original_id = record.id.as_str().to_string();
                        if journal.emitted_ids.contains(&original_id) {
                            let namespaced =
                                truncate_token(&format!("{}:{original_id}", probe.kind.as_str()), 200);
                            if journal.emitted_ids.contains(&namespaced) {
                                push_rejection(
                                    &mut journal,
                                    index,
                                    probe,
                                    source_key,
                                    "duplicate_id",
                                    "record id collides with an earlier imported record",
                                );
                                continue;
                            }
                            match MemoryId::new(namespaced) {
                                Ok(new_id) => {
                                    record.id = new_id;
                                    record.metadata.insert(
                                        "original_id".to_string(),
                                        Value::String(original_id),
                                    );
                                    transformed = true;
                                }
                                Err(error) => {
                                    push_rejection(
                                        &mut journal,
                                        index,
                                        probe,
                                        source_key,
                                        "invalid_id",
                                        &error.to_string(),
                                    );
                                    continue;
                                }
                            }
                        }

                        match store.get(&record.id, None)? {
                            Some(existing) if existing == record => {}
                            Some(_) => {
                                return Err(ImportError::Conflict(format!(
                                    "record {} already exists in the canonical store with \
                                     different content",
                                    record.id.as_str()
                                )));
                            }
                            None => store.put(&record)?,
                        }
                        journal
                            .emitted_ids
                            .insert(record.id.as_str().to_string());
                        if transformed {
                            journal.sources[index].counts.transformed += 1;
                        } else {
                            journal.sources[index].counts.imported += 1;
                        }
                    }
                    Outcome::Skipped { reason } => {
                        journal.sources[index].counts.skipped += 1;
                        journal.sources[index].skipped_rows.push(RejectedRow {
                            source: probe.kind.as_str().to_string(),
                            source_key,
                            reason,
                            detail: "derived cache or audit artifact, not canonical truth"
                                .to_string(),
                        });
                    }
                    Outcome::Rejected { reason, detail } => {
                        push_rejection(&mut journal, index, probe, source_key, &reason, &detail);
                    }
                }
            }
            journal.sources[index].committed_rows = end as u64;
            journal.committed_batches += 1;
            journal.persist(&journal_path)?;
            cursor = end;
            if config.interrupt_after_batches == Some(journal.committed_batches as usize) {
                let verify = verify_summary(store)?;
                let report = build_report(&journal, false, verify);
                return Err(ImportError::Interrupted(Box::new(report)));
            }
        }
    }

    // 6. Verify the canonical store before declaring the run complete.
    let verify = verify_summary(store)?;
    if !verify.clean {
        return Err(ImportError::Integrity(format!(
            "{} integrity problem(s) after import",
            verify.problems.len()
        )));
    }
    journal.completed = true;
    journal.persist(&journal_path)?;

    // 7. Integrity report.
    Ok(build_report(&journal, false, verify))
}

fn push_rejection(
    journal: &mut ImportJournal,
    index: usize,
    probe: &Probe,
    source_key: String,
    reason: &str,
    detail: &str,
) {
    journal.sources[index].counts.rejected += 1;
    journal.sources[index].rejected_rows.push(RejectedRow {
        source: probe.kind.as_str().to_string(),
        source_key,
        reason: reason.to_string(),
        detail: detail.to_string(),
    });
}
