//! The staged import pipeline: probe, backup, transform, write in committed
//! transactional batches, checkpoint in the `import_runs` resume journal,
//! rebuild indexes, verify, report (ADR Part 4.2, FASE 9 T1).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use rhizoma_domain::{MemoryId, MemoryStatus};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::dedup::{duplicate_groups, similarity_between};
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
    /// Explicit `--no-backup` safety override: skip the backup taken before the
    /// first write. Never default: every ordinary run backs up first.
    pub skip_backup: bool,
}

impl Default for ImportConfig {
    fn default() -> Self {
        Self {
            batch_size: 100,
            policy_version: 1,
            backup_path: None,
            journal_path: None,
            interrupt_after_batches: None,
            skip_backup: false,
        }
    }
}

/// One source in the dry-run [`MigrationPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanSource {
    /// Detected source shape.
    pub kind: super::report::SourceKind,
    /// Source path (directory for Gaia state).
    pub path: PathBuf,
    /// Detected schema version, when versioned.
    pub version: Option<i64>,
    /// Stable 128-bit hex fingerprint of the source bytes.
    pub fingerprint: String,
    /// Rows the probe observed.
    pub rows_expected: u64,
}

/// The dry-run migration plan emitted by the probe stage before anything is
/// backed up or written (ADR Part 4.2 stage 1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationPlan {
    /// Deterministic run id derived from the policy version and source digest.
    pub run_id: String,
    /// Policy version the mapping will be produced with.
    pub policy_version: u32,
    /// Total rows observed across sources.
    pub rows_expected: u64,
    /// Per-source probe slice.
    pub sources: Vec<PlanSource>,
    /// Unknown/unsupported source versions found (always empty when the plan
    /// succeeds: the probe refuses an unknown version loudly).
    pub unsupported: Vec<String>,
}

/// Probes every source without touching the canonical store or any backup.
pub fn plan_import(
    sources: &[ImportSource],
    policy_version: u32,
) -> Result<MigrationPlan, ImportError> {
    if sources.is_empty() {
        return Err(ImportError::InvalidInput(
            "no import sources configured".to_string(),
        ));
    }
    let probes: Vec<Probe> = sources
        .iter()
        .map(|source| source.probe())
        .collect::<Result<_, _>>()?;
    let combined = combined_fingerprint(&probes);
    let run_id = run_id_for(policy_version, &combined);
    let rows_expected = probes
        .iter()
        .map(|probe| probe.rows_expected)
        .sum::<u64>();
    Ok(MigrationPlan {
        run_id,
        policy_version,
        rows_expected,
        sources: probes
            .iter()
            .map(|probe| PlanSource {
                kind: probe.kind,
                path: probe.path.clone(),
                version: probe.version,
                fingerprint: probe.fingerprint.clone(),
                rows_expected: probe.rows_expected,
            })
            .collect(),
        unsupported: Vec::new(),
    })
}

/// Runs the full import pipeline over the configured sources.
///
/// Probing refuses an unknown source version loudly before any backup or write.
/// A completed identical run is a no-op returning the previous counts with
/// `already_imported = true`; a journal left by an interrupted run (in the
/// additive `import_runs` table or its JSON sibling) resumes at the last
/// committed batch.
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

/// Reads the persisted integrity report of one import run from `import_runs`.
pub fn stored_import_report(
    store: &Store,
    run_id: &str,
) -> Result<Option<ImportReport>, ImportError> {
    let Some(row) = store.import_run(run_id)? else {
        return Ok(None);
    };
    let journal = ImportJournal::from_state_json(&row.state_json)?;
    if let Some(report) = journal.final_report.clone() {
        return Ok(Some(report));
    }
    let verify = verify_summary(store)?;
    Ok(Some(build_report(&journal, false, verify)))
}

fn sibling_path(store_path: &Path, suffix: &str) -> PathBuf {
    let name = store_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "rhizoma.sqlite3".to_string());
    store_path.with_file_name(format!("{name}.{suffix}"))
}

fn run_id_for(policy_version: u32, combined: &str) -> String {
    format!(
        "import-{}-{}",
        policy_version,
        &combined[..16.min(combined.len())]
    )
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
        index_rebuild: journal.index_rebuild.clone(),
        verify,
    }
}

fn persist_journal(
    store: &Store,
    journal: &ImportJournal,
    journal_path: &Path,
) -> Result<(), ImportError> {
    journal.persist(journal_path)?;
    store.save_import_run(&journal.to_run_row()?)?;
    Ok(())
}

/// Marks near-duplicate paraphrases as `Superseded` (invalidated, never
/// deleted) using the audited dedup rule; the newer `valid_from` wins and a
/// tie goes to the later arrival.
fn collapse_duplicates(outcomes: &mut [Outcome]) {
    let mut record_indices: Vec<usize> = Vec::new();
    let mut contents: Vec<String> = Vec::new();
    for (index, outcome) in outcomes.iter().enumerate() {
        if let Outcome::Record { record, .. } = outcome {
            if record.status == MemoryStatus::Active {
                record_indices.push(index);
                contents.push(record.content.clone());
            }
        }
    }
    for group in duplicate_groups(&contents) {
        let survivor_position = group
            .iter()
            .copied()
            .max_by_key(|&position| {
                let record_index = record_indices[position];
                let valid_from = match &outcomes[record_index] {
                    Outcome::Record { record, .. } => record
                        .bi_temporal
                        .event_time
                        .and_then(|range| range.start)
                        .map(|start| start.millis()),
                    _ => None,
                };
                (valid_from, position)
            })
            .expect("duplicate groups are never empty");
        let survivor_index = record_indices[survivor_position];
        let survivor_id = match &outcomes[survivor_index] {
            Outcome::Record { record, .. } => record.id.as_str().to_string(),
            _ => continue,
        };
        for position in group {
            if position == survivor_position {
                continue;
            }
            let record_index = record_indices[position];
            let similarity = similarity_between(&contents[survivor_position], &contents[position]);
            if let Outcome::Record {
                record,
                transformed,
            } = &mut outcomes[record_index]
            {
                let at = record.updated_at.max(record.bi_temporal.record_time);
                if let Ok(mut closed) = record.with_invalidation(at) {
                    closed.metadata.insert(
                        "superseded_by".to_string(),
                        Value::String(survivor_id.clone()),
                    );
                    closed.metadata.insert(
                        "dedup_kind".to_string(),
                        Value::String("superseded".to_string()),
                    );
                    // Stored as a canonical decimal string so the metadata
                    // JSON round-trips byte-identically through SQLite.
                    closed.metadata.insert(
                        "dedup_similarity".to_string(),
                        Value::String(format!("{similarity}")),
                    );
                    **record = closed;
                    *transformed = true;
                }
            }
        }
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
    let run_id = run_id_for(config.policy_version, &combined);

    let store_path = store.path().to_path_buf();
    let backup_path = if config.skip_backup {
        None
    } else {
        Some(config.backup_path.clone().unwrap_or_else(|| {
            sibling_path(&store_path, "import-backup.sqlite3")
        }))
    };
    let journal_path = config
        .journal_path
        .clone()
        .unwrap_or_else(|| sibling_path(&store_path, "import-journal.json"));

    // The additive `import_runs` table is the primary resume journal; the JSON
    // sibling remains a readable mirror for older runs.
    let existing = match store.import_run(&run_id)? {
        Some(row) => Some(ImportJournal::from_state_json(&row.state_json)?),
        None => ImportJournal::load(&journal_path)?,
    };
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

    // 2. Mandatory backup before the first write (unless explicitly overridden).
    if let Some(backup_path) = &backup_path {
        store.backup(backup_path)?;
    }

    let mut journal = match matching {
        Some(journal) => journal,
        None => ImportJournal {
            run_id: run_id.clone(),
            source_fingerprint: combined,
            policy_version: config.policy_version,
            batch_size,
            backup_path: backup_path.clone(),
            completed: false,
            committed_batches: 0,
            emitted_ids: BTreeSet::new(),
            index_rebuild: Vec::new(),
            final_report: None,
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
    journal.backup_path = backup_path.clone();
    persist_journal(store, &journal, &journal_path)?;

    // 3 + 4. Transform, collapse near-duplicates and write in committed,
    // transactional, checkpointed batches.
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
        let keys: Vec<String> = rows.iter().map(|row| row.key.clone()).collect();
        let mut outcomes: Vec<Option<Outcome>> = rows
            .into_iter()
            .map(|row| Some(transform(row, &context)))
            .collect();
        // Dedup collapse runs over the source's full deterministic row order so
        // a resume at any batch boundary reaches the same decisions.
        {
            let mut flat: Vec<Outcome> = outcomes
                .iter_mut()
                .map(|slot| slot.take().expect("every outcome slot is filled once"))
                .collect();
            collapse_duplicates(&mut flat);
            for (slot, outcome) in outcomes.iter_mut().zip(flat) {
                *slot = Some(outcome);
            }
        }

        let mut cursor = journal.sources[index].committed_rows as usize;
        while cursor < outcomes.len() {
            let end = (cursor + batch_size).min(outcomes.len());
            let mut batch_records = Vec::new();
            for row_index in cursor..end {
                let source_key = keys[row_index].clone();
                let outcome = outcomes[row_index]
                    .take()
                    .expect("every pending outcome is processed once");
                match outcome {
                    Outcome::Record {
                        record,
                        mut transformed,
                    } => {
                        let mut record = *record;
                        let original_id = record.id.as_str().to_string();
                        if journal.emitted_ids.contains(&original_id) {
                            let namespaced = truncate_token(
                                &format!("{}:{original_id}", probe.kind.as_str()),
                                200,
                            );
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
                            None => batch_records.push(record.clone()),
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
                        push_rejection(
                            &mut journal,
                            index,
                            probe,
                            source_key,
                            &reason,
                            &detail,
                        );
                    }
                }
            }
            if !batch_records.is_empty() {
                store.put_batch(&batch_records)?;
            }
            journal.sources[index].committed_rows = end as u64;
            journal.committed_batches += 1;
            persist_journal(store, &journal, &journal_path)?;
            cursor = end;
            if config.interrupt_after_batches == Some(journal.committed_batches as usize) {
                let verify = verify_summary(store)?;
                let report = build_report(&journal, false, verify);
                return Err(ImportError::Interrupted(Box::new(report)));
            }
        }
    }

    // 5. Rebuild derived indexes and stamp their metadata.
    let index_meta = store.rebuild_indexes()?;
    journal.index_rebuild = vec![index_meta];

    // 6. Verify the canonical store before declaring the run complete.
    let verify = verify_summary(store)?;
    if !verify.clean {
        return Err(ImportError::Integrity(format!(
            "{} integrity problem(s) after import: {}",
            verify.problems.len(),
            verify.problems.join("; ")
        )));
    }
    journal.completed = true;
    let report = build_report(&journal, false, verify);
    journal.final_report = Some(report.clone());
    persist_journal(store, &journal, &journal_path)?;

    // 7. Integrity report.
    Ok(report)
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
