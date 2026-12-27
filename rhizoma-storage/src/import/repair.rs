//! Repair/backfill of records imported with epoch-0 timestamps.
//!
//! The pre-fix import path parsed legacy instants with the audited ISO-8601
//! subset only, so Engram `datetime('now')` instants (`YYYY-MM-DD HH:MM:SS`,
//! UTC, no offset designator) failed to parse and landed as `created_at_ms =
//! 0` (with `record_time_ms = 0` and no `valid_from`). This module re-reads
//! the configured sources through the exact same read-only readers and
//! deterministic transform the import pipeline uses, and repairs every record
//! whose canonical row still carries the epoch-0 import fingerprint:
//!
//! - only records with `created_at_ms = 0` **and** `record_time_ms = 0` are
//!   eligible; a non-zero timestamp is never overwritten;
//! - a closed (invalidated) version is skipped rather than re-dated, because
//!   repairing it would fabricate an invalidation instant;
//! - a record with no matching source row, or whose source instants are still
//!   unparseable/absent, is skipped without failing the run;
//! - every repair is written through the canonical append-only `put` contract
//!   ([`Store::put_batch`], one transaction), so history keeps the epoch-0
//!   version and the repaired version supersedes it;
//! - the run is idempotent: a second pass finds no epoch-0 fingerprint and
//!   writes nothing.

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use rhizoma_domain::{MemoryRecord, OpKind, RecordQuery, TimeRange, Timestamp};
use serde::{Deserialize, Serialize};

use super::report::ImportError;
use super::source::{ImportSource, Probe, read_rows};
use super::transform::{Outcome, SourceContext, transform, truncate_token};
use crate::store::Store;

/// What a repair run did to one record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepairAction {
    /// The record's epoch-0 timestamps were replaced with the source instants.
    Repaired,
    /// The record was left untouched; the report detail explains why.
    Skipped,
}

/// Per-record outcome of a repair run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairDetail {
    /// Record id.
    pub id: String,
    /// What the run did (or did not do) to this record.
    pub action: RepairAction,
    /// Why a skipped record was skipped; always `None` for repaired records.
    pub reason: Option<String>,
    /// `created_at_ms` after the run (unchanged when skipped).
    pub created_at_ms: i64,
    /// `updated_at_ms` after the run (unchanged when skipped).
    pub updated_at_ms: i64,
    /// `record_time_ms` after the run (unchanged when skipped).
    pub record_time_ms: i64,
    /// Event-time instant after the run, when the record carries one.
    pub valid_from_ms: Option<i64>,
}

/// Aggregate outcome of one repair run.
///
/// `scanned` counts every record examined in the canonical store. `repaired`
/// counts epoch-0 records whose timestamps were replaced. `skipped` counts
/// every record not repaired: records that are not eligible (a non-zero
/// timestamp is never overwritten) and epoch-0 records the run could not
/// safely repair. `details` carries one entry per epoch-0 record examined
/// (repaired or skipped with a reason); non-eligible records are counted in
/// `skipped` but carry no detail entry.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RepairReport {
    /// Records examined in the canonical store.
    pub scanned: u64,
    /// Epoch-0 records whose timestamps were repaired.
    pub repaired: u64,
    /// Records left untouched (not eligible, or not safely repairable).
    pub skipped: u64,
    /// Per-record outcomes for every epoch-0 record examined.
    pub details: Vec<RepairDetail>,
}

/// Source instants mapped from one transformed source row.
#[derive(Debug, Clone, Copy)]
struct SourceInstants {
    created_ms: i64,
    updated_ms: i64,
    valid_from_ms: Option<i64>,
}

/// Repairs records whose canonical row still carries the epoch-0 import
/// fingerprint (`created_at_ms = 0`, `record_time_ms = 0`) by re-reading the
/// configured sources and applying their parsed instants.
///
/// Sources are probed and read exactly like an import run (read-only, unknown
/// versions refused loudly). Repaired records are written in one transaction
/// through [`Store::put_batch`]; a failed write leaves the store unchanged and
/// the run is safe to repeat. Never overwrites a non-zero timestamp.
pub fn repair_record_timestamps(
    store: &Store,
    sources: &[ImportSource],
) -> Result<RepairReport, ImportError> {
    if sources.is_empty() {
        return Err(ImportError::InvalidInput(
            "no import sources configured".to_string(),
        ));
    }

    // 1. Probe every source (dry run, no writes) and re-read + re-transform
    //    every row through the same deterministic mapping the import pipeline
    //    uses, so the repaired instants are exactly what a fresh import would
    //    have produced.
    let probes: Vec<Probe> = sources
        .iter()
        .map(|source| source.probe())
        .collect::<Result<_, _>>()?;
    let instants = source_instants(sources, &probes)?;

    // 2. Scan the canonical store for the epoch-0 import fingerprint.
    let records = store.list(&RecordQuery::default())?;
    let mut report = RepairReport::default();
    let mut repaired_records: Vec<MemoryRecord> = Vec::new();

    for record in &records {
        report.scanned += 1;
        if record.created_at.millis() != 0 {
            // Not the epoch-0 fingerprint: never overwritten, no detail entry.
            report.skipped += 1;
            continue;
        }
        if record.bi_temporal.record_time.millis() != 0 {
            report.skipped += 1;
            report.details.push(skipped_detail(
                record,
                "record_time is non-zero: not the epoch-0 import fingerprint",
            ));
            continue;
        }
        if record.bi_temporal.invalidated_at.is_some() {
            report.skipped += 1;
            report.details.push(skipped_detail(
                record,
                "record version is closed: repairing it would fabricate an invalidation instant",
            ));
            continue;
        }
        let Some(instants) = instants.get(record.id.as_str()) else {
            report.skipped += 1;
            report.details.push(skipped_detail(
                record,
                "no matching source row carries this record id",
            ));
            continue;
        };
        if instants.created_ms == 0 {
            report.skipped += 1;
            report.details.push(skipped_detail(
                record,
                "source instants are absent or unparseable: nothing to backfill",
            ));
            continue;
        }

        let repaired = match apply_instants(record, *instants) {
            Ok(repaired) => repaired,
            Err(reason) => {
                report.skipped += 1;
                report.details.push(skipped_detail(record, &reason));
                continue;
            }
        };
        report.repaired += 1;
        report.details.push(RepairDetail {
            id: record.id.as_str().to_string(),
            action: RepairAction::Repaired,
            reason: None,
            created_at_ms: repaired.created_at.millis(),
            updated_at_ms: repaired.updated_at.millis(),
            record_time_ms: repaired.bi_temporal.record_time.millis(),
            valid_from_ms: repaired
                .bi_temporal
                .event_time
                .and_then(|range| range.start)
                .map(|start| start.millis()),
        });
        repaired_records.push(repaired);
    }

    // 3. Write every repair in one transaction through the canonical
    //    append-only contract; a failure leaves the store unchanged.
    if !repaired_records.is_empty() {
        store.put_batch(&repaired_records)?;
    }
    Ok(report)
}

/// Re-reads and re-transforms every source row, mapping record id to the
/// instants the deterministic transform derived from it. Colliding ids are
/// mapped the way the import pipeline namespaces them (a later occurrence of
/// an id becomes `{kind}:{id}`), so repaired stores match either shape.
fn source_instants(
    sources: &[ImportSource],
    probes: &[Probe],
) -> Result<BTreeMap<String, SourceInstants>, ImportError> {
    let mut instants: BTreeMap<String, SourceInstants> = BTreeMap::new();
    // Global across sources, mirroring the pipeline's `emitted_ids`.
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for (index, source) in sources.iter().enumerate() {
        let probe = &probes[index];
        let rows = read_rows(source, probe)?;
        let context = SourceContext {
            system: probe.kind.as_str(),
            store: probe.store_label.clone(),
        };
        for row in rows {
            let Outcome::Record { record, .. } = transform(row, &context) else {
                continue;
            };
            let id = record.id.as_str().to_string();
            let row_instants = SourceInstants {
                created_ms: record.created_at.millis(),
                updated_ms: record.updated_at.millis(),
                valid_from_ms: record
                    .bi_temporal
                    .event_time
                    .and_then(|range| range.start)
                    .map(|start| start.millis()),
            };
            if seen.insert(id.clone()) {
                instants.insert(id, row_instants);
            } else {
                let namespaced = truncate_token(&format!("{}:{id}", probe.kind.as_str()), 200);
                instants.entry(namespaced).or_insert(row_instants);
            }
        }
    }
    Ok(instants)
}

/// Builds the repaired copy of one epoch-0 record: the source instants replace
/// the epoch-0 timestamps, a non-zero `updated_at` is never lowered, and a
/// parseable source `valid_from` becomes the event-time instant (mirroring the
/// import transform). The record is re-validated before it is written.
fn apply_instants(record: &MemoryRecord, instants: SourceInstants) -> Result<MemoryRecord, String> {
    let created = timestamp(instants.created_ms, "created_at")?;
    let updated_ms = instants.updated_ms.max(instants.created_ms);
    let updated = timestamp(updated_ms, "updated_at")?;

    let mut repaired = record.clone();
    repaired.created_at = created;
    // Never lower an existing non-zero updated_at.
    repaired.updated_at = if record.updated_at.millis() > updated_ms {
        record.updated_at
    } else {
        updated
    };
    repaired.bi_temporal.record_time = created;

    // The buggy import stamped the import contribution at the epoch; repair it
    // together with the record timestamps.
    for contribution in &mut repaired.provenance.contributions {
        if contribution.at.millis() == 0 && contribution.operation == OpKind::Import {
            contribution.at = created;
        }
    }

    // Mirror the import transform: a parseable source `valid_from` becomes the
    // event-time instant, and only when the record carries no event time.
    if repaired.bi_temporal.event_time.is_none() {
        if let Some(valid_from_ms) = instants.valid_from_ms.filter(|millis| *millis != 0) {
            let valid_from = timestamp(valid_from_ms, "valid_from")?;
            repaired.bi_temporal.event_time = Some(TimeRange::point(valid_from));
        }
    }

    repaired
        .validate()
        .map_err(|error| format!("repaired record violates its invariants: {error}"))?;
    Ok(repaired)
}

fn timestamp(millis: i64, field: &str) -> Result<Timestamp, String> {
    Timestamp::from_millis(millis).map_err(|error| format!("invalid {field} instant: {error}"))
}

fn skipped_detail(record: &MemoryRecord, reason: &str) -> RepairDetail {
    RepairDetail {
        id: record.id.as_str().to_string(),
        action: RepairAction::Skipped,
        reason: Some(reason.to_string()),
        created_at_ms: record.created_at.millis(),
        updated_at_ms: record.updated_at.millis(),
        record_time_ms: record.bi_temporal.record_time.millis(),
        valid_from_ms: record
            .bi_temporal
            .event_time
            .and_then(|range| range.start)
            .map(|start| start.millis()),
    }
}
