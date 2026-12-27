//! Deterministic own-scenario measurement harness (FASE 7 T2).
//!
//! Numbers produced here are **synthetic, single-run, two-replica, in-process**
//! figures for the fixed workload in this module. They are not a product
//! benchmark and must be quoted with those caveats.
//!
//! Fixed workload (same shape as the ADR-017 spike):
//!
//! - `n_records` base records (content ~110 B, tags `t0,t1,t2`) created once;
//! - per sample, two replicas fork the same base state and each performs
//!   `m = n_records / 10` mutations over `k in 0..m`:
//!   - `k % 5 == 0`: both write `content` of the same record (conflict);
//!   - `k % 5 == 1`: each adds a replica-specific tag to the same record;
//!   - `k % 5 == 2`: both write `importance` of the same record (conflict);
//!   - `k % 5 == 3`: each inserts an independent record;
//!   - `k % 5 == 4`: each removes a different base tag of the same record;
//! - merge is one timed delta exchange (A builds the delta B lacks and B applies
//!   it), followed by the reverse exchange so both replicas converge.

use std::time::Instant;

use rhizoma_domain::{
    KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SemanticBody, SourceRef, Timestamp,
};

use crate::error::SyncResult;
use crate::register::FieldName;
use crate::replica::Replica;
use rhizoma_domain::AgentId;

/// Fixed own-scenario workload parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Workload {
    /// Base records created once before the measured merges.
    pub n_records: usize,
    /// Independent samples taken from the same base state.
    pub reps: usize,
}

/// Default fixed workload: 1 000 base records, 20 samples.
pub const DEFAULT_WORKLOAD: Workload = Workload {
    n_records: 1_000,
    reps: 20,
};

/// Observed numbers of one workload run.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasurementReport {
    /// Base records in the fixed workload.
    pub n_records: usize,
    /// Samples taken.
    pub reps: usize,
    /// Local mutations each replica performs per sample (`n_records / 10`).
    pub mutations_per_replica: usize,
    /// Records materialised after the two-way merge.
    pub records_after_merge: usize,
    /// Conflict records after the two-way merge.
    pub conflicts_after_merge: usize,
    /// Median of the one-direction merge samples, in milliseconds.
    pub merge_p50_ms: f64,
    /// Nearest-rank p95 of the one-direction merge samples, in milliseconds.
    pub merge_p95_ms: f64,
    /// Serialized delta bytes of the one-direction merge payload.
    pub delta_bytes: usize,
    /// Op-log entries before the checkpoint compaction.
    pub op_log_entries_before_compaction: usize,
    /// Op-log entries after the checkpoint compaction.
    pub op_log_entries_after_compaction: usize,
    /// Serialized op-log bytes before compaction.
    pub op_log_bytes_before_compaction: usize,
    /// Serialized op-log bytes after compaction.
    pub op_log_bytes_after_compaction: usize,
    /// Time spent compacting the op log at the version-vector checkpoint, in ms.
    pub compaction_time_ms: f64,
    /// Whether every sample's two-way merge reached identical state/conflicts.
    pub converged: bool,
    /// Whether re-delivering the delta was a no-op in every sample.
    pub idempotent: bool,
}

fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("static agent id is valid")
}

fn ts(ms: i64) -> Timestamp {
    Timestamp::from_millis(ms).expect("workload timestamp is valid")
}

fn record_id(index: usize) -> MemoryId {
    MemoryId::new(format!("rec-{index:06}")).expect("workload record id is valid")
}

fn base_record(id: &MemoryId, index: usize) -> MemoryRecord {
    let content = format!(
        "synthetic concept {index:06}: {}",
        "0123456789abcdef ".repeat(5)
    );
    let body = SemanticBody::new("concept", format!("definition {index:06}"), None)
        .expect("valid semantic body");
    let mut record = MemoryRecord::new(
        id.clone(),
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(body),
        Scope::Global,
        agent("agent:a"),
        SourceRef::new("rhizoma", None, None).expect("valid source"),
        ts(1_000),
    )
    .expect("valid workload record");
    record.tags.insert("t0".to_string());
    record.tags.insert("t1".to_string());
    record.tags.insert("t2".to_string());
    record.bi_temporal.record_time = ts(1_000);
    record.validate().expect("valid workload record");
    record
}

fn inserted_record(id: &MemoryId, label: &str) -> MemoryRecord {
    let content = format!("inserted by {label}: {}", "0123456789abcdef ".repeat(4));
    let body = SemanticBody::new("concept", format!("definition {label}"), None)
        .expect("valid semantic body");
    let mut record = MemoryRecord::new(
        id.clone(),
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(body),
        Scope::Global,
        agent("agent:a"),
        SourceRef::new("rhizoma", None, None).expect("valid source"),
        ts(1_000),
    )
    .expect("valid workload record");
    record.bi_temporal.record_time = ts(1_000);
    record.validate().expect("valid workload record");
    record
}

fn nearest_rank(sorted: &[f64], percentile: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((percentile * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1]
}

/// Runs the fixed workload and returns its measurements.
pub fn run_workload(workload: &Workload) -> SyncResult<MeasurementReport> {
    let n = workload.n_records.max(50);
    let reps = workload.reps.max(1);
    let m = n / 10;

    let mut origin = Replica::new(agent("agent:a"));
    for index in 0..n {
        origin.create_record(base_record(&record_id(index), index), ts(1_000))?;
    }
    let base_export = origin.export_oplog_json()?;

    let mut samples_ms: Vec<f64> = Vec::with_capacity(reps);
    let mut delta_bytes = 0usize;
    let mut records_after_merge = 0usize;
    let mut conflicts_after_merge = 0usize;
    let mut converged = true;
    let mut idempotent = true;
    let mut last_replica: Option<Replica> = None;

    for _ in 0..reps {
        let mut ra = Replica::new(agent("agent:a"));
        let mut rb = Replica::new(agent("agent:b"));
        ra.import_oplog_json_from(origin.actor(), &base_export)?;
        rb.import_oplog_json_from(origin.actor(), &base_export)?;

        for k in 0..m {
            let index = k % n;
            let rec = record_id(index);
            let at_ms = 10_000 + (k as i64) * 20;
            match k % 5 {
                0 => {
                    ra.set_field(
                        &rec,
                        FieldName::Content,
                        serde_json::json!(format!("A-edit-{k}")),
                        ts(at_ms),
                    )?;
                    rb.set_field(
                        &rec,
                        FieldName::Content,
                        serde_json::json!(format!("B-edit-{k}")),
                        ts(at_ms + 1),
                    )?;
                }
                1 => {
                    ra.add_tag(&rec, &format!("tagA{k}"), ts(at_ms))?;
                    rb.add_tag(&rec, &format!("tagB{k}"), ts(at_ms + 1))?;
                }
                2 => {
                    ra.set_field(
                        &rec,
                        FieldName::Importance,
                        serde_json::json!(0.25),
                        ts(at_ms),
                    )?;
                    rb.set_field(
                        &rec,
                        FieldName::Importance,
                        serde_json::json!(0.75),
                        ts(at_ms + 1),
                    )?;
                }
                3 => {
                    ra.create_record(
                        inserted_record(&MemoryId::new(format!("rec-newA-{k:06}"))?, "A"),
                        ts(at_ms),
                    )?;
                    rb.create_record(
                        inserted_record(&MemoryId::new(format!("rec-newB-{k:06}"))?, "B"),
                        ts(at_ms + 1),
                    )?;
                }
                _ => {
                    ra.remove_tag(&rec, "t0", ts(at_ms))?;
                    rb.remove_tag(&rec, "t1", ts(at_ms + 1))?;
                }
            }
        }

        let delta_a = ra.export_delta_json(&rb.state().version)?;
        delta_bytes = delta_a.len();
        let started = Instant::now();
        rb.import_oplog_json_from(ra.actor(), &delta_a)?;
        samples_ms.push(started.elapsed().as_secs_f64() * 1_000.0);

        let delta_b = rb.export_delta_json(&ra.state().version)?;
        ra.import_oplog_json_from(rb.actor(), &delta_b)?;

        if ra.state() != rb.state() || ra.conflicts() != rb.conflicts() {
            converged = false;
        }
        let before_redelivery = ra.state().clone();
        let redelivered = ra.import_oplog_json_from(rb.actor(), &delta_b)?;
        if redelivered.applied != 0 || ra.state() != &before_redelivery {
            idempotent = false;
        }

        records_after_merge = ra
            .state()
            .records
            .values()
            .filter(|record| record.exists())
            .count();
        conflicts_after_merge = ra.conflicts().len();
        last_replica = Some(ra);
    }

    let replica = last_replica.expect("at least one sample runs");
    let entries_before = replica.oplog().len();
    let bytes_before = replica.export_oplog_json()?.len();
    let compact_started = Instant::now();
    let mut compacted = replica;
    let report = compacted.checkpoint();
    let compaction_time_ms = compact_started.elapsed().as_secs_f64() * 1_000.0;
    let entries_after = report.retained;
    let bytes_after = compacted.export_oplog_json()?.len();

    samples_ms.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    Ok(MeasurementReport {
        n_records: n,
        reps,
        mutations_per_replica: m,
        records_after_merge,
        conflicts_after_merge,
        merge_p50_ms: nearest_rank(&samples_ms, 0.50),
        merge_p95_ms: nearest_rank(&samples_ms, 0.95),
        delta_bytes,
        op_log_entries_before_compaction: entries_before,
        op_log_entries_after_compaction: entries_after,
        op_log_bytes_before_compaction: bytes_before,
        op_log_bytes_after_compaction: bytes_after,
        compaction_time_ms,
        converged,
        idempotent,
    })
}

/// Renders one report as a stable, human-readable block.
pub fn format_report(label: &str, report: &MeasurementReport) -> String {
    format!(
        "[{label}] n={} reps={} mutations_per_replica={} | merge p50={:.3} ms p95={:.3} ms \
         delta_bytes={} | records_after_merge={} conflicts_after_merge={} | \
         compaction: entries {} -> {} bytes {} -> {} time={:.3} ms | \
         converged={} idempotent={} \
         (caveats: synthetic fixed workload, 2 replicas, single run, in-process, no disk I/O, \
         uncompressed codec)",
        report.n_records,
        report.reps,
        report.mutations_per_replica,
        report.merge_p50_ms,
        report.merge_p95_ms,
        report.delta_bytes,
        report.records_after_merge,
        report.conflicts_after_merge,
        report.op_log_entries_before_compaction,
        report.op_log_entries_after_compaction,
        report.op_log_bytes_before_compaction,
        report.op_log_bytes_after_compaction,
        report.compaction_time_ms,
        report.converged,
        report.idempotent,
    )
}
