//! Product-health metric panel (T5, S6): behaviour-first tests for the pure,
//! deterministic composition over caller-hand-in sources — the usage ledger
//! snapshot, the memory-health counts, the Gaia caretaker state and the doctor
//! report. Every pin goes through the public interface; no I/O beyond the
//! ledger fixture, no clock, no randomness.

use std::collections::BTreeMap;

use rhizoma_consolidation::health::{
    GaiaHealthInput, HEALTH_SCHEMA_ID, HealthInputs, HealthPanel, HealthSource, MemoryHealthCounts,
};
use rhizoma_consolidation::{GaiaAuditCounters, GaiaCounters, QuarantineStatus, gaia::LastRun};
use rhizoma_observability::{
    LedgerConfig, LedgerSnapshot, ObservabilityConfig, ObservabilityDoctorReport, RecordKind,
    RecordOutcome, UsageLedger, read_ledger,
};
use tempfile::TempDir;

/// A ledger snapshot for `outcomes`, built through the public ledger API over
/// a fresh system temp directory (removed on drop).
fn snapshot_with(outcomes: &[RecordOutcome]) -> LedgerSnapshot {
    let dir = TempDir::new().expect("temp dir");
    let path = dir.path().join("ledger.jsonl");
    let ledger =
        UsageLedger::new(LedgerConfig::new(&path).with_enabled(true)).expect("enabled ledger");
    ledger
        .open_epoch("run-000001", "0.1.0", 1_700_000_000_000)
        .expect("epoch opens");
    for outcome in outcomes {
        ledger
            .record(RecordKind::Query, *outcome, "content", None)
            .expect("record appends");
    }
    read_ledger(&path).expect("ledger reads back")
}

/// A last-run summary with `actions` mutating actions.
fn last_run(actions: usize) -> LastRun {
    LastRun {
        run_id: "run-000001".to_string(),
        started_at: "2026-01-01T00:00:00Z".to_string(),
        finished_at: "2026-01-01T00:00:01Z".to_string(),
        cursor_before: None,
        cursor_after: None,
        window_count: 3,
        actions,
        capped: false,
        ops: BTreeMap::new(),
        footprint_bytes: 10,
    }
}

fn default_gaia_input<'a>(
    audit: &'a GaiaAuditCounters,
    counters: &'a GaiaCounters,
    quarantine: &'a QuarantineStatus,
) -> GaiaHealthInput<'a> {
    GaiaHealthInput {
        audit,
        counters,
        last_run: None,
        quarantine,
    }
}

#[test]
fn empty_ledger_reports_absent_rates_not_zero_over_zero() {
    // An epoch with zero records, and a ledger file that never existed, both
    // compose the section with total 0 and rates `None` — never 0.0/0.0 or NaN.
    let empty_epoch = snapshot_with(&[]);
    let panel = HealthPanel::compose(HealthInputs {
        ledger: Some(&empty_epoch),
        memory: None,
        gaia: None,
        doctor: None,
    });
    let retrieval = panel.retrieval.expect("ledger source present");
    assert_eq!(retrieval.source, HealthSource::UsageLedger);
    assert_eq!(retrieval.total, 0);
    assert!(retrieval.outcome_counts.is_empty());
    assert_eq!(retrieval.hit_rate, None);
    assert_eq!(retrieval.abstain_rate, None);
    assert_eq!(retrieval.degraded_rate, None);

    let missing_dir = TempDir::new().expect("temp dir");
    let missing_path = missing_dir.path().join("never-written-ledger.jsonl");
    let missing = read_ledger(&missing_path).expect("missing ledger reads as empty");
    let panel = HealthPanel::compose(HealthInputs {
        ledger: Some(&missing),
        memory: None,
        gaia: None,
        doctor: None,
    });
    let retrieval = panel.retrieval.expect("ledger source present");
    assert_eq!(retrieval.total, 0);
    assert_eq!(retrieval.hit_rate, None);
    assert_eq!(retrieval.abstain_rate, None);
    assert_eq!(retrieval.degraded_rate, None);
}

#[test]
fn all_ok_outcomes_give_hit_rate_one() {
    let snapshot = snapshot_with(&[RecordOutcome::Ok; 3]);
    let panel = HealthPanel::compose(HealthInputs {
        ledger: Some(&snapshot),
        memory: None,
        gaia: None,
        doctor: None,
    });
    let retrieval = panel.retrieval.expect("retrieval section");
    assert_eq!(retrieval.total, 3);
    assert_eq!(retrieval.outcome_counts.get(&RecordOutcome::Ok), Some(&3));
    assert_eq!(retrieval.hit_rate, Some(1.0));
    assert_eq!(retrieval.abstain_rate, Some(0.0));
    assert_eq!(retrieval.degraded_rate, Some(0.0));
}

#[test]
fn mixed_outcomes_give_exact_rates_and_keep_error_count() {
    let snapshot = snapshot_with(&[
        RecordOutcome::Ok,
        RecordOutcome::Ok,
        RecordOutcome::Abstain,
        RecordOutcome::Degraded,
        RecordOutcome::Error,
    ]);
    let panel = HealthPanel::compose(HealthInputs {
        ledger: Some(&snapshot),
        memory: None,
        gaia: None,
        doctor: None,
    });
    let retrieval = panel.retrieval.expect("retrieval section");
    assert_eq!(retrieval.total, 5);
    assert_eq!(retrieval.outcome_counts.get(&RecordOutcome::Ok), Some(&2));
    assert_eq!(
        retrieval.outcome_counts.get(&RecordOutcome::Abstain),
        Some(&1)
    );
    assert_eq!(
        retrieval.outcome_counts.get(&RecordOutcome::Degraded),
        Some(&1)
    );
    assert_eq!(
        retrieval.outcome_counts.get(&RecordOutcome::Error),
        Some(&1)
    );
    assert_eq!(retrieval.hit_rate, Some(0.4));
    assert_eq!(retrieval.abstain_rate, Some(0.2));
    assert_eq!(retrieval.degraded_rate, Some(0.2));
}

#[test]
fn single_record_rates_are_finite_not_nan() {
    let snapshot = snapshot_with(&[RecordOutcome::Abstain]);
    let panel = HealthPanel::compose(HealthInputs {
        ledger: Some(&snapshot),
        memory: None,
        gaia: None,
        doctor: None,
    });
    let retrieval = panel.retrieval.expect("retrieval section");
    assert_eq!(retrieval.hit_rate, Some(0.0));
    assert_eq!(retrieval.abstain_rate, Some(1.0));
    assert_eq!(retrieval.degraded_rate, Some(0.0));
}

#[test]
fn absent_sources_report_absent_sections_never_zero() {
    let panel = HealthPanel::compose(HealthInputs {
        ledger: None,
        memory: None,
        gaia: None,
        doctor: None,
    });
    assert_eq!(panel.schema, HEALTH_SCHEMA_ID);
    assert_eq!(panel.retrieval, None);
    assert_eq!(panel.memory, None);
    assert_eq!(panel.gaia, None);
    assert_eq!(panel.product_checks, None);
}

#[test]
fn memory_counts_pass_through_with_their_source() {
    let counts = MemoryHealthCounts {
        contradictions: 3,
        duplicates: 2,
        stale: 7,
        quarantined: 1,
    };
    let panel = HealthPanel::compose(HealthInputs {
        ledger: None,
        memory: Some(&counts),
        gaia: None,
        doctor: None,
    });
    let memory = panel.memory.expect("memory section");
    assert_eq!(memory.source, HealthSource::MemoryHealth);
    assert_eq!(memory.contradictions, 3);
    assert_eq!(memory.duplicates, 2);
    assert_eq!(memory.stale, 7);
    assert_eq!(memory.quarantined, 1);
}

#[test]
fn gaia_section_composes_audit_actions_expired_and_pending() {
    let audit = GaiaAuditCounters {
        duplicates_removed: 4,
        contradictions_detected: 2,
        obsolete_retired: 1,
        false_positives: 1,
        restores_needed: 1,
        important_info_lost: 0,
    };
    let counters = GaiaCounters {
        ops: 12,
        cure_actions: 9,
        expired: 6,
        quarantined: 5,
        ..GaiaCounters::default()
    };
    let quarantine = QuarantineStatus {
        records: 5,
        expired: 2,
        bytes: 100,
    };

    // No run summary yet: actions fall back to the lifetime cure-action count.
    // The expired/pending numbers come from the live quarantine readout
    // (2/5), never from the persisted counters (6/5) — T5 R2-002 precedence.
    let panel = HealthPanel::compose(HealthInputs {
        ledger: None,
        memory: None,
        gaia: Some(default_gaia_input(&audit, &counters, &quarantine)),
        doctor: None,
    });
    let gaia = panel.gaia.expect("gaia section");
    assert_eq!(gaia.source, HealthSource::GaiaCaretaker);
    assert_eq!(gaia.audit, audit);
    assert_eq!(gaia.actions_taken, 9);
    assert_eq!(gaia.expired, 2);
    assert_eq!(gaia.pending, 3);

    // With a run summary: actions are the last run's mutating actions.
    let run = last_run(3);
    let mut input = default_gaia_input(&audit, &counters, &quarantine);
    input.last_run = Some(&run);
    let panel = HealthPanel::compose(HealthInputs {
        ledger: None,
        memory: None,
        gaia: Some(input),
        doctor: None,
    });
    let gaia = panel.gaia.expect("gaia section");
    assert_eq!(gaia.actions_taken, 3);
    assert_eq!(gaia.expired, 2);
    assert_eq!(gaia.pending, 3);
}

#[test]
fn doctor_failure_surfaces_as_a_failing_product_check() {
    let failing = ObservabilityConfig {
        export_enabled: true,
        ..ObservabilityConfig::default()
    };
    let report = ObservabilityDoctorReport::from_config(&failing);
    let panel = HealthPanel::compose(HealthInputs {
        ledger: None,
        memory: None,
        gaia: None,
        doctor: Some(&report),
    });
    let checks = panel.product_checks.expect("product checks section");
    assert_eq!(checks.source, HealthSource::DoctorReport);
    assert!(!checks.all_ok);
    let export_check = checks
        .checks
        .iter()
        .find(|check| check.name == "export_disabled")
        .expect("export_disabled check present");
    assert!(!export_check.ok);
    assert!(!export_check.detail.is_empty());
    // The other checks still pass.
    assert!(checks.checks.iter().filter(|c| c.ok).count() >= 1);

    let healthy = ObservabilityDoctorReport::from_config(&ObservabilityConfig::default());
    let panel = HealthPanel::compose(HealthInputs {
        ledger: None,
        memory: None,
        gaia: None,
        doctor: Some(&healthy),
    });
    let checks = panel.product_checks.expect("product checks section");
    assert!(checks.all_ok);
    assert!(checks.checks.iter().all(|check| check.ok));
}

#[test]
fn health_source_serializes_from_its_single_name_source() {
    // The serialized names have one source (`HealthSource::as_str`); the
    // serde output must agree with it variant for variant (T5 R2-001).
    for source in [
        HealthSource::UsageLedger,
        HealthSource::MemoryHealth,
        HealthSource::GaiaCaretaker,
        HealthSource::DoctorReport,
    ] {
        let serialized = serde_json::to_value(source).expect("source serializes");
        assert_eq!(
            serialized,
            serde_json::json!(source.as_str()),
            "{} serializes as its as_str name",
            source.as_str()
        );
    }
}

#[test]
fn panel_serializes_absent_sections_as_null_and_rates_as_numbers() {
    let snapshot = snapshot_with(&[RecordOutcome::Ok, RecordOutcome::Abstain]);
    let panel = HealthPanel::compose(HealthInputs {
        ledger: Some(&snapshot),
        memory: None,
        gaia: None,
        doctor: None,
    });
    let value = serde_json::to_value(&panel).expect("panel serializes");
    assert_eq!(value["schema"], HEALTH_SCHEMA_ID);
    assert!(value["memory"].is_null());
    assert!(value["gaia"].is_null());
    assert!(value["product_checks"].is_null());
    assert_eq!(value["retrieval"]["source"], "usage_ledger");
    assert_eq!(value["retrieval"]["total"], 2);
    assert_eq!(value["retrieval"]["hit_rate"], 0.5);
    assert_eq!(value["retrieval"]["abstain_rate"], 0.5);
    assert_eq!(value["retrieval"]["degraded_rate"], 0.0);
    let outcome_keys: Vec<String> = value["retrieval"]["outcome_counts"]
        .as_object()
        .expect("outcome counts object")
        .keys()
        .cloned()
        .collect();
    assert_eq!(outcome_keys, vec!["abstain".to_string(), "ok".to_string()]);
}
