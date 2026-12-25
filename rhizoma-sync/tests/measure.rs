use rhizoma_sync::measure::{format_report, run_workload, DEFAULT_WORKLOAD};

#[test]
fn fixed_own_scenario_workload_is_deterministic_and_converges() {
    let report = run_workload(&DEFAULT_WORKLOAD).expect("measurement workload runs");
    println!("{}", format_report("own-scenario", &report));
    assert_eq!(report.n_records, DEFAULT_WORKLOAD.n_records);
    assert_eq!(report.reps, DEFAULT_WORKLOAD.reps);
    assert_eq!(report.mutations_per_replica, report.n_records / 10);
    assert!(
        report.conflicts_after_merge >= 2 * (report.mutations_per_replica / 5),
        "every concurrent content/importance write produces a conflict record"
    );
    assert_eq!(
        report.records_after_merge,
        report.n_records + 2 * (report.mutations_per_replica / 5),
        "independent inserts survive merge"
    );
    assert!(report.converged, "two-way merge must converge");
    assert!(report.idempotent, "redelivered delta must be idempotent");
    assert!(report.compaction_time_ms >= 0.0);
    assert!(report.merge_p50_ms > 0.0);
    assert!(report.merge_p95_ms >= report.merge_p50_ms);
    assert!(report.op_log_entries_after_compaction <= report.op_log_entries_before_compaction);

    let again = run_workload(&DEFAULT_WORKLOAD).expect("repeatable");
    assert_eq!(again.records_after_merge, report.records_after_merge);
    assert_eq!(again.conflicts_after_merge, report.conflicts_after_merge);
    assert_eq!(again.delta_bytes, report.delta_bytes);
}
