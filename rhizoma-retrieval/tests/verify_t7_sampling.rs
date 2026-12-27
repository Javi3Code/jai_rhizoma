//! Independent T7 sampling probes (verifier-authored): per-event rate
//! approximation (item 4) and determinism. Single test fn: env is process-global.
use rhizoma_observability::{LedgerConfig, RecordKind, RecordOutcome, UsageLedger};
use rhizoma_retrieval::telemetry::UsageEmission;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

fn enabled_ledger(tag: &str) -> (std::path::PathBuf, Arc<UsageLedger>) {
    let dir = std::env::temp_dir().join(format!(
        "verify-t7-sample-{tag}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("ledger.jsonl");
    let ledger = Arc::new(
        UsageLedger::new(LedgerConfig::new(&path).with_enabled(true)).expect("ledger builds"),
    );
    ledger.open_epoch("run-x", "1.0", 7_000).expect("epoch");
    (path, ledger)
}

fn decisions(ledger: &Arc<UsageLedger>, now_ms: i64, total: usize) -> Vec<bool> {
    let emission = UsageEmission::new(Arc::clone(ledger), now_ms);
    (0..total)
        .map(|index| {
            emission.emit(
                RecordKind::Query,
                RecordOutcome::Ok,
                &format!("q{index}"),
                &[],
                1.0,
            )
        })
        .collect()
}

#[test]
fn probe_per_event_rate_and_determinism() {
    unsafe { std::env::remove_var("NAN_TELEMETRY_MODE") };
    unsafe { std::env::set_var("NAN_TELEMETRY_SAMPLE", "0.5") };
    let total = 4_000usize;
    let (_path1, ledger1) = enabled_ledger("rate");
    let run1 = decisions(&ledger1, 12_345, total);
    let kept1 = run1.iter().filter(|kept| **kept).count();
    // std-dev ~31.6; band is ~3.2 sigma and excludes per-run all-or-nothing outcomes.
    assert!(
        kept1 > 1_900 && kept1 < 2_100,
        "rate 0.5 must keep ~50% of events, kept {kept1} of {total}"
    );
    assert!(kept1 > 0 && kept1 < total, "not whole runs");
    assert_eq!(ledger1.records().len(), kept1);
    let (_path2, ledger2) = enabled_ledger("repeat");
    let run2 = decisions(&ledger2, 12_345, total);
    assert_eq!(run1, run2, "identical inputs must give identical decisions");
    let (_path3, ledger3) = enabled_ledger("other-instant");
    let run3 = decisions(&ledger3, 54_321, total);
    assert_ne!(run1, run3, "a different instant must shift the decisions");
    unsafe { std::env::remove_var("NAN_TELEMETRY_SAMPLE") };
}
