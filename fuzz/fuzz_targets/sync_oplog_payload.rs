//! Fuzz target for op-log / merge payload decoding (ADR-017, FASE 7 T4).
//!
//! Arbitrary bytes are fed through the real wire-format entry points —
//! `OpLog::import_bytes`, `OpLog::import_json` and `Replica::import_oplog_json`
//! — and, for whatever the decoders accept, through the single apply path
//! (`ReplicaState::apply` via `Replica::import_oplog_json`). A refused payload
//! (`Err`) is a valid outcome; a panic, an abort or a hang is the defect this
//! target hunts.
//!
//! Oracles asserted on accepted payloads (the crate's documented invariants,
//! not new policy):
//! - an accepted op log exports canonically and re-parses to the same entries;
//! - every accepted entry validates;
//! - re-importing the same log is idempotent (no applied entry, every entry a
//!   duplicate) and leaves the replica state unchanged;
//! - delivering the accepted entries in reverse order never errors, and for a
//!   pure-concurrency log (every `seen` vector empty) converges to the same
//!   state and the same conflict records;
//! - `materialize` never panics for any record the log touched.
//!
//! Order convergence is only asserted on causally consistent histories: a
//! decoded log can encode arbitrary `seen` vectors, and the register algebra's
//! causal dominance assumes monotone observations (see
//! `fuzz_targets/sync_merge_apply.rs`, which generates consistent histories).

#![no_main]

use libfuzzer_sys::fuzz_target;
use rhizoma_domain::AgentId;
use rhizoma_sync::{OpEntry, OpLog, Replica, ReplicaState};

fuzz_target!(|data: &[u8]| {
    let Ok(log) = OpLog::import_bytes(data) else {
        return;
    };

    // An accepted op log round-trips canonically through its own export.
    let json = log.export_json().expect("an accepted op log must export");
    let reparsed = OpLog::import_json(&json).expect("an exported op log must re-parse");
    assert_eq!(
        reparsed.entries(),
        log.entries(),
        "an op log must round-trip through its canonical JSON"
    );
    let from_bytes =
        OpLog::import_bytes(json.as_bytes()).expect("canonical export bytes must import");
    assert_eq!(from_bytes.entries(), log.entries());

    // `import_json` on a &str agrees with `import_bytes` on the same UTF-8.
    if let Ok(text) = std::str::from_utf8(data) {
        if let Ok(by_str) = OpLog::import_json(text) {
            assert_eq!(
                by_str.entries(),
                log.entries(),
                "import_json and import_bytes must agree on UTF-8 input"
            );
        }
    }

    // Every accepted entry passes the payload validation rule.
    for entry in log.entries() {
        entry
            .validate()
            .expect("an accepted op-log entry must validate");
    }

    let Ok(actor) = AgentId::new("agent:fuzz") else {
        return;
    };
    let mut replica = Replica::new(actor.clone());
    let Ok(first) = replica.import_oplog_json(&json) else {
        return;
    };
    assert_eq!(
        first.applied + first.duplicates,
        log.entries().len(),
        "a successful import must account for every entry"
    );

    // Redelivery of the same log is an idempotent no-op.
    let state_after_first = replica.state().clone();
    let second = replica
        .import_oplog_json(&json)
        .expect("redelivering an applied op log must not fail");
    assert_eq!(second.applied, 0, "redelivered entries must never re-apply");
    assert_eq!(
        second.duplicates,
        log.entries().len(),
        "every redelivered entry must be a duplicate"
    );
    assert_eq!(
        replica.state(),
        &state_after_first,
        "idempotent redelivery must leave the replica state unchanged"
    );

    // Reverse delivery order never errors on an accepted log. Convergence is a
    // property of causally consistent histories: for a log whose every entry
    // observed nothing (`seen` empty — pure concurrent writes) delivery order
    // must converge to the same state and the same conflict records.
    let pure_concurrency = log.entries().iter().all(|entry| entry.seen.is_empty());
    let reversed: Vec<OpEntry> = log.entries().iter().rev().cloned().collect();
    let mut reverse_replica = Replica::new(actor);
    let reverse_report = reverse_replica
        .apply_remote(&reversed)
        .expect("an accepted op log must apply in reverse delivery order");
    assert_eq!(
        reverse_report.applied + reverse_report.duplicates,
        reversed.len(),
        "a successful reverse import must account for every entry"
    );

    // The same order-independence through the bare `ReplicaState::apply` path.
    let mut reversed_state = ReplicaState::new();
    for entry in &reversed {
        reversed_state
            .apply(entry)
            .expect("an accepted op log must apply in reverse delivery order");
    }

    if pure_concurrency {
        assert_eq!(
            reverse_replica.state(),
            &state_after_first,
            "merge must be order-independent: reverse delivery must converge"
        );
        assert_eq!(
            reverse_replica.conflicts(),
            replica.conflicts(),
            "conflict records must be order-independent"
        );
        assert_eq!(
            &reversed_state, &state_after_first,
            "ReplicaState::apply must converge under reversed delivery"
        );
    }

    // Materialising any touched record must not panic, and a successfully
    // materialised record must validate.
    for entry in log.entries() {
        if let Ok(Some(record)) = replica.materialize(entry.record_id()) {
            record
                .validate()
                .expect("a materialised record must validate");
        }
    }
});
