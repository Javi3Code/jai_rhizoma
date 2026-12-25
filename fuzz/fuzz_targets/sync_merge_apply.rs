//! Fuzz target for the merge/apply path (ADR-017, FASE 7 T4).
//!
//! Unlike [`sync_oplog_payload`](../sync_oplog_payload.rs), which fuzzes the
//! wire decoding, this target derives a batch of structurally valid operation
//! entries from the fuzzer bytes (byte → actor, counter, record, field, value,
//! op kind) and drives them through the single apply path
//! (`ReplicaState::apply`) and `Replica::apply_remote`. A panic, an abort or a
//! hang is the defect this target hunts; the oracles asserted are the merge
//! properties ADR-017 binds:
//! - every generated entry applies and a redelivered entry is an idempotent
//!   duplicate that leaves the state unchanged;
//! - forward and reverse delivery converge to the same state and conflicts
//!   (the generated histories are causally consistent);
//! - local and remote application go through one path (`ReplicaState::apply`
//!   and `Replica::apply_remote` agree);
//! - a differing entry reusing an applied stamp is refused and mutates nothing;
//! - merge never deletes a record: once a creation op was applied the record
//!   materialises and validates, and a conflict record always carries two or
//!   more competing versions.

#![no_main]

use libfuzzer_sys::fuzz_target;
use rhizoma_domain::{
    AgentId, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SemanticBody, SourceRef,
    Timestamp,
};
use rhizoma_sync::{
    ApplyStatus, FieldName, OpEntry, OpPayload, OpStamp, Replica, ReplicaState, TagElementId,
    VersionVector,
};
use serde_json::Value;

const ACTORS: [&str; 3] = ["agent:a", "agent:b", "agent:c"];
const RECORD_IDS: [&str; 2] = ["rec-fuzz-0", "rec-fuzz-1"];
const MAX_ENTRIES: usize = 8;

fn agent(index: usize) -> AgentId {
    AgentId::new(ACTORS[index % ACTORS.len()]).expect("valid fuzz agent id")
}

fn record_id(index: usize) -> MemoryId {
    MemoryId::new(RECORD_IDS[index % RECORD_IDS.len()]).expect("valid fuzz record id")
}

fn timestamp(byte: u8) -> Timestamp {
    Timestamp::from_millis(1_000 + i64::from(byte)).expect("valid fuzz timestamp")
}

fn create_payload(id: MemoryId, owner: AgentId, seed: u8, at: Timestamp) -> OpPayload {
    let content = format!("c{seed}");
    let body = SemanticBody::new("concept", format!("definition of {content}"), None)
        .expect("valid fuzz semantic body");
    let mut record = MemoryRecord::new(
        id,
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(body),
        Scope::Global,
        owner,
        SourceRef::new("rhizoma", None, None).expect("valid fuzz source"),
        at,
    )
    .expect("valid fuzz record");
    record.bi_temporal.record_time = at;
    record.validate().expect("valid fuzz record");
    OpPayload::CreateRecord {
        record: Box::new(record),
    }
}

/// Deterministic byte → entry derivation.
///
/// The batch models plausible replica histories so the merge oracles are exact:
/// an actor's counters are strictly increasing in generation order, and its
/// `seen` vector is either empty (a concurrent first write, which is what makes
/// genuine conflicts) or the complete version vector of everything generated so
/// far (a replica that has observed every earlier operation). Stamps are unique
/// by construction, so every entry must apply cleanly.
fn entries_from_bytes(data: &[u8]) -> Vec<OpEntry> {
    let mut entries: Vec<OpEntry> = Vec::new();
    let mut next_counter = [0u64; ACTORS.len()];
    let mut generated = [0u64; ACTORS.len()];
    for chunk in data.chunks(4).take(MAX_ENTRIES) {
        let b0 = chunk[0];
        let b1 = chunk.get(1).copied().unwrap_or(b0);
        let b2 = chunk.get(2).copied().unwrap_or(b1);
        let b3 = chunk.get(3).copied().unwrap_or(b2);
        let actor_index = usize::from(b0) % ACTORS.len();
        next_counter[actor_index] += 1;
        let counter = next_counter[actor_index];

        // Causal `seen`: a first write may be concurrent (empty vector); every
        // later write — and every write that observed the history — carries the
        // full version vector generated so far.
        let mut seen = VersionVector::new();
        if counter > 1 || b1 % 2 == 1 {
            for (index, generated_counter) in generated.iter().enumerate() {
                if *generated_counter > 0 {
                    seen.set(&agent(index), *generated_counter);
                }
            }
        }

        let actor = agent(actor_index);
        let id = record_id(usize::from(b1));
        let at = timestamp(b2);

        let payload = match b3 % 5 {
            0 => create_payload(id.clone(), agent(usize::from(b1).wrapping_add(1)), b2, at),
            1 => OpPayload::SetField {
                record_id: id,
                field: FieldName::Content,
                value: Value::String(format!("v{b2}")),
            },
            2 => OpPayload::SetField {
                record_id: id,
                field: FieldName::Importance,
                value: Value::from(f64::from(b2 % 101) / 100.0),
            },
            3 => OpPayload::AddTag {
                record_id: id,
                tag: format!("t{}", b2 % 3),
            },
            _ => {
                let tag = format!("t{}", b2 % 3);
                OpPayload::RemoveTag {
                    record_id: id,
                    tag: tag.clone(),
                    observed: vec![TagElementId {
                        tag,
                        actor: agent(actor_index.wrapping_add(1)),
                        counter: 1 + u64::from(b2 % 3),
                    }],
                }
            }
        };

        entries.push(OpEntry {
            stamp: OpStamp { actor, counter, at },
            seen,
            payload,
        });
        generated[actor_index] = counter;
    }
    entries
}

fuzz_target!(|data: &[u8]| {
    let entries = entries_from_bytes(data);
    if entries.is_empty() {
        return;
    }

    // Forward application through the single apply path.
    let mut forward = ReplicaState::new();
    for entry in &entries {
        let outcome = forward
            .apply(entry)
            .expect("a generated valid entry must apply");
        assert_eq!(
            outcome.status,
            ApplyStatus::Applied,
            "a unique stamp must apply exactly once"
        );
    }
    let forward_state = forward.clone();

    // Reverse delivery converges to the same state and conflict records.
    let mut reverse = ReplicaState::new();
    for entry in entries.iter().rev() {
        reverse
            .apply(entry)
            .expect("a generated valid entry must apply in reverse order");
    }
    assert_eq!(
        reverse, forward_state,
        "merge must be order-independent: reverse delivery must converge"
    );
    assert_eq!(
        reverse.conflicts(),
        forward_state.conflicts(),
        "conflict records must be order-independent"
    );

    // Redelivery is an idempotent duplicate and mutates nothing.
    let before_redelivery = forward.clone();
    for entry in &entries {
        let outcome = forward
            .apply(entry)
            .expect("redelivering an applied entry must not fail");
        assert_eq!(
            outcome.status,
            ApplyStatus::Duplicate,
            "redelivered stamps must be duplicates"
        );
    }
    assert_eq!(
        forward, before_redelivery,
        "idempotent redelivery must leave the state unchanged"
    );

    // Remote application through a Replica matches the bare apply path.
    let Ok(actor) = AgentId::new("agent:fuzz") else {
        return;
    };
    let mut replica = Replica::new(actor);
    let report = replica
        .apply_remote(&entries)
        .expect("a generated valid batch must apply remotely");
    assert_eq!(report.applied, entries.len(), "every entry must apply once");
    assert_eq!(report.duplicates, 0, "a fresh replica has no duplicates");
    assert_eq!(
        replica.state(),
        &forward_state,
        "Replica::apply_remote and ReplicaState::apply must agree"
    );

    // A differing entry reusing an applied stamp is refused and mutates
    // nothing (commit e40ff3e: conflicting stamps are never silently accepted).
    let mut forged = entries[0].clone();
    forged.stamp.at = Timestamp::from_millis(9_999).expect("valid fuzz timestamp");
    assert_ne!(forged, entries[0], "the forged entry must differ");
    let before_forged = replica.state().clone();
    assert!(
        replica.apply_remote(std::slice::from_ref(&forged)).is_err(),
        "a differing entry for an applied stamp must be refused"
    );
    assert_eq!(
        replica.state(),
        &before_forged,
        "a refused conflicting stamp must leave the state unchanged"
    );

    // No loss: a record with an applied creation op materialises and validates,
    // and any conflict record names at least two competing versions.
    for entry in &entries {
        let id = entry.record_id();
        let created = entries.iter().any(|candidate| {
            matches!(&candidate.payload, OpPayload::CreateRecord { record } if &record.id == id)
        });
        let materialized = replica
            .materialize(id)
            .expect("materialize must not fail on a valid record");
        if created {
            let record = materialized.expect("a created record must materialise");
            record
                .validate()
                .expect("a materialised record must validate");
        }
        for conflict in replica.conflicts_for(id) {
            assert!(
                conflict.versions.len() >= 2,
                "a conflict record must carry every competing version"
            );
        }
    }
});
