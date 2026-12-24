//! Property tests for the lifecycle invariants: retention decisions never
//! forget canonical or important knowledge, and any sequence of lifecycle
//! operations leaves the canonical store consistent.

mod common;

use std::collections::BTreeSet;
use std::time::Duration;

use proptest::prelude::*;
use rhizoma_domain::{
    Clock, MemoryKind, MemoryRecord, MemoryStatus, RecordQuery, RetentionClass, RetentionPolicy,
    Scope,
};
use rhizoma_memory::{MemoryError, RetentionConfig, RetentionDecision, RetentionPolicyEngine};

fn kind_strategy() -> impl Strategy<Value = MemoryKind> {
    prop::sample::select(MemoryKind::ALL.to_vec())
}

fn class_strategy() -> impl Strategy<Value = RetentionClass> {
    prop::sample::select(vec![
        RetentionClass::Canonical,
        RetentionClass::Ephemeral,
        RetentionClass::Session,
        RetentionClass::Derived,
    ])
}

fn unit() -> impl Strategy<Value = f64> {
    0.0f64..=1.0
}

/// Builds a valid record from generated values, clamping the retention policy so
/// `compress_after <= ttl` always holds.
#[allow(clippy::too_many_arguments)]
fn lifecycle_record(
    kind: MemoryKind,
    class: RetentionClass,
    importance: f64,
    created: i64,
    updated: i64,
    ttl_ms: Option<i64>,
    compress_ms: Option<i64>,
) -> MemoryRecord {
    let (created, updated) = if created <= updated {
        (created, updated)
    } else {
        (updated, created)
    };
    let ada = common::agent("agent:ada");
    let mut record = common::record(
        kind,
        "rec-prop",
        Scope::Private(ada.clone()),
        &ada,
        common::ts(created),
    );
    record.updated_at = common::ts(updated);
    record.bi_temporal.record_time = common::ts(updated);
    record.importance = importance;
    let ttl = ttl_ms.map(|ms| Duration::from_millis(ms.max(1) as u64));
    let mut compress = compress_ms.map(|ms| Duration::from_millis(ms.max(1) as u64));
    if let (Some(ttl), Some(limit)) = (ttl, compress) {
        if limit > ttl {
            compress = Some(ttl);
        }
    }
    record.retention_policy =
        RetentionPolicy::new(class, ttl, compress).expect("valid retention policy");
    record.validate().expect("valid record");
    record
}

proptest! {
    #[test]
    fn retention_never_deletes_canonical_or_important_knowledge(
        kind in kind_strategy(),
        class in class_strategy(),
        importance in unit(),
        floor in unit(),
        created in 0i64..1_000_000,
        updated in 0i64..1_000_000,
        now in 0i64..2_000_000,
        ttl_ms in prop::option::of(1i64..200_000),
        compress_ms in prop::option::of(1i64..200_000),
        summarize_after_ms in prop::option::of(1i64..200_000),
        max_age_ms in prop::option::of(1i64..200_000),
    ) {
        let record = lifecycle_record(kind, class, importance, created, updated, ttl_ms, compress_ms);
        let config = RetentionConfig {
            enabled: true,
            importance_floor: floor,
            max_age_ms,
            summarize_after_ms,
        };
        let policy = RetentionPolicyEngine::new(config).expect("floor within [0, 1]");
        let decision = policy.evaluate(&record, common::ts(now));
        prop_assert_eq!(
            decision,
            policy.evaluate(&record, common::ts(now)),
            "the decision is deterministic"
        );
        if kind != MemoryKind::Working {
            if class == RetentionClass::Canonical {
                prop_assert_ne!(
                    decision,
                    RetentionDecision::Delete,
                    "canonical knowledge is never auto-deleted"
                );
            }
            if importance >= floor {
                prop_assert_ne!(
                    decision,
                    RetentionDecision::Delete,
                    "important records are never auto-deleted"
                );
            }
        }
        let disabled = RetentionPolicyEngine::neutral();
        prop_assert_eq!(
            disabled.evaluate(&record, common::ts(now)),
            RetentionDecision::Keep,
            "automation off means no forgetting"
        );
    }
}

#[derive(Debug, Clone)]
enum Op {
    Write(u8),
    Invalidate(u8),
    Delete(u8),
    ReadAsOf(u8, i64),
    DeniedWrite(u8),
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        (0u8..3).prop_map(Op::Write),
        (0u8..3).prop_map(Op::Invalidate),
        (0u8..3).prop_map(Op::Delete),
        (0u8..3, 1_000i64..5_000).prop_map(|(index, at)| Op::ReadAsOf(index, at)),
        (0u8..3).prop_map(Op::DeniedWrite),
    ]
}

fn kind_for_index(index: u8) -> MemoryKind {
    match index % 3 {
        0 => MemoryKind::Semantic,
        1 => MemoryKind::Working,
        _ => MemoryKind::Episodic,
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn any_lifecycle_sequence_keeps_the_store_consistent(ops in prop::collection::vec(op_strategy(), 1..12)) {
        let fixture = common::Fixture::new();
        let ada = common::agent("agent:ada");
        let grace = common::agent("agent:grace");
        let scope = Scope::Private(ada.clone());
        let mut created: BTreeSet<u8> = BTreeSet::new();

        for op in ops {
            match op {
                Op::Write(index) => {
                    let record_id = format!("rec-{index}");
                    let kind = kind_for_index(index);
                    let built = common::record(kind, &record_id, scope.clone(), &ada, common::ts(1_000));
                    let stored = fixture
                        .engine
                        .write(&ada, built)
                        .expect("the owner may always write");
                    created.insert(index);
                    prop_assert!(stored.created_at <= stored.updated_at);
                    prop_assert_eq!(stored.bi_temporal.record_time, stored.updated_at);
                    prop_assert!(!stored.provenance.contributions.is_empty());
                    prop_assert_eq!(stored.provenance.contributions.last().map(|c| c.actor.clone()), Some(ada.clone()));
                    stored.validate().expect("the stored record is valid");
                }
                Op::Invalidate(index) => {
                    let record_id = format!("rec-{index}");
                    let at = fixture.clock.now();
                    match fixture.engine.invalidate(&ada, &memory_id(&record_id), at) {
                        Ok(true) => {
                            let current = fixture
                                .engine
                                .get(&ada, &memory_id(&record_id))
                                .expect("read")
                                .expect("present");
                            prop_assert_eq!(current.status, MemoryStatus::Superseded);
                            prop_assert!(current.bi_temporal.invalidated_at.is_some());
                        }
                        Ok(false) => {}
                        Err(error) => {
                            let already_closed = matches!(
                                error,
                                MemoryError::Domain(rhizoma_domain::DomainError::InvalidInvalidation(_))
                            );
                            prop_assert!(already_closed, "unexpected close error: {error:?}");
                        }
                    }
                }
                Op::Delete(index) => {
                    let record_id = format!("rec-{index}");
                    let at = fixture.clock.now();
                    match fixture.engine.delete(&ada, &memory_id(&record_id), at) {
                        Ok(true) => {
                            let current = fixture
                                .engine
                                .get(&ada, &memory_id(&record_id))
                                .expect("read")
                                .expect("present");
                            prop_assert_eq!(current.status, MemoryStatus::Purged);
                            prop_assert!(current.bi_temporal.invalidated_at.is_some());
                        }
                        Ok(false) => {}
                        Err(error) => {
                            let already_closed = matches!(
                                error,
                                MemoryError::Domain(rhizoma_domain::DomainError::InvalidInvalidation(_))
                            );
                            prop_assert!(already_closed, "unexpected purge error: {error:?}");
                        }
                    }
                }
                Op::ReadAsOf(index, at_ms) => {
                    let record_id = format!("rec-{index}");
                    if let Some(record_value) = fixture
                        .engine
                        .get_as_of(&ada, &memory_id(&record_id), common::ts(at_ms))
                        .expect("as-of read never fails")
                    {
                        prop_assert_eq!(record_value.id.as_str(), record_id.as_str());
                        record_value.validate().expect("the reconstructed version is valid");
                    }
                }
                Op::DeniedWrite(index) => {
                    if created.contains(&index) {
                        let record_id = format!("rec-{index}");
                        let current = fixture
                            .engine
                            .get(&ada, &memory_id(&record_id))
                            .expect("read")
                            .expect("present");
                        let mut forged = current.clone();
                        forged.content = "forged by another agent".to_string();
                        let before = fixture.engine.content_fingerprint();
                        let error = fixture
                            .engine
                            .write(&grace, forged)
                            .expect_err("another agent may not write");
                        let denied = matches!(error, MemoryError::ScopeDenied { .. });
                        prop_assert!(denied);
                        prop_assert_eq!(fixture.engine.content_fingerprint(), before);
                    }
                }
            }
        }

        let report = fixture.engine.verify().expect("verify succeeds");
        prop_assert!(report.is_clean(), "problems: {:?}", report.problems);
        let listed = fixture
            .engine
            .list(&ada, &RecordQuery::default())
            .expect("list succeeds");
        prop_assert_eq!(listed.len(), created.len(), "logical closes never remove rows");
        for index in &created {
            let record_id = format!("rec-{index}");
            let current = fixture
                .engine
                .get(&ada, &memory_id(&record_id))
                .expect("read succeeds")
                .expect("every created record keeps a current version");
            current.validate().expect("the current record is valid");
        }
    }
}

/// Small helper so the generated id strings go through the validating constructor.
fn memory_id(raw: &str) -> rhizoma_domain::MemoryId {
    common::id(raw)
}
