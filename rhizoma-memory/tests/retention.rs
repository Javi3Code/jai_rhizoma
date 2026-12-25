//! Controlled forgetting (6.4): policies are off by default and no canonical
//! or important knowledge is ever forgotten automatically.

mod common;

use common::{Fixture, agent, id, record, ts, with_importance, with_retention};
use rhizoma_domain::{MemoryKind, MemoryStatus, RecordQuery, RetentionClass, Scope};
use rhizoma_memory::{RetentionConfig, RetentionDecision, RetentionPolicyEngine};

fn enabled(importance_floor: f64) -> RetentionPolicyEngine {
    RetentionPolicyEngine::new(RetentionConfig {
        enabled: true,
        importance_floor,
        max_age_ms: None,
        summarize_after_ms: None,
    })
    .expect("valid retention config")
}

#[test]
fn automation_is_off_by_default() {
    let policy = RetentionPolicyEngine::neutral();
    assert!(!policy.enabled(), "controlled forgetting is off by default");
    let ada = agent("agent:ada");
    let expired = with_retention(
        with_importance(
            record(
                MemoryKind::Semantic,
                "rec-expired",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
            0.01,
        ),
        RetentionClass::Ephemeral,
        Some(10),
        None,
    );
    assert_eq!(
        policy.evaluate(&expired, ts(1_000_000)),
        RetentionDecision::Keep
    );
}

#[test]
fn canonical_records_are_never_automatically_deleted() {
    let policy = enabled(0.5);
    let ada = agent("agent:ada");
    let mut canonical = with_importance(
        record(
            MemoryKind::Semantic,
            "rec-canonical",
            Scope::Private(ada.clone()),
            &ada,
            ts(1_000),
        ),
        0.01,
    );
    assert_eq!(canonical.retention_policy.class, RetentionClass::Canonical);
    assert_eq!(
        policy.evaluate(&canonical, ts(1_000_000)),
        RetentionDecision::Keep
    );

    // Even an explicit TTL on a canonical knowledge record is not applied automatically.
    canonical = with_retention(canonical, RetentionClass::Canonical, Some(10), Some(5));
    assert_eq!(
        policy.evaluate(&canonical, ts(1_000_000)),
        RetentionDecision::Keep
    );
}

#[test]
fn important_records_are_protected_by_the_importance_floor() {
    let policy = enabled(0.5);
    let ada = agent("agent:ada");
    let expired_important = with_retention(
        with_importance(
            record(
                MemoryKind::Semantic,
                "rec-important",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
            0.9,
        ),
        RetentionClass::Ephemeral,
        Some(10),
        None,
    );
    assert_eq!(
        policy.evaluate(&expired_important, ts(1_000_000)),
        RetentionDecision::Keep
    );

    let expired_unimportant = with_importance(expired_important.clone(), 0.1);
    assert_eq!(
        policy.evaluate(&expired_unimportant, ts(1_000_000)),
        RetentionDecision::Delete
    );
}

#[test]
fn expired_ephemeral_and_session_records_are_deleted() {
    let policy = enabled(0.5);
    let ada = agent("agent:ada");
    let ephemeral = with_retention(
        with_importance(
            record(
                MemoryKind::Semantic,
                "rec-ephemeral",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
            0.1,
        ),
        RetentionClass::Ephemeral,
        Some(1_000),
        None,
    );
    // Fresh: age 999 < ttl 1_000.
    assert_eq!(
        policy.evaluate(&ephemeral, ts(1_999)),
        RetentionDecision::Keep
    );
    // Expired: age 1_000 == ttl.
    assert_eq!(
        policy.evaluate(&ephemeral, ts(2_000)),
        RetentionDecision::Delete
    );

    let session = with_retention(
        with_importance(ephemeral.clone(), 0.1),
        RetentionClass::Session,
        Some(1_000),
        None,
    );
    assert_eq!(
        policy.evaluate(&session, ts(2_000)),
        RetentionDecision::Delete
    );
}

#[test]
fn max_age_deletes_records_below_the_floor() {
    let policy = RetentionPolicyEngine::new(RetentionConfig {
        enabled: true,
        importance_floor: 0.5,
        max_age_ms: Some(50_000),
        summarize_after_ms: None,
    })
    .expect("valid config");
    let ada = agent("agent:ada");
    let aged = with_retention(
        with_importance(
            record(
                MemoryKind::Semantic,
                "rec-aged",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
            0.1,
        ),
        RetentionClass::Derived,
        None,
        None,
    );
    assert_eq!(policy.evaluate(&aged, ts(50_999)), RetentionDecision::Keep);
    assert_eq!(
        policy.evaluate(&aged, ts(51_000)),
        RetentionDecision::Delete
    );
}

#[test]
fn summarize_then_archive_ordering_is_stable() {
    let policy = RetentionPolicyEngine::new(RetentionConfig {
        enabled: true,
        importance_floor: 0.5,
        max_age_ms: None,
        summarize_after_ms: Some(1_000),
    })
    .expect("valid config");
    let ada = agent("agent:ada");
    let record_value = with_retention(
        with_importance(
            record(
                MemoryKind::Semantic,
                "rec-compress",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
            0.1,
        ),
        RetentionClass::Derived,
        None,
        Some(5_000),
    );
    // Before summarize_after: keep.
    assert_eq!(
        policy.evaluate(&record_value, ts(1_999)),
        RetentionDecision::Keep
    );
    // summarize_after elapsed, compress_after not yet: summarize.
    assert_eq!(
        policy.evaluate(&record_value, ts(2_000)),
        RetentionDecision::Summarize
    );
    // compress_after elapsed: archive wins over summarize.
    assert_eq!(
        policy.evaluate(&record_value, ts(6_000)),
        RetentionDecision::Archive
    );
}

#[test]
fn working_memory_ttl_is_an_explicit_expiry() {
    let policy = enabled(0.5);
    let ada = agent("agent:ada");
    // The Working body carries a mandatory 60_000 ms TTL (`body_for`).
    let working = with_importance(
        record(
            MemoryKind::Working,
            "rec-working",
            Scope::Private(ada.clone()),
            &ada,
            ts(1_000),
        ),
        0.4,
    );
    let updated_at = working.updated_at.millis();
    assert_eq!(
        policy.evaluate(&working, ts(updated_at + 59_999)),
        RetentionDecision::Keep
    );
    assert_eq!(
        policy.evaluate(&working, ts(updated_at + 60_000)),
        RetentionDecision::Delete
    );
    // Automation off means the TTL never fires.
    assert_eq!(
        RetentionPolicyEngine::neutral().evaluate(&working, ts(updated_at + 10_000_000)),
        RetentionDecision::Keep
    );
}

#[test]
fn invalid_retention_config_is_refused() {
    let error = RetentionPolicyEngine::new(RetentionConfig {
        enabled: true,
        importance_floor: 1.5,
        ..RetentionConfig::default()
    })
    .expect_err("an out-of-range floor is refused");
    assert!(matches!(
        error,
        rhizoma_memory::MemoryError::Configuration(_)
    ));
    let error = RetentionPolicyEngine::new(RetentionConfig {
        enabled: true,
        importance_floor: 0.5,
        max_age_ms: Some(0),
        ..RetentionConfig::default()
    })
    .expect_err("a zero max age is refused");
    assert!(matches!(
        error,
        rhizoma_memory::MemoryError::Configuration(_)
    ));
}

#[test]
fn apply_retention_is_inert_when_disabled() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    fixture
        .engine
        .write(
            &ada,
            with_retention(
                with_importance(
                    record(
                        MemoryKind::Semantic,
                        "rec-expired",
                        Scope::Private(ada.clone()),
                        &ada,
                        ts(1_000),
                    ),
                    0.1,
                ),
                RetentionClass::Ephemeral,
                Some(10),
                None,
            ),
        )
        .expect("write");
    fixture.clock.set(1_000_000);

    let report = fixture
        .engine
        .apply_retention(&ada)
        .expect("apply retention");
    assert!(!report.enabled);
    assert_eq!(report.evaluated, 0);
    assert!(report.decisions.is_empty());
    assert!(report.deleted.is_empty());
    assert_eq!(
        fixture
            .engine
            .get(&ada, &id("rec-expired"))
            .expect("read")
            .expect("present")
            .status,
        MemoryStatus::Active
    );
}

#[test]
fn apply_retention_deletes_only_unimportant_expired_records_in_writable_scopes() {
    let fixture = Fixture::with_retention(enabled(0.5));
    let ada = agent("agent:ada");
    let grace = agent("agent:grace");
    let ada_scope = Scope::Private(ada.clone());

    fixture
        .engine
        .write(
            &ada,
            with_importance(
                record(
                    MemoryKind::Semantic,
                    "rec-canonical",
                    ada_scope.clone(),
                    &ada,
                    ts(1_000),
                ),
                0.01,
            ),
        )
        .expect("canonical write");
    fixture
        .engine
        .write(
            &ada,
            with_retention(
                with_importance(
                    record(
                        MemoryKind::Semantic,
                        "rec-important",
                        ada_scope.clone(),
                        &ada,
                        ts(1_000),
                    ),
                    0.9,
                ),
                RetentionClass::Ephemeral,
                Some(10),
                None,
            ),
        )
        .expect("important write");
    fixture
        .engine
        .write(
            &ada,
            with_retention(
                with_importance(
                    record(
                        MemoryKind::Semantic,
                        "rec-expired",
                        ada_scope.clone(),
                        &ada,
                        ts(1_000),
                    ),
                    0.1,
                ),
                RetentionClass::Ephemeral,
                Some(10),
                None,
            ),
        )
        .expect("expired write");
    fixture
        .engine
        .write(
            &ada,
            with_retention(
                with_importance(
                    record(
                        MemoryKind::Semantic,
                        "rec-fresh",
                        ada_scope.clone(),
                        &ada,
                        ts(1_000),
                    ),
                    0.1,
                ),
                RetentionClass::Ephemeral,
                Some(10_000_000),
                None,
            ),
        )
        .expect("fresh write");
    fixture
        .engine
        .write(
            &grace,
            with_retention(
                with_importance(
                    record(
                        MemoryKind::Semantic,
                        "rec-grace-expired",
                        Scope::Private(grace.clone()),
                        &grace,
                        ts(1_000),
                    ),
                    0.1,
                ),
                RetentionClass::Ephemeral,
                Some(10),
                None,
            ),
        )
        .expect("grace write");

    fixture.clock.set(1_000_000);
    let report = fixture
        .engine
        .apply_retention(&ada)
        .expect("apply retention");

    assert!(report.enabled);
    assert_eq!(
        report.evaluated, 4,
        "only ada's writable records are evaluated"
    );
    assert_eq!(report.count(RetentionDecision::Keep), 3);
    assert_eq!(report.count(RetentionDecision::Delete), 1);
    assert_eq!(report.deleted, vec![id("rec-expired")]);

    let expired = fixture
        .engine
        .get(&ada, &id("rec-expired"))
        .expect("read")
        .expect("present");
    assert_eq!(expired.status, MemoryStatus::Purged);
    assert_eq!(
        expired.provenance.contributions.last().map(|c| c.operation),
        Some(rhizoma_domain::OpKind::Purge)
    );
    // Logical purge preserves history: the previous version is still reconstructable.
    let history = fixture
        .engine
        .get_as_of(&ada, &id("rec-expired"), ts(50_000))
        .expect("as-of read")
        .expect("previous version present");
    assert_eq!(history.status, MemoryStatus::Active);

    for kept in ["rec-canonical", "rec-important", "rec-fresh"] {
        let record_value = fixture
            .engine
            .get(&ada, &id(kept))
            .expect("read")
            .expect("present");
        assert_eq!(
            record_value.status,
            MemoryStatus::Active,
            "{kept} must not be forgotten"
        );
    }
    // Another agent's private record is out of the actor's reach.
    assert_eq!(
        fixture
            .engine
            .get(&grace, &id("rec-grace-expired"))
            .expect("grace reads")
            .expect("present")
            .status,
        MemoryStatus::Active
    );
    let report = fixture.engine.verify().expect("verify");
    assert!(report.is_clean(), "{:?}", report.problems);
    let _ = fixture
        .engine
        .list(&ada, &RecordQuery::default())
        .expect("list");
}
