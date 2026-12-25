//! Metamemory facts (kind H): the readback reports only what the stored records
//! actually state — no invented topics, confidences or calibration numbers.

mod common;

use common::{Fixture, agent, id, record, ts};
use rhizoma_domain::{KindBody, MemoryKind, RecordQuery, Scope};

#[test]
fn empty_store_invents_nothing() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let readback = fixture
        .engine
        .metamemory(&ada, &RecordQuery::default())
        .expect("readback succeeds");
    assert!(readback.known.is_empty());
    assert!(readback.unknown.is_empty());
    assert_eq!(readback.calibration_ece, None);
    assert_eq!(readback.mean_confidence, None);
    assert!(readback.provenance.is_empty());
    assert_eq!(readback.records_considered, 0);
}

#[test]
fn readback_reports_stored_known_unknown_confidence_and_ece() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let scope = Scope::Private(ada.clone());

    let semantic = fixture
        .engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-semantic",
                scope.clone(),
                &ada,
                ts(1_000),
            ),
        )
        .expect("semantic write");

    let mut meta_one = record(
        MemoryKind::Metamemory,
        "rec-meta-1",
        scope.clone(),
        &ada,
        ts(1_000),
    );
    meta_one.confidence = 0.8;
    if let KindBody::Metamemory(body) = &mut meta_one.body {
        body.known = vec!["rust".to_string()];
        body.unknown = vec!["quantum gravity".to_string()];
        body.calibration_ece = Some(0.25);
    }
    let meta_one = fixture
        .engine
        .write(&ada, meta_one)
        .expect("first metamemory write");

    let mut meta_two = record(MemoryKind::Metamemory, "rec-meta-2", scope, &ada, ts(1_000));
    meta_two.confidence = 0.9;
    if let KindBody::Metamemory(body) = &mut meta_two.body {
        body.known = vec!["cargo".to_string(), "rust".to_string()];
        body.unknown = vec!["sea turtles".to_string()];
        body.calibration_ece = Some(0.1);
    }
    let meta_two = fixture
        .engine
        .write(&ada, meta_two)
        .expect("second metamemory write");
    assert!(meta_two.bi_temporal.record_time > meta_one.bi_temporal.record_time);

    let readback = fixture
        .engine
        .metamemory(&ada, &RecordQuery::default())
        .expect("readback succeeds");
    assert_eq!(
        readback.known,
        vec!["cargo".to_string(), "rust".to_string()]
    );
    assert_eq!(
        readback.unknown,
        vec!["quantum gravity".to_string(), "sea turtles".to_string()]
    );
    // The most recently recorded measurement, never an invented average.
    assert_eq!(readback.calibration_ece, Some(0.1));
    // A freshly created record states confidence 1.0; the readback averages what
    // the records state, never a neutral guess.
    let expected_mean = (1.0 + 0.8 + 0.9) / 3.0;
    let mean = readback.mean_confidence.expect("mean confidence present");
    assert!(
        (mean - expected_mean).abs() < 1e-12,
        "mean {mean} differs from {expected_mean}"
    );
    assert_eq!(readback.records_considered, 3);
    assert_eq!(
        readback.provenance,
        vec![id("rec-meta-1"), id("rec-meta-2"), semantic.id.clone()]
    );
}

#[test]
fn readback_respects_scope_isolation() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let grace = agent("agent:grace");
    let mut secret = record(
        MemoryKind::Metamemory,
        "rec-secret",
        Scope::Private(ada.clone()),
        &ada,
        ts(1_000),
    );
    if let KindBody::Metamemory(body) = &mut secret.body {
        body.known = vec!["private topic".to_string()];
        body.unknown = vec!["private gap".to_string()];
    }
    fixture.engine.write(&ada, secret).expect("write");

    let grace_readback = fixture
        .engine
        .metamemory(&grace, &RecordQuery::default())
        .expect("readback succeeds");
    assert!(grace_readback.known.is_empty());
    assert!(grace_readback.unknown.is_empty());
    assert_eq!(grace_readback.records_considered, 0);

    let ada_readback = fixture
        .engine
        .metamemory(&ada, &RecordQuery::default())
        .expect("readback succeeds");
    assert_eq!(ada_readback.known, vec!["private topic".to_string()]);
}

#[test]
fn readback_ignores_closed_versions() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    let scope = Scope::Private(ada.clone());
    let mut meta = record(
        MemoryKind::Metamemory,
        "rec-closed-meta",
        scope,
        &ada,
        ts(1_000),
    );
    if let KindBody::Metamemory(body) = &mut meta.body {
        body.known = vec!["retired topic".to_string()];
        body.calibration_ece = Some(0.4);
    }
    fixture.engine.write(&ada, meta).expect("write");
    fixture
        .engine
        .invalidate(&ada, &id("rec-closed-meta"), ts(50_000))
        .expect("invalidate");

    let readback = fixture
        .engine
        .metamemory(&ada, &RecordQuery::default())
        .expect("readback succeeds");
    assert!(readback.known.is_empty());
    assert_eq!(readback.calibration_ece, None);
    assert_eq!(readback.records_considered, 0);
}
