//! Concurrency contract: every write funnels through the single writer actor of
//! the canonical store, so concurrent writers never corrupt history.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use common::{Fixture, agent, id, record, ts};
use rhizoma_domain::{MemoryKind, RecordQuery, Scope};
use rhizoma_memory::MemoryError;

#[test]
fn concurrent_writes_are_serialised_by_the_store_actor() {
    let fixture = Arc::new(Fixture::new());
    let threads = 8usize;
    let per_thread = 5usize;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::new();

    for thread in 0..threads {
        let fixture = Arc::clone(&fixture);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let ada = agent("agent:ada");
            barrier.wait();
            for item in 0..per_thread {
                let built = record(
                    MemoryKind::Semantic,
                    &format!("rec-{thread}-{item}"),
                    Scope::Private(ada.clone()),
                    &ada,
                    ts(1_000),
                );
                fixture.engine.write(&ada, built).expect("concurrent write");
            }
        }));
    }
    for handle in handles {
        handle.join().expect("writer thread joins");
    }

    let total = threads * per_thread;
    let listed = fixture
        .engine
        .list(&agent("agent:ada"), &RecordQuery::default())
        .expect("list");
    assert_eq!(listed.len(), total);
    let report = fixture.engine.verify().expect("verify");
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_history_rows, total);
    assert_eq!(fixture.engine.content_fingerprint().value(), total as u64);
}

#[test]
fn concurrent_appends_to_one_record_never_corrupt_history() {
    let fixture = Arc::new(Fixture::new());
    let ada = agent("agent:ada");
    let created = fixture
        .engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-shared-id",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
        )
        .expect("create");

    let writers = 4usize;
    let barrier = Arc::new(Barrier::new(writers));
    let successes = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for writer in 0..writers {
        let fixture = Arc::clone(&fixture);
        let barrier = Arc::clone(&barrier);
        let successes = Arc::clone(&successes);
        handles.push(std::thread::spawn(move || {
            let ada = agent("agent:ada");
            barrier.wait();
            for attempt in 0..50 {
                let current = fixture
                    .engine
                    .get(&ada, &id("rec-shared-id"))
                    .expect("read")
                    .expect("present");
                let mut next = current.clone();
                next.content = format!("writer {writer} attempt {attempt}");
                match fixture.engine.update(&ada, next) {
                    Ok(_) => {
                        successes.fetch_add(1, Ordering::SeqCst);
                        return;
                    }
                    Err(MemoryError::Conflict(_)) | Err(MemoryError::Domain(_)) => continue,
                    Err(other) => panic!("unexpected error: {other:?}"),
                }
            }
            panic!("writer {writer} never managed to append a version");
        }));
    }
    for handle in handles {
        handle.join().expect("writer thread joins");
    }

    assert_eq!(successes.load(Ordering::SeqCst), writers);
    let current = fixture
        .engine
        .get(&ada, &id("rec-shared-id"))
        .expect("read")
        .expect("present");
    assert!(current.content.starts_with("writer "));
    assert_eq!(current.provenance.contributions.len(), 1 + writers);
    let report = fixture.engine.verify().expect("verify");
    assert!(report.is_clean(), "{:?}", report.problems);
    assert_eq!(report.checked_history_rows, 1 + writers);
    // The original version stays reconstructable.
    let first = fixture
        .engine
        .get_as_of(&ada, &id("rec-shared-id"), created.updated_at)
        .expect("as-of read")
        .expect("present");
    assert_eq!(first, created);
}

#[test]
fn concurrent_reads_never_observe_a_partial_write() {
    let fixture = Arc::new(Fixture::new());
    let ada = agent("agent:ada");
    for index in 0..10 {
        fixture
            .engine
            .write(
                &ada,
                record(
                    MemoryKind::Semantic,
                    &format!("rec-seed-{index}"),
                    Scope::Private(ada.clone()),
                    &ada,
                    ts(1_000),
                ),
            )
            .expect("seed write");
    }

    let readers = 4usize;
    let barrier = Arc::new(Barrier::new(readers + 1));
    let mut handles = Vec::new();
    for _ in 0..readers {
        let fixture = Arc::clone(&fixture);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let ada = agent("agent:ada");
            barrier.wait();
            for _ in 0..20 {
                let listed = fixture
                    .engine
                    .list(&ada, &RecordQuery::default())
                    .expect("concurrent list");
                assert!(listed.len() >= 10);
                for record_value in &listed {
                    record_value
                        .validate()
                        .expect("every observed row validates");
                }
            }
        }));
    }

    barrier.wait();
    for index in 0..20 {
        fixture
            .engine
            .write(
                &ada,
                record(
                    MemoryKind::Semantic,
                    &format!("rec-live-{index}"),
                    Scope::Private(ada.clone()),
                    &ada,
                    ts(1_000),
                ),
            )
            .expect("live write");
    }
    for handle in handles {
        handle.join().expect("reader thread joins");
    }
    let report = fixture.engine.verify().expect("verify");
    assert!(report.is_clean(), "{:?}", report.problems);
}
