//! Derived-index rebuild coordinator (ADR-003/ADR-007): the engine verifies the
//! canonical store first and only then invokes the injected rebuild callbacks.

mod common;

use std::sync::Mutex;

use common::{Fixture, agent, record, ts};
use rhizoma_domain::{MemoryKind, RecordQuery, Scope};
use rhizoma_memory::{DerivedIndexHook, MemoryError, MemoryResult, RebuildContext};
use rhizoma_storage::Fingerprint;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Seen {
    fingerprint: Fingerprint,
    records: usize,
}

struct RecordingHook {
    name: String,
    seen: Mutex<Option<Seen>>,
}

impl RecordingHook {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            seen: Mutex::new(None),
        }
    }

    fn seen(&self) -> Option<Seen> {
        *self.seen.lock().expect("lock")
    }
}

impl DerivedIndexHook for RecordingHook {
    fn name(&self) -> &str {
        &self.name
    }

    fn rebuild(&self, context: &RebuildContext<'_>) -> MemoryResult<()> {
        let records = context
            .repository
            .list(&RecordQuery::default())
            .map_err(MemoryError::from)?;
        *self.seen.lock().expect("lock") = Some(Seen {
            fingerprint: context.fingerprint,
            records: records.len(),
        });
        Ok(())
    }
}

struct FailingHook;

impl DerivedIndexHook for FailingHook {
    fn name(&self) -> &str {
        "vector"
    }

    fn rebuild(&self, _context: &RebuildContext<'_>) -> MemoryResult<()> {
        Err(MemoryError::Conflict("corrupt cache".to_string()))
    }
}

#[test]
fn rebuild_invokes_every_hook_after_verifying_the_store() {
    let fixture = Fixture::new();
    let ada = agent("agent:ada");
    fixture
        .engine
        .write(
            &ada,
            record(
                MemoryKind::Semantic,
                "rec-1",
                Scope::Private(ada.clone()),
                &ada,
                ts(1_000),
            ),
        )
        .expect("write");

    let keyword = RecordingHook::new("keyword");
    let vector = RecordingHook::new("vector");
    let report = fixture
        .engine
        .rebuild_derived_indexes(&[&keyword, &vector])
        .expect("rebuild succeeds");

    assert!(report.integrity.is_clean());
    assert_eq!(
        report.rebuilt,
        vec!["keyword".to_string(), "vector".to_string()]
    );
    assert_eq!(report.fingerprint, fixture.engine.content_fingerprint());
    let expected = Seen {
        fingerprint: fixture.engine.content_fingerprint(),
        records: 1,
    };
    assert_eq!(keyword.seen(), Some(expected));
    assert_eq!(vector.seen(), Some(expected));
}

#[test]
fn rebuild_without_hooks_still_verifies() {
    let fixture = Fixture::new();
    let report = fixture
        .engine
        .rebuild_derived_indexes(&[])
        .expect("rebuild succeeds");
    assert!(report.integrity.is_clean());
    assert!(report.rebuilt.is_empty());
    assert_eq!(report.fingerprint, fixture.engine.content_fingerprint());
}

#[test]
fn a_failing_hook_names_the_index_and_stops_the_run() {
    let fixture = Fixture::new();
    let keyword = RecordingHook::new("keyword");
    let error = fixture
        .engine
        .rebuild_derived_indexes(&[&keyword, &FailingHook])
        .expect_err("hook failure surfaces");
    match error {
        MemoryError::IndexRebuild { index, reason } => {
            assert_eq!(index, "vector");
            assert!(
                reason.contains("corrupt cache"),
                "unexpected reason: {reason}"
            );
        }
        other => panic!("expected IndexRebuild, got {other:?}"),
    }
    assert!(keyword.seen().is_some(), "earlier hooks ran in order");
}
