//! The lexical projection narrows reads, never decides final ranking or visibility.
mod common;

use common::{agent, id, record, ts, version};
use rhizoma_domain::Scope;
use rhizoma_storage::{Store, StoreConfig};

fn hits(store: &Store, query: &str) -> Vec<String> {
    let mut ids = Vec::new();
    store
        .visit_lexical_search_records(&agent("agent:test"), None, query, |row| {
            ids.push(row.id.as_str().to_owned());
        })
        .unwrap();
    ids.sort();
    ids
}

#[test]
fn selective_reads_follow_committed_versions_across_handles_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite3");
    let open = || Store::open(&path, StoreConfig::default()).unwrap();
    let reader = open();
    let writer = open();
    let mut private = record("private", "café", 1);
    private.owner = agent("agent:other");
    private.scope = Scope::Private(private.owner.clone());
    writer
        .put_batch(&[
            record("a", "CAFÉ 東京", 1),
            record("b", "cache_key", 1),
            record("c", "cafeteria cache", 1),
            private,
        ])
        .unwrap();
    assert_eq!(hits(&reader, "cafe 東京 cache_key"), ["a", "b"]);
    assert!(hits(&reader, "absent").is_empty());
    assert_eq!(reader.lexical_candidates(Some("東京")).unwrap().len(), 1);
    let mut scoped = Vec::new();
    let owner = agent("agent:other");
    reader
        .visit_lexical_search_records(
            &owner,
            Some(&Scope::Private(owner.clone())),
            "café",
            |row| scoped.push(row.id),
        )
        .unwrap();
    assert_eq!(scoped, [id("private")]);
    assert!(
        writer
            .put_batch(&[version("a", "delta", 2), version("b", "conflict", 1)])
            .is_err()
    );
    assert_eq!(hits(&reader, "東京"), ["a"]);
    assert!(hits(&reader, "delta").is_empty());
    writer.put(&version("a", "delta", 3)).unwrap();
    assert!(hits(&reader, "cafe").is_empty());
    assert_eq!(hits(&reader, "delta"), ["a"]);
    writer.delete(&id("b"), ts(4)).unwrap();
    drop(writer);
    drop(reader);
    let reopened = open();
    assert_eq!(hits(&reopened, "delta cache_key"), ["a"]);
    assert_eq!(hits(&reopened, ""), ["a", "c"]);
}

#[test]
fn older_store_opens_without_backfill_and_resumes_between_searches() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite3");
    let open = || Store::open(&path, StoreConfig::default()).unwrap();
    let seed = open();
    let records: Vec<_> = (0..150)
        .map(|n| record(&format!("row{n:03}"), &format!("document key_{n}"), 1))
        .collect();
    seed.put_batch(&records).unwrap();
    drop(seed);
    // Simulate losing a disposable projection, then a canonical-only store.
    let health = || {
        let (report, index) = Store::diagnose(&path).unwrap();
        assert!(report.is_clean());
        (index.state, index.scanned)
    };
    let fixture = rusqlite::Connection::open(&path).unwrap();
    fixture
        .execute_batch("DROP TABLE derived_lexical_postings;")
        .unwrap();
    assert_eq!(health(), ("unavailable", None));
    fixture
        .execute_batch("DROP TABLE derived_lexical_state; DROP TABLE derived_lexical_progress;")
        .unwrap();
    drop(fixture);
    let store = open();
    assert_eq!(health(), ("stale", None));
    let before = store.content_fingerprint();
    // Incomplete postings must not hide a match in the last page.
    assert_eq!(hits(&store, "key_149").len(), 150);
    drop(store);
    assert_eq!(health(), ("rebuilding", Some(64)));
    let store = open();
    store.put(&version("row000", "replacement", 2)).unwrap();
    assert_eq!(hits(&store, "replacement").len(), 150);
    drop(store);
    assert_eq!(health(), ("rebuilding", Some(128)));
    let store = open();
    assert_eq!(hits(&store, "key_149").len(), 150);
    drop(store);
    let store = open();
    assert_eq!(health(), ("ready", None));
    assert_eq!(hits(&store, "key_149"), ["row149"]);
    assert_eq!(hits(&store, "replacement"), ["row000"]);
    assert!(hits(&store, "key_0").is_empty());
    assert_eq!(store.content_fingerprint().value(), before.value() + 1);
}
