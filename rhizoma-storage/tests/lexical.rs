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
fn first_and_subsequent_lookups_are_selective_after_projection_loss() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite3");
    let open = || Store::open(&path, StoreConfig::default()).unwrap();
    let seed = open();
    let rows: Vec<_> = (0..150)
        .map(|n| record(&format!("row{n:03}"), &format!("key_{n}"), 1))
        .collect();
    seed.put_batch(&rows).unwrap();
    let before = seed.content_fingerprint();
    drop(seed);
    rusqlite::Connection::open(&path)
        .unwrap()
        .execute_batch("DROP TABLE derived_lexical_postings; DROP TABLE derived_lexical_state;")
        .unwrap();
    let store = open();
    assert_eq!(hits(&store, "key_149"), ["row149"]);
    assert_eq!(store.lexical_candidates(Some("key_1")).unwrap().len(), 1);
    assert_eq!(Store::diagnose(&path).unwrap().1.state, "ready");
    open().put(&version("row000", "replacement", 2)).unwrap();
    assert_eq!(hits(&store, "replacement"), ["row000"]);
    assert!(hits(&store, "key_0").is_empty());
    assert_eq!(store.verify().unwrap().write_counter, before.value() + 1);
}

#[test]
fn interrupted_second_page_resumes_from_committed_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite3");
    let open = || Store::open(&path, StoreConfig::default()).unwrap();
    let records: Vec<_> = (0..2049)
        .map(|n| record(&format!("row{n:04}"), &format!("key_{n}"), 1))
        .collect();
    open().put_batch(&records).unwrap();
    let fixture = rusqlite::Connection::open(&path).unwrap();
    fixture
        .execute_batch(
            "DELETE FROM derived_lexical_state;
                           DELETE FROM derived_lexical_postings;
                           CREATE TRIGGER stop_tail BEFORE INSERT ON derived_lexical_postings
                           WHEN NEW.record_id = 'row2048'
                           BEGIN SELECT RAISE(ABORT, 'second page'); END;",
        )
        .unwrap();
    drop(open());
    let (_, health) = Store::diagnose(&path).unwrap();
    assert_eq!((health.state, health.scanned), ("rebuilding", Some(2048)));
    fixture
        .execute_batch(
            "DROP TRIGGER stop_tail;
                           CREATE TRIGGER protect_prefix BEFORE DELETE ON derived_lexical_postings
                           WHEN OLD.record_id < 'row2048'
                           BEGIN SELECT RAISE(ABORT, 'prefix rewritten'); END;",
        )
        .unwrap();
    let store = open();
    assert_eq!(Store::diagnose(&path).unwrap().1.state, "ready");
    assert_eq!(hits(&store, "key_2048"), ["row2048"]);
    assert_eq!(hits(&store, "key_0"), ["row0000"]);
    assert_eq!(store.verify().unwrap().write_counter, 2049);
}

#[test]
fn failed_open_pages_preserve_fallback_and_resume_between_searches() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite3");
    let open = || Store::open(&path, StoreConfig::default()).unwrap();
    let seed = open();
    let records: Vec<_> = (0..150)
        .map(|n| record(&format!("row{n:03}"), &format!("document key_{n}"), 1))
        .collect();
    seed.put_batch(&records).unwrap();
    drop(seed);
    // Simulate losing the disposable projection.
    let health = || {
        let (report, index) = Store::diagnose(&path).unwrap();
        assert!(report.is_clean());
        (index.state, index.scanned)
    };
    let fixture = rusqlite::Connection::open(&path).unwrap();
    fixture
        .execute_batch("ALTER TABLE derived_lexical_postings RENAME TO saved_postings;")
        .unwrap();
    assert_eq!(health(), ("unavailable", None));
    fixture
        .execute_batch(
            "ALTER TABLE saved_postings RENAME TO derived_lexical_postings;
                        DELETE FROM derived_lexical_postings;
                        DELETE FROM derived_lexical_state;",
        )
        .unwrap();
    drop(fixture);
    // Fail an actual page during each open, then allow the search-triggered
    // transaction to commit. Never publish or trust a partial projection.
    let interrupted = || {
        let db = rusqlite::Connection::open(&path).unwrap();
        db.execute_batch(
            "CREATE TRIGGER interrupt_page BEFORE INSERT ON derived_lexical_postings
                          BEGIN SELECT RAISE(ABORT, 'page interrupted'); END;",
        )
        .unwrap();
        let store = open();
        db.execute_batch("DROP TRIGGER interrupt_page;").unwrap();
        store
    };
    let store = interrupted();
    assert_eq!(health(), ("stale", None));
    let before = store.content_fingerprint();
    // Incomplete postings must not hide a match in the last page.
    assert_eq!(hits(&store, "key_149").len(), 150);
    drop(store);
    assert_eq!(health(), ("rebuilding", Some(64)));
    let store = interrupted();
    store.put(&version("row000", "replacement", 2)).unwrap();
    assert_eq!(hits(&store, "replacement").len(), 150);
    drop(store);
    assert_eq!(health(), ("rebuilding", Some(128)));
    let store = interrupted();
    assert_eq!(hits(&store, "key_149").len(), 150);
    drop(store);
    let store = open();
    assert_eq!(health(), ("ready", None));
    assert_eq!(hits(&store, "key_149"), ["row149"]);
    assert_eq!(hits(&store, "replacement"), ["row000"]);
    assert!(hits(&store, "key_0").is_empty());
    assert_eq!(store.content_fingerprint().value(), before.value() + 1);
}
