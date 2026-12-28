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
