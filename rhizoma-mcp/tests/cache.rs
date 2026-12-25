//! Process-level candidate-pool cache tests: the bounded FIFO-4 reuse, the
//! O(1) invalidation by the store's content fingerprint, and the guarantee that
//! the cache lives only in the process.

mod common;

use common::Harness;
use rhizoma_mcp::cache::MAX_CACHE_ENTRIES;
use serde_json::{Value, json};

fn hit_ids(harness: &Harness, response: &Value) -> Vec<String> {
    harness
        .payload(response)
        .as_array()
        .expect("ranked array")
        .iter()
        .map(|hit| hit["id"].as_str().expect("hit id").to_string())
        .collect()
}

#[test]
fn the_bounded_cache_declares_four_entries() {
    assert_eq!(MAX_CACHE_ENTRIES, 4);
}

#[test]
fn the_candidate_pool_is_reused_across_identical_queries() {
    let harness = Harness::plain();
    harness.seed("rec-deploy", "deployment runbook for the pipeline");
    harness.seed("rec-backup", "backup restore procedure");
    let initial = harness.server.cache_stats();
    assert_eq!((initial.entries, initial.hits, initial.misses), (0, 0, 0));

    let args = json!({"query": "deployment runbook", "top_k": 2});
    let first = harness.call(1, "smart_search", args.clone());
    let after_first = harness.server.cache_stats();
    assert_eq!(
        (after_first.entries, after_first.misses, after_first.hits),
        (1, 1, 0),
        "a fresh pool is built once and cached"
    );

    let second = harness.call(2, "smart_search", args);
    let after_second = harness.server.cache_stats();
    assert_eq!(
        (after_second.entries, after_second.misses, after_second.hits),
        (1, 1, 1),
        "the identical query reuses the cached pool"
    );
    assert_eq!(hit_ids(&harness, &first), hit_ids(&harness, &second));
    assert_eq!(hit_ids(&harness, &first), ["rec-deploy"]);
}

#[test]
fn a_committed_write_invalidates_the_cached_pool() {
    let harness = Harness::plain();
    harness.seed("rec-deploy", "deployment runbook for the pipeline");
    let args = json!({"query": "deployment runbook", "top_k": 3});
    let first = harness.call(1, "smart_search", args.clone());
    assert_eq!(hit_ids(&harness, &first), ["rec-deploy"]);

    // A committed write moves the content fingerprint: the next query is a miss
    // and the new record appears, so the cache can never serve a stale pool.
    harness.seed("rec-fresh", "deployment runbook fresh copy");
    let after_write = harness.call(2, "smart_search", args);
    let stats = harness.server.cache_stats();
    assert_eq!(stats.misses, 2, "the write invalidated the pool: {stats:?}");
    assert!(
        hit_ids(&harness, &after_write).contains(&"rec-fresh".to_string()),
        "the fresh record is visible: {after_write}"
    );
}

#[test]
fn the_cache_keeps_at_most_four_entries_and_evicts_oldest_first() {
    let harness = Harness::plain();
    harness.seed("rec-deploy", "deployment runbook for the pipeline");
    let queries = ["alpha", "bravo", "charlie", "delta", "echo"];
    for (index, query) in queries.iter().enumerate() {
        let _ = harness.call(index as i64 + 1, "smart_search", json!({"query": query}));
    }
    let stats = harness.server.cache_stats();
    assert_eq!(stats.entries, MAX_CACHE_ENTRIES);
    assert_eq!(stats.misses, 5);
    assert_eq!(
        stats.evictions, 1,
        "the oldest entry was evicted: {stats:?}"
    );

    // The fifth query is still cached (a hit), the evicted first one is not.
    let _ = harness.call(6, "smart_search", json!({"query": "echo"}));
    assert_eq!(harness.server.cache_stats().hits, 1);
    let _ = harness.call(7, "smart_search", json!({"query": "alpha"}));
    let stats = harness.server.cache_stats();
    assert_eq!(stats.misses, 6, "the evicted entry is rebuilt: {stats:?}");
    assert_eq!(stats.entries, MAX_CACHE_ENTRIES);
}

#[test]
fn the_cache_is_in_process_only_and_writes_no_file() {
    let harness = Harness::plain();
    harness.seed("rec-deploy", "deployment runbook for the pipeline");
    let _ = harness.call(1, "smart_search", json!({"query": "deployment runbook"}));
    assert_eq!(harness.server.cache_stats().entries, 1);
    for entry in std::fs::read_dir(harness.dir.path()).expect("read the temp dir") {
        let name = entry
            .expect("dir entry")
            .file_name()
            .to_string_lossy()
            .to_string();
        assert!(
            name.starts_with("store.sqlite3"),
            "the cache persists nothing: found {name:?}"
        );
    }
}
