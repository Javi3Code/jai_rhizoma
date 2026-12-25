//! Bounded metrics registry (FASE 8): counts and digests only, never record
//! content, never off-process export.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use rhizoma_observability::{DEFAULT_MAX_METRICS, METRICS_SCHEMA_ID, MetricsRegistry, digest_hex};

#[test]
fn default_registry_is_bounded_and_local_only() {
    let registry = MetricsRegistry::default();
    assert_eq!(registry.capacity(), DEFAULT_MAX_METRICS);
    assert_eq!(registry.len(), 0);
    assert!(registry.is_empty());
    assert_eq!(registry.dropped(), 0);

    let export = registry.export();
    assert_eq!(export.schema, METRICS_SCHEMA_ID);
    assert_eq!(export.capacity, DEFAULT_MAX_METRICS);
    assert_eq!(export.entries, 0);
    assert_eq!(export.dropped, 0);
    assert!(export.counts.is_empty());
    assert!(export.digests.is_empty());
    assert!(export.local_only);
    assert!(!export.export_enabled);
    assert!(export.disclosure.contains("never"));
}

#[test]
fn counts_increment_and_export_in_canonical_order() {
    let registry = MetricsRegistry::new(8);
    assert!(registry.increment("http_requests_total", 1));
    assert!(registry.increment("http_requests_total", 2));
    assert!(registry.increment("http_status_200", 1));
    assert_eq!(registry.count_of("http_requests_total"), Some(3));
    assert_eq!(registry.count_of("http_status_200"), Some(1));
    assert_eq!(registry.count_of("missing"), None);
    assert_eq!(registry.len(), 2);

    let export = registry.export();
    assert_eq!(export.entries, 2);
    assert_eq!(export.counts.len(), 2);
    let keys: Vec<&String> = export.counts.keys().collect();
    assert_eq!(keys, vec!["http_requests_total", "http_status_200"]);
    assert_eq!(export.counts["http_requests_total"], 3);

    let json = serde_json::to_value(&export).expect("export serializes");
    assert_eq!(json["schema"], METRICS_SCHEMA_ID);
    assert_eq!(json["counts"]["http_requests_total"], 3);
    assert_eq!(json["local_only"], true);
    assert_eq!(json["export_enabled"], false);
}

#[test]
fn digests_never_store_content_and_export_contains_no_record_content() {
    let registry = MetricsRegistry::new(8);
    let secret = "sk-live-SECRETRECORDCONTENT1234567890";
    assert!(registry.record_digest("last_retrieval_query", secret));
    let digest = registry
        .digest_of("last_retrieval_query")
        .expect("digest stored");
    assert_eq!(digest, digest_hex(secret));
    assert_eq!(digest.len(), 16);
    assert!(digest.chars().all(|ch| ch.is_ascii_hexdigit()));
    assert_ne!(digest, secret);

    let export = registry.export();
    assert_eq!(export.digests["last_retrieval_query"], digest);
    let rendered = serde_json::to_string(&export).expect("export serializes");
    assert!(!rendered.contains(secret));
    assert!(!rendered.contains("SECRETRECORDCONTENT"));
    assert!(!rendered.contains("sk-live"));
}

#[test]
fn capacity_is_enforced_and_dropped_is_reported() {
    let registry = MetricsRegistry::new(2);
    assert!(registry.increment("first", 1));
    assert!(registry.record_digest("second", "payload"));
    assert_eq!(registry.len(), 2);

    assert!(
        !registry.increment("third", 1),
        "a new key past the cap is dropped"
    );
    assert!(
        !registry.record_digest("fourth", "payload"),
        "a new digest past the cap is dropped"
    );
    assert_eq!(registry.len(), 2);
    assert_eq!(registry.dropped(), 2);

    // Existing keys stay updatable at capacity.
    assert!(registry.increment("first", 4));
    assert!(registry.record_digest("second", "other"));
    assert_eq!(registry.count_of("first"), Some(5));
    assert_eq!(registry.len(), 2);
    assert_eq!(registry.dropped(), 2);

    let export = registry.export();
    assert_eq!(export.capacity, 2);
    assert_eq!(export.entries, 2);
    assert_eq!(export.dropped, 2);
}

#[test]
fn zero_capacity_discards_every_metric() {
    let registry = MetricsRegistry::new(0);
    assert!(!registry.increment("count", 1));
    assert!(!registry.record_digest("digest", "payload"));
    assert!(registry.is_empty());
    assert_eq!(registry.dropped(), 2);
    let export = registry.export();
    assert_eq!(export.entries, 0);
}

#[test]
fn invalid_metric_names_are_refused_without_storing_content() {
    let registry = MetricsRegistry::new(8);
    for invalid in [
        "",
        "has space",
        "path/with/slash",
        "sk-live-abcdefgh12345678",
        "line\nbreak",
        &"x".repeat(97),
    ] {
        assert!(!registry.increment(invalid, 1), "increment {invalid:?}");
        assert!(
            !registry.record_digest(invalid, "payload"),
            "digest {invalid:?}"
        );
    }
    assert!(registry.is_empty());
    let rendered = serde_json::to_string(&registry.export()).expect("export serializes");
    assert!(!rendered.contains("sk-live"));
    assert!(!rendered.contains("has space"));
}

#[test]
fn digest_is_deterministic_and_registry_is_thread_safe() {
    assert_eq!(digest_hex("deployment"), digest_hex("deployment"));
    assert_ne!(digest_hex("deployment"), digest_hex("rollback"));
    assert_eq!(digest_hex(""), "cbf29ce484222325");

    let registry = Arc::new(MetricsRegistry::new(8));
    thread::scope(|scope| {
        for _ in 0..4 {
            let registry = Arc::clone(&registry);
            scope.spawn(move || {
                for _ in 0..25 {
                    registry.increment("http_requests_total", 1);
                }
            });
        }
    });
    assert_eq!(registry.count_of("http_requests_total"), Some(100));
    assert_eq!(registry.len(), 1);
    assert_eq!(registry.dropped(), 0);
}

#[test]
fn export_contains_only_counts_and_digests_maps() {
    let registry = MetricsRegistry::new(4);
    registry.increment("alpha", 2);
    registry.record_digest("beta", "some text");

    let export = registry.export();
    assert_eq!(
        export.counts,
        BTreeMap::from([("alpha".to_string(), 2_u64)])
    );
    assert_eq!(export.digests.len(), 1);
    assert!(export.digests.contains_key("beta"));
    let rendered = serde_json::to_string(&export).expect("export serializes");
    assert!(!rendered.contains("some text"));
}
