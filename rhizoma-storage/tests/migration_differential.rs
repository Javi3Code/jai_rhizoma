//! Differential compatibility suite: the Rust import/read path against the
//! recorded expectations of the audited Python migration adapter.
//!
//! The fixture corpus and the expectation document live in
//! `tests/fixtures/migration/`. The expectations were recorded once from the
//! read-only Python reference (`memory_migration.adapt_record` /
//! `adapt_batch` and `dedup.find_duplicates`); this suite never invokes a
//! Python runtime.

use std::path::{Path, PathBuf};

use rhizoma_domain::{MemoryRecord, MemoryStatus};
use rhizoma_storage::import::{ImportConfig, ImportSource, SourceKind, import};
use rhizoma_storage::{Store, StoreConfig};
use serde_json::Value;
use tempfile::TempDir;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("migration")
}

fn all_records(store: &Store) -> Vec<MemoryRecord> {
    let mut records = store
        .list(&rhizoma_domain::RecordQuery::default())
        .expect("list records");
    records.sort_by(|left, right| left.id.as_str().cmp(right.id.as_str()));
    records
}

fn metadata_string<'a>(record: &'a MemoryRecord, key: &str) -> Option<&'a str> {
    record.metadata.get(key).and_then(Value::as_str)
}

fn metadata_f64(record: &MemoryRecord, key: &str) -> Option<f64> {
    match record.metadata.get(key)? {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.parse::<f64>().ok(),
        _ => None,
    }
}

#[test]
fn rust_import_matches_the_recorded_python_expectations() {
    let dir = fixture_dir();
    let export = dir.join("export.json");
    let expectations_text =
        std::fs::read_to_string(dir.join("python_expectations.json")).expect("read expectations");
    let expectations: Value = serde_json::from_str(&expectations_text).expect("parse expectations");

    let root = TempDir::new().expect("tempdir");
    let store = Store::open(root.path().join("rhizoma.sqlite3"), StoreConfig::default())
        .expect("open store");
    let report = import(
        &store,
        &[ImportSource::JsonArray { path: export }],
        &ImportConfig::default(),
    )
    .expect("import fixture corpus");

    assert_eq!(report.sources[0].kind, SourceKind::JsonExport);
    assert_eq!(
        report.pending, 0,
        "a completed import never leaves pending rows"
    );
    assert!(
        report.verify.clean,
        "verify clean: {:?}",
        report.verify.problems
    );

    let expected_rejected = expectations["rejected"].as_array().expect("rejected array");
    assert_eq!(
        report.rejected as usize,
        expected_rejected.len(),
        "rejected count parity: {:?}",
        report.rejected_rows
    );
    for expected in expected_rejected {
        let index = expected["index"].as_u64().expect("index") as usize;
        let reason = expected["reason"].as_str().expect("reason");
        let source_key = format!("[{index}]");
        assert!(
            report
                .rejected_rows
                .iter()
                .any(|row| row.source_key == source_key && row.reason == reason),
            "missing rejected row {source_key} with reason {reason}: {:?}",
            report.rejected_rows
        );
    }

    let records = all_records(&store);
    let kept = expectations["kept"].as_array().expect("kept array");
    let invalidated = expectations["invalidated"]
        .as_array()
        .expect("invalidated array");
    assert_eq!(
        records.len(),
        kept.len() + invalidated.len(),
        "no record is ever deleted: kept + invalidated stay in the store"
    );

    for expected in kept {
        let id = expected["id"].as_str().expect("id");
        let record = records
            .iter()
            .find(|record| record.id.as_str() == id)
            .unwrap_or_else(|| panic!("kept record {id} missing"));
        assert_eq!(
            record.status,
            MemoryStatus::Active,
            "kept record {id} is Active"
        );
        assert_eq!(
            record.content,
            expected["content"].as_str().expect("content")
        );
        let mut tags: Vec<String> = record.tags.iter().cloned().collect();
        tags.sort();
        let expected_tags: Vec<String> = expected["tags"]
            .as_array()
            .expect("tags")
            .iter()
            .map(|tag| tag.as_str().expect("tag").to_string())
            .collect();
        assert_eq!(tags, expected_tags, "tags parity for {id}");
        assert_eq!(
            record.importance,
            expected["salience"].as_f64().expect("salience"),
            "salience parity for {id}"
        );
        assert_eq!(
            metadata_f64(record, "valence"),
            expected["valence"].as_f64(),
            "valence parity for {id}"
        );
        if let Some(metadata) = expected["metadata"].as_object() {
            for (key, value) in metadata {
                assert_eq!(
                    record.metadata.get(key),
                    Some(value),
                    "metadata key {key} parity for {id}"
                );
            }
        }
        if let Some(valid_from) = expected["valid_from"].as_str() {
            assert!(
                record
                    .bi_temporal
                    .event_time
                    .and_then(|range| range.start)
                    .is_some(),
                "valid_from {valid_from} must map to event_time.start for {id}"
            );
        }
    }

    for expected in invalidated {
        let id = expected["id"].as_str().expect("id");
        let record = records
            .iter()
            .find(|record| record.id.as_str() == id)
            .unwrap_or_else(|| panic!("invalidated record {id} missing (never deleted)"));
        assert_eq!(
            record.status,
            MemoryStatus::Superseded,
            "{id} is superseded"
        );
        assert_eq!(
            record.content,
            expected["content"].as_str().expect("content")
        );
        assert_eq!(
            metadata_string(record, "superseded_by"),
            Some(expected["superseded_by"].as_str().expect("superseded_by")),
            "superseded_by for {id}"
        );
        let expected_similarity = expected["similarity"].as_f64().expect("similarity");
        let actual_similarity =
            metadata_f64(record, "dedup_similarity").expect("dedup_similarity metadata");
        assert!(
            (actual_similarity - expected_similarity).abs() < 1e-9,
            "similarity parity for {id}: expected {expected_similarity}, got {actual_similarity}"
        );
    }

    // Read parity: the canonical rows read back byte-identically after a fresh
    // read-only reopen of the same store.
    drop(store);
    let reopened = Store::open(root.path().join("rhizoma.sqlite3"), StoreConfig::default())
        .expect("reopen store");
    assert_eq!(all_records(&reopened), records);
    assert!(reopened.verify().expect("verify reopened").is_clean());
}
