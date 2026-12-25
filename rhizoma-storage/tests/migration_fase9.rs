//! FASE 9 T1 contract: the repeatable, repeatable-disabled, resumable
//! migration pipeline layers on top of the audited import adapter — the
//! additive `import_runs` resume journal, batched transactional writes, index
//! rebuild metadata, the dry-run plan and the explicit `--no-backup` override.

use std::path::{Path, PathBuf};

use rhizoma_domain::{
    AgentId, KindBody, MemoryId, MemoryKind, MemoryRecord, RecordQuery, Scope, SemanticBody,
    SourceRef, Timestamp,
};
use rhizoma_storage::import::{
    ImportConfig, ImportError, ImportSource, import, plan_import, resume_import,
    stored_import_report,
};
use rhizoma_storage::{Store, StoreConfig};
use serde_json::Value;
use tempfile::TempDir;

fn export_fixture(root: &Path, name: &str, body: &str) -> PathBuf {
    let path = root.join(name);
    std::fs::write(&path, body).expect("write export fixture");
    path
}

fn all_records(store: &Store) -> Vec<MemoryRecord> {
    store.list(&RecordQuery::default()).expect("list records")
}

fn record(id_raw: &str, content: &str) -> MemoryRecord {
    let at = Timestamp::from_millis(1_000).expect("timestamp");
    let body = SemanticBody::new("concept", content, None).expect("semantic body");
    MemoryRecord::new(
        MemoryId::new(id_raw).expect("id"),
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(body),
        Scope::Global,
        AgentId::new("agent:test").expect("agent"),
        SourceRef::new("rhizoma", None, None).expect("source"),
        at,
    )
    .expect("record")
}

#[test]
fn import_run_journal_lives_in_import_runs_and_resumes_without_the_json_journal() {
    let root = TempDir::new().expect("tempdir");
    let export = export_fixture(
        root.path(),
        "export.json",
        "[{\"id\":\"r1\",\"content\":\"one\"},{\"id\":\"r2\",\"content\":\"two\"},\
         {\"id\":\"r3\",\"content\":\"three\"},{\"id\":\"r4\",\"content\":\"four\"},\
         {\"id\":\"r5\",\"content\":\"five\"}]",
    );
    let store_path = root.path().join("store").join("rhizoma.sqlite3");
    let store = Store::open(&store_path, StoreConfig::default()).expect("open store");
    let sources = vec![ImportSource::JsonArray { path: export }];

    let interrupted = import(
        &store,
        &sources,
        &ImportConfig {
            batch_size: 2,
            interrupt_after_batches: Some(1),
            ..ImportConfig::default()
        },
    )
    .expect_err("interrupted import must stop");
    let report = match interrupted {
        ImportError::Interrupted(report) => *report,
        other => panic!("expected Interrupted, got {other}"),
    };
    assert_eq!(report.imported, 2);
    assert_eq!(report.pending, 3);

    let runs = store.import_runs().expect("import runs table");
    assert_eq!(runs.len(), 1, "one import_runs row per run");
    let run = &runs[0];
    assert_eq!(run.run_id, report.run_id);
    assert_eq!(run.batch_size, 2);
    assert!(!run.completed);
    assert_eq!(run.committed_batches, 1);
    assert!(!run.source_fingerprint.is_empty());
    let cursor: Value = serde_json::from_str(&run.cursor_json).expect("cursor JSON");
    assert_eq!(
        cursor[0]["committed_rows"].as_u64(),
        Some(2),
        "cursor per source records the committed rows: {cursor}"
    );

    // The resume journal lives in `import_runs`: moving the legacy JSON
    // sibling away must not lose the cursor.
    let journal_path = store_path.with_file_name("rhizoma.sqlite3.import-journal.json");
    assert!(journal_path.is_file());
    std::fs::rename(&journal_path, journal_path.with_extension("moved")).expect("move journal");

    let resumed = resume_import(
        &store,
        &sources,
        &ImportConfig {
            batch_size: 2,
            ..ImportConfig::default()
        },
    )
    .expect("resume from import_runs");
    assert_eq!(resumed.imported, 5);
    assert_eq!(resumed.pending, 0);
    assert!(resumed.verify.clean);
    assert_eq!(all_records(&store).len(), 5);
    let runs = store.import_runs().expect("import runs");
    assert_eq!(runs.len(), 1);
    assert!(runs[0].completed);
    assert_eq!(runs[0].committed_batches, 3);

    // The stored integrity report is retrievable by run id and matches.
    let stored = stored_import_report(&store, &resumed.run_id)
        .expect("stored report")
        .expect("completed run report");
    assert_eq!(stored.imported, 5);
    assert_eq!(stored.pending, 0);
    assert!(stored.verify.clean);

    // A deterministic re-run is a no-op with the same run id.
    let fingerprint = store.content_fingerprint();
    let again = import(&store, &sources, &ImportConfig::default()).expect("idempotent rerun");
    assert!(again.already_imported);
    assert_eq!(again.run_id, resumed.run_id);
    assert_eq!(store.content_fingerprint(), fingerprint);
    assert_eq!(store.import_runs().expect("runs").len(), 1);
}

#[test]
fn index_rebuild_metadata_is_recorded_and_batched_writes_are_transactional() {
    let root = TempDir::new().expect("tempdir");
    let export = export_fixture(
        root.path(),
        "export.json",
        "[{\"id\":\"a\",\"content\":\"alpha body content\"},{\"id\":\"b\",\"content\":\"beta body content\"}]",
    );
    let store = Store::open(root.path().join("rhizoma.sqlite3"), StoreConfig::default())
        .expect("open store");
    let report = import(
        &store,
        &[ImportSource::JsonArray { path: export }],
        &ImportConfig::default(),
    )
    .expect("import");
    assert_eq!(report.index_rebuild.len(), 1);
    let meta = &report.index_rebuild[0];
    assert!(!meta.kind.is_empty());
    assert!(meta.rebuildable);
    assert_eq!(
        meta.source_fingerprint,
        store.content_fingerprint().to_string(),
        "index metadata stamps the canonical fingerprint it was built from"
    );
    assert!(report.verify.clean);

    // Batched transactional write: one invalid record rolls the whole batch back.
    let batch_store = Store::open(
        root.path().join("batch").join("store.sqlite3"),
        StoreConfig::default(),
    )
    .expect("open batch store");
    let mut invalid = record("bad", "will become invalid");
    invalid.content = "   ".to_string();
    let error = batch_store
        .put_batch(&[record("ok-1", "first valid"), invalid])
        .expect_err("an invalid member must fail the whole batch");
    assert!(
        error.to_string().contains("invalid record") || error.to_string().contains("content"),
        "unexpected batch error: {error}"
    );
    assert!(
        all_records(&batch_store).is_empty(),
        "the failed batch wrote nothing (single transaction)"
    );

    let written = batch_store
        .put_batch(&[
            record("ok-1", "first valid"),
            record("ok-2", "second valid"),
        ])
        .expect("valid batch");
    assert_eq!(written, 2);
    assert_eq!(all_records(&batch_store).len(), 2);
    assert_eq!(batch_store.content_fingerprint().value(), 2);
    assert!(batch_store.verify().expect("verify").is_clean());
}

#[test]
fn plan_import_is_a_dry_run_and_no_backup_is_an_explicit_override() {
    let root = TempDir::new().expect("tempdir");
    let export = export_fixture(
        root.path(),
        "export.json",
        "[{\"id\":\"a\",\"content\":\"alpha\"}]",
    );
    let sources = vec![ImportSource::JsonArray { path: export }];

    let plan = plan_import(&sources, 1).expect("dry-run plan");
    assert_eq!(plan.rows_expected, 1);
    assert_eq!(plan.sources.len(), 1);
    assert!(!plan.run_id.is_empty());
    assert_eq!(plan.sources[0].rows_expected, 1);
    assert!(!root.path().join("unused-store.sqlite3").exists());

    let store_path = root.path().join("store").join("rhizoma.sqlite3");
    let store = Store::open(&store_path, StoreConfig::default()).expect("open store");
    let report = import(
        &store,
        &sources,
        &ImportConfig {
            skip_backup: true,
            ..ImportConfig::default()
        },
    )
    .expect("import without backup override");
    assert_eq!(report.backup_path, None);
    assert!(
        !store_path
            .with_file_name("rhizoma.sqlite3.import-backup.sqlite3")
            .exists(),
        "--no-backup must not leave a backup behind"
    );
    assert_eq!(report.imported, 1);
    assert_eq!(report.pending, 0);
}
