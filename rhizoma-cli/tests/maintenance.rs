//! Contract tests of the maintenance verbs: `migrate`, `export-view`,
//! `backup` / `restore`, `cache` and `envelope merge`.

mod common;

use std::fs;

use common::{Sandbox, run as rhiz_run};

#[test]
fn migrate_imports_an_export_and_reports_the_integrity_buckets() {
    let sandbox = Sandbox::new("migrate");
    let source = sandbox.write(
        "export.json",
        concat!(
            "[{\"id\":\"ext-1\",\"title\":\"Wheels\",\"content\":\"the deployment ships a wheel\"},",
            "{\"id\":\"ext-2\",\"content\":\"\"}]"
        ),
    );
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &[
            "migrate",
            "--from",
            source.to_str().expect("utf-8 path"),
            "--store",
            &store,
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["command"], "migrate");
    assert_eq!(report["store"], store);
    assert_eq!(report["imported"], 1);
    assert_eq!(report["rejected"], 1);
    assert_eq!(report["pending"], 0);
    assert_eq!(report["skipped"], 0);
    assert_eq!(report["already_imported"], false);
    assert_eq!(report["verify"]["clean"], true);
    assert_eq!(
        report["rejected_rows"][0]["reason"], "missing_content",
        "a blank record is refused individually and counted: {report}"
    );
    assert_eq!(report["sources"].as_array().map(Vec::len), Some(1));

    // The imported record is a canonical record the search floor finds.
    let search = rhiz_run(
        &sandbox,
        &["search", "--store", &store, "--query", "deployment wheel"],
    );
    let document = search.expect_ok();
    let results = document["results"].as_array().expect("results");
    assert!(
        results
            .iter()
            .any(|hit| hit["content"] == "the deployment ships a wheel"),
        "the migrated record is searchable: {document}"
    );

    // A re-run of the same export is idempotent and reports it.
    let again = rhiz_run(
        &sandbox,
        &[
            "migrate",
            "--from",
            source.to_str().expect("utf-8 path"),
            "--store",
            &store,
        ],
    );
    let report = again.expect_ok();
    assert_eq!(report["already_imported"], true);
}

#[test]
fn migrate_refuses_a_missing_source_and_the_alias_flags() {
    let sandbox = Sandbox::new("migrate-refusals");
    let store = sandbox.store_str();
    let missing = sandbox.path("absent.json");
    let run = rhiz_run(
        &sandbox,
        &[
            "migrate",
            "--from",
            missing.to_str().expect("utf-8 path"),
            "--store",
            &store,
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("does not exist"), "{stderr}");

    let source = sandbox.write("export.json", "[{\"content\":\"a record\"}]");
    let run = rhiz_run(
        &sandbox,
        &[
            "migrate",
            "--from",
            source.to_str().expect("utf-8 path"),
            "--store",
            &store,
            "--type",
            "long_term",
        ],
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("refuses --type"), "{stderr}");
}

#[test]
fn export_view_demo_writes_the_rhizoma_view_schema_and_an_html_view() {
    let sandbox = Sandbox::new("export-demo");
    let out = sandbox.path("view.json");
    let html = sandbox.path("view.html");
    let run = rhiz_run(
        &sandbox,
        &[
            "export-view",
            "--out",
            out.to_str().expect("utf-8 path"),
            "--demo",
            "--html",
            html.to_str().expect("utf-8 path"),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["schema"], "rhizoma-view/1");
    assert_eq!(report["nodes"], 2);
    assert_eq!(report["edges"], 1);
    let document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out).expect("view file")).expect("valid JSON");
    assert_eq!(document["schema"], "rhizoma-view/1");
    assert_eq!(document["nodes"].as_array().map(Vec::len), Some(2));
    assert_eq!(document["nodes"][0]["id"], "demo-deployment");
    assert_eq!(document["edges"][0]["from"], "demo-deployment");

    let page = fs::read_to_string(&html).expect("html view");
    assert!(page.starts_with("<!DOCTYPE html>"), "{page}");
    assert!(page.contains("Nodes (2)"), "{page}");
    assert!(page.contains("demo-deployment"), "{page}");
    assert!(
        !page.contains("http://"),
        "the view makes no external request: {page}"
    );
    assert!(!page.contains("<script"), "the view is static: {page}");
}

#[test]
fn export_view_reads_the_store_and_refuses_missing_or_conflicting_sources() {
    let sandbox = Sandbox::new("export-store");
    let store = sandbox.store_str();
    let remember = rhiz_run(
        &sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--content",
            "a stored record",
            "--type",
            "long_term",
            "--id",
            "mem-view",
        ],
    );
    assert_eq!(remember.code, 0, "{}", remember.stderr);
    let out = sandbox.path("store-view.json");
    let run = rhiz_run(
        &sandbox,
        &[
            "export-view",
            "--out",
            out.to_str().expect("utf-8 path"),
            "--store",
            &store,
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["nodes"], 1);
    assert_eq!(report["store"], store);
    let document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out).expect("view")).expect("valid JSON");
    assert_eq!(document["schema"], "rhizoma-view/1");
    assert_eq!(document["nodes"][0]["id"], "mem-view");

    let missing = sandbox.path("absent.sqlite3");
    let run = rhiz_run(
        &sandbox,
        &[
            "export-view",
            "--out",
            out.to_str().expect("utf-8 path"),
            "--store",
            missing.to_str().expect("utf-8 path"),
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("store not found"), "{stderr}");

    let run = rhiz_run(
        &sandbox,
        &[
            "export-view",
            "--out",
            out.to_str().expect("utf-8 path"),
            "--store",
            &store,
            "--demo",
        ],
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("mutually exclusive"), "{stderr}");

    let run = rhiz_run(&sandbox, &["export-view", "--demo"]);
    let stderr = run.expect_usage();
    assert!(stderr.contains("requires --out"), "{stderr}");
}

#[test]
fn export_view_normalizes_a_records_file() {
    let sandbox = Sandbox::new("export-file");
    let nodes = sandbox.write(
        "nodes.json",
        "[{\"id\":\"n2\",\"title\":\"Two\"},{\"id\":\"n1\",\"title\":\"One\"}]",
    );
    let relations = sandbox.write(
        "relations.json",
        "[{\"from\":\"n1\",\"to\":\"n2\",\"kind\":\"mentions\"}]",
    );
    let out = sandbox.path("file-view.json");
    let run = rhiz_run(
        &sandbox,
        &[
            "export-view",
            "--out",
            out.to_str().expect("utf-8 path"),
            "--from-file",
            nodes.to_str().expect("utf-8 path"),
            "--relations-file",
            relations.to_str().expect("utf-8 path"),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["nodes"], 2);
    assert_eq!(report["edges"], 1);
    let document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out).expect("view")).expect("valid JSON");
    assert_eq!(document["nodes"][0]["id"], "n1", "nodes are ordered by id");
    assert_eq!(
        document["edges"][0]["id"], "rel:n1->n2:mentions",
        "a relation id is derived deterministically when absent"
    );
}

#[test]
fn backup_and_restore_round_trip_files_with_checksums() {
    let sandbox = Sandbox::new("backup-files");
    sandbox.write("a.txt", "alpha contents\n");
    sandbox.write("nested/b.txt", "beta contents\n");
    let bundle = sandbox.path("bundle.rzb");
    let run = rhiz_run(
        &sandbox,
        &[
            "backup",
            "--out",
            bundle.to_str().expect("utf-8 path"),
            "--created-at",
            "2026-01-01T00:00:00.000Z",
            "a.txt",
            "nested/b.txt",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["mode"], "files");
    assert_eq!(report["format"], "rhizoma-bundle/1");
    assert_eq!(report["created_at"], "2026-01-01T00:00:00.000Z");
    assert_eq!(report["count"], 2);
    assert_eq!(
        report["files"][0]["path"], "a.txt",
        "members are ordered deterministically: {report}"
    );
    assert!(report["files"][0]["crc32"].as_str().is_some());

    // Identical inputs and timestamp produce a byte-identical bundle.
    let bundle_again = sandbox.path("bundle-again.rzb");
    let run = rhiz_run(
        &sandbox,
        &[
            "backup",
            "--out",
            bundle_again.to_str().expect("utf-8 path"),
            "--created-at",
            "2026-01-01T00:00:00.000Z",
            "nested/b.txt",
            "a.txt",
        ],
    );
    assert_eq!(run.expect_ok()["count"], 2);
    assert_eq!(
        fs::read(&bundle).expect("bundle"),
        fs::read(&bundle_again).expect("bundle"),
        "the bundle is deterministic for identical inputs"
    );

    let target = sandbox.path("restored");
    let run = rhiz_run(
        &sandbox,
        &[
            "restore",
            bundle.to_str().expect("utf-8 path"),
            "--target",
            target.to_str().expect("utf-8 path"),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["mode"], "files");
    assert_eq!(report["restored"], 2);
    assert_eq!(
        fs::read_to_string(target.join("a.txt")).expect("restored a"),
        "alpha contents\n"
    );
    assert_eq!(
        fs::read_to_string(target.join("nested/b.txt")).expect("restored b"),
        "beta contents\n"
    );

    // A second restore without --overwrite refuses before writing anything.
    let run = rhiz_run(
        &sandbox,
        &[
            "restore",
            bundle.to_str().expect("utf-8 path"),
            "--target",
            target.to_str().expect("utf-8 path"),
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("would overwrite"), "{stderr}");
    assert!(stderr.contains("nothing was written"), "{stderr}");

    let run = rhiz_run(
        &sandbox,
        &[
            "restore",
            bundle.to_str().expect("utf-8 path"),
            "--target",
            target.to_str().expect("utf-8 path"),
            "--overwrite",
        ],
    );
    assert_eq!(run.expect_ok()["restored"], 2);
}

#[test]
fn restore_refuses_a_tampered_bundle_before_writing_anything() {
    let sandbox = Sandbox::new("restore-tampered");
    sandbox.write("a.txt", "alpha contents\n");
    let bundle = sandbox.path("bundle.rzb");
    let run = rhiz_run(
        &sandbox,
        &[
            "backup",
            "--out",
            bundle.to_str().expect("utf-8 path"),
            "a.txt",
        ],
    );
    assert_eq!(run.expect_ok()["count"], 1);
    let mut bytes = fs::read(&bundle).expect("bundle");
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    fs::write(&bundle, &bytes).expect("tamper");
    let target = sandbox.path("tampered-target");
    let run = rhiz_run(
        &sandbox,
        &[
            "restore",
            bundle.to_str().expect("utf-8 path"),
            "--target",
            target.to_str().expect("utf-8 path"),
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("checksum mismatch"), "{stderr}");
    assert!(!target.exists(), "a refused restore writes no file");
}

#[test]
fn backup_and_restore_round_trip_the_canonical_store() {
    let sandbox = Sandbox::new("backup-store");
    let store = sandbox.store_str();
    let remember = rhiz_run(
        &sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--content",
            "stored before the backup",
            "--type",
            "long_term",
            "--id",
            "mem-backup",
        ],
    );
    assert_eq!(remember.code, 0, "{}", remember.stderr);
    let bundle = sandbox.path("store.bak");
    let run = rhiz_run(
        &sandbox,
        &[
            "backup",
            "--store",
            &store,
            "--out",
            bundle.to_str().expect("utf-8 path"),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["mode"], "local_store");
    assert_eq!(report["schema_version"], 1);

    let restored_store = sandbox.path("restored.sqlite3");
    let run = rhiz_run(
        &sandbox,
        &[
            "restore",
            bundle.to_str().expect("utf-8 path"),
            "--store",
            restored_store.to_str().expect("utf-8 path"),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["mode"], "local_store");
    assert_eq!(report["restored"], true);
    assert_eq!(report["schema_version"], 1);

    let search = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            restored_store.to_str().expect("utf-8 path"),
            "--query",
            "backup",
        ],
    );
    let document = search.expect_ok();
    assert!(
        document["results"]
            .as_array()
            .expect("results")
            .iter()
            .any(|hit| hit["id"] == "mem-backup"),
        "the restored store carries the backed-up record: {document}"
    );

    let run = rhiz_run(
        &sandbox,
        &[
            "restore",
            bundle.to_str().expect("utf-8 path"),
            "--store",
            &store,
            "--target",
            sandbox.path("x").to_str().expect("utf-8 path"),
        ],
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("mutually exclusive"), "{stderr}");
}

#[test]
fn backup_requires_a_source_or_a_configured_store() {
    let sandbox = Sandbox::new("backup-nosource");
    let out = sandbox.path("bundle.rzb");
    let run = rhiz_run(
        &sandbox,
        &["backup", "--out", out.to_str().expect("utf-8 path")],
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("needs --store PATH"), "{stderr}");
}

#[test]
fn cache_maintenance_covers_stats_verify_compact_and_reset() {
    let sandbox = Sandbox::new("cache");
    let snapshot = sandbox.write(
        "embeddings.json",
        "{\"sidecar_version\":1,\"aaa\":[0.1,0.2],\"bbb\":[0.3,0.4]}",
    );
    sandbox.write(
        "embeddings.json.journal",
        concat!(
            "{\"k\":\"ccc\",\"v\":[0.5,0.6]}\n",
            "not a journal line\n",
            "{\"k\":\"bbb\",\"v\":[0.9,0.9]}\n"
        ),
    );
    let path = snapshot.to_str().expect("utf-8 path");

    let stats = rhiz_run(&sandbox, &["cache", "stats", path]).expect_ok();
    assert_eq!(stats["snapshot_present"], true);
    assert_eq!(stats["snapshot_status"], "ok");
    assert_eq!(stats["snapshot_entries"], 2);
    assert_eq!(stats["journal_present"], true);
    assert_eq!(stats["journal_lines"], 3);
    assert_eq!(stats["journal_valid_lines"], 2);
    assert_eq!(stats["journal_torn_lines"], 1);
    assert_eq!(stats["dims"], serde_json::json!([2]));

    let verify = rhiz_run(&sandbox, &["cache", "verify", path]).expect_ok();
    assert_eq!(verify["valid"], true);
    assert_eq!(verify["entries"], 3);
    assert_eq!(verify["torn_lines"], 1);
    assert_eq!(verify["shadowed_keys"], serde_json::json!(["bbb"]));
    assert_eq!(verify["length_mismatch"], false);

    let compact = rhiz_run(&sandbox, &["cache", "compact", path]).expect_ok();
    assert_eq!(compact["no_op"], false);
    assert_eq!(compact["journal_lines_folded"], 3);
    assert_eq!(compact["entries_after"], 3);
    assert_eq!(compact["journal_removed"], true);
    assert!(!sandbox.path("embeddings.json.journal").exists());
    let folded: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&snapshot).expect("snapshot")).expect("json");
    assert_eq!(
        folded["bbb"],
        serde_json::json!([0.9, 0.9]),
        "the journal wins: {folded}"
    );
    assert_eq!(folded["ccc"], serde_json::json!([0.5, 0.6]));
    assert_eq!(folded["sidecar_version"], 1);

    let noop = rhiz_run(&sandbox, &["cache", "compact", path]).expect_ok();
    assert_eq!(noop["no_op"], true);
    assert_eq!(noop["reason"], "journal absent");

    let backup = sandbox.path("cache-backup.json");
    let reset = rhiz_run(
        &sandbox,
        &[
            "cache",
            "reset",
            path,
            "--backup",
            backup.to_str().expect("utf-8 path"),
        ],
    )
    .expect_ok();
    assert_eq!(reset["entries_removed"], 3);
    assert!(reset["bytes_freed"].as_u64().is_some_and(|bytes| bytes > 0));
    assert!(!snapshot.exists(), "the derived cache is purged");
    assert!(
        backup.is_file(),
        "the verified backup sits at the chosen path"
    );
    let backed_up: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&backup).expect("backup")).expect("json");
    assert_eq!(backed_up["ccc"], serde_json::json!([0.5, 0.6]));

    let again = rhiz_run(&sandbox, &["cache", "reset", path]);
    let stderr = again.expect_error();
    assert!(stderr.contains("no cache files to reset"), "{stderr}");
}

#[test]
fn cache_stats_reports_a_missing_cache_without_failing() {
    let sandbox = Sandbox::new("cache-missing");
    let missing = sandbox.path("absent.json");
    let stats = rhiz_run(
        &sandbox,
        &["cache", "stats", missing.to_str().expect("utf-8 path")],
    )
    .expect_ok();
    assert_eq!(stats["snapshot_present"], false);
    assert_eq!(stats["snapshot_status"], "missing");
    assert_eq!(stats["journal_present"], false);
}

#[test]
fn cache_compact_refuses_a_versioned_sidecar_loudly() {
    let sandbox = Sandbox::new("cache-rerank");
    let snapshot = sandbox.write("rerank.json", "{\"version\":1,\"entries\":{}}");
    sandbox.write("rerank.json.journal", "{\"k\":\"a\",\"v\":[0.1]}\n");
    let run = rhiz_run(
        &sandbox,
        &["cache", "compact", snapshot.to_str().expect("utf-8 path")],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("versioned sidecar shape"), "{stderr}");
    assert!(
        snapshot.exists() && sandbox.path("rerank.json.journal").exists(),
        "a refused compact leaves the files untouched"
    );
}

#[test]
fn envelope_merge_is_append_only_and_idempotent() {
    let sandbox = Sandbox::new("envelope");
    let local = sandbox.write(
        "local.json",
        concat!(
            "{\"envelope_version\":1,\"agent\":\"ada\",\"created_at\":\"2026-01-01T00:00:00Z\",",
            "\"records\":[{\"id\":\"r1\",\"title\":\"One\",\"content\":\"first\"}],\"relations\":[]}"
        ),
    );
    let incoming = sandbox.write(
        "incoming.json",
        concat!(
            "{\"envelope_version\":1,\"agent\":\"grace\",\"created_at\":\"2026-01-02T00:00:00Z\",",
            "\"records\":[{\"id\":\"r1\",\"title\":\"One\",\"content\":\"first\"},",
            "{\"id\":\"r2\",\"title\":\"Two\",\"content\":\"second\"},",
            "{\"id\":\"r3\",\"title\":\"Three\",\"content\":\"conflicting\"}],",
            "\"relations\":[{\"from\":\"r2\",\"to\":\"r1\",\"kind\":\"mentions\"}]}"
        ),
    );
    let local_conflict = sandbox.write(
        "local-conflict.json",
        concat!(
            "{\"envelope_version\":1,\"agent\":\"ada\",\"created_at\":\"2026-01-01T00:00:00Z\",",
            "\"records\":[{\"id\":\"r3\",\"title\":\"Three\",\"content\":\"local wins\"}],",
            "\"relations\":[]}"
        ),
    );
    let out = sandbox.path("merged.json");
    let run = rhiz_run(
        &sandbox,
        &[
            "envelope",
            "merge",
            local.to_str().expect("utf-8 path"),
            incoming.to_str().expect("utf-8 path"),
            "--out",
            out.to_str().expect("utf-8 path"),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["added_records"], 2);
    assert_eq!(report["already_present_records"], 1);
    assert_eq!(report["conflicting_records"], 0);
    assert_eq!(report["added_relations"], 1);
    assert_eq!(report["records"].as_array().map(Vec::len), Some(3));

    let merged: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out).expect("merged")).expect("json");
    assert_eq!(merged["envelope_version"], 1);
    assert_eq!(
        merged["agent"], "ada",
        "the merged envelope inherits the local metadata: {merged}"
    );
    assert_eq!(merged["created_at"], "2026-01-01T00:00:00Z");

    // Merging an envelope with itself is idempotent and loses nothing.
    let run = rhiz_run(
        &sandbox,
        &[
            "envelope",
            "merge",
            local.to_str().expect("utf-8 path"),
            local.to_str().expect("utf-8 path"),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["added_records"], 0);
    assert_eq!(report["already_present_records"], 1);
    assert!(
        report.get("out").is_none(),
        "no --out writes nothing: {report}"
    );

    // A conflicting record keeps the local row and preserves the incoming one.
    let run = rhiz_run(
        &sandbox,
        &[
            "envelope",
            "merge",
            local_conflict.to_str().expect("utf-8 path"),
            incoming.to_str().expect("utf-8 path"),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["conflicting_records"], 1);
    assert_eq!(report["conflicts"][0]["kind"], "record");
    assert_eq!(report["conflicts"][0]["id"], "r3");
    assert_eq!(report["conflicts"][0]["incoming"]["content"], "conflicting");
    let kept = report["records"]
        .as_array()
        .expect("records")
        .iter()
        .find(|record| record["id"] == "r3")
        .cloned()
        .expect("r3 is kept");
    assert_eq!(
        kept["content"], "local wins",
        "the local record wins the conflict"
    );
}

#[test]
fn envelope_merge_refuses_a_dangling_endpoint_and_an_unknown_version() {
    let sandbox = Sandbox::new("envelope-refusals");
    let local = sandbox.write(
        "local.json",
        "{\"envelope_version\":1,\"agent\":\"ada\",\"created_at\":\"2026-01-01T00:00:00Z\",\"records\":[{\"id\":\"r1\",\"title\":\"One\",\"content\":\"first\"}],\"relations\":[]}",
    );
    let dangling = sandbox.write(
        "dangling.json",
        "{\"envelope_version\":1,\"agent\":\"grace\",\"created_at\":\"2026-01-02T00:00:00Z\",\"records\":[],\"relations\":[{\"from\":\"r1\",\"to\":\"missing\",\"kind\":\"mentions\"}]}",
    );
    let run = rhiz_run(
        &sandbox,
        &[
            "envelope",
            "merge",
            local.to_str().expect("utf-8 path"),
            dangling.to_str().expect("utf-8 path"),
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("unknown endpoint"), "{stderr}");

    let future = sandbox.write(
        "future.json",
        "{\"envelope_version\":99,\"agent\":\"ada\",\"created_at\":\"2026-01-01T00:00:00Z\",\"records\":[],\"relations\":[]}",
    );
    let run = rhiz_run(
        &sandbox,
        &[
            "envelope",
            "merge",
            local.to_str().expect("utf-8 path"),
            future.to_str().expect("utf-8 path"),
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("unsupported envelope_version"), "{stderr}");
}
