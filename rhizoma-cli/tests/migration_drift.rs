//! Contract tests of the additive read-only `rhiz migrate-rust --stage drift`
//! check: it compares explicit sources (probed read-only) against the prior
//! import evidence (the store's own `import_runs` rows, or an explicit prior
//! integrity report) and distinguishes `not_imported`, `changed`, `matching`
//! and `unknown` without ever writing a store, a source or a sidecar.

mod common;

use std::fs;
use std::path::Path;

use common::{Sandbox, run as rhiz_run};
use rhizoma_storage::{ImportRunRow, Store, StoreConfig};

fn seed_export(sandbox: &Sandbox) -> String {
    let path = sandbox.write(
        "export.json",
        concat!(
            "[{\"id\":\"ext-1\",\"title\":\"Deploy\",\"content\":\"Deploy runs on Fridays\"},",
            "{\"id\":\"ext-2\",\"content\":\"Secondary fact about wheels\"}]"
        ),
    );
    path.to_str().expect("utf-8 path").to_string()
}

/// Sorted list of every path under `root`, relative to it; files carry their
/// byte size so a sidecar that grows or shrinks is detected, directories end
/// in `/`.
fn tree(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read dir") {
            let path = entry.expect("entry").path();
            let rel = path
                .strip_prefix(root)
                .expect("inside root")
                .display()
                .to_string();
            if path.is_dir() {
                out.push(format!("{rel}/"));
                stack.push(path);
            } else {
                let len = fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
                out.push(format!("{rel}({len})"));
            }
        }
    }
    out.sort();
    out
}

fn import(sandbox: &Sandbox, source: &str, store: &Path) -> serde_json::Value {
    rhiz_run(
        sandbox,
        &[
            "migrate-rust",
            "--from",
            source,
            "--store",
            store.to_str().expect("utf-8 path"),
            "--no-backup",
        ],
    )
    .expect_ok()
}

fn drift(sandbox: &Sandbox, store: &Path, sources: &[&str]) -> common::Run {
    let mut args = vec![
        "migrate-rust".to_string(),
        "--stage".to_string(),
        "drift".to_string(),
        "--store".to_string(),
        store.display().to_string(),
    ];
    for source in sources {
        args.push("--from".to_string());
        args.push((*source).to_string());
    }
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    rhiz_run(sandbox, &refs)
}

#[test]
fn drift_requires_explicit_sources_and_never_discovers_local_ones() {
    let sandbox = Sandbox::new("drift-usage");
    let stderr = rhiz_run(&sandbox, &["migrate-rust", "--stage", "drift"]).expect_usage();
    assert!(stderr.contains("--from"), "{stderr}");
    assert!(
        !sandbox.home.join(".local/share/rhizoma2").exists(),
        "a usage refusal creates nothing"
    );
}

#[test]
fn drift_without_a_store_is_not_imported_and_creates_nothing() {
    let sandbox = Sandbox::new("drift-not-imported");
    let source = seed_export(&sandbox);
    let store = sandbox.path("rhizoma2/store.sqlite3");
    let before = tree(&sandbox.root);
    let doc = drift(&sandbox, &store, &[&source]).expect_ok();
    assert_eq!(doc["command"], "migrate-rust");
    assert_eq!(doc["stage"], "drift");
    assert_eq!(doc["verdict"], "not_imported");
    assert_eq!(doc["evidence"], "none");
    assert_eq!(doc["dry_run"], true);
    assert_eq!(doc["wrote"], false);
    assert_eq!(doc["run_id"], serde_json::Value::Null);
    assert!(
        doc["reason"]
            .as_str()
            .expect("reason")
            .contains("no canonical store")
    );
    assert_eq!(doc["sources"].as_array().map(Vec::len), Some(1));
    assert_eq!(doc["sources"][0]["status"], "unknown");
    assert_eq!(
        doc["sources"][0]["recorded_fingerprint"],
        serde_json::Value::Null
    );
    assert_eq!(
        doc["sources"][0]["current_fingerprint"]
            .as_str()
            .expect("fingerprint")
            .len(),
        32
    );
    assert!(
        doc["caveat"]
            .as_str()
            .expect("caveat")
            .contains("not proof")
    );
    assert!(!store.exists(), "drift never creates the store");
    assert_eq!(tree(&sandbox.root), before, "drift writes nothing");
}

#[test]
fn drift_after_import_is_matching_and_leaves_the_store_untouched() {
    let sandbox = Sandbox::new("drift-matching");
    let source = seed_export(&sandbox);
    let store = sandbox.path("rhizoma2/store.sqlite3");
    let report = import(&sandbox, &source, &store);
    let store_bytes = fs::read(&store).expect("read store");
    let dir_before = tree(&sandbox.path("rhizoma2"));
    // SQLite can rewrite a shared-memory index without changing its size.
    let sidecars =
        || ["-wal", "-shm"].map(|suffix| fs::read(format!("{}{suffix}", store.display())).ok());
    let before = sidecars();
    let doc = drift(&sandbox, &store, &[&source]).expect_ok();
    assert!(before == sidecars(), "drift changed SQLite sidecar bytes");
    assert_eq!(doc["verdict"], "matching");
    assert_eq!(doc["evidence"], "import_runs");
    assert_eq!(doc["run_id"], report["run_id"]);
    assert_eq!(doc["reason"], serde_json::Value::Null);
    assert_eq!(doc["sources"][0]["status"], "matching");
    assert_eq!(
        doc["sources"][0]["recorded_fingerprint"],
        doc["sources"][0]["current_fingerprint"]
    );
    assert_eq!(doc["not_probed"].as_array().map(Vec::len), Some(0));
    assert_eq!(
        fs::read(&store).expect("read store"),
        store_bytes,
        "store bytes"
    );
    assert_eq!(
        tree(&sandbox.path("rhizoma2")),
        dir_before,
        "drift creates no sidecar, backup or journal"
    );

    // The store still holds exactly the imported records and one run.
    let reopened = Store::open(&store, StoreConfig::default()).expect("reopen");
    assert_eq!(reopened.import_runs().expect("runs").len(), 1);
}

#[test]
fn drift_detects_a_changed_source_even_when_the_row_count_is_unchanged() {
    let sandbox = Sandbox::new("drift-changed");
    let source = seed_export(&sandbox);
    let store = sandbox.path("rhizoma2/store.sqlite3");
    import(&sandbox, &source, &store);

    // Same row count, different bytes: the fingerprint must still catch it.
    sandbox.write(
        "export.json",
        concat!(
            "[{\"id\":\"ext-1\",\"title\":\"Deploy\",\"content\":\"Deploy runs on Fridays\"},",
            "{\"id\":\"ext-2\",\"content\":\"Secondary fact about wheelz\"}]"
        ),
    );
    let doc = drift(&sandbox, &store, &[&source]).expect_ok();
    assert_eq!(doc["verdict"], "changed");
    assert_eq!(doc["sources"][0]["status"], "changed");
    assert_ne!(
        doc["sources"][0]["recorded_fingerprint"],
        doc["sources"][0]["current_fingerprint"]
    );
    assert_eq!(doc["sources"][0]["recorded_rows"], 2);
    assert_eq!(doc["sources"][0]["current_rows"], 2);
}

#[test]
fn drift_is_unknown_when_a_probed_source_was_never_imported() {
    let sandbox = Sandbox::new("drift-never-imported");
    let imported = seed_export(&sandbox);
    let other = sandbox.write("other.json", "[{\"id\":\"o1\",\"content\":\"other fact\"}]");
    let other = other.to_str().expect("utf-8 path");
    let store = sandbox.path("rhizoma2/store.sqlite3");
    import(&sandbox, &imported, &store);

    let doc = drift(&sandbox, &store, &[other]).expect_ok();
    assert_eq!(doc["verdict"], "unknown");
    assert_eq!(doc["evidence"], "import_runs");
    assert_eq!(doc["sources"][0]["status"], "unknown");
    assert_eq!(
        doc["sources"][0]["recorded_fingerprint"],
        serde_json::Value::Null
    );
    assert_eq!(doc["not_probed"].as_array().map(Vec::len), Some(1));
    assert!(
        doc["reason"]
            .as_str()
            .expect("reason")
            .contains("no recorded fingerprint")
    );
}

#[test]
fn drift_is_unknown_when_the_recorded_run_covers_more_sources_than_probed() {
    let sandbox = Sandbox::new("drift-extra-source");
    let first = seed_export(&sandbox);
    let second = sandbox.write(
        "second.json",
        "[{\"id\":\"s1\",\"content\":\"second fact\"}]",
    );
    let second = second.to_str().expect("utf-8 path");
    let store = sandbox.path("rhizoma2/store.sqlite3");
    let store_str = store.to_str().expect("utf-8 path");
    rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--from",
            &first,
            "--from",
            second,
            "--store",
            store_str,
            "--no-backup",
        ],
    )
    .expect_ok();

    let doc = drift(&sandbox, &store, &[&first]).expect_ok();
    assert_eq!(doc["verdict"], "unknown");
    assert_eq!(doc["sources"][0]["status"], "matching");
    assert_eq!(doc["not_probed"].as_array().map(Vec::len), Some(1));
    assert_eq!(doc["not_probed"][0]["kind"], "json_export");
    assert!(
        doc["reason"]
            .as_str()
            .expect("reason")
            .contains("not probed")
    );
}

#[test]
fn drift_falls_back_to_an_explicit_import_report_when_the_store_is_absent() {
    let sandbox = Sandbox::new("drift-report-fallback");
    let source = seed_export(&sandbox);
    let store = sandbox.path("rhizoma2/store.sqlite3");
    import(&sandbox, &source, &store);
    let report = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--stage",
            "report",
            "--store",
            store.to_str().expect("utf-8 path"),
        ],
    )
    .expect_ok();
    let report_path = sandbox.write(
        "prior-report.json",
        &serde_json::to_string_pretty(&report).expect("serialize report"),
    );
    let missing = sandbox.path("elsewhere/store.sqlite3");

    let doc = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--stage",
            "drift",
            "--store",
            missing.to_str().expect("utf-8 path"),
            "--import-report",
            report_path.to_str().expect("utf-8 path"),
            "--from",
            &source,
        ],
    )
    .expect_ok();
    assert_eq!(doc["verdict"], "matching");
    assert_eq!(doc["evidence"], "import_report");
    assert_eq!(doc["run_id"], report["run_id"]);

    // The same report against a changed source is a changed verdict.
    sandbox.write(
        "export.json",
        "[{\"id\":\"ext-1\",\"content\":\"Deploy runs on Saturdays\"},{\"id\":\"ext-2\",\"content\":\"Secondary fact about wheels\"}]",
    );
    let doc = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--stage",
            "drift",
            "--store",
            missing.to_str().expect("utf-8 path"),
            "--import-report",
            report_path.to_str().expect("utf-8 path"),
            "--from",
            &source,
        ],
    )
    .expect_ok();
    assert_eq!(doc["verdict"], "changed");
    assert_eq!(doc["evidence"], "import_report");
}

#[test]
fn drift_refuses_a_missing_report_file_and_reports_inconsistent_ones_as_unknown() {
    let sandbox = Sandbox::new("drift-report-bad");
    let source = seed_export(&sandbox);
    let store = sandbox.path("rhizoma2/store.sqlite3");
    import(&sandbox, &source, &store);
    let report = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--stage",
            "report",
            "--store",
            store.to_str().expect("utf-8 path"),
        ],
    )
    .expect_ok();
    let missing_store = sandbox.path("elsewhere/store.sqlite3");

    let stderr = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--stage",
            "drift",
            "--store",
            missing_store.to_str().expect("utf-8 path"),
            "--import-report",
            sandbox.path("nope.json").to_str().expect("utf-8 path"),
            "--from",
            &source,
        ],
    )
    .expect_error();
    assert!(stderr.contains("does not exist"), "{stderr}");

    // An inconsistent report (pending rows, invalid fingerprint) is unknown,
    // never a false current verdict.
    let mut pending = report.clone();
    pending["pending"] = serde_json::json!(1);
    let pending_path = sandbox.write(
        "pending.json",
        &serde_json::to_string(&pending).expect("serialize"),
    );
    let mut fingerprint = report.clone();
    fingerprint["sources"][0]["fingerprint"] = serde_json::json!("zz");
    let fingerprint_path = sandbox.write(
        "fingerprint.json",
        &serde_json::to_string(&fingerprint).expect("serialize"),
    );
    for path in [&pending_path, &fingerprint_path] {
        let doc = rhiz_run(
            &sandbox,
            &[
                "migrate-rust",
                "--stage",
                "drift",
                "--store",
                missing_store.to_str().expect("utf-8 path"),
                "--import-report",
                path.to_str().expect("utf-8 path"),
                "--from",
                &source,
            ],
        )
        .expect_ok();
        assert_eq!(doc["verdict"], "unknown", "{}", path.display());
        assert_eq!(doc["evidence"], "import_report");
        assert!(doc["reason"].as_str().is_some());
    }
}

#[test]
fn drift_reports_an_incomplete_recorded_run_and_an_empty_store_honestly() {
    let sandbox = Sandbox::new("drift-incomplete");
    let source = seed_export(&sandbox);
    let store = sandbox.path("store.sqlite3");

    // A store opened but never imported: no import runs at all.
    Store::open(&store, StoreConfig::default()).expect("open store");
    let doc = drift(&sandbox, &store, &[&source]).expect_ok();
    assert_eq!(doc["verdict"], "not_imported");
    assert!(
        doc["reason"]
            .as_str()
            .expect("reason")
            .contains("no import run recorded")
    );

    // A store whose only recorded run is incomplete: unknown, never current.
    let handle = Store::open(&store, StoreConfig::default()).expect("reopen");
    handle
        .save_import_run(&ImportRunRow {
            run_id: "import-1-incomplete".to_string(),
            policy_version: 1,
            source_fingerprint: "a".repeat(32),
            batch_size: 100,
            backup_path: None,
            cursor_json: "[]".to_string(),
            counts_json:
                "{\"imported\":0,\"transformed\":0,\"rejected\":0,\"pending\":2,\"skipped\":0}"
                    .to_string(),
            completed: false,
            committed_batches: 0,
            state_json: "{}".to_string(),
        })
        .expect("save run");
    drop(handle);
    let doc = drift(&sandbox, &store, &[&source]).expect_ok();
    assert_eq!(doc["verdict"], "unknown");
    assert!(
        doc["reason"]
            .as_str()
            .expect("reason")
            .contains("incomplete")
    );
}

// --- correction regressions (job-23): sidecar safety, run ordering, guards ---

#[test]
fn drift_refuses_a_live_wal_pair_without_updating_the_index() {
    let sandbox = Sandbox::new("drift-live");
    let store = sandbox.path("store.sqlite3");
    let source = seed_export(&sandbox);
    let handle = Store::open(&store, StoreConfig::default()).expect("open store");
    let snapshot = || {
        ["", "-wal", "-shm"].map(|suffix| {
            fs::read(format!("{}{suffix}", store.display())).expect("complete SQLite snapshot")
        })
    };
    let before = snapshot();
    let doc = drift(&sandbox, &store, &[&source]).expect_ok();
    assert_eq!(doc["verdict"], "unknown");
    assert!(doc["reason"].as_str().unwrap().contains("WAL"));
    assert!(
        before == snapshot(),
        "drift changed a live store or sidecar"
    );
    drop(handle);
    assert!(!sandbox.path("store.sqlite3-wal").exists());
    assert!(!sandbox.path("store.sqlite3-shm").exists());
}

#[test]
fn drift_refuses_blank_report_before_probing() {
    let sandbox = Sandbox::new("drift-empty-report");
    let err = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--stage",
            "drift",
            "--from",
            "absent.json",
            "--import-report",
            " ",
        ],
    )
    .expect_usage();
    assert!(err.contains("--import-report"), "{err}");
}

/// A cleanly closed WAL-mode store (no sidecars) must be read
/// by drift without recreating `-wal`/`-shm`. The whole filesystem is asserted
/// before any inspecting SQL or reopening, so a sidecar drift creates is caught.
#[test]
fn drift_on_a_cleanly_closed_store_creates_no_sidecar() {
    let sandbox = Sandbox::new("drift-clean-close");
    let store = sandbox.path("store.sqlite3");
    let source = sandbox.write(
        "export.json",
        "[{\"id\":\"j1\",\"content\":\"plain fact\"}]",
    );
    let source_str = source.to_str().expect("utf-8 path");
    // In-process: one completed run, then a clean close (no sidecars remain).
    {
        let handle = Store::open(&store, StoreConfig::default()).expect("open");
        handle
            .save_import_run(&ImportRunRow {
                run_id: "import-1-clean".to_string(),
                policy_version: 1,
                source_fingerprint: "b".repeat(32),
                batch_size: 100,
                backup_path: None,
                cursor_json: format!(
                    "[{{\"kind\":\"json_export\",\"path\":{},\"fingerprint\":\"{}\",\"rows_total\":1,\"committed_rows\":1}}]",
                    serde_json::json!(source_str),
                    "c".repeat(32)
                ),
                counts_json: "{\"imported\":1,\"transformed\":0,\"rejected\":0,\"pending\":0,\"skipped\":0}".to_string(),
                completed: true,
                committed_batches: 1,
                state_json: "{}".to_string(),
            })
            .expect("save run");
    }
    let before = tree(&sandbox.root);
    assert!(
        !before
            .iter()
            .any(|name| name.ends_with("-wal") || name.ends_with("-shm")),
        "a clean close leaves no sidecar: {before:?}"
    );
    let doc = drift(&sandbox, &store, &[source_str]).expect_ok();
    assert_eq!(doc["evidence"], "import_runs");
    assert_eq!(doc["run_id"], "import-1-clean");
    // The recorded fingerprint is a placeholder, so the source reads changed,
    // but the read itself must have created nothing.
    assert_eq!(doc["sources"][0]["status"], "changed");
    assert_eq!(
        tree(&sandbox.root),
        before,
        "drift created no sidecar on a clean store"
    );
}

/// Repeated CLI imports must make drift report the run just committed, not the
/// highest `run_id` hash: `run_id` is a content digest and sorts arbitrarily,
/// so the reader orders by insertion (`rowid`). The five digests are asserted
/// to NOT sort into insertion order, so the test genuinely forces the bug.
#[test]
fn drift_uses_the_newest_run_not_the_highest_hash() {
    let sandbox = Sandbox::new("drift-order");
    let store = sandbox.path("rhizoma2/store.sqlite3");
    let mut run_ids: Vec<String> = Vec::new();
    for index in 1..=5u32 {
        let source = sandbox.write(
            &format!("export-{index}.json"),
            &format!(
                "[{{\"id\":\"{index}\",\"content\":\"message number {index}\",\"type\":\"decision\"}}]"
            ),
        );
        let source_str = source.to_str().expect("utf-8 path");
        let report = import(&sandbox, source_str, &store);
        run_ids.push(report["run_id"].as_str().expect("run_id").to_string());
        let before = tree(&sandbox.root);
        let doc = drift(&sandbox, &store, &[source_str]).expect_ok();
        assert_eq!(doc["verdict"], "matching", "after import {index}");
        assert_eq!(
            doc["run_id"], report["run_id"],
            "drift after import {index} reports the run just committed"
        );
        assert_eq!(
            tree(&sandbox.root),
            before,
            "drift after import {index} writes nothing"
        );
    }
    let mut sorted = run_ids.clone();
    sorted.sort();
    assert_ne!(
        run_ids, sorted,
        "the five run ids must not sort into insertion order, or the test does not exercise the bug"
    );
}

/// `--import-report` is drift-only evidence: it must be refused on any other
/// stage before the invocation can fall through to the default import/all.
#[test]
fn import_report_is_refused_outside_the_drift_stage() {
    let sandbox = Sandbox::new("drift-report-guard");
    let missing = sandbox.path("nope.json");
    let missing_str = missing.to_str().expect("utf-8 path");
    for stage in [None, Some("probe"), Some("import"), Some("all")] {
        let mut args = vec!["migrate-rust", "--import-report", missing_str];
        if let Some(stage) = stage {
            args.splice(1..1, ["--stage", stage]);
        }
        let stderr = rhiz_run(&sandbox, &args).expect_usage();
        assert!(stderr.contains("--stage drift"), "{stderr}");
    }
    assert!(
        !sandbox.home.join(".local/share/rhizoma2").exists(),
        "a refused --import-report never runs the default import"
    );
}

/// A blank `--from` is a usage refusal before anything is probed.
#[test]
fn drift_refuses_a_blank_from_source() {
    let sandbox = Sandbox::new("drift-blank-from");
    let stderr = rhiz_run(
        &sandbox,
        &["migrate-rust", "--stage", "drift", "--from", ""],
    )
    .expect_usage();
    assert!(stderr.contains("--from"), "{stderr}");
}

/// Duplicate recorded evidence for one source is inconsistent: `unknown`,
/// never a false current verdict.
#[test]
fn drift_reports_duplicate_recorded_evidence_as_unknown() {
    let sandbox = Sandbox::new("drift-duplicate");
    let store = sandbox.path("store.sqlite3");
    let source = sandbox.write(
        "export.json",
        "[{\"id\":\"j1\",\"content\":\"plain fact\"}]",
    );
    let source_str = source.to_str().expect("utf-8 path");
    {
        let handle = Store::open(&store, StoreConfig::default()).expect("open");
        handle
            .save_import_run(&ImportRunRow {
                run_id: "import-1-dup".to_string(),
                policy_version: 1,
                source_fingerprint: "b".repeat(32),
                batch_size: 100,
                backup_path: None,
                cursor_json: format!(
                    "[{{\"kind\":\"json_export\",\"path\":{},\"fingerprint\":\"{}\",\"rows_total\":1}},\
                     {{\"kind\":\"json_export\",\"path\":{},\"fingerprint\":\"{}\",\"rows_total\":1}}]",
                    serde_json::json!(source_str),
                    "c".repeat(32),
                    serde_json::json!(source_str),
                    "d".repeat(32)
                ),
                counts_json: "{\"imported\":1,\"transformed\":0,\"rejected\":0,\"pending\":0,\"skipped\":0}".to_string(),
                completed: true,
                committed_batches: 1,
                state_json: "{}".to_string(),
            })
            .expect("save run");
    }
    let doc = drift(&sandbox, &store, &[source_str]).expect_ok();
    assert_eq!(doc["verdict"], "unknown");
    assert!(
        doc["reason"]
            .as_str()
            .expect("reason")
            .contains("duplicate")
    );
}

/// A store whose WAL has no shared-memory index cannot be read without
/// recreating the index: drift refuses it as `unknown` rather than reading a
/// stale main file, and leaves the sidecar untouched.
#[test]
fn drift_reports_a_wal_without_its_index_as_unknown() {
    let sandbox = Sandbox::new("drift-wal-no-index");
    let store = sandbox.path("store.sqlite3");
    let source = sandbox.write(
        "export.json",
        "[{\"id\":\"j1\",\"content\":\"plain fact\"}]",
    );
    let source_str = source.to_str().expect("utf-8 path");
    {
        let handle = Store::open(&store, StoreConfig::default()).expect("open");
        handle
            .save_import_run(&ImportRunRow {
                run_id: "import-1-wal".to_string(),
                policy_version: 1,
                source_fingerprint: "b".repeat(32),
                batch_size: 100,
                backup_path: None,
                cursor_json: "[]".to_string(),
                counts_json:
                    "{\"imported\":0,\"transformed\":0,\"rejected\":0,\"pending\":0,\"skipped\":0}"
                        .to_string(),
                completed: true,
                committed_batches: 1,
                state_json: "{}".to_string(),
            })
            .expect("save run");
    }
    // A WAL sidecar without its index: the read-only path must refuse it.
    let wal = format!("{}-wal", store.display());
    fs::write(&wal, []).expect("write wal sidecar");
    let before = tree(&sandbox.root);
    let doc = drift(&sandbox, &store, &[source_str]).expect_ok();
    assert_eq!(doc["verdict"], "unknown");
    assert!(
        doc["reason"]
            .as_str()
            .expect("reason")
            .contains("WAL without its -shm index")
    );
    assert_eq!(
        tree(&sandbox.root),
        before,
        "drift leaves the refused sidecar untouched"
    );
}

/// A cleanly closed WAL-mode SQLite source would make the read-only probe
/// recreate `-wal`/`-shm` on the source: drift refuses it as `unknown` instead
/// of probing it, leaving the source untouched.
#[test]
fn drift_refuses_a_cleanly_closed_wal_source_as_unknown() {
    let sandbox = Sandbox::new("drift-wal-source");
    let store = sandbox.path("rhizoma2/store.sqlite3");
    // A second store used as a SQLite-shaped source: cleanly closed, WAL mode.
    let source = sandbox.path("source.sqlite3");
    {
        let handle = Store::open(&source, StoreConfig::default()).expect("open source");
        handle
            .save_import_run(&ImportRunRow {
                run_id: "import-1-src".to_string(),
                policy_version: 1,
                source_fingerprint: "b".repeat(32),
                batch_size: 100,
                backup_path: None,
                cursor_json: "[]".to_string(),
                counts_json: "{}".to_string(),
                completed: true,
                committed_batches: 1,
                state_json: "{}".to_string(),
            })
            .expect("save");
    }
    let before = tree(&sandbox.root);
    assert!(
        !before
            .iter()
            .any(|name| name.starts_with("source.sqlite3-")),
        "the cleanly closed source has no sidecar: {before:?}"
    );
    // Prior evidence: import a JSON source into the canonical store.
    let json = sandbox.write(
        "export.json",
        "[{\"id\":\"j1\",\"content\":\"plain fact\"}]",
    );
    import(&sandbox, json.to_str().expect("utf-8 path"), &store);
    let before = tree(&sandbox.root);
    let doc = drift(&sandbox, &store, &[source.to_str().expect("utf-8 path")]).expect_ok();
    assert_eq!(doc["verdict"], "unknown");
    assert!(
        doc["reason"]
            .as_str()
            .expect("reason")
            .contains("cleanly closed WAL"),
        "{}",
        doc["reason"]
    );
    assert_eq!(
        tree(&sandbox.root),
        before,
        "the refused source was never probed, so nothing changed"
    );
}
