//! Contract tests of the additive FASE 9 `rhiz migrate-rust` pipeline:
//! dry-run probe, mandatory automatic backup bundle, batched import with the
//! `import_runs` resume journal, index rebuild + verify report, idempotent
//! re-run, deterministic re-import on a copy and restore-from-backup rehearsal.

mod common;

use std::fs;
use std::path::Path;

use common::{Sandbox, run as rhiz_run};
use rhizoma_domain::RecordQuery;
use rhizoma_storage::{Store, StoreConfig};

fn seed_export(sandbox: &Sandbox) -> String {
    let path = sandbox.write(
        "export.json",
        concat!(
            "[{\"id\":\"ext-1\",\"title\":\"Deploy\",\"content\":\"Deploy runs on Fridays\",\"tags\":[\"deploy-ops\"],\"salience\":0.9},",
            "{\"id\":\"ext-2\",\"content\":\"Secondary fact about wheels\"},",
            "{\"id\":\"ext-blank\",\"content\":\"\"}]"
        ),
    );
    path.to_str().expect("utf-8 path").to_string()
}

fn canonical_rows(store_path: &Path) -> String {
    let store = Store::open(store_path, StoreConfig::default()).expect("open store");
    let records = store.list(&RecordQuery::default()).expect("list");
    serde_json::to_string(&records).expect("serialize canonical rows")
}

#[test]
fn probe_is_a_dry_run_and_reports_counts_for_every_source_shape() {
    let sandbox = Sandbox::new("migrate-rust-probe");
    let json = sandbox.write(
        "export.json",
        "[{\"id\":\"j1\",\"content\":\"plain fact\"},{\"id\":\"j2\"}]",
    );
    let jsonl = sandbox.write(
        "export.jsonl",
        "{\"id\":\"l1\",\"content\":\"line one\"}\nnot json\n",
    );
    let markdown = sandbox.write("notes.md", "## First note\nalpha body\n");
    let gaia = sandbox.path("gaia");
    fs::create_dir_all(gaia.join("quarantine")).expect("gaia quarantine");
    fs::write(
        gaia.join("state.json"),
        "{\"schema_version\":1,\"cursor\":{\"last_key\":null},\"counters\":{}}",
    )
    .expect("state.json");
    fs::write(
        gaia.join("quarantine").join("q-1.json"),
        "{\"key\":\"q-1\",\"content\":\"quarantined note\",\"reason\":\"superseded\"}",
    )
    .expect("quarantine record");
    fs::write(gaia.join("trace.jsonl"), "{\"op\":\"review\"}\n").expect("trace");

    let store = sandbox.path("rhizoma2/store.sqlite3");
    let backup_dir = sandbox.path("rhizoma2/backups");
    let run = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--stage",
            "probe",
            "--store",
            store.to_str().expect("utf-8 path"),
            "--backup-dir",
            backup_dir.to_str().expect("utf-8 path"),
            "--from",
            json.to_str().expect("utf-8 path"),
            "--from",
            jsonl.to_str().expect("utf-8 path"),
            "--from",
            markdown.to_str().expect("utf-8 path"),
            "--from",
            gaia.to_str().expect("utf-8 path"),
        ],
    );
    let plan = run.expect_ok();
    assert_eq!(plan["command"], "migrate-rust");
    assert_eq!(plan["stage"], "probe");
    assert_eq!(plan["dry_run"], true);
    assert_eq!(plan["sources"].as_array().map(Vec::len), Some(4));
    assert_eq!(plan["rows_expected"], 2 + 2 + 1 + 2);
    assert_eq!(plan["sources"][0]["kind"], "json_export");
    assert_eq!(plan["sources"][1]["kind"], "jsonl_export");
    assert_eq!(plan["sources"][2]["kind"], "markdown_export");
    assert_eq!(plan["sources"][3]["kind"], "gaia_state");
    assert_eq!(plan["sources"][3]["rows_expected"], 2);
    assert!(
        !store.exists(),
        "probe is a dry run and never creates the canonical store"
    );
    assert!(
        !backup_dir.exists(),
        "probe is a dry run and never creates a backup bundle"
    );
}

#[test]
fn import_runs_the_mandatory_backup_bundle_verify_report_and_idempotent_rerun() {
    let sandbox = Sandbox::new("migrate-rust-import");
    let source = seed_export(&sandbox);
    let store = sandbox.path("rhizoma2/store.sqlite3");
    let store_str = store.to_str().expect("utf-8 path");
    let args = ["migrate-rust", "--from", &source, "--store", store_str];
    let run = rhiz_run(&sandbox, &args);
    let report = run.expect_ok();
    assert_eq!(report["command"], "migrate-rust");
    assert_eq!(report["stage"], "all");
    assert_eq!(report["imported"], 2);
    assert_eq!(report["rejected"], 1);
    assert_eq!(report["pending"], 0);
    assert_eq!(report["already_imported"], false);
    assert_eq!(report["verify"]["clean"], true);
    assert_eq!(report["rejected_rows"][0]["reason"], "missing_content");
    assert_eq!(report["index_rebuild"].as_array().map(Vec::len), Some(1));

    // The automatic backup bundle is retained next to the new store with its
    // manifest and the pre-write SQLite backup.
    let bundle = Path::new(report["backup_bundle"].as_str().expect("backup_bundle"));
    assert!(bundle.is_dir(), "backup bundle dir: {}", bundle.display());
    assert!(bundle.join("store.sqlite3").is_file());
    assert!(bundle.join("manifest.json").is_file());
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(bundle.join("manifest.json")).expect("manifest"))
            .expect("manifest JSON");
    assert_eq!(manifest["run_id"], report["run_id"]);
    assert_eq!(manifest["backup_file"], "store.sqlite3");
    assert_eq!(manifest["sources"].as_array().map(Vec::len), Some(1));

    // The rehearsal restored the pre-write backup into a fresh store.
    assert_eq!(report["restore_rehearsal"]["restored"], true);
    assert_eq!(report["restore_rehearsal"]["verify"]["clean"], true);

    // The new store holds exactly the kept records and verifies clean.
    let reopened = Store::open(&store, StoreConfig::default()).expect("reopen");
    assert_eq!(
        reopened.list(&RecordQuery::default()).expect("list").len(),
        2
    );
    assert!(reopened.verify().expect("verify").is_clean());
    assert_eq!(reopened.import_runs().expect("runs").len(), 1);

    // A deterministic re-run is a no-op with the same run id.
    let again = rhiz_run(&sandbox, &args).expect_ok();
    assert_eq!(again["already_imported"], true);
    assert_eq!(again["run_id"], report["run_id"]);
    assert_eq!(again["pending"], 0);
    let reopened = Store::open(&store, StoreConfig::default()).expect("reopen");
    assert_eq!(
        reopened.list(&RecordQuery::default()).expect("list").len(),
        2
    );
    assert_eq!(reopened.import_runs().expect("runs").len(), 1);

    // A verify stage report is clean; the report stage returns the stored run.
    let verify = rhiz_run(
        &sandbox,
        &["migrate-rust", "--stage", "verify", "--store", store_str],
    )
    .expect_ok();
    assert_eq!(verify["verify"]["clean"], true);
    assert_eq!(verify["record_count"], 2);
    let stored = rhiz_run(
        &sandbox,
        &["migrate-rust", "--stage", "report", "--store", store_str],
    )
    .expect_ok();
    assert_eq!(stored["imported"], 2);
    assert_eq!(stored["pending"], 0);
    assert_eq!(stored["stage"], "report");
}

#[test]
fn default_store_is_the_new_rhizoma2_directory_and_no_backup_is_an_explicit_override() {
    let sandbox = Sandbox::new("migrate-rust-default");
    let source = seed_export(&sandbox);
    let run = rhiz_run(
        &sandbox,
        &["migrate-rust", "--from", &source, "--no-backup"],
    );
    let report = run.expect_ok();
    let expected = sandbox.home.join(".local/share/rhizoma2/store.sqlite3");
    assert_eq!(report["store"], expected.display().to_string());
    assert!(
        expected.is_file(),
        "the default Rust store lives in rhizoma2"
    );
    assert_eq!(report["backup_path"], serde_json::Value::Null);
    assert_eq!(report["backup_bundle"], serde_json::Value::Null);
    assert!(
        !sandbox.home.join(".local/share/rhizoma2/backups").exists(),
        "--no-backup writes no bundle"
    );
    assert_eq!(report["imported"], 2);
    assert_eq!(report["pending"], 0);

    // Without --no-backup, an empty backup destination is refused loudly.
    let other = sandbox.path("refuse/store.sqlite3");
    let run = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--from",
            &source,
            "--store",
            other.to_str().expect("utf-8 path"),
            "--backup-dir",
            "",
        ],
    );
    let stderr = run.expect_usage();
    assert!(
        stderr.contains("without a backup") && stderr.contains("--no-backup"),
        "{stderr}"
    );
    assert!(!other.exists(), "a refused import writes nothing");
}

#[test]
fn backup_stage_and_restore_rehearsal_into_a_fresh_store() {
    let sandbox = Sandbox::new("migrate-rust-rehearsal");
    let source = seed_export(&sandbox);
    let store = sandbox.path("rhizoma2/store.sqlite3");
    let store_str = store.to_str().expect("utf-8 path");
    let import = rhiz_run(
        &sandbox,
        &["migrate-rust", "--from", &source, "--store", store_str],
    )
    .expect_ok();
    assert_eq!(import["imported"], 2);

    let post_backups = sandbox.path("rhizoma2/backups-post");
    let backup = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--stage",
            "backup",
            "--store",
            store_str,
            "--backup-dir",
            post_backups.to_str().expect("utf-8 path"),
        ],
    )
    .expect_ok();
    let bundle = Path::new(backup["backup_bundle"].as_str().expect("backup bundle"));
    assert!(bundle.join("store.sqlite3").is_file());
    assert!(bundle.join("manifest.json").is_file());

    let fresh = sandbox.path("rhizoma2/rehearsal/fresh.sqlite3");
    let rehearsal = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--stage",
            "restore-rehearsal",
            "--store",
            store_str,
            "--backup",
            bundle.to_str().expect("utf-8 path"),
            "--rehearsal-store",
            fresh.to_str().expect("utf-8 path"),
        ],
    )
    .expect_ok();
    assert_eq!(rehearsal["stage"], "restore-rehearsal");
    assert_eq!(rehearsal["restored"], true);
    assert_eq!(rehearsal["restored_records"], 2);
    assert_eq!(rehearsal["verify"]["clean"], true);
    let fresh_store = Store::open(&fresh, StoreConfig::default()).expect("open fresh");
    assert!(fresh_store.verify().expect("verify fresh").is_clean());
    assert_eq!(
        fresh_store
            .list(&RecordQuery::default())
            .expect("list")
            .len(),
        2
    );
}

#[test]
fn deterministic_reimport_on_a_copy_produces_byte_identical_canonical_rows() {
    let sandbox = Sandbox::new("migrate-rust-determinism");
    let source = seed_export(&sandbox);
    let other = sandbox.write(
        "copy/export.json",
        &fs::read_to_string(&source).expect("read export"),
    );
    let first_store = sandbox.path("run-a/store.sqlite3");
    let second_store = sandbox.path("run-b/store.sqlite3");
    let first = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--from",
            other.to_str().expect("utf-8 path"),
            "--store",
            first_store.to_str().expect("utf-8 path"),
        ],
    )
    .expect_ok();
    let second = rhiz_run(
        &sandbox,
        &[
            "migrate-rust",
            "--from",
            other.to_str().expect("utf-8 path"),
            "--store",
            second_store.to_str().expect("utf-8 path"),
        ],
    )
    .expect_ok();
    assert_eq!(first["run_id"], second["run_id"]);
    assert_eq!(first["imported"], second["imported"]);
    assert_eq!(first["transformed"], second["transformed"]);
    assert_eq!(first["rejected"], second["rejected"]);
    assert_eq!(first["pending"], 0);
    assert_eq!(second["pending"], 0);
    assert_eq!(
        canonical_rows(&first_store),
        canonical_rows(&second_store),
        "the same source digest and policy produce byte-identical canonical rows"
    );
}
