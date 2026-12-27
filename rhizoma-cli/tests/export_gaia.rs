//! Contract tests of the additive gaia block on `rhiz export-view --store`
//! (G7, spec S3): the CLI bridge resolves the gaia settings the same way the
//! studio server does (the settings document chain), so the export carries
//! the caretaker block when gaia is configured and the honest unavailability
//! when it is not. The stdout one-JSON contract of the verb stays frozen.

mod common;

use std::fs;

use common::{Sandbox, run as rhiz_run};
use serde_json::{Value, json};

fn seed_store(sandbox: &Sandbox) {
    let remember = rhiz_run(
        sandbox,
        &[
            "remember",
            "--store",
            &sandbox.store_str(),
            "--content",
            "a stored record",
            "--type",
            "long_term",
            "--id",
            "mem-view",
        ],
    );
    assert_eq!(remember.code, 0, "seed write failed: {}", remember.stderr);
}

fn read_document(sandbox: &Sandbox, name: &str) -> Value {
    serde_json::from_str(&fs::read_to_string(sandbox.path(name)).expect("view file"))
        .expect("valid JSON")
}

#[test]
fn export_view_store_carries_the_gaia_block_when_gaia_is_configured() {
    let sandbox = Sandbox::new("export-gaia");
    seed_store(&sandbox);

    // The gaia keys in the settings chain (the same file the settings chain
    // reads): the export bridge must resolve them the way the server does.
    let gaia_dir = sandbox.path("gaia");
    let settings = json!({
        "gaiaEnabled": true,
        "gaiaStateDir": gaia_dir.display().to_string(),
    });
    sandbox.write("home/.pi/agent/rhizoma.json", &settings.to_string());

    // One caretaker cycle so the state directory carries a real run.
    let run = rhiz_run(&sandbox, &["gaia", "run", "--store", &sandbox.store_str()]);
    assert_eq!(run.code, 0, "gaia run failed: {}", run.stderr);
    assert!(
        gaia_dir.join("state.json").is_file(),
        "the caretaker cycle wrote its state"
    );

    let out = sandbox.path("view.json");
    let export = rhiz_run(
        &sandbox,
        &[
            "export-view",
            "--out",
            out.to_str().expect("utf-8 path"),
            "--store",
            &sandbox.store_str(),
        ],
    );
    let report = export.expect_ok();
    // The frozen stdout contract of the verb stays untouched.
    assert_eq!(report["command"], json!("export-view"));
    assert_eq!(report["schema"], json!("rhizoma-view/1"));
    assert_eq!(report["nodes"], json!(1));
    assert_eq!(report["store"], json!(sandbox.store_str()));
    assert!(
        report.get("gaia").is_none(),
        "the stdout report stays frozen: {report}"
    );

    let document = read_document(&sandbox, "view.json");
    assert_eq!(document["schema"], json!("rhizoma-view/1"));
    let gaia = &document["gaia"];
    assert_eq!(gaia["available"], json!(true), "gaia block: {gaia}");
    assert!(gaia["last_run"].is_object(), "last run: {gaia}");
    assert!(gaia["counters"].is_object());
    assert!(gaia["audit"].is_object());
    assert!(gaia["quarantine"].is_object());
    assert!(gaia["cursor"].is_object());
    assert!(gaia["footprint"].is_object());
    let entries = gaia["timeline"]["entries"]
        .as_array()
        .expect("timeline entries");
    assert!(
        !entries.is_empty(),
        "the run left an action in the trace: {}",
        gaia["timeline"]
    );
}

#[test]
fn export_view_store_reports_the_honest_unavailability_when_gaia_is_unconfigured() {
    let sandbox = Sandbox::new("export-gaia-off");
    seed_store(&sandbox);

    let out = sandbox.path("view.json");
    let export = rhiz_run(
        &sandbox,
        &[
            "export-view",
            "--out",
            out.to_str().expect("utf-8 path"),
            "--store",
            &sandbox.store_str(),
        ],
    );
    let report = export.expect_ok();
    assert_eq!(report["schema"], json!("rhizoma-view/1"));

    let document = read_document(&sandbox, "view.json");
    let gaia = &document["gaia"];
    assert_eq!(gaia["available"], json!(false), "gaia block: {gaia}");
    assert!(
        gaia["reason"].is_string(),
        "the unavailability names its reason: {gaia}"
    );
}

#[test]
fn export_view_store_never_creates_the_gaia_state_directory() {
    let sandbox = Sandbox::new("export-gaia-no-state");
    seed_store(&sandbox);

    // Configured, but the state directory does not exist yet: the export
    // reports the missing state and never creates it.
    let gaia_dir = sandbox.path("gaia-absent");
    let settings = json!({
        "gaiaEnabled": true,
        "gaiaStateDir": gaia_dir.display().to_string(),
    });
    sandbox.write("home/.pi/agent/rhizoma.json", &settings.to_string());

    let out = sandbox.path("view.json");
    let export = rhiz_run(
        &sandbox,
        &[
            "export-view",
            "--out",
            out.to_str().expect("utf-8 path"),
            "--store",
            &sandbox.store_str(),
        ],
    );
    export.expect_ok();
    assert!(
        !gaia_dir.exists(),
        "the export never creates the caretaker state directory"
    );
    let document = read_document(&sandbox, "view.json");
    let gaia = &document["gaia"];
    assert_eq!(gaia["available"], json!(false), "gaia block: {gaia}");
    assert!(gaia["reason"].is_string());
}
