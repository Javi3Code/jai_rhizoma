//! Contract tests of the diagnostic and local-first verbs: `doctor`, `init`,
//! `capabilities` and the `gaia` caretaker surface (real provision, run,
//! review, cure, reorder, purge, restore, expire, status, trace and cron
//! outcomes; no simulated caretaker action).

mod common;

use std::fs;

use common::{Sandbox, run as rhiz_run, run_env};

fn remember(sandbox: &Sandbox) {
    let store = sandbox.store_str();
    let run = rhiz_run(
        sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--content",
            "a stored record",
            "--type",
            "long_term",
            "--id",
            "mem-doctor",
        ],
    );
    assert_eq!(run.code, 0, "seed failed: {}", run.stderr);
}

#[test]
fn doctor_reports_the_resolved_provider_configuration() {
    let sandbox = Sandbox::new("doctor");
    let run = rhiz_run(&sandbox, &["doctor", "--no-probe"]);
    let report = run.expect_ok();
    assert_eq!(report["command"], "doctor");
    assert_eq!(report["ok"], true);
    assert_eq!(report["local_only_guard"], false);
    assert!(
        report.get("local_only").is_none(),
        "the misnamed local_only field is gone: {report}"
    );
    assert_eq!(report["embed"]["base_url"], "https://api.nan.builders/v1");
    assert_eq!(
        report["embed"]["origin"], "the unconfigured default",
        "the typed default keeps its label: {report}"
    );
    assert_eq!(report["embed"]["loopback"], false);
    assert_eq!(report["embed"]["reachable"], serde_json::Value::Null);
    assert_eq!(report["embed"]["detail"], "probe skipped (--no-probe)");
    assert_eq!(report["rerank"]["loopback"], false);
    assert_eq!(report["local_store"]["configured"], false);
    assert!(
        report["issues"]
            .as_array()
            .is_some_and(|issues| !issues.is_empty())
    );
}

#[test]
fn doctor_reports_loopback_endpoints_and_a_readable_store() {
    let sandbox = Sandbox::new("doctor-ready");
    remember(&sandbox);
    let store = sandbox.store_str();
    let before = fs::read(&store).unwrap();
    let run = run_env(
        &sandbox,
        &["doctor", "--no-probe"],
        &[
            ("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8082/v1"),
            ("RHIZOMA_RERANK_BASE_URL", "http://localhost:8082/v1"),
            ("RHIZOMA_LOCAL_STORE_PATH", &store),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["ok"], true);
    assert_eq!(report["embed"]["loopback"], true);
    assert_eq!(report["embed"]["base_url"], "http://127.0.0.1:8082/v1");
    assert_eq!(
        report["embed"]["origin"], "set by RHIZOMA_EMBED_BASE_URL",
        "{report}"
    );
    assert_eq!(report["rerank"]["loopback"], true);
    assert_eq!(
        report["rerank"]["origin"], "set by RHIZOMA_RERANK_BASE_URL",
        "{report}"
    );
    assert_eq!(report["local_store"]["configured"], true);
    assert_eq!(report["local_store"]["source"], "env");
    assert_eq!(report["local_store"]["available"], true);
    assert_eq!(fs::read(&store).unwrap(), before);
    for suffix in ["-wal", "-shm"] {
        assert!(!std::path::Path::new(&format!("{store}{suffix}")).exists());
    }
    assert_eq!(
        report["local_store"]["lexical_index"],
        serde_json::json!({"state": "ready", "scanned": null})
    );
    assert!(
        report["local_store"]["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("schema version 1")),
        "{report}"
    );
}

#[test]
fn doctor_rejects_a_non_loopback_endpoint_under_the_local_only_guard() {
    let sandbox = Sandbox::new("doctor-guard");
    let run = run_env(
        &sandbox,
        &["doctor", "--no-probe"],
        &[
            ("RHIZOMA_LOCAL_ONLY", "1"),
            ("RHIZOMA_EMBED_BASE_URL", "http://example.com/v1"),
            ("RHIZOMA_RERANK_BASE_URL", "http://127.0.0.1:8082/v1"),
        ],
    );
    assert_eq!(run.code, 1, "the guard rejects with exit 1");
    let report: serde_json::Value =
        serde_json::from_str(run.stdout.trim()).expect("the report is still emitted");
    assert_eq!(report["ok"], false);
    assert_eq!(report["local_only_guard"], true);
    assert_eq!(report["embed"]["loopback"], false);
    assert_eq!(report["rerank"]["loopback"], true);
    assert_eq!(
        report["embed"]["origin"], "set by RHIZOMA_EMBED_BASE_URL",
        "{report}"
    );
    assert!(
        run.stderr.starts_with(
            "local-only mode (RHIZOMA_LOCAL_ONLY) requires a loopback endpoint for embed: \
             embed_base_url is 'http://example.com/v1' (set by RHIZOMA_EMBED_BASE_URL); \
             local-only mode accepts only localhost, 127.0.0.1 or ::1. Set \
             RHIZOMA_EMBED_BASE_URL to a loopback endpoint, or unset RHIZOMA_LOCAL_ONLY."
        ),
        "the audited sentence rides on stderr verbatim: {:?}",
        run.stderr
    );
    assert!(
        report["issues"]
            .as_array()
            .expect("issues")
            .iter()
            .any(|issue| issue
                .as_str()
                .is_some_and(|issue| issue.starts_with("local-only mode"))),
        "{report}"
    );
}

/// P2: a settings-provided `localOnly: true` with no environment guard must
/// not read as protection. The report states separately whether the settings
/// ask for local-only, whether the effective guard is armed, and which one
/// protects (nothing: the CLI guard reads the environment only).
#[test]
fn doctor_reports_the_settings_local_only_requirement_without_claiming_protection() {
    let sandbox = Sandbox::new("doctor-settings-guard");
    let settings = sandbox.write("settings.json", "{\"localOnly\": true}");
    let run = run_env(
        &sandbox,
        &["doctor", "--no-probe"],
        &[("RHIZOMA_SETTINGS", settings.to_str().expect("utf-8 path"))],
    );
    let report = run.expect_ok();
    assert_eq!(report["ok"], true);
    assert_eq!(
        report["local_only_guard"], false,
        "the environment guard is not armed: {report}"
    );
    assert_eq!(
        report["settings_local_only"], true,
        "the settings ask for local-only: {report}"
    );
    assert_eq!(
        report["local_only_protected_by"],
        "nothing: the effective guard reads the environment only; the resolved settings \
         localOnly (settings document or typed default) does not arm it",
        "a settings localOnly that arms nothing must not read as protection: {report}"
    );
}

/// P2: with the environment guard armed, the report says the environment
/// guard is what protects.
#[test]
fn doctor_says_the_environment_guard_protects_when_it_is_armed() {
    let sandbox = Sandbox::new("doctor-env-guard");
    let run = run_env(
        &sandbox,
        &["doctor", "--no-probe"],
        &[
            ("RHIZOMA_LOCAL_ONLY", "1"),
            ("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8082/v1"),
            ("RHIZOMA_RERANK_BASE_URL", "http://localhost:8082/v1"),
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["local_only_guard"], true);
    assert_eq!(report["settings_local_only"], true);
    assert_eq!(
        report["local_only_protected_by"],
        "the environment guard (RHIZOMA_LOCAL_ONLY / JAI_CTX_LOCAL_ONLY)"
    );
}

/// P3: endpoint values that came from the settings document are labelled as
/// the settings document, never as "the unconfigured default".
#[test]
fn doctor_labels_settings_provided_endpoints_as_the_settings_document() {
    let sandbox = Sandbox::new("doctor-origin-settings");
    let settings = sandbox.write(
        "settings.json",
        "{\"embedBaseUrl\": \"http://127.0.0.1:8082/v1\", \"embedModel\": \"custom-embed\", \"rerankBaseUrl\": \"http://localhost:8082/v1\", \"rerankModel\": \"custom-rerank\"}",
    );
    let run = run_env(
        &sandbox,
        &["doctor", "--no-probe"],
        &[("RHIZOMA_SETTINGS", settings.to_str().expect("utf-8 path"))],
    );
    let report = run.expect_ok();
    for capability in ["embed", "rerank"] {
        let endpoint = &report[capability];
        assert_ne!(
            endpoint["origin"], "the unconfigured default",
            "a settings-provided value must not read as the default: {report}"
        );
        assert_eq!(
            endpoint["origin"], "provided by the settings document",
            "{report}"
        );
    }
    assert_eq!(report["embed"]["base_url"], "http://127.0.0.1:8082/v1");
    assert_eq!(report["embed"]["model"], "custom-embed");
    assert_eq!(report["rerank"]["model"], "custom-rerank");
}

/// P3: an environment-provided endpoint is labelled by the deciding key of the
/// full environment chain (legacy keys included), not by the default label.
#[test]
fn doctor_labels_environment_provided_endpoints_by_the_deciding_key() {
    let sandbox = Sandbox::new("doctor-origin-env");
    let run = run_env(
        &sandbox,
        &["doctor", "--no-probe"],
        &[("JAI_CTX_EMBED_BASE_URL", "http://127.0.0.1:8082/v1")],
    );
    let report = run.expect_ok();
    assert_eq!(
        report["embed"]["origin"], "set by JAI_CTX_EMBED_BASE_URL",
        "{report}"
    );
    assert_eq!(
        report["rerank"]["origin"], "the unconfigured default",
        "rerank has no environment value: {report}"
    );
}

#[test]
fn doctor_reports_a_configured_but_unavailable_store_loudly() {
    let sandbox = Sandbox::new("doctor-missing-store");
    let missing = sandbox.path("absent.sqlite3");
    let run = run_env(
        &sandbox,
        &["doctor", "--no-probe"],
        &[(
            "RHIZOMA_LOCAL_STORE_PATH",
            missing.to_str().expect("utf-8 path"),
        )],
    );
    assert_eq!(run.code, 1);
    let report: serde_json::Value =
        serde_json::from_str(run.stdout.trim()).expect("the report is still emitted");
    assert_eq!(report["ok"], false);
    assert_eq!(report["local_store"]["configured"], true);
    assert_eq!(report["local_store"]["available"], false);
    assert!(run.stderr.starts_with("rhiz: "), "{:?}", run.stderr);
    assert!(run.stderr.contains("unavailable"), "{:?}", run.stderr);
}

#[test]
fn doctor_refuses_a_malformed_settings_file() {
    let sandbox = Sandbox::new("doctor-malformed");
    let bad = sandbox.write("bad.json", "{ not json");
    let run = run_env(
        &sandbox,
        &["doctor", "--no-probe"],
        &[("RHIZOMA_SETTINGS", bad.to_str().expect("utf-8 path"))],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("malformed settings file"), "{stderr}");
}

#[test]
fn init_writes_the_local_first_settings_file_and_refuses_to_overwrite() {
    let sandbox = Sandbox::new("init");
    let path = sandbox.path("settings/rhizoma.json");
    let target = path.to_str().expect("utf-8 path");
    let run = rhiz_run(&sandbox, &["init", "--path", target]);
    let report = run.expect_ok();
    assert_eq!(report["command"], "init");
    assert_eq!(report["path"], target);
    assert_eq!(report["embed"]["base_url"], "http://127.0.0.1:8082/v1");
    assert_eq!(report["embed"]["model"], "Qwen3-Embedding-8B-4bit-DWQ");
    assert_eq!(report["rerank"]["base_url"], "http://127.0.0.1:8082/v1");
    assert_eq!(report["rerank"]["model"], serde_json::Value::Null);
    assert_eq!(report["local_only"], false);

    let written: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&path).expect("settings file")).expect("json");
    assert_eq!(written["embedBaseUrl"], "http://127.0.0.1:8082/v1");
    assert_eq!(written["rerankModel"], serde_json::Value::Null);
    assert!(written.get("localOnly").is_none());

    let again = rhiz_run(&sandbox, &["init", "--path", target]);
    let stderr = again.expect_error();
    assert!(stderr.contains("settings file already exists"), "{stderr}");

    let forced = rhiz_run(&sandbox, &["init", "--path", target, "--force"]);
    assert_eq!(forced.expect_ok()["local_only"], false);
}

#[test]
fn init_local_only_durably_writes_the_guard_and_refuses_a_remote_endpoint() {
    let sandbox = Sandbox::new("init-local-only");
    let path = sandbox.path("local.json");
    let target = path.to_str().expect("utf-8 path");
    let run = rhiz_run(
        &sandbox,
        &[
            "init",
            "--path",
            target,
            "--local-only",
            "--embed-model",
            "custom-embed",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["local_only"], true);
    assert_eq!(report["wrote_local_only"], true);
    let written: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&path).expect("settings file")).expect("json");
    assert_eq!(written["localOnly"], true);
    assert_eq!(
        written["localStorePath"],
        "~/.local/share/rhizoma/store.sqlite3"
    );
    assert_eq!(written["embedModel"], "custom-embed");

    let remote_path = sandbox.path("remote.json");
    let run = rhiz_run(
        &sandbox,
        &[
            "init",
            "--path",
            remote_path.to_str().expect("utf-8 path"),
            "--local-only",
            "--embed-url",
            "http://example.com/v1",
        ],
    );
    assert_eq!(run.code, 1);
    assert!(
        run.stderr
            .contains("local-only mode (RHIZOMA_LOCAL_ONLY) requires a loopback endpoint"),
        "{:?}",
        run.stderr
    );
    assert!(run.stdout.is_empty());
    assert!(
        !remote_path.exists(),
        "a refused init writes no settings file before any byte"
    );

    // Without the guard the same remote endpoint is written verbatim.
    let run = rhiz_run(
        &sandbox,
        &[
            "init",
            "--path",
            remote_path.to_str().expect("utf-8 path"),
            "--embed-url",
            "http://example.com/v1",
        ],
    );
    assert_eq!(
        run.expect_ok()["embed"]["base_url"],
        "http://example.com/v1"
    );

    // The guard from the environment refuses the same endpoint too.
    let env_path = sandbox.path("env-guard.json");
    let run = run_env(
        &sandbox,
        &[
            "init",
            "--path",
            env_path.to_str().expect("utf-8 path"),
            "--embed-url",
            "http://example.com/v1",
        ],
        &[("RHIZOMA_LOCAL_ONLY", "1")],
    );
    assert_eq!(run.code, 1);
    assert!(!env_path.exists());
}

#[test]
fn init_refuses_a_url_carrying_a_credential() {
    let sandbox = Sandbox::new("init-credential");
    let path = sandbox.path("cred.json");
    let run = rhiz_run(
        &sandbox,
        &[
            "init",
            "--path",
            path.to_str().expect("utf-8 path"),
            "--embed-url",
            "http://user:secretpass@example.com/v1",
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("must not carry a credential"), "{stderr}");
    assert!(!stderr.contains("secretpass"), "{stderr}");
    assert!(!path.exists());
}

#[test]
fn init_honours_the_settings_override_variable() {
    let sandbox = Sandbox::new("init-env-path");
    let path = sandbox.path("from-env.json");
    let run = run_env(
        &sandbox,
        &["init"],
        &[("RHIZOMA_SETTINGS", path.to_str().expect("utf-8 path"))],
    );
    let report = run.expect_ok();
    assert_eq!(report["path"], path.to_str().expect("utf-8 path"));
    assert!(path.is_file());
}

#[test]
fn capabilities_reads_the_resolved_catalogue() {
    let sandbox = Sandbox::new("capabilities");
    let workspace = sandbox.path("workspace");
    fs::create_dir_all(&workspace).expect("workspace dir");
    let first = rhiz_run(
        &sandbox,
        &[
            "capabilities",
            "--workspace",
            workspace.to_str().expect("utf-8 path"),
        ],
    )
    .expect_ok();
    assert_eq!(first["command"], "capabilities");
    assert_eq!(first["kind"], "rhizoma-capabilities/1");
    assert_eq!(first["offline"], true);
    assert_eq!(first["exit_codes"]["ok"], 0);
    assert_eq!(first["exit_codes"]["error"], 1);
    assert_eq!(first["exit_codes"]["usage"], 2);
    assert_eq!(
        first["scope"]["workspace_root"],
        workspace.to_str().expect("utf-8 path")
    );
    let published = first["tools_published"].as_array().expect("published");
    assert_eq!(
        published.len(),
        6,
        "the six frozen tools are published by default"
    );
    for tool in [
        "smart_search",
        "find_related",
        "build_context",
        "prospective_due",
        "transactive_who_knows",
        "schema_derive",
    ] {
        assert!(
            published.iter().any(|entry| entry == tool),
            "{tool} is published"
        );
    }
    assert!(first["denied"].as_array().is_some_and(Vec::is_empty));
    let fingerprint = first["contract_fingerprint"].as_str().expect("fingerprint");
    assert!(fingerprint.starts_with("crc32:"), "{fingerprint}");

    let second = rhiz_run(
        &sandbox,
        &[
            "capabilities",
            "--workspace",
            workspace.to_str().expect("utf-8 path"),
        ],
    )
    .expect_ok();
    assert_eq!(
        first["contract_fingerprint"], second["contract_fingerprint"],
        "the readout is deterministic for identical inputs"
    );
    assert_eq!(first["capabilities"], second["capabilities"]);
}

#[test]
fn capabilities_honours_a_workspace_tool_switch() {
    let sandbox = Sandbox::new("capabilities-switch");
    let workspace = sandbox.path("workspace");
    fs::create_dir_all(&workspace).expect("workspace dir");
    fs::write(
        workspace.join(".rhizoma.json"),
        "{\"enableSmartSearch\": false}",
    )
    .expect("workspace settings");
    let report = rhiz_run(
        &sandbox,
        &[
            "capabilities",
            "--workspace",
            workspace.to_str().expect("utf-8 path"),
        ],
    )
    .expect_ok();
    assert_eq!(report["capabilities"]["smart_search"]["enabled"], false);
    assert_eq!(report["capabilities"]["schema_derive"]["enabled"], true);
    let denied = report["denied"].as_array().expect("denied");
    assert!(denied.iter().any(|entry| entry == "smart_search"));
    assert_eq!(report["tools_published"].as_array().map(Vec::len), Some(5));
}

#[test]
fn capabilities_refuses_a_malformed_settings_file_and_a_missing_workspace() {
    let sandbox = Sandbox::new("capabilities-bad");
    let workspace = sandbox.path("bad-workspace");
    fs::create_dir_all(&workspace).expect("workspace dir");
    fs::write(workspace.join(".rhizoma.json"), "{ broken").expect("broken settings");
    let run = rhiz_run(
        &sandbox,
        &[
            "capabilities",
            "--workspace",
            workspace.to_str().expect("utf-8 path"),
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("malformed settings file"), "{stderr}");
    assert!(stderr.contains(".rhizoma.json"), "{stderr}");

    let missing = sandbox.path("absent");
    let run = rhiz_run(
        &sandbox,
        &[
            "capabilities",
            "--workspace",
            missing.to_str().expect("utf-8 path"),
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("is not a directory"), "{stderr}");
}

/// Seeds two duplicate records into the sandbox store through `rhiz remember`
/// in the global scope: the caretaker's window is the shared global corpus.
fn gaia_seeded(sandbox: &Sandbox) -> String {
    let store = sandbox.store_str();
    for id in ["dup-1", "dup-2"] {
        let run = rhiz_run(
            sandbox,
            &[
                "remember",
                "--store",
                &store,
                "--content",
                "el usuario configura el proyecto rhizoma en el servidor local cada lunes",
                "--type",
                "long_term",
                "--scope",
                "\"global\"",
                "--id",
                id,
            ],
        );
        assert_eq!(run.code, 0, "seed failed: {}", run.stderr);
    }
    store
}

#[test]
fn gaia_provision_writes_the_settings_keys_and_provisions_the_state_dir() {
    let sandbox = Sandbox::new("gaia-provision");
    let path = sandbox.write("settings.json", "{\"keep\": true}");
    let target = path.to_str().expect("utf-8 path");
    let store = sandbox.path("store.sqlite3");
    let state_dir = sandbox.path("gaia-state");
    let run = rhiz_run(
        &sandbox,
        &[
            "gaia",
            "provision",
            "--path",
            target,
            "--store-path",
            store.to_str().expect("utf-8 path"),
            "--state-dir",
            state_dir.to_str().expect("utf-8 path"),
            "--batch-size",
            "25",
            "--schedule",
            "0 * * * *",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["operation"], "provision");
    assert_eq!(report["written"], true);
    assert_eq!(
        report["available"], true,
        "the caretaker is wired in this build"
    );
    assert_eq!(report["created"], true);
    assert_eq!(report["installed"], false);
    assert!(
        report["state_file"]
            .as_str()
            .is_some_and(|file| file.ends_with("state.json")),
        "{report}"
    );
    assert!(
        report["cron"]
            .as_str()
            .is_some_and(|line| line.starts_with("0 * * * *")),
        "{report}"
    );
    assert!(
        state_dir.join("state.json").is_file(),
        "the checkpoint was provisioned"
    );
    assert!(state_dir.join("ephemeral").is_dir());
    assert!(state_dir.join("quarantine").is_dir());
    assert!(state_dir.join("backups").is_dir());
    assert!(
        !store.exists(),
        "provision never creates the canonical store"
    );
    let written: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&path).expect("settings")).expect("json");
    assert_eq!(written["keep"], true, "existing keys are preserved");
    assert_eq!(written["gaiaEnabled"], true);
    assert_eq!(
        written["gaiaStorePath"],
        store.to_str().expect("utf-8 path")
    );
    assert_eq!(
        written["gaiaStateDir"],
        state_dir.to_str().expect("utf-8 path")
    );
    assert_eq!(written["gaiaBatchSize"], 25);

    // A dry run never writes the settings nor provisions the state dir.
    let dry_path = sandbox.path("dry.json");
    let dry_state = sandbox.path("dry-state");
    let run = rhiz_run(
        &sandbox,
        &[
            "gaia",
            "provision",
            "--path",
            dry_path.to_str().expect("utf-8 path"),
            "--state-dir",
            dry_state.to_str().expect("utf-8 path"),
            "--dry-run",
        ],
    );
    let report = run.expect_ok();
    assert_eq!(report["written"], false);
    assert_eq!(report["dry_run"], true);
    assert_eq!(report["available"], true);
    assert!(!dry_path.exists());
    assert!(!dry_state.exists(), "a dry run provisions nothing");
}

#[test]
fn gaia_provision_refuses_a_credential_carrying_agent_url() {
    let sandbox = Sandbox::new("gaia-provision-credential");
    let path = sandbox.write("settings.json", "{}");
    let run = rhiz_run(
        &sandbox,
        &[
            "gaia",
            "provision",
            "--path",
            path.to_str().expect("utf-8 path"),
            "--agent-base-url",
            "http://user:supersecret@example.com/v1",
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("must not carry a credential"), "{stderr}");
    assert!(!stderr.contains("supersecret"), "{stderr}");
    let written = fs::read_to_string(&path).expect("settings");
    assert!(!written.contains("gaiaAgentBaseUrl"), "{written}");
}

#[test]
fn gaia_cron_prints_a_scheduler_line_and_never_installs_it() {
    let sandbox = Sandbox::new("gaia-cron");
    let store = sandbox.store_str();
    let run = rhiz_run(&sandbox, &["gaia", "cron", "--print", "--store", &store]);
    let report = run.expect_ok();
    assert_eq!(report["operation"], "cron");
    assert_eq!(report["schedule"], "*/30 * * * *");
    assert_eq!(report["installed"], false);
    assert_eq!(report["written"], false);
    let line = report["line"].as_str().expect("line");
    assert!(line.starts_with("*/30 * * * * "), "{line}");
    assert!(line.contains("gaia run"), "{line}");
    assert!(line.contains(&store), "{line}");
    assert!(line.contains("--json"), "{line}");
    assert_eq!(report["cron_line"], line);
    assert!(!sandbox.store.exists(), "cron --print writes nothing");
    assert!(
        !sandbox.path("gaia-state").exists(),
        "cron --print never creates caretaker state"
    );
}

#[test]
fn gaia_status_and_trace_are_real_readouts() {
    let sandbox = Sandbox::new("gaia-readouts");
    let store = gaia_seeded(&sandbox);
    let state_dir = sandbox.path("gaia-state");
    let state = state_dir.to_str().expect("utf-8 path");

    // `status` needs no opt-in and creates no caretaker state.
    let run = rhiz_run(
        &sandbox,
        &["gaia", "status", "--store", &store, "--state-dir", state],
    );
    let status = run.expect_ok();
    assert_eq!(status["operation"], "status");
    assert_eq!(status["op"], "status");
    assert_eq!(status["available"], true);
    assert_eq!(status["exists"], false);
    assert_eq!(status["counters"]["runs"], 0);
    assert_eq!(status["store_rows"], 2);
    assert_eq!(status["store"], store);
    assert!(
        !state_dir.exists(),
        "a readout never creates caretaker state"
    );

    // `run` without the opt-in refuses loudly, naming the remedy.
    let run = rhiz_run(
        &sandbox,
        &["gaia", "run", "--store", &store, "--state-dir", state],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("gaia is not enabled"), "{stderr}");
    assert!(stderr.contains("provision"), "{stderr}");
    assert!(!state_dir.exists());

    // The environment opt-in approves this invocation: one bounded cycle.
    let enabled = [("RHIZOMA_GAIA_ENABLED", "1")];
    let run = run_env(
        &sandbox,
        &[
            "gaia",
            "run",
            "--store",
            &store,
            "--state-dir",
            state,
            "--batch-size",
            "1",
        ],
        &enabled,
    );
    let first = run.expect_ok();
    assert_eq!(first["op"], "run");
    assert_eq!(first["operation"], "run");
    assert_eq!(first["available"], true);
    assert_eq!(
        first["window"]["count"], 1,
        "the cycle is bounded by batch_size"
    );
    assert!(first["cursor_after"].is_string(), "the cursor advanced");
    assert!(
        first["footprint_bytes"]
            .as_u64()
            .is_some_and(|bytes| bytes > 0),
        "the observed footprint is reported: {first}"
    );
    assert_eq!(first["ops"]["reorder"]["planner"], "deterministic");
    assert_eq!(first["ops"]["reorder"]["model_calls"], 0);

    let run = run_env(
        &sandbox,
        &[
            "gaia",
            "run",
            "--store",
            &store,
            "--state-dir",
            state,
            "--batch-size",
            "1",
        ],
        &enabled,
    );
    let second = run.expect_ok();
    assert_eq!(
        second["cursor_before"], first["cursor_after"],
        "the durable cursor resumes the next cycle"
    );
    assert_ne!(second["run_id"], first["run_id"]);

    let run = rhiz_run(
        &sandbox,
        &["gaia", "status", "--store", &store, "--state-dir", state],
    );
    let status = run.expect_ok();
    assert_eq!(status["exists"], true);
    assert!(
        status["counters"]["runs"]
            .as_u64()
            .is_some_and(|runs| runs >= 2)
    );
    assert!(
        status["footprint"]["total_bytes"]
            .as_u64()
            .is_some_and(|bytes| bytes > 0)
    );

    let run = rhiz_run(
        &sandbox,
        &[
            "gaia",
            "trace",
            "--store",
            &store,
            "--state-dir",
            state,
            "--limit",
            "5",
        ],
    );
    let trace = run.expect_ok();
    assert_eq!(trace["op"], "trace");
    assert_eq!(trace["operation"], "trace");
    assert_eq!(trace["available"], true);
    assert!(
        trace["entry_count"]
            .as_u64()
            .is_some_and(|n| (1..=5).contains(&n))
    );
    assert!(
        trace["footprint_bytes"]
            .as_u64()
            .is_some_and(|bytes| bytes > 0)
    );
    assert!(
        trace["timeline"]["total_recorded"]
            .as_u64()
            .is_some_and(|n| n >= 1)
    );

    let run = run_env(
        &sandbox,
        &["gaia", "review", "--store", &store, "--state-dir", state],
        &enabled,
    );
    let review = run.expect_ok();
    assert_eq!(review["op"], "review");
    assert_eq!(review["available"], true);
    assert_eq!(
        review["store_mutated"], false,
        "review never mutates the store"
    );
    assert!(review["counts"].is_object(), "{review}");
    assert!(review["window"].is_object(), "{review}");
}

#[test]
fn gaia_caretaker_operations_refuse_without_the_opt_in() {
    let sandbox = Sandbox::new("gaia-gate");
    let store = sandbox.store_str();
    let state_dir = sandbox.path("gaia-state");
    let state = state_dir.to_str().expect("utf-8 path");
    for operation in [
        "run", "review", "cure", "reorder", "purge", "restore", "expire",
    ] {
        let run = rhiz_run(
            &sandbox,
            &["gaia", operation, "--store", &store, "--state-dir", state],
        );
        let stderr = run.expect_error();
        assert!(
            stderr.contains("gaia is not enabled"),
            "{operation}: {stderr}"
        );
        assert!(stderr.contains("provision"), "{operation}: {stderr}");
        assert!(
            !sandbox.store.exists(),
            "{operation} never creates or mutates a store"
        );
        assert!(
            !state_dir.exists(),
            "{operation} never creates caretaker state"
        );
    }
}

#[test]
fn gaia_cure_reorder_purge_restore_and_expire_run_the_real_caretaker() {
    let sandbox = Sandbox::new("gaia-ops");
    let store = gaia_seeded(&sandbox);
    let state_dir = sandbox.path("gaia-state");
    let state = state_dir.to_str().expect("utf-8 path");
    let enabled = [("RHIZOMA_GAIA_ENABLED", "1")];

    let run = run_env(
        &sandbox,
        &["gaia", "cure", "--store", &store, "--state-dir", state],
        &enabled,
    );
    let cured = run.expect_ok();
    assert_eq!(cured["op"], "cure");
    assert_eq!(cured["available"], true);
    assert!(
        cured["counts"]["superseded"]
            .as_u64()
            .is_some_and(|n| n >= 1),
        "the duplicate pair collapses by supersession: {cured}"
    );
    assert!(cured["plan_id"].is_string(), "{cured}");

    let run = run_env(
        &sandbox,
        &["gaia", "reorder", "--store", &store, "--state-dir", state],
        &enabled,
    );
    let reordered = run.expect_ok();
    assert_eq!(reordered["op"], "reorder");
    assert_eq!(reordered["planner"], "deterministic");
    assert_eq!(reordered["model_calls"], 0);
    assert!(
        reordered["ranking"]
            .as_array()
            .is_some_and(|rows| !rows.is_empty())
    );

    let run = run_env(
        &sandbox,
        &["gaia", "purge", "--store", &store, "--state-dir", state],
        &enabled,
    );
    let purged = run.expect_ok();
    assert_eq!(purged["op"], "purge");
    assert!(purged["quarantined"].is_array());
    assert!(purged["counts"]["quarantined"].as_u64().is_some());

    let run = run_env(
        &sandbox,
        &["gaia", "restore", "--store", &store, "--state-dir", state],
        &enabled,
    );
    let restored = run.expect_ok();
    assert_eq!(restored["op"], "restore");
    assert!(restored["restored"].is_array());
    assert!(restored["unknown"].is_array());

    let run = run_env(
        &sandbox,
        &[
            "gaia",
            "restore",
            "--store",
            &store,
            "--state-dir",
            state,
            "--key",
            "absent-row",
        ],
        &enabled,
    );
    let restored = run.expect_ok();
    assert_eq!(restored["unknown"], serde_json::json!(["absent-row"]));

    let run = run_env(
        &sandbox,
        &["gaia", "expire", "--store", &store, "--state-dir", state],
        &enabled,
    );
    let expired = run.expect_ok();
    assert_eq!(expired["op"], "expire");
    assert_eq!(
        expired["counts"]["deleted"], 0,
        "nothing has reached its expiry"
    );
}

#[test]
fn gaia_option_values_are_validated_as_usage_errors() {
    let sandbox = Sandbox::new("gaia-usage");
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &["gaia", "trace", "--store", &store, "--limit", "0"],
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("within 1..=200"), "{stderr}");
    let run = rhiz_run(
        &sandbox,
        &["gaia", "run", "--store", &store, "--batch-size", "0"],
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("--batch-size"), "{stderr}");
    let run = rhiz_run(
        &sandbox,
        &["gaia", "status", "--store", &store, "--batch-size", "x"],
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("must be an integer"), "{stderr}");
}

#[test]
fn doctor_skips_disallowed_probes_before_address_resolution() {
    let sandbox = Sandbox::new("doctor-guard-before-probe");
    // Both are local test inputs: a numeric address outside the exact allowlist
    // and a malformed endpoint. Neither needs an external DNS lookup.
    let env = [
        ("RHIZOMA_LOCAL_ONLY", "1"),
        ("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.2:1/v1"),
        ("RHIZOMA_RERANK_BASE_URL", "http://"),
    ];
    let skipped = run_env(&sandbox, &["doctor", "--no-probe"], &env);
    let checked = run_env(&sandbox, &["doctor"], &env);
    assert_eq!((checked.code, skipped.code), (1, 1));
    assert_eq!(checked.stderr, skipped.stderr);
    let mut expected: serde_json::Value = serde_json::from_str(&skipped.stdout).unwrap();
    for key in ["embed", "rerank"] {
        assert_eq!(expected[key]["loopback"], false);
        assert!(expected[key]["reachable"].is_null());
        assert_eq!(expected[key]["detail"], "probe skipped (--no-probe)");
        expected[key]["detail"] = "probe skipped (local-only guard)".into();
    }
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&checked.stdout).unwrap(),
        expected
    );
}
