//! Host wiring of the durable usage ledger over `rhiz search` / `rhiz context`
//! (usage-telemetry T3b, spec S3): with the host setting off nothing is
//! written and the request behaves as before; with it on, one record lands
//! per search/context with the right kind and no raw query text in the file.

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{Sandbox, run as rhiz_run, run_env, run_stdin_env};

fn seed(sandbox: &Sandbox, id: &str, content: &str) {
    let store = sandbox.store_str();
    let run = rhiz_run(
        sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--content",
            content,
            "--type",
            "long_term",
            "--id",
            id,
        ],
    );
    assert_eq!(run.code, 0, "seed write failed: {}", run.stderr);
}

/// The ledger JSON Lines document as parsed values.
fn ledger_lines(path: &Path) -> Vec<serde_json::Value> {
    let text = fs::read_to_string(path).expect("the ledger file exists");
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("each ledger line is a JSON document"))
        .collect()
}

/// The `search`/`context` arguments turning the host ledger on.
fn ledger_env(ledger: &Path) -> Vec<(&'static str, String)> {
    vec![
        ("RHIZOMA_LEDGER_ENABLED", "1".to_string()),
        ("RHIZOMA_LEDGER_PATH", ledger.display().to_string()),
    ]
}

/// Writes one settings document at the sandbox home's documented settings
/// path (`~/.pi/agent/rhizoma.json` with the hermetic HOME) and returns it.
fn write_settings_document(sandbox: &Sandbox, document: &serde_json::Value) -> PathBuf {
    sandbox.write("home/.pi/agent/rhizoma.json", &document.to_string())
}

#[test]
fn search_with_the_ledger_setting_off_writes_nothing() {
    let sandbox = Sandbox::new("usage-ledger-off");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let ledger = sandbox.path("usage-ledger.jsonl");
    let run = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
        ],
    );
    let document = run.expect_ok();
    assert!(
        !document["results"]
            .as_array()
            .is_some_and(|results| results.is_empty()),
        "the request is served as before: {document}"
    );
    assert!(
        !ledger.exists(),
        "nothing is written while the host setting is off"
    );
}

#[test]
fn search_with_the_ledger_setting_on_records_one_query_record() {
    let sandbox = Sandbox::new("usage-ledger-search");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let ledger = sandbox.path("usage-ledger.jsonl");
    let env = ledger_env(&ledger);
    let env: Vec<(&str, &str)> = env
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    let run = run_env(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
        ],
        &env,
    );
    let document = run.expect_ok();
    assert!(
        !document["results"]
            .as_array()
            .is_some_and(|results| results.is_empty()),
        "the request is served: {document}"
    );
    let lines = ledger_lines(&ledger);
    let epochs = lines.iter().filter(|line| line["type"] == "epoch").count();
    let records: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .collect();
    assert_eq!(epochs, 1, "one epoch opened for the run");
    assert_eq!(records.len(), 1, "one record per search");
    assert_eq!(records[0]["kind"], "query");
    let text = fs::read_to_string(&ledger).expect("ledger text");
    assert!(
        text.contains("zero dependency wheel"),
        "the additive S5 query field carries the query text: {text}"
    );
}

#[test]
fn batch_search_records_one_record_per_query() {
    let sandbox = Sandbox::new("usage-ledger-batch");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let ledger = sandbox.path("usage-ledger.jsonl");
    let env = ledger_env(&ledger);
    let env: Vec<(&str, &str)> = env
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    let stdin = "{\"query\": \"zero dependency wheel\"}\n{\"query\": \"zzqqxx\"}\n";
    let run = run_stdin_env(
        &sandbox,
        &["search", "--store", &sandbox.store_str(), "--batch"],
        &env,
        stdin,
    );
    assert_eq!(run.code, 0, "batch search ok: {}", run.stderr);
    let lines = run.json_lines();
    assert_eq!(lines.len(), 2, "both queries are answered");
    let parsed = ledger_lines(&ledger);
    let records: Vec<&serde_json::Value> = parsed
        .iter()
        .filter(|line| line["type"] == "record")
        .collect();
    assert_eq!(records.len(), 2, "one record per query");
    assert!(records.iter().all(|record| record["kind"] == "query"));
    let text = fs::read_to_string(&ledger).expect("ledger text");
    assert!(
        text.contains("zero dependency wheel"),
        "the additive S5 query field carries the query text: {text}"
    );
}

#[test]
fn context_with_the_ledger_setting_on_records_one_context_record() {
    let sandbox = Sandbox::new("usage-ledger-context");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let ledger = sandbox.path("usage-ledger.jsonl");
    let env = ledger_env(&ledger);
    let env: Vec<(&str, &str)> = env
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    let run = run_env(
        &sandbox,
        &[
            "context",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
            "--max-tokens",
            "500",
        ],
        &env,
    );
    let document = run.expect_ok();
    assert!(
        document["text"]
            .as_str()
            .is_some_and(|text| !text.is_empty()),
        "the context packet is served: {document}"
    );
    let lines = ledger_lines(&ledger);
    let records: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .collect();
    assert_eq!(records.len(), 1, "one record per context");
    assert_eq!(records[0]["kind"], "context");
    let text = fs::read_to_string(&ledger).expect("ledger text");
    assert!(
        !text.contains("zero dependency wheel"),
        "no raw query text in the ledger file"
    );
}

#[test]
fn settings_document_ledger_keys_turn_the_ledger_on_without_environment() {
    let sandbox = Sandbox::new("usage-ledger-document");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let ledger = sandbox.path("usage-ledger.jsonl");
    write_settings_document(
        &sandbox,
        &serde_json::json!({
            "ledgerEnabled": true,
            "ledgerPath": ledger.display().to_string(),
        }),
    );
    let run = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
        ],
    );
    let document = run.expect_ok();
    assert!(
        !document["results"]
            .as_array()
            .is_some_and(|results| results.is_empty()),
        "the request is served: {document}"
    );
    let lines = ledger_lines(&ledger);
    let epochs = lines.iter().filter(|line| line["type"] == "epoch").count();
    let records: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .collect();
    assert_eq!(epochs, 1, "one epoch opened for the run");
    assert_eq!(records.len(), 1, "the document keys turn the ledger on");
    assert_eq!(records[0]["kind"], "query");
}

#[test]
fn the_environment_wins_over_the_settings_document() {
    let sandbox = Sandbox::new("usage-ledger-env-wins");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let document_ledger = sandbox.path("document-ledger.jsonl");
    let environment_ledger = sandbox.path("environment-ledger.jsonl");
    // The document says off at the document path; both environment heads
    // override it.
    write_settings_document(
        &sandbox,
        &serde_json::json!({
            "ledgerEnabled": false,
            "ledgerPath": document_ledger.display().to_string(),
        }),
    );
    let env: Vec<(&str, String)> = vec![
        ("RHIZOMA_LEDGER_ENABLED", "1".to_string()),
        (
            "RHIZOMA_LEDGER_PATH",
            environment_ledger.display().to_string(),
        ),
    ];
    let env: Vec<(&str, &str)> = env
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    let run = run_env(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
        ],
        &env,
    );
    let document = run.expect_ok();
    assert!(
        !document["results"]
            .as_array()
            .is_some_and(|results| results.is_empty()),
        "the request is served: {document}"
    );
    let lines = ledger_lines(&environment_ledger);
    let records: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .collect();
    assert_eq!(
        records.len(),
        1,
        "the environment turns the ledger on at the environment path"
    );
    assert!(
        !document_ledger.exists(),
        "the document path never receives a record"
    );
}

#[test]
fn a_non_truthy_environment_value_keeps_the_document_opt_in_off() {
    let sandbox = Sandbox::new("usage-ledger-env-off");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let ledger = sandbox.path("usage-ledger.jsonl");
    write_settings_document(
        &sandbox,
        &serde_json::json!({
            "ledgerEnabled": true,
            "ledgerPath": ledger.display().to_string(),
        }),
    );
    let run = run_env(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
        ],
        &[("RHIZOMA_LEDGER_ENABLED", "no")],
    );
    let document = run.expect_ok();
    assert!(
        !document["results"]
            .as_array()
            .is_some_and(|results| results.is_empty()),
        "the request is served as before: {document}"
    );
    assert!(
        !ledger.exists(),
        "a non-truthy environment value keeps the ledger off"
    );
}

#[test]
fn enabled_without_a_path_refuses_loudly() {
    let sandbox = Sandbox::new("usage-ledger-no-path");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    write_settings_document(&sandbox, &serde_json::json!({ "ledgerEnabled": true }));
    let run = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
        ],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("ledgerPath") && stderr.contains("RHIZOMA_LEDGER_PATH"),
        "the refusal names both configured heads: {stderr}"
    );
}

#[test]
fn a_malformed_ledger_key_is_a_loud_refusal() {
    let sandbox = Sandbox::new("usage-ledger-malformed");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    write_settings_document(&sandbox, &serde_json::json!({ "ledgerEnabled": "yes" }));
    let run = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
        ],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("ledgerEnabled") && stderr.contains("str"),
        "the refusal names the key and the rejected shape: {stderr}"
    );
}

#[test]
fn settings_document_tilde_ledger_path_resolves_against_the_home() {
    let sandbox = Sandbox::new("usage-ledger-tilde-document");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    // The directory the issue names exists on the host; only the ledger file
    // does not (the first write creates it).
    sandbox.write("home/.local/share/rhizoma2/.keep", "");
    let ledger = sandbox.path("home/.local/share/rhizoma2/usage-ledger.jsonl");
    write_settings_document(
        &sandbox,
        &serde_json::json!({
            "ledgerEnabled": true,
            "ledgerPath": "~/.local/share/rhizoma2/usage-ledger.jsonl",
        }),
    );
    let run = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
        ],
    );
    let document = run.expect_ok();
    assert!(
        !document["results"]
            .as_array()
            .is_some_and(|results| results.is_empty()),
        "the request is served: {document}"
    );
    let lines = ledger_lines(&ledger);
    let epochs = lines.iter().filter(|line| line["type"] == "epoch").count();
    let records: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .collect();
    assert_eq!(epochs, 1, "one epoch opened for the run");
    assert_eq!(
        records.len(),
        1,
        "the tilde document path lands its record in the home"
    );
    assert_eq!(records[0]["kind"], "query");
}

#[test]
fn environment_tilde_ledger_path_still_resolves_against_the_home() {
    let sandbox = Sandbox::new("usage-ledger-tilde-env");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    sandbox.write("home/.local/share/rhizoma2/.keep", "");
    let ledger = sandbox.path("home/.local/share/rhizoma2/usage-ledger.jsonl");
    let env: Vec<(&str, &str)> = vec![
        ("RHIZOMA_LEDGER_ENABLED", "1"),
        (
            "RHIZOMA_LEDGER_PATH",
            "~/.local/share/rhizoma2/usage-ledger.jsonl",
        ),
    ];
    let run = run_env(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
        ],
        &env,
    );
    let document = run.expect_ok();
    assert!(
        !document["results"]
            .as_array()
            .is_some_and(|results| results.is_empty()),
        "the request is served: {document}"
    );
    let lines = ledger_lines(&ledger);
    let records: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .collect();
    assert_eq!(
        records.len(),
        1,
        "the environment tilde path still lands its record in the home"
    );
    assert_eq!(records[0]["kind"], "query");
}

#[test]
fn a_blank_document_ledger_path_stays_the_existing_refusal() {
    let sandbox = Sandbox::new("usage-ledger-blank-document");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    write_settings_document(
        &sandbox,
        &serde_json::json!({ "ledgerEnabled": true, "ledgerPath": "" }),
    );
    let run = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "zero dependency wheel",
        ],
    );
    let stderr = run.expect_error();
    assert!(
        stderr.contains("ledgerPath") && stderr.contains("RHIZOMA_LEDGER_PATH"),
        "the refusal names both configured heads: {stderr}"
    );
}

#[test]
fn an_existing_ledger_file_survives_a_second_run() {
    let sandbox = Sandbox::new("usage-ledger-reuse");
    seed(
        &sandbox,
        "mem-wheel",
        "the deployment ships as a zero-dependency wheel",
    );
    let ledger = sandbox.path("usage-ledger.jsonl");
    let ledger_values = ledger_env(&ledger);
    let env: Vec<(&str, &str)> = ledger_values
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    for _ in 0..2 {
        let run = run_env(
            &sandbox,
            &[
                "search",
                "--store",
                &sandbox.store_str(),
                "--query",
                "zero dependency wheel",
            ],
            &env,
        );
        let document = run.expect_ok();
        assert!(
            !document["results"]
                .as_array()
                .is_some_and(|results| results.is_empty()),
            "the request is served: {document}"
        );
    }
    let lines = ledger_lines(&ledger);
    let epochs: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "epoch")
        .collect();
    let records: Vec<&serde_json::Value> = lines
        .iter()
        .filter(|line| line["type"] == "record")
        .collect();
    assert_eq!(
        epochs.len(),
        1,
        "the existing epoch is reused, not replaced"
    );
    assert_eq!(records.len(), 2, "one record per run lands");
    assert!(
        records
            .iter()
            .all(|record| record["epoch"] == epochs[0]["epoch"]),
        "both records belong to the existing epoch"
    );
}

#[test]
fn build_identity_matches_doctor_and_rotates_a_legacy_epoch_once() {
    let sandbox = Sandbox::new("build-epoch");
    let ledger = sandbox.path("usage-ledger.jsonl");
    let values = ledger_env(&ledger);
    let env: Vec<_> = values.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let version = rhiz_run(&sandbox, &["version"]).expect_ok();
    assert_eq!(version["command"], "version");
    let build = version["build"].as_str().unwrap();
    assert!(build.starts_with('v') && build.contains('+'));
    assert_eq!(
        rhiz_run(&sandbox, &["doctor", "--no-probe"]).expect_ok()["build"],
        build
    );
    seed(&sandbox, "wheel", "deployment wheel");
    let search = || {
        run_env(
            &sandbox,
            &[
                "search",
                "--store",
                &sandbox.store_str(),
                "--query",
                "deployment wheel",
            ],
            &env,
        )
        .expect_ok()
    };
    search();
    let legacy = fs::read_to_string(&ledger).unwrap().replace(build, "0.1.0");
    fs::write(&ledger, &legacy).unwrap();
    search();
    search();
    assert!(fs::read_to_string(&ledger).unwrap().starts_with(&legacy));
    let report = rhiz_run(
        &sandbox,
        &[
            "usage",
            "report",
            "--enabled",
            "--ledger",
            ledger.to_str().unwrap(),
        ],
    )
    .expect_ok();
    let epochs = report["epochs"].as_array().unwrap();
    assert_eq!(epochs.len(), 2);
    assert_eq!(epochs[0]["version"], "0.1.0");
    assert_eq!(epochs[0]["total"], 1);
    assert_eq!(epochs[1]["version"], build);
    assert_eq!(epochs[1]["total"], 2);
}

#[test]
fn embedding_timeout_preserves_lexical_hits_and_reports_degradation() {
    use std::io::Read;
    use std::time::Duration;
    let sandbox = Sandbox::new("embedding-timeout");
    seed(&sandbox, "quartz", "quartz deployment manual");
    let ledger = sandbox.path("usage-ledger.jsonl");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut values = ledger_env(&ledger);
    values.push((
        "RHIZOMA_EMBED_BASE_URL",
        format!("http://{}/v1", listener.local_addr().unwrap()),
    ));
    values.push(("RHIZOMA_TIMEOUT", "0.15".into()));
    let env: Vec<_> = values
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    let server = std::thread::spawn(move || {
        listener.set_nonblocking(true).unwrap();
        let start = std::time::Instant::now();
        loop {
            if let Ok((mut stream, _)) = listener.accept() {
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut buf = [0; 4096];
                assert!(stream.read(&mut buf).unwrap() > 0);
                // Do not close first: a generic disconnect would mask a missing timeout.
                while stream
                    .read(&mut buf)
                    .expect("client must close before watchdog")
                    != 0
                {}
                return;
            }
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(5));
        }
    });
    let result = run_env(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "quartz deployment",
        ],
        &env,
    )
    .expect_ok();
    server.join().unwrap();
    assert_eq!(result["results"][0]["id"], "quartz");
    assert_eq!(result["degraded_reason"], "provider_error");
    let mined = rhiz_run(
        &sandbox,
        &[
            "usage",
            "queries",
            "--enabled",
            "--ledger",
            ledger.to_str().unwrap(),
        ],
    )
    .expect_ok();
    assert_eq!(mined["queries"][0]["outcome"], "degraded");
}
