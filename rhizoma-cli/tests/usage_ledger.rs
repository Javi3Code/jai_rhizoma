//! Host wiring of the durable usage ledger over `rhiz search` / `rhiz context`
//! (usage-telemetry T3b, spec S3): with the host setting off nothing is
//! written and the request behaves as before; with it on, one record lands
//! per search/context with the right kind and no raw query text in the file.

mod common;

use std::fs;
use std::path::Path;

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
        !text.contains("zero dependency wheel"),
        "no raw query text in the ledger file"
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
    assert!(!text.contains("zero dependency wheel"));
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
