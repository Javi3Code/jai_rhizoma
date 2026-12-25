//! Contract tests of `rhiz remember` and `rhiz remember --undo`: the validated
//! offline write, the secret filter, the append-only undo journal and the
//! reversible, drift-checked undo.

mod common;

use std::fs;

use common::{Sandbox, run as rhiz_run, undo_journal};

fn remember(sandbox: &Sandbox, id: &str, content: &str) -> common::Run {
    let store = sandbox.store_str();
    rhiz_run(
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
    )
}

#[test]
fn remember_writes_a_validated_record_and_journals_it() {
    let sandbox = Sandbox::new("remember");
    let run = remember(
        &sandbox,
        "mem-one",
        "the deployment ships a zero-dependency wheel",
    );
    let report = run.expect_ok();
    assert_eq!(report["command"], "remember");
    assert_eq!(report["id"], "mem-one");
    assert_eq!(report["type"], "long_term");
    assert_eq!(report["kind"], "semantic");
    assert_eq!(report["created"], true);
    assert_eq!(report["written"], 1);
    assert_eq!(report["journal_seq"], 1);
    assert_eq!(report["scope"], serde_json::json!({"private": "local"}));
    assert_eq!(report["provenance_source"], "env");

    let journal = undo_journal(&sandbox.store);
    let text = fs::read_to_string(&journal).expect("the undo journal exists");
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    assert_eq!(lines.len(), 1, "one journaled entry per write");
    let entry: serde_json::Value = serde_json::from_str(lines[0]).expect("journal line is JSON");
    assert_eq!(entry["kind"], "remember");
    assert_eq!(entry["key"], "mem-one");
    assert!(entry["before"].is_null(), "a create has no prior row");
    assert_eq!(entry["after"]["id"], "mem-one");
    assert_eq!(
        entry["after"]["content"],
        "the deployment ships a zero-dependency wheel"
    );
    assert!(
        entry["ts"].as_str().is_some_and(|ts| ts.ends_with('Z')),
        "an ISO-8601 instant"
    );
}

#[test]
fn remember_refuses_a_credential_before_writing_anything() {
    let sandbox = Sandbox::new("remember-secret");
    let secret = "sk-proj-abcdefghijklmnop1234";
    let run = remember(&sandbox, "mem-secret", &format!("my key is {secret}"));
    let stderr = run.expect_error();
    assert!(stderr.contains("secret patterns"), "{stderr}");
    assert!(stderr.contains("openai-style-key"), "{stderr}");
    assert!(
        !stderr.contains(secret),
        "the refusal never echoes the credential: {stderr}"
    );
    assert!(!run.stdout.contains(secret));
    assert!(
        !sandbox.store.exists(),
        "a refused write creates no store and writes no record"
    );
    assert!(
        !undo_journal(&sandbox.store).exists(),
        "a refused write journals nothing"
    );
}

#[test]
fn remember_refuses_a_credential_assignment_and_a_credential_url() {
    let sandbox = Sandbox::new("remember-secret-shapes");
    let run = remember(&sandbox, "mem-a", "password = hunter2hunter2");
    let stderr = run.expect_error();
    assert!(stderr.contains("credential-assignment"), "{stderr}");
    assert!(!stderr.contains("hunter2hunter2"), "{stderr}");

    let run = remember(
        &sandbox,
        "mem-b",
        "database at postgres://ada:s3cr3tpass@db.internal/app",
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("credential-url"), "{stderr}");
    assert!(!stderr.contains("s3cr3tpass"), "{stderr}");
    assert!(!sandbox.store.exists());
}

#[test]
fn remember_refuses_an_unknown_type_naming_the_allowed_values() {
    let sandbox = Sandbox::new("remember-type");
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--content",
            "content",
            "--type",
            "gossip",
        ],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("unknown memory type"), "{stderr}");
    assert!(stderr.contains("long_term"), "{stderr}");
    assert!(!sandbox.store.exists());
}

#[test]
fn remember_accepts_every_audited_functional_level() {
    let sandbox = Sandbox::new("remember-levels");
    let store = sandbox.store_str();
    for (index, level) in [
        "working",
        "short_term",
        "long_term",
        "knowledge",
        "episodic",
        "relational",
    ]
    .iter()
    .enumerate()
    {
        let id = format!("mem-level-{index}");
        let run = rhiz_run(
            &sandbox,
            &[
                "remember",
                "--store",
                &store,
                "--content",
                &format!("content of the {level} level"),
                "--type",
                level,
                "--id",
                &id,
            ],
        );
        let report = run.expect_ok();
        assert_eq!(report["type"], *level);
        assert_eq!(report["id"], id);
    }
}

#[test]
fn remember_reads_the_body_from_a_positional_argument_and_from_stdin() {
    let sandbox = Sandbox::new("remember-sources");
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &[
            "remember",
            "--store",
            &store,
            "body from the positional argument",
            "--type",
            "knowledge",
            "--id",
            "mem-positional",
        ],
    );
    assert_eq!(run.expect_ok()["id"], "mem-positional");

    let run = common::run_stdin(
        &sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--type",
            "knowledge",
            "--id",
            "mem-stdin",
        ],
        "body from stdin\n",
    );
    assert_eq!(run.expect_ok()["id"], "mem-stdin");
}

#[test]
fn remember_without_content_is_a_usage_error() {
    let sandbox = Sandbox::new("remember-empty");
    let store = sandbox.store_str();
    let stderr = rhiz_run(
        &sandbox,
        &["remember", "--store", &store, "--type", "long_term"],
    )
    .expect_usage();
    assert!(stderr.contains("needs content"), "{stderr}");
    let stderr =
        rhiz_run(&sandbox, &["remember", "--store", &store, "--content", "x"]).expect_usage();
    assert!(stderr.contains("needs --type"), "{stderr}");
}

#[test]
fn remember_without_a_store_is_a_usage_error() {
    let sandbox = Sandbox::new("remember-nostore");
    let stderr = rhiz_run(
        &sandbox,
        &["remember", "--content", "content", "--type", "long_term"],
    )
    .expect_usage();
    assert!(stderr.contains("needs --store PATH"), "{stderr}");
    assert!(stderr.contains("localStorePath"), "{stderr}");
}

#[test]
fn remember_uses_the_configured_local_store_path() {
    let sandbox = Sandbox::new("remember-env-store");
    let store = sandbox.store_str();
    let run = common::run_env(
        &sandbox,
        &[
            "remember",
            "--content",
            "configured store",
            "--type",
            "long_term",
            "--id",
            "mem-env",
        ],
        &[("RHIZOMA_LOCAL_STORE_PATH", &store)],
    );
    let report = run.expect_ok();
    assert_eq!(report["store"], store);
}

#[test]
fn undo_with_an_empty_journal_is_an_honest_no_op() {
    let sandbox = Sandbox::new("undo-empty");
    let store = sandbox.store_str();
    let run = rhiz_run(&sandbox, &["remember", "--store", &store, "--undo"]);
    let report = run.expect_ok();
    assert_eq!(report["action"], "undo");
    assert_eq!(report["undone"], false);
    assert_eq!(report["reason"], "nothing to undo");
    assert!(!sandbox.store.exists(), "an empty journal creates no store");
    assert!(!undo_journal(&sandbox.store).exists());
}

#[test]
fn undo_refuses_every_write_argument() {
    let sandbox = Sandbox::new("undo-conflict");
    let store = sandbox.store_str();
    let stderr = rhiz_run(
        &sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--undo",
            "--type",
            "long_term",
        ],
    )
    .expect_usage();
    assert!(stderr.contains("takes no write arguments"), "{stderr}");
    assert!(stderr.contains("--type"), "{stderr}");
    let stderr = rhiz_run(
        &sandbox,
        &["remember", "--store", &store, "--undo", "--content", "x"],
    )
    .expect_usage();
    assert!(stderr.contains("--content"), "{stderr}");
}

#[test]
fn undo_reverses_a_create_and_is_itself_reversible() {
    let sandbox = Sandbox::new("undo-reversible");
    assert_eq!(remember(&sandbox, "mem-undo", "reversible content").code, 0);

    let undo = rhiz_run(
        &sandbox,
        &["remember", "--store", &sandbox.store_str(), "--undo"],
    );
    let report = undo.expect_ok();
    assert_eq!(report["undone"], true);
    assert_eq!(report["key"], "mem-undo");
    assert_eq!(report["inverse"], "delete");
    assert_eq!(report["removed"], 1);
    assert_eq!(report["status_after"], "purged");
    assert_eq!(report["journal_seq"], 2);

    let undo_again = rhiz_run(
        &sandbox,
        &["remember", "--store", &sandbox.store_str(), "--undo"],
    );
    let report = undo_again.expect_ok();
    assert_eq!(report["undone"], true);
    assert_eq!(report["inverse"], "write-back");
    assert_eq!(report["written"], 1);
    assert_eq!(report["status_after"], "active");
    assert_eq!(report["journal_seq"], 3);

    let journal = undo_journal(&sandbox.store);
    let text = fs::read_to_string(&journal).expect("journal");
    let entries: Vec<serde_json::Value> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("journal line"))
        .collect();
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[1]["kind"], "remember-undo");
    assert!(
        entries[1]["after"].is_null(),
        "the undo of a create leaves the key absent"
    );
    assert_eq!(entries[2]["kind"], "remember-undo");
    assert!(
        entries[2]["before"].is_null(),
        "the undo of the undo replaced an absent key"
    );
    assert_eq!(entries[2]["after"]["content"], "reversible content");
}

#[test]
fn undo_removes_the_record_from_search() {
    let sandbox = Sandbox::new("undo-search");
    assert_eq!(
        remember(&sandbox, "mem-undo-search", "undoable runbook content").code,
        0
    );

    let search = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "undoable runbook content",
            "--top-k",
            "5",
        ],
    );
    let document = search.expect_ok();
    let results = document["results"].as_array().expect("results array");
    assert!(
        results.iter().any(|hit| hit["id"] == "mem-undo-search"),
        "the written record is searchable: {document}"
    );

    let undo = rhiz_run(
        &sandbox,
        &["remember", "--store", &sandbox.store_str(), "--undo"],
    );
    let report = undo.expect_ok();
    assert_eq!(report["undone"], true);
    assert_eq!(report["key"], "mem-undo-search");
    assert_eq!(report["status_after"], "purged");

    let search = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "undoable runbook content",
            "--top-k",
            "5",
        ],
    );
    let document = search.expect_ok();
    let results = document["results"].as_array().expect("results array");
    assert!(
        results.is_empty(),
        "a purged record is absent from search: {document}"
    );
}

#[test]
fn undo_refuses_on_drift_and_leaves_store_and_journal_unchanged() {
    let sandbox = Sandbox::new("undo-drift");
    assert_eq!(remember(&sandbox, "mem-drift", "first content").code, 0);
    let journal = undo_journal(&sandbox.store);
    let original_journal = fs::read_to_string(&journal).expect("journal");

    // A second write changes the stored record; the journal file is then
    // rewound to its first entry, so the newest journal entry still expects
    // the first content while the store holds the second.
    assert_eq!(remember(&sandbox, "mem-drift", "second content").code, 0);
    fs::write(&journal, &original_journal).expect("rewind the journal");

    let run = rhiz_run(
        &sandbox,
        &["remember", "--store", &sandbox.store_str(), "--undo"],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("refused"), "{stderr}");
    assert!(
        stderr.contains("changed behind the journal's back"),
        "{stderr}"
    );
    assert!(stderr.contains("unchanged"), "{stderr}");
    assert_eq!(
        fs::read_to_string(&journal).expect("journal"),
        original_journal,
        "a refused undo appends nothing"
    );
    // The store still holds the second content.
    let search = rhiz_run(
        &sandbox,
        &[
            "search",
            "--store",
            &sandbox.store_str(),
            "--query",
            "second content",
            "--top-k",
            "5",
        ],
    );
    let document = search.expect_ok();
    let results = document["results"].as_array().expect("results array");
    assert!(
        results
            .iter()
            .any(|hit| hit["id"] == "mem-drift" && hit["content"] == "second content"),
        "the store keeps the journaled-away write: {document}"
    );
}

#[test]
fn a_corrupt_journal_is_a_runtime_refusal() {
    let sandbox = Sandbox::new("undo-corrupt");
    assert_eq!(remember(&sandbox, "mem-corrupt", "content").code, 0);
    let journal = undo_journal(&sandbox.store);
    fs::write(&journal, "not json at all\n").expect("corrupt the journal");
    let run = rhiz_run(
        &sandbox,
        &["remember", "--store", &sandbox.store_str(), "--undo"],
    );
    let stderr = run.expect_error();
    assert!(stderr.contains("corrupt"), "{stderr}");
}
