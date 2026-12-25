//! CLI tests of the local multi-agent surface (`agents`, `workspaces`,
//! `shares`): one JSON document on stdout, exit codes 0/1/2, explicit share
//! grants, attributed provenance, the audited transfer envelope and the
//! denied paths.

mod common;

use common::{Sandbox, run as rhiz_run};
use serde_json::Value;

fn seed_agent_store(sandbox: &Sandbox) -> String {
    let store = sandbox.store_str();
    let remember = rhiz_run(
        sandbox,
        &[
            "remember",
            "--store",
            &store,
            "--content",
            "alice shared note",
            "--type",
            "long_term",
            "--id",
            "rec-alice",
            "--scope",
            "{\"shared\":[\"agent:alice\",\"local\"]}",
        ],
    );
    assert_eq!(remember.code, 0, "stderr: {}", remember.stderr);
    store
}

#[test]
fn agents_register_and_list_emit_one_json_document() {
    let sandbox = Sandbox::new("ma-agents");
    let store = sandbox.store_str();
    let register = rhiz_run(
        &sandbox,
        &[
            "agents",
            "register",
            "--store",
            &store,
            "--agent",
            "agent:alice",
        ],
    );
    assert_eq!(register.code, 0, "stderr: {}", register.stderr);
    let payload = register.json();
    assert_eq!(payload["command"], "agents");
    assert_eq!(payload["operation"], "register");
    assert_eq!(payload["created"], true);
    assert_eq!(payload["agent"]["id"], "agent:alice");
    assert_eq!(register.stdout.trim().lines().count(), 1);

    let repeat = rhiz_run(
        &sandbox,
        &[
            "agents",
            "register",
            "--store",
            &store,
            "--agent",
            "agent:alice",
        ],
    );
    assert_eq!(repeat.code, 0);
    assert_eq!(repeat.json()["created"], false);

    let bob = rhiz_run(
        &sandbox,
        &[
            "agents",
            "register",
            "--store",
            &store,
            "--agent",
            "agent:bob",
        ],
    );
    assert_eq!(bob.code, 0);

    let list = rhiz_run(&sandbox, &["agents", "list", "--store", &store]);
    assert_eq!(list.code, 0, "stderr: {}", list.stderr);
    let payload = list.json();
    assert_eq!(payload["count"], 2);
    assert_eq!(payload["agents"][0]["id"], "agent:alice");
    assert_eq!(payload["agents"][1]["id"], "agent:bob");

    // A blank agent id is a usage refusal (exit 2); a missing store is exit 1.
    let blank = rhiz_run(
        &sandbox,
        &["agents", "register", "--store", &store, "--agent", " "],
    );
    let stderr = blank.expect_usage();
    assert!(stderr.contains("--agent"), "{stderr}");
    let missing = sandbox.path("missing.sqlite3");
    let absent = rhiz_run(
        &sandbox,
        &[
            "agents",
            "list",
            "--store",
            missing.to_str().expect("utf-8 path"),
        ],
    );
    let stderr = absent.expect_error();
    assert!(stderr.contains("store not found"), "{stderr}");
}

#[test]
fn workspaces_create_add_members_assign_and_list() {
    let sandbox = Sandbox::new("ma-workspaces");
    let store = seed_agent_store(&sandbox);
    for name in ["agent:alice", "agent:bob"] {
        let register = rhiz_run(
            &sandbox,
            &["agents", "register", "--store", &store, "--agent", name],
        );
        assert_eq!(register.code, 0, "stderr: {}", register.stderr);
    }

    let create = rhiz_run(
        &sandbox,
        &[
            "workspaces",
            "create",
            "--store",
            &store,
            "--workspace",
            "ws-team",
        ],
    );
    assert_eq!(create.code, 0, "stderr: {}", create.stderr);
    assert_eq!(create.json()["created"], true);
    assert_eq!(create.json()["workspace"]["id"], "ws-team");

    for name in ["agent:alice", "agent:bob"] {
        let added = rhiz_run(
            &sandbox,
            &[
                "workspaces",
                "add-member",
                "--store",
                &store,
                "--workspace",
                "ws-team",
                "--agent",
                name,
            ],
        );
        assert_eq!(added.code, 0, "stderr: {}", added.stderr);
        assert_eq!(added.json()["added"], true);
    }
    let assigned = rhiz_run(
        &sandbox,
        &[
            "workspaces",
            "assign",
            "--store",
            &store,
            "--workspace",
            "ws-team",
            "--record",
            "rec-alice",
        ],
    );
    assert_eq!(assigned.code, 0, "stderr: {}", assigned.stderr);
    assert_eq!(assigned.json()["assigned"], true);

    let list = rhiz_run(&sandbox, &["workspaces", "list", "--store", &store]);
    assert_eq!(list.code, 0, "stderr: {}", list.stderr);
    let payload = list.json();
    assert_eq!(payload["count"], 1);
    assert_eq!(
        payload["workspaces"][0]["members"],
        serde_json::json!(["agent:alice", "agent:bob"])
    );
    assert_eq!(
        payload["workspaces"][0]["records"],
        serde_json::json!(["rec-alice"])
    );

    // An unknown workspace is a loud runtime refusal naming it.
    let unknown = rhiz_run(
        &sandbox,
        &[
            "workspaces",
            "add-member",
            "--store",
            &store,
            "--workspace",
            "ws-missing",
            "--agent",
            "agent:alice",
        ],
    );
    let stderr = unknown.expect_error();
    assert!(stderr.contains("unknown workspace"), "{stderr}");
}

#[test]
fn shares_grant_revoke_transfer_and_the_shared_record_is_attributable() {
    let sandbox = Sandbox::new("ma-shares");
    let store = seed_agent_store(&sandbox);
    for name in ["agent:alice", "agent:bob", "agent:carol"] {
        let register = rhiz_run(
            &sandbox,
            &["agents", "register", "--store", &store, "--agent", name],
        );
        assert_eq!(register.code, 0, "stderr: {}", register.stderr);
    }

    // A stranger cannot grant.
    let denied = rhiz_run(
        &sandbox,
        &[
            "shares",
            "grant",
            "--store",
            &store,
            "--by",
            "agent:carol",
            "--record",
            "rec-alice",
            "--grantee",
            "agent:carol",
            "--permission",
            "read",
        ],
    );
    let stderr = denied.expect_error();
    assert_eq!(
        stderr.trim(),
        "rhiz: scope denied: agent agent:carol may not share"
    );
    assert!(denied.stdout.is_empty());

    // The owner grants read to bob; the record version attributes the share.
    let granted = rhiz_run(
        &sandbox,
        &[
            "shares",
            "grant",
            "--store",
            &store,
            "--by",
            "agent:alice",
            "--record",
            "rec-alice",
            "--grantee",
            "agent:bob",
            "--permission",
            "read",
        ],
    );
    assert_eq!(granted.code, 0, "stderr: {}", granted.stderr);
    let payload = granted.json();
    assert_eq!(payload["granted"], true);
    assert_eq!(payload["share"]["grantee"], "agent:bob");
    let contributions = payload["record"]["provenance"]["contributions"]
        .as_array()
        .expect("contributions");
    assert_eq!(contributions.len(), 2);
    assert_eq!(contributions[1]["operation"], "share");
    assert_eq!(contributions[1]["actor"], "agent:alice");

    let listed = rhiz_run(
        &sandbox,
        &["shares", "list", "--store", &store, "--record", "rec-alice"],
    );
    assert_eq!(listed.code, 0, "stderr: {}", listed.stderr);
    assert_eq!(listed.json()["count"], 1);
    assert_eq!(listed.json()["shares"][0]["grantee"], "agent:bob");

    // Transfer builds the audited envelope and grants the receiver write access.
    let create = rhiz_run(
        &sandbox,
        &[
            "workspaces",
            "create",
            "--store",
            &store,
            "--workspace",
            "ws-b",
        ],
    );
    assert_eq!(create.code, 0);
    let transfer = rhiz_run(
        &sandbox,
        &[
            "shares",
            "transfer",
            "--store",
            &store,
            "--by",
            "agent:alice",
            "--record",
            "rec-alice",
            "--to",
            "agent:bob",
            "--workspace",
            "ws-b",
        ],
    );
    assert_eq!(transfer.code, 0, "stderr: {}", transfer.stderr);
    let payload = transfer.json();
    assert_eq!(payload["envelope"]["envelope_version"], 1);
    assert_eq!(payload["envelope"]["action"], "transfer");
    assert_eq!(payload["envelope"]["sender"], "agent:alice");
    assert_eq!(payload["envelope"]["receiver"], "agent:bob");
    assert_eq!(payload["envelope"]["payload"]["record_id"], "rec-alice");
    assert!(
        payload["envelope"]["audit_id"]
            .as_str()
            .is_some_and(|id| id.starts_with("env:"))
    );
    assert_eq!(payload["audit_inserted"], true);
    assert_eq!(payload["share_inserted"], true);
    assert_eq!(payload["workspace_assigned"], true);

    let audit = rhiz_run(&sandbox, &["shares", "audit", "--store", &store]);
    assert_eq!(audit.code, 0, "stderr: {}", audit.stderr);
    let payload = audit.json();
    assert_eq!(payload["count"], 1);
    assert_eq!(payload["envelopes"][0]["receiver"], "agent:bob");
    assert_eq!(payload["envelopes"][0]["action"], "transfer");

    // Revoke removes the explicit read grant.
    let revoked = rhiz_run(
        &sandbox,
        &[
            "shares",
            "revoke",
            "--store",
            &store,
            "--by",
            "agent:alice",
            "--record",
            "rec-alice",
            "--grantee",
            "agent:bob",
            "--permission",
            "read",
        ],
    );
    assert_eq!(revoked.code, 0, "stderr: {}", revoked.stderr);
    assert_eq!(revoked.json()["revoked"], true);

    // An unknown permission is a usage refusal (exit 2), never a silent accept.
    let bad = rhiz_run(
        &sandbox,
        &[
            "shares",
            "grant",
            "--store",
            &store,
            "--by",
            "agent:alice",
            "--record",
            "rec-alice",
            "--grantee",
            "agent:bob",
            "--permission",
            "owner",
        ],
    );
    let stderr = bad.expect_usage();
    assert!(stderr.contains("--permission"), "{stderr}");

    // A JSON document is one line on stdout.
    assert_eq!(listed.stdout.trim().lines().count(), 1);
    let _: Value = listed.json();
}

#[test]
fn multi_agent_verbs_are_documented_in_help() {
    let sandbox = Sandbox::new("ma-help");
    let help = rhiz_run(&sandbox, &["--help"]).stdout;
    for verb in ["agents", "workspaces", "shares"] {
        assert!(help.contains(&format!("  {verb}")), "{help}");
    }
    for (verb, operation) in [
        ("agents", "register"),
        ("agents", "list"),
        ("workspaces", "create"),
        ("workspaces", "list"),
        ("workspaces", "add-member"),
        ("workspaces", "assign"),
        ("shares", "grant"),
        ("shares", "revoke"),
        ("shares", "list"),
        ("shares", "transfer"),
        ("shares", "audit"),
    ] {
        let run = rhiz_run(&sandbox, &[verb, "--help"]);
        assert_eq!(run.code, 0, "{verb} --help");
        assert!(
            run.stdout.contains(operation),
            "{verb} help: {}",
            run.stdout
        );
    }
}
