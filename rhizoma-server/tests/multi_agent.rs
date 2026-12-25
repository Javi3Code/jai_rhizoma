//! Multi-agent surface tests (FASE 7 T3, ADR-011): the REST routes
//! (`/api/agents`, `/api/workspaces`, `/api/shares`), the storage-layer
//! isolation through the service layer, the explicit share path with
//! attributable contributions, the A2A-equivalent audited envelope and the
//! concurrent-write conflict record.

mod common;

use common::{Harness, agent, episodic, mem_id, ts};
use rhizoma_domain::{Scope, ScopeAction};
use rhizoma_server::envelope::{
    AgentEnvelope, ENVELOPE_VERSION, EnvelopeAction, EnvelopeError, EnvelopePayload,
};
use rhizoma_server::multi_agent::{MultiAgentService, WriteOutcome};
use rhizoma_server::{ADMIN_TOKEN_HEADER, READ_ONLY_REFUSAL_MESSAGE};
use rhizoma_storage::SharePermission;
use serde_json::{Value, json};

fn admin_with_token(target: &str, body: &str, harness: &Harness) -> common::Response {
    harness.request_full(
        "POST",
        target,
        &[(ADMIN_TOKEN_HEADER, harness.token())],
        body,
    )
}

// --- REST surface ------------------------------------------------------------------

#[test]
fn read_only_mode_serves_the_multi_agent_reads_and_refuses_writes() {
    let harness = Harness::read_only();
    let agents = harness.get("/api/agents");
    assert_eq!(agents.status, 200);
    let payload = agents.json();
    assert_eq!(payload["agents"], json!([]));
    assert_eq!(payload["count"], 0);

    let workspaces = harness.get("/api/workspaces");
    assert_eq!(workspaces.status, 200);
    assert_eq!(workspaces.json()["workspaces"], json!([]));

    let shares = harness.get("/api/shares");
    assert_eq!(shares.status, 200);
    let payload = shares.json();
    assert_eq!(payload["shares"], json!([]));
    assert_eq!(payload["envelopes"], json!([]));

    // Writes stay refused in read-only mode, before any route logic.
    let response = harness.request_full("POST", "/api/agents", &[], r#"{"agent":"agent:alice"}"#);
    assert_eq!(response.status, 405);
    assert_eq!(response.error(), READ_ONLY_REFUSAL_MESSAGE);
}

#[test]
fn admin_session_registers_agents_workspaces_and_grants_shares() {
    let harness = Harness::admin();
    harness.seed_as(
        "agent:alice",
        &episodic(
            "rec-alice",
            "alice private note",
            "agent:alice",
            Scope::Private(agent("agent:alice")),
            1_600_000_000_000,
        ),
    );

    // A valid token is required on the multi-agent write routes.
    let no_token = harness.request_full("POST", "/api/agents", &[], r#"{"agent":"agent:alice"}"#);
    assert_eq!(no_token.status, 403);
    assert!(no_token.error().contains(ADMIN_TOKEN_HEADER));

    let created = admin_with_token("/api/agents", r#"{"agent":"agent:alice"}"#, &harness);
    assert_eq!(created.status, 201, "{}", created.body);
    let payload = created.json();
    assert_eq!(payload["agent"]["id"], "agent:alice");
    assert_eq!(payload["created"], true);
    let again = admin_with_token("/api/agents", r#"{"agent":"agent:alice"}"#, &harness);
    assert_eq!(again.status, 200);
    assert_eq!(again.json()["created"], false);

    let bob = admin_with_token("/api/agents", r#"{"agent":"agent:bob"}"#, &harness);
    assert_eq!(bob.status, 201);
    // An invalid agent id is a loud 400, never a silent accept.
    let bad = admin_with_token("/api/agents", r#"{"agent":"  "}"#, &harness);
    assert_eq!(bad.status, 400);

    let workspace = admin_with_token("/api/workspaces", r#"{"workspace":"ws-team"}"#, &harness);
    assert_eq!(workspace.status, 201, "{}", workspace.body);
    assert_eq!(workspace.json()["workspace"]["id"], "ws-team");

    for member in ["agent:alice", "agent:bob"] {
        let added = admin_with_token(
            "/api/workspaces",
            &format!(r#"{{"action":"add_member","workspace":"ws-team","agent":"{member}"}}"#),
            &harness,
        );
        assert_eq!(added.status, 200, "{}", added.body);
    }
    let workspaces = harness.get("/api/workspaces").json();
    assert_eq!(workspaces["count"], 1);
    assert_eq!(
        workspaces["workspaces"][0]["members"],
        json!(["agent:alice", "agent:bob"])
    );

    let members = harness.get("/api/workspaces?workspace=ws-team").json();
    assert_eq!(
        members["workspaces"][0]["members"],
        json!(["agent:alice", "agent:bob"])
    );
    let unknown = harness.get("/api/workspaces?workspace=ws-missing").json();
    assert_eq!(unknown["count"], 0);

    let agents = harness.get("/api/agents").json();
    assert_eq!(agents["count"], 2);

    // Grant read on alice's private record to bob, granted by alice.
    let granted = admin_with_token(
        "/api/shares",
        r#"{"action":"grant","by":"agent:alice","record_id":"rec-alice","grantee":"agent:bob","permission":"read"}"#,
        &harness,
    );
    assert_eq!(granted.status, 201, "{}", granted.body);
    let payload = granted.json();
    assert_eq!(payload["granted"], true);
    assert_eq!(payload["share"]["grantee"], "agent:bob");
    assert_eq!(payload["share"]["permission"], "read");
    assert_eq!(
        payload["record"]["provenance"]["contributions"][1]["operation"],
        "share"
    );

    let listed = harness.get("/api/shares?record_id=rec-alice").json();
    assert_eq!(listed["count"], 1);
    assert_eq!(listed["shares"][0]["grantee"], "agent:bob");

    // A registered stranger is refused with the closed denial message.
    admin_with_token("/api/agents", r#"{"agent":"agent:carol"}"#, &harness);
    let denied = admin_with_token(
        "/api/shares",
        r#"{"action":"grant","by":"agent:carol","record_id":"rec-alice","grantee":"agent:carol","permission":"read"}"#,
        &harness,
    );
    assert_eq!(denied.status, 403, "{}", denied.body);
    assert_eq!(
        denied.error(),
        "scope denied: agent agent:carol may not share"
    );

    // The owner revokes the grant.
    let revoked = admin_with_token(
        "/api/shares",
        r#"{"action":"revoke","by":"agent:alice","record_id":"rec-alice","grantee":"agent:bob","permission":"read"}"#,
        &harness,
    );
    assert_eq!(revoked.status, 200, "{}", revoked.body);
    assert_eq!(revoked.json()["revoked"], true);
    assert_eq!(
        harness.get("/api/shares?record_id=rec-alice").json()["count"],
        0
    );

    // Unknown actions and malformed bodies are refused loudly.
    let bad_action = admin_with_token("/api/shares", r#"{"action":"wiretap"}"#, &harness);
    assert_eq!(bad_action.status, 400);
    let bad_permission = admin_with_token(
        "/api/shares",
        r#"{"action":"grant","by":"agent:alice","record_id":"rec-alice","grantee":"agent:bob","permission":"owner"}"#,
        &harness,
    );
    assert_eq!(bad_permission.status, 400);
}

#[test]
fn explicit_share_is_the_only_way_across_agents_and_contributions_are_attributable() {
    let harness = Harness::admin();
    for name in ["agent:alice", "agent:bob"] {
        admin_with_token("/api/agents", &format!(r#"{{"agent":"{name}"}}"#), &harness);
    }
    admin_with_token("/api/workspaces", r#"{"workspace":"ws-team"}"#, &harness);
    for name in ["agent:alice", "agent:bob"] {
        admin_with_token(
            "/api/workspaces",
            &format!(r#"{{"action":"add_member","workspace":"ws-team","agent":"{name}"}}"#),
            &harness,
        );
    }
    harness.seed_as(
        "agent:alice",
        &episodic(
            "rec-alice",
            "alice private note",
            "agent:alice",
            Scope::Private(agent("agent:alice")),
            1_600_000_000_000,
        ),
    );
    // A global record keeps the existing read route byte-identical.
    harness.seed_as(
        "agent:alice",
        &episodic(
            "rec-global",
            "public note",
            "agent:alice",
            Scope::Global,
            1_600_000_001_000,
        ),
    );
    let global = harness.get("/api/records/rec-global");
    assert_eq!(global.status, 200, "{}", global.body);

    // Two agents in the same workspace: bob cannot read alice's private record.
    let as_alice = harness.get("/api/records/rec-alice?agent=agent:alice");
    assert_eq!(as_alice.status, 200, "{}", as_alice.body);
    assert_eq!(as_alice.json()["content"], "alice private note");
    let as_bob = harness.get("/api/records/rec-alice?agent=agent:bob");
    assert_eq!(as_bob.status, 404);
    assert!(as_bob.error().contains("unknown record"));
    assert!(
        !as_bob.body.contains("alice private note"),
        "a denied read must not leak content: {}",
        as_bob.body
    );

    // The explicit share is the only path across.
    let granted = admin_with_token(
        "/api/shares",
        r#"{"action":"grant","by":"agent:alice","record_id":"rec-alice","grantee":"agent:bob","permission":"read"}"#,
        &harness,
    );
    assert_eq!(granted.status, 201, "{}", granted.body);
    let as_bob = harness.get("/api/records/rec-alice?agent=agent:bob");
    assert_eq!(as_bob.status, 200, "{}", as_bob.body);
    let record = as_bob.json();
    assert_eq!(record["content"], "alice private note");
    let contributions = record["provenance"]["contributions"]
        .as_array()
        .expect("contributions array");
    assert_eq!(
        contributions.len(),
        2,
        "the create and the share are both attributed: {record}"
    );
    assert_eq!(contributions[0]["actor"], "agent:alice");
    assert_eq!(contributions[0]["operation"], "create");
    assert_eq!(contributions[1]["actor"], "agent:alice");
    assert_eq!(contributions[1]["operation"], "share");
}

#[test]
fn system_and_config_disclose_the_multi_agent_routes_without_the_token() {
    let harness = Harness::admin();
    let system = harness.get("/api/system");
    assert_eq!(system.status, 200);
    let payload = system.json();
    assert_eq!(
        payload["admin"]["multi_agent_routes"],
        json!(["/api/agents", "/api/workspaces", "/api/shares"])
    );
    assert_eq!(
        payload["admin"]["api_write_routes"],
        json!(["/api/records", "/api/context"])
    );
    assert!(!system.body.contains(harness.token()));
}

// --- Typed A2A-equivalent envelope -------------------------------------------------

fn provenance_for(actor: &str, at_ms: i64) -> rhizoma_domain::Provenance {
    let source = rhizoma_domain::SourceRef::new("rhizoma", None, None).expect("source");
    rhizoma_domain::Provenance::new(source.clone()).with_contribution(
        rhizoma_domain::Contribution::new(
            agent(actor),
            ts(at_ms),
            rhizoma_domain::OpKind::Share,
            Some(source),
        ),
    )
}

fn payload_for(record_id: &str) -> EnvelopePayload {
    EnvelopePayload {
        record_id: record_id.to_string(),
        source_workspace: Some("ws-a".to_string()),
        target_workspace: Some("ws-b".to_string()),
        permission: Some("write".to_string()),
    }
}

#[test]
fn agent_envelope_is_typed_versioned_validated_and_deterministic() {
    let envelope = AgentEnvelope::new(
        "env:0001",
        agent("agent:alice"),
        agent("agent:bob"),
        EnvelopeAction::Transfer,
        payload_for("rec-1"),
        provenance_for("agent:alice", 1_700_000_000_000),
        1_700_000_000_000,
    )
    .expect("valid envelope");
    assert_eq!(envelope.envelope_version, ENVELOPE_VERSION);
    assert_eq!(ENVELOPE_VERSION, 1);
    let json = envelope.to_json().expect("serialize");
    let parsed = AgentEnvelope::parse(&json).expect("parse");
    assert_eq!(parsed, envelope);
    assert_eq!(parsed.to_json().expect("serialize again"), json);
    assert_eq!(parsed.action.as_str(), "transfer");

    // The audit id is derived deterministically from the envelope identity.
    let derived = AgentEnvelope::derive_audit_id(
        &agent("agent:alice"),
        &agent("agent:bob"),
        EnvelopeAction::Transfer,
        "rec-1",
        1_700_000_000_000,
    );
    assert_eq!(
        derived,
        AgentEnvelope::derive_audit_id(
            &agent("agent:alice"),
            &agent("agent:bob"),
            EnvelopeAction::Transfer,
            "rec-1",
            1_700_000_000_000,
        )
    );
    assert_ne!(
        derived,
        AgentEnvelope::derive_audit_id(
            &agent("agent:alice"),
            &agent("agent:bob"),
            EnvelopeAction::Transfer,
            "rec-2",
            1_700_000_000_000,
        )
    );

    // Every defect is loud and names the field.
    let mut doc: Value = serde_json::from_str(&json).expect("json");
    doc["envelope_version"] = json!(2);
    let error = AgentEnvelope::parse(&doc.to_string()).expect_err("unknown version");
    assert!(
        matches!(error, EnvelopeError::UnsupportedVersion(2)),
        "unexpected error: {error:?}"
    );
    assert!(
        error
            .to_string()
            .contains("unsupported; this build reads version 1")
    );

    let mut doc: Value = serde_json::from_str(&json).expect("json");
    doc["audit_id"] = json!("  ");
    assert!(matches!(
        AgentEnvelope::parse(&doc.to_string()),
        Err(EnvelopeError::InvalidField {
            field: "audit_id",
            ..
        })
    ));

    let mut doc: Value = serde_json::from_str(&json).expect("json");
    doc["payload"]["record_id"] = json!("");
    assert!(matches!(
        AgentEnvelope::parse(&doc.to_string()),
        Err(EnvelopeError::InvalidField {
            field: "payload.record_id",
            ..
        })
    ));

    let mut doc: Value = serde_json::from_str(&json).expect("json");
    doc["action"] = json!("wiretap");
    assert!(matches!(
        AgentEnvelope::parse(&doc.to_string()),
        Err(EnvelopeError::InvalidField {
            field: "action",
            ..
        })
    ));

    let mut doc: Value = serde_json::from_str(&json).expect("json");
    doc["payload"]["permission"] = json!("owner");
    assert!(matches!(
        AgentEnvelope::parse(&doc.to_string()),
        Err(EnvelopeError::InvalidField {
            field: "payload.permission",
            ..
        })
    ));
}

// --- Service-level isolation, provenance and conflict -------------------------------

fn service(harness: &Harness) -> MultiAgentService {
    harness.state.multi_agent()
}

fn register_both(harness: &Harness, alice: &str, bob: &str) {
    let service = service(harness);
    service
        .register_agent(&agent(alice))
        .expect("register alice");
    service.register_agent(&agent(bob)).expect("register bob");
}

fn shared_record(
    id: &str,
    content: &str,
    members: [&str; 2],
    owner: &str,
) -> rhizoma_domain::MemoryRecord {
    let scope = Scope::shared(vec![agent(members[0]), agent(members[1])]).expect("shared scope");
    episodic(id, content, owner, scope, 1_600_000_000_000)
}

#[test]
fn service_reads_and_writes_are_isolated_and_refusals_leave_data_unchanged() {
    let harness = Harness::admin();
    register_both(&harness, "agent:alice", "agent:bob");
    let service = service(&harness);
    service.create_workspace("ws-team").expect("workspace");
    service
        .add_member("ws-team", &agent("agent:alice"))
        .expect("alice member");
    service
        .add_member("ws-team", &agent("agent:bob"))
        .expect("bob member");

    let private = episodic(
        "rec-private",
        "alice private note",
        "agent:alice",
        Scope::Private(agent("agent:alice")),
        1_600_000_000_000,
    );
    let written = service
        .write_record(&agent("agent:alice"), private, None)
        .expect("create as alice");
    let WriteOutcome::Written { record, created } = written else {
        panic!("a fresh create must be written");
    };
    assert!(created);
    assert_eq!(record.owner, agent("agent:alice"));
    assert_eq!(record.provenance.contributions.len(), 1);
    assert_eq!(
        record.provenance.contributions[0].actor,
        agent("agent:alice")
    );
    assert_eq!(
        record.provenance.contributions[0].operation,
        rhizoma_domain::OpKind::Create
    );

    // Isolation: bob sees nothing and cannot update or delete.
    assert!(
        service
            .read_record(&agent("agent:bob"), "rec-private")
            .expect("read")
            .is_none()
    );
    let visible: Vec<String> = service
        .list_records(&agent("agent:bob"), &rhizoma_domain::RecordQuery::default())
        .expect("list")
        .into_iter()
        .map(|record| record.id.as_str().to_string())
        .collect();
    assert!(
        visible.is_empty(),
        "bob must not see alice's private record: {visible:?}"
    );

    let mut tampered = (*record).clone();
    tampered.content = "bob edit".to_string();
    tampered.bi_temporal.record_time = ts(1_700_000_000_000);
    tampered.updated_at = ts(1_700_000_000_000);
    let error = service
        .write_record(&agent("agent:bob"), tampered, Some(1))
        .expect_err("bob may not update alice's private record");
    assert_eq!(
        error.to_string(),
        "scope denied: agent agent:bob may not write"
    );
    let error = service
        .delete_record(&agent("agent:bob"), "rec-private")
        .expect_err("bob may not delete alice's private record");
    assert_eq!(
        error.to_string(),
        "scope denied: agent agent:bob may not admin"
    );
    let stored = harness
        .state
        .store()
        .get(&mem_id("rec-private"), None)
        .expect("get")
        .expect("stored");
    assert_eq!(stored.content, "alice private note");
    assert_eq!(
        harness
            .state
            .store()
            .record_version(&mem_id("rec-private"))
            .expect("version"),
        Some(1)
    );

    // Explicit grant of write lets bob append a version attributed to bob.
    service
        .grant_share(
            &agent("agent:alice"),
            "rec-private",
            &agent("agent:bob"),
            SharePermission::Write,
        )
        .expect("grant");
    let mut edit = (*record).clone();
    edit.content = "bob edit".to_string();
    let outcome = service
        .write_record(&agent("agent:bob"), edit, None)
        .expect("bob write after grant");
    let WriteOutcome::Written {
        record: stored,
        created,
    } = outcome
    else {
        panic!("an authorized update must be written");
    };
    assert!(!created);
    let actors: Vec<String> = stored
        .provenance
        .contributions
        .iter()
        .map(|contribution| contribution.actor.to_string())
        .collect();
    assert_eq!(actors, vec!["agent:alice", "agent:alice", "agent:bob"]);
    assert_eq!(
        stored.provenance.contributions[2].operation,
        rhizoma_domain::OpKind::Update
    );
    assert_eq!(stored.content, "bob edit");

    // The storage query layer itself refuses a bypass attempt.
    assert!(matches!(
        harness
            .state
            .store()
            .authorize_action(&agent("agent:bob"), "rec-private", ScopeAction::Admin)
            .expect("authorize"),
        Some(rhizoma_storage::AccessDecision::Denied { action: "admin" })
    ));
}

#[test]
fn concurrent_write_produces_a_conflict_record_with_both_sources_and_no_loss() {
    let harness = Harness::admin();
    register_both(&harness, "agent:alice", "agent:bob");
    let service = service(&harness);

    let base = shared_record(
        "rec-shared",
        "base content",
        ["agent:alice", "agent:bob"],
        "agent:alice",
    );
    let WriteOutcome::Written { record, .. } = service
        .write_record(&agent("agent:alice"), base, None)
        .expect("alice creates")
    else {
        panic!("fresh create must write");
    };
    assert_eq!(
        harness
            .state
            .store()
            .record_version(&mem_id("rec-shared"))
            .expect("version"),
        Some(1)
    );

    // Bob observed version 1 and writes version 2.
    let mut bob_edit = (*record).clone();
    bob_edit.content = "bob edit".to_string();
    let WriteOutcome::Written {
        record: after_bob,
        created,
    } = service
        .write_record(&agent("agent:bob"), bob_edit, Some(1))
        .expect("bob writes")
    else {
        panic!("bob's observed write must be written");
    };
    assert!(!created);
    assert_eq!(
        harness
            .state
            .store()
            .record_version(&mem_id("rec-shared"))
            .expect("version"),
        Some(2)
    );
    assert_eq!(after_bob.content, "bob edit");

    // Alice also observed version 1: a concurrent write, never a silent overwrite.
    let mut alice_edit = (*record).clone();
    alice_edit.content = "alice edit".to_string();
    let outcome = service
        .write_record(&agent("agent:alice"), alice_edit, Some(1))
        .expect("conflict is a value, not an error");
    let WriteOutcome::Conflict {
        record_id,
        field,
        versions,
    } = outcome
    else {
        panic!("a stale concurrent write must produce a conflict record");
    };
    assert_eq!(record_id, "rec-shared");
    assert_eq!(field, "content");
    assert_eq!(
        versions.len(),
        2,
        "both competing versions survive: {versions:?}"
    );
    let actors: Vec<&str> = versions
        .iter()
        .map(|version| version.actor.as_str())
        .collect();
    assert!(
        actors.contains(&"agent:alice") && actors.contains(&"agent:bob"),
        "{actors:?}"
    );
    let values: Vec<&str> = versions
        .iter()
        .map(|version| version.value.as_str())
        .collect();
    assert!(
        values.contains(&"alice edit") && values.contains(&"bob edit"),
        "no version is lost: {values:?}"
    );

    // The stored record stays at bob's version 2; nothing was overwritten.
    let stored = harness
        .state
        .store()
        .get(&mem_id("rec-shared"), None)
        .expect("get")
        .expect("stored");
    assert_eq!(stored.content, "bob edit");
    assert_eq!(
        harness
            .state
            .store()
            .record_version(&mem_id("rec-shared"))
            .expect("version"),
        Some(2)
    );

    // The conflict is persisted as data on the same `conflicts` table path
    // rhizoma-sync writes (`versions` JSON array of {actor, counter, value}).
    let conflicts = harness
        .state
        .store()
        .conflicts(Some("rec-shared"))
        .expect("conflicts");
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0].field, "content");
    let persisted: Value = serde_json::from_str(&conflicts[0].versions_json).expect("json");
    let entries = persisted.as_array().expect("versions array");
    assert_eq!(entries.len(), 2);
    for entry in entries {
        assert!(entry["actor"].is_string(), "{entry}");
        assert!(entry["counter"].is_u64(), "{entry}");
        assert!(entry["value"].is_string(), "{entry}");
    }

    // Retrying with the fresh version resolves the write and keeps attribution.
    let mut retry = stored.clone();
    retry.content = "alice edit".to_string();
    let WriteOutcome::Written {
        record: resolved, ..
    } = service
        .write_record(&agent("agent:alice"), retry, Some(2))
        .expect("fresh version applies")
    else {
        panic!("an observed write must apply");
    };
    assert_eq!(resolved.content, "alice edit");
    assert_eq!(
        resolved.provenance.contributions.len(),
        3,
        "create, bob update and alice update are all attributed: {:?}",
        resolved.provenance.contributions
    );
    assert_eq!(
        resolved
            .provenance
            .contributions
            .last()
            .map(|contribution| contribution.actor.clone()),
        Some(agent("agent:alice"))
    );
}

#[test]
fn transfer_uses_the_audited_envelope_and_grants_the_receiver_explicit_access() {
    let harness = Harness::admin();
    for name in ["agent:alice", "agent:bob", "agent:carol"] {
        admin_with_token("/api/agents", &format!(r#"{{"agent":"{name}"}}"#), &harness);
    }
    admin_with_token("/api/workspaces", r#"{"workspace":"ws-a"}"#, &harness);
    admin_with_token("/api/workspaces", r#"{"workspace":"ws-b"}"#, &harness);
    harness.seed_as(
        "agent:alice",
        &episodic(
            "rec-move",
            "alice private note",
            "agent:alice",
            Scope::Private(agent("agent:alice")),
            1_600_000_000_000,
        ),
    );
    let service = service(&harness);
    service
        .assign_to_workspace("ws-a", "rec-move")
        .expect("assign");

    let report = service
        .transfer(
            &agent("agent:alice"),
            "rec-move",
            &agent("agent:bob"),
            Some("ws-b"),
        )
        .expect("transfer");
    assert_eq!(report.envelope.envelope_version, ENVELOPE_VERSION);
    assert_eq!(report.envelope.sender, agent("agent:alice"));
    assert_eq!(report.envelope.receiver, agent("agent:bob"));
    assert_eq!(report.envelope.action, EnvelopeAction::Transfer);
    assert_eq!(report.envelope.payload.record_id, "rec-move");
    assert_eq!(
        report.envelope.payload.target_workspace.as_deref(),
        Some("ws-b")
    );
    assert!(!report.envelope.provenance.contributions.is_empty());
    assert_eq!(
        report
            .envelope
            .provenance
            .contributions
            .last()
            .map(|contribution| contribution.actor.clone()),
        Some(agent("agent:alice"))
    );
    assert!(report.audit_inserted);

    // The envelope is persisted with sender, receiver, action, payload and provenance.
    let audits = harness.state.store().envelope_audits().expect("audits");
    assert_eq!(audits.len(), 1);
    assert_eq!(audits[0].audit_id, report.envelope.audit_id);
    assert_eq!(audits[0].sender, "agent:alice");
    assert_eq!(audits[0].receiver, "agent:bob");
    assert_eq!(audits[0].action, "transfer");
    let persisted_payload: Value =
        serde_json::from_str(&audits[0].payload_json).expect("payload json");
    assert_eq!(persisted_payload["record_id"], "rec-move");
    assert!(report.audit_inserted && report.share_inserted && report.workspace_assigned);

    // The receiver now reads the record and the workspace was moved.
    let received = service
        .read_record(&agent("agent:bob"), "rec-move")
        .expect("read")
        .expect("bob reads the transferred record");
    assert_eq!(received.content, "alice private note");
    assert_eq!(
        received
            .provenance
            .contributions
            .iter()
            .map(|contribution| contribution.operation)
            .collect::<Vec<_>>(),
        vec![
            rhizoma_domain::OpKind::Create,
            rhizoma_domain::OpKind::Share
        ]
    );
    assert_eq!(
        harness
            .state
            .store()
            .workspace_records("ws-b")
            .expect("ws-b records"),
        vec!["rec-move"]
    );
    assert!(
        service
            .read_record(&agent("agent:carol"), "rec-move")
            .expect("read")
            .is_none()
    );

    // A stranger cannot transfer the record.
    let denied = service
        .transfer(
            &agent("agent:carol"),
            "rec-move",
            &agent("agent:carol"),
            Some("ws-b"),
        )
        .expect_err("stranger may not transfer");
    assert_eq!(
        denied.to_string(),
        "scope denied: agent agent:carol may not share"
    );
}

/// The isolation matrix at the service layer: visibility x granted permission x
/// operation through [`MultiAgentService`], which funnels every call through the
/// storage query layer. Every allowed cell must produce its observable effect;
/// every denied cell must report the closed `scope denied` message and leave the
/// stored data untouched.
#[test]
fn service_isolation_matrix_covers_every_visibility_permission_and_operation() {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Visibility {
        Private,
        Shared,
        Global,
    }
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Op {
        Create,
        Read,
        Update,
        Delete,
        Share,
    }
    impl Op {
        const ALL: [Op; 5] = [Op::Create, Op::Read, Op::Update, Op::Delete, Op::Share];
        fn name(self) -> &'static str {
            match self {
                Op::Create => "create",
                Op::Read => "read",
                Op::Update => "update",
                Op::Delete => "delete",
                Op::Share => "share",
            }
        }
        fn required(self) -> Option<ScopeAction> {
            match self {
                Op::Create => None,
                Op::Read => Some(ScopeAction::Read),
                Op::Update => Some(ScopeAction::Write),
                Op::Delete => Some(ScopeAction::Admin),
                Op::Share => Some(ScopeAction::Share),
            }
        }
        fn denied_action(self) -> &'static str {
            match self {
                Op::Create => "write",
                Op::Read => "read",
                Op::Update => "write",
                Op::Delete => "admin",
                Op::Share => "share",
            }
        }
    }
    let visibilities = [
        (Visibility::Private, "private"),
        (Visibility::Shared, "shared"),
        (Visibility::Global, "global"),
    ];
    let grants: [Option<SharePermission>; 5] = [
        None,
        Some(SharePermission::Read),
        Some(SharePermission::Write),
        Some(SharePermission::Share),
        Some(SharePermission::Admin),
    ];
    let baseline = |visibility: Visibility, op: Op| match (visibility, op) {
        (Visibility::Private, _) => false,
        (Visibility::Shared, Op::Read | Op::Update | Op::Create) => true,
        (Visibility::Shared, Op::Delete | Op::Share) => false,
        (Visibility::Global, Op::Read | Op::Update | Op::Share | Op::Create) => true,
        (Visibility::Global, Op::Delete) => false,
    };

    let harness = Harness::admin();
    let service = service(&harness);
    let mut cells = 0_usize;
    let mut allowed = 0_usize;
    let mut denied = 0_usize;

    for (visibility, vis_name) in visibilities {
        for grant in grants {
            let grant_name = grant.map_or("none", |permission| permission.as_str());
            for op in Op::ALL {
                cells += 1;
                let tag = format!("svc-{vis_name}-{grant_name}-{}", op.name());
                let owner = agent(&format!("agent:owner-{tag}"));
                let actor = agent(&format!("agent:actor-{tag}"));
                let third = agent(&format!("agent:third-{tag}"));
                for (index, name) in [&owner, &actor, &third].iter().enumerate() {
                    service
                        .register_agent(name)
                        .unwrap_or_else(|error| panic!("{tag}: register {index}: {error}"));
                }
                let workspace = format!("ws-{tag}");
                service
                    .create_workspace(&workspace)
                    .unwrap_or_else(|error| panic!("{tag}: workspace: {error}"));
                service
                    .add_member(&workspace, &owner)
                    .unwrap_or_else(|error| panic!("{tag}: owner member: {error}"));
                service
                    .add_member(&workspace, &actor)
                    .unwrap_or_else(|error| panic!("{tag}: actor member: {error}"));

                let scope = match visibility {
                    Visibility::Private => Scope::Private(owner.clone()),
                    Visibility::Shared => {
                        Scope::shared(vec![owner.clone(), actor.clone()]).expect("shared scope")
                    }
                    Visibility::Global => Scope::Global,
                };
                let record_id = format!("rec-{tag}");
                let original = episodic(
                    &record_id,
                    &format!("service content for {tag}"),
                    owner.as_str(),
                    scope,
                    1_600_000_000_000,
                );
                service
                    .write_record(&owner, original.clone(), None)
                    .unwrap_or_else(|error| panic!("{tag}: owner creates: {error}"));
                if let Some(permission) = grant {
                    service
                        .grant_share(&owner, &record_id, &actor, permission)
                        .unwrap_or_else(|error| panic!("{tag}: owner grants: {error}"));
                }

                let expected_allowed = match op {
                    Op::Create => true,
                    _ => {
                        baseline(visibility, op)
                            || grant.is_some_and(|permission| {
                                op.required()
                                    .is_some_and(|action| permission.covers(action))
                            })
                    }
                };
                let id = mem_id(&record_id);
                let version_before = harness.state.store().record_version(&id).expect("version");
                let shares_before = harness
                    .state
                    .store()
                    .shares(Some(&record_id))
                    .expect("shares")
                    .len();
                let fingerprint_before = harness.state.store().content_fingerprint();

                let denial_message =
                    format!("scope denied: agent {actor} may not {}", op.denied_action());
                match op {
                    Op::Create => {
                        let new_scope = match visibility {
                            Visibility::Private => Scope::Private(actor.clone()),
                            Visibility::Shared => Scope::shared(vec![owner.clone(), actor.clone()])
                                .expect("shared scope"),
                            Visibility::Global => Scope::Global,
                        };
                        let created = episodic(
                            &format!("new-rec-{tag}"),
                            &format!("actor created for {tag}"),
                            actor.as_str(),
                            new_scope,
                            1_600_000_000_000,
                        );
                        let outcome =
                            service
                                .write_record(&actor, created, None)
                                .unwrap_or_else(|error| {
                                    panic!("{tag}: create must be allowed: {error}")
                                });
                        match outcome {
                            WriteOutcome::Written { record, created } => {
                                assert!(created, "{tag}");
                                assert_eq!(record.owner, actor, "{tag}");
                                assert_eq!(
                                    record
                                        .provenance
                                        .contributions
                                        .last()
                                        .map(|c| c.actor.clone()),
                                    Some(actor.clone()),
                                    "{tag}: the create is attributed"
                                );
                            }
                            other => panic!("{tag}: expected a written create: {other:?}"),
                        }
                        allowed += 1;
                    }
                    Op::Read => {
                        let record = service
                            .read_record(&actor, &record_id)
                            .unwrap_or_else(|error| panic!("{tag}: read call: {error}"));
                        if expected_allowed {
                            let record = record.unwrap_or_else(|| panic!("{tag}: read allowed"));
                            assert_eq!(record.content, original.content, "{tag}");
                            allowed += 1;
                        } else {
                            assert!(record.is_none(), "{tag}: read must be denied");
                            denied += 1;
                        }
                    }
                    Op::Update => {
                        let mut next = original.clone();
                        next.content = format!("service updated for {tag}");
                        let outcome = service.write_record(&actor, next, None);
                        if expected_allowed {
                            match outcome.unwrap_or_else(|error| panic!("{tag}: update: {error}")) {
                                WriteOutcome::Written { record, created } => {
                                    assert!(!created, "{tag}");
                                    assert_eq!(
                                        record.content,
                                        format!("service updated for {tag}")
                                    );
                                    assert_eq!(
                                        record
                                            .provenance
                                            .contributions
                                            .last()
                                            .map(|c| c.actor.clone()),
                                        Some(actor.clone()),
                                        "{tag}: the update is attributed"
                                    );
                                }
                                other => panic!("{tag}: expected a written update: {other:?}"),
                            }
                            assert_eq!(
                                harness.state.store().record_version(&id).expect("version"),
                                version_before.map(|version| version + 1),
                                "{tag}"
                            );
                            allowed += 1;
                        } else {
                            let error =
                                outcome.expect_err(&format!("{tag}: update must be denied"));
                            assert_eq!(error.to_string(), denial_message, "{tag}");
                            let stored = harness
                                .state
                                .store()
                                .get(&id, None)
                                .expect("get")
                                .expect("stored");
                            assert_eq!(stored.content, original.content, "{tag}: no overwrite");
                            assert_eq!(
                                harness.state.store().record_version(&id).expect("version"),
                                version_before,
                                "{tag}"
                            );
                            denied += 1;
                        }
                    }
                    Op::Delete => {
                        let outcome = service.delete_record(&actor, &record_id);
                        if expected_allowed {
                            assert!(
                                outcome.unwrap_or_else(|error| panic!("{tag}: delete: {error}"))
                            );
                            let stored = harness
                                .state
                                .store()
                                .get(&id, None)
                                .expect("get")
                                .expect("stored");
                            assert_eq!(stored.status.as_str(), "purged", "{tag}");
                            allowed += 1;
                        } else {
                            let error =
                                outcome.expect_err(&format!("{tag}: delete must be denied"));
                            assert_eq!(error.to_string(), denial_message, "{tag}");
                            let stored = harness
                                .state
                                .store()
                                .get(&id, None)
                                .expect("get")
                                .expect("stored");
                            assert_eq!(stored.status.as_str(), "active", "{tag}: not deleted");
                            assert_eq!(
                                harness.state.store().record_version(&id).expect("version"),
                                version_before,
                                "{tag}"
                            );
                            denied += 1;
                        }
                    }
                    Op::Share => {
                        let outcome =
                            service.grant_share(&actor, &record_id, &third, SharePermission::Read);
                        if expected_allowed {
                            let report =
                                outcome.unwrap_or_else(|error| panic!("{tag}: share: {error}"));
                            assert!(report.granted, "{tag}");
                            assert_eq!(
                                harness
                                    .state
                                    .store()
                                    .shares(Some(&record_id))
                                    .expect("shares")
                                    .len(),
                                shares_before + 1,
                                "{tag}"
                            );
                            assert_eq!(
                                report
                                    .record
                                    .provenance
                                    .contributions
                                    .last()
                                    .map(|c| c.operation),
                                Some(rhizoma_domain::OpKind::Share),
                                "{tag}: the share is attributed"
                            );
                            allowed += 1;
                        } else {
                            let error = outcome.expect_err(&format!("{tag}: share must be denied"));
                            assert_eq!(error.to_string(), denial_message, "{tag}");
                            assert_eq!(
                                harness
                                    .state
                                    .store()
                                    .shares(Some(&record_id))
                                    .expect("shares")
                                    .len(),
                                shares_before,
                                "{tag}: no grant row on denial"
                            );
                            denied += 1;
                        }
                    }
                }
                if !expected_allowed {
                    assert_eq!(
                        harness.state.store().content_fingerprint(),
                        fingerprint_before,
                        "{tag}: a denied operation must not write"
                    );
                }
            }
        }
    }
    assert_eq!(cells, 75, "3 visibilities x 5 permissions x 5 operations");
    assert!(allowed > 0 && denied > 0);
    assert!(
        harness.state.store().verify().expect("verify").is_clean(),
        "the store stays integrity-clean after the matrix"
    );
}

#[test]
fn set_visibility_requires_share_and_attributes_the_change() {
    let harness = Harness::admin();
    for name in ["agent:alice", "agent:bob", "agent:carol"] {
        admin_with_token("/api/agents", &format!(r#"{{"agent":"{name}"}}"#), &harness);
    }
    harness.seed_as(
        "agent:alice",
        &episodic(
            "rec-vis",
            "alice private note",
            "agent:alice",
            Scope::Private(agent("agent:alice")),
            1_600_000_000_000,
        ),
    );
    let service = service(&harness);

    // A stranger may not change visibility.
    let denied = service
        .set_visibility(
            &agent("agent:carol"),
            "rec-vis",
            Scope::shared(vec![agent("agent:alice"), agent("agent:carol")]).expect("shared"),
        )
        .expect_err("carol may not share");
    assert_eq!(
        denied.to_string(),
        "scope denied: agent agent:carol may not share"
    );
    assert!(
        service
            .read_record(&agent("agent:carol"), "rec-vis")
            .expect("read")
            .is_none()
    );

    // The owner publishes it to a shared scope with bob, attributed as a share.
    let updated = service
        .set_visibility(
            &agent("agent:alice"),
            "rec-vis",
            Scope::shared(vec![agent("agent:alice"), agent("agent:bob")]).expect("shared"),
        )
        .expect("owner changes visibility");
    assert_eq!(updated.owner, agent("agent:alice"));
    assert_eq!(
        updated
            .provenance
            .contributions
            .iter()
            .map(|contribution| contribution.operation)
            .collect::<Vec<_>>(),
        vec![
            rhizoma_domain::OpKind::Create,
            rhizoma_domain::OpKind::Share
        ]
    );
    assert_eq!(
        updated
            .provenance
            .contributions
            .last()
            .map(|c| c.actor.clone()),
        Some(agent("agent:alice"))
    );
    assert_eq!(
        service
            .read_record(&agent("agent:bob"), "rec-vis")
            .expect("read")
            .map(|record| record.content),
        Some("alice private note".to_string())
    );
    assert!(
        service
            .read_record(&agent("agent:carol"), "rec-vis")
            .expect("read")
            .is_none()
    );
    // The previous version stays reconstructible in the append-only history.
    let as_of = harness
        .state
        .store()
        .get(
            &mem_id("rec-vis"),
            Some(updated.bi_temporal.record_time.millis() - 1),
        )
        .expect("as-of")
        .expect("old version");
    assert_eq!(as_of.scope, Scope::Private(agent("agent:alice")));

    // A visibility change that breaks record ownership is refused loudly.
    let error = service
        .set_visibility(
            &agent("agent:alice"),
            "rec-vis",
            Scope::Private(agent("agent:bob")),
        )
        .expect_err("owner may not hand the record to a private scope of another agent");
    assert!(
        error
            .to_string()
            .contains("own a private scope it does not own"),
        "{error}"
    );
}
