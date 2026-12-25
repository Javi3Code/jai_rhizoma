//! Additive multi-agent persistence tests (FASE 7 T3, ADR-011): `agents`,
//! `workspaces`, `workspace_members`, `workspace_records`, `shares` and
//! `envelope_audit` live alongside the untouched schema v1 tables (`meta`,
//! `records`, `record_history`) and the sync tables, and every access decision
//! is enforced at the storage query layer.

use rhizoma_domain::{
    AgentId, Contribution, KindBody, MemoryId, MemoryKind, MemoryRecord, OpKind, Provenance, Scope,
    ScopeAction, SemanticBody, SourceRef, Timestamp,
};
use rhizoma_storage::{
    AccessDecision, AccessError, EnvelopeAuditRow, SharePermission, StorageError, Store,
    StoreConfig,
};
use rusqlite::Connection;
use tempfile::tempdir;

const LEGACY_META: &str = "CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
)";
const LEGACY_RECORDS: &str = "CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY NOT NULL,
    content TEXT NOT NULL,
    kind TEXT NOT NULL,
    scope TEXT NOT NULL,
    owner TEXT NOT NULL,
    provenance TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    record_time_ms INTEGER NOT NULL,
    event_start_ms INTEGER,
    event_end_ms INTEGER,
    event_granularity TEXT,
    valid_from_ms INTEGER,
    valid_until_ms INTEGER,
    invalidated_at_ms INTEGER,
    confidence REAL NOT NULL,
    importance REAL NOT NULL,
    tags TEXT NOT NULL,
    entities TEXT NOT NULL,
    relations TEXT NOT NULL,
    references_json TEXT NOT NULL,
    status TEXT NOT NULL,
    metadata TEXT NOT NULL,
    retention TEXT NOT NULL,
    body TEXT NOT NULL,
    version INTEGER NOT NULL,
    content_fingerprint INTEGER NOT NULL
)";
const LEGACY_HISTORY: &str = "CREATE TABLE IF NOT EXISTS record_history (
    record_id TEXT NOT NULL,
    version_no INTEGER NOT NULL,
    recorded_at_ms INTEGER NOT NULL,
    superseded_at_ms INTEGER,
    change_kind TEXT NOT NULL,
    content_fingerprint INTEGER NOT NULL,
    snapshot TEXT NOT NULL,
    PRIMARY KEY (record_id, version_no),
    FOREIGN KEY (record_id) REFERENCES records (id)
)";

fn normalize(sql: &str) -> String {
    sql.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn legacy_database(path: &std::path::Path) {
    let conn = Connection::open(path).expect("create legacy database");
    conn.execute_batch(&format!(
        "{LEGACY_META};\n{LEGACY_RECORDS};\n\
         CREATE INDEX IF NOT EXISTS idx_records_kind ON records (kind);\n\
         CREATE INDEX IF NOT EXISTS idx_records_status ON records (status);\n\
         CREATE INDEX IF NOT EXISTS idx_records_owner ON records (owner);\n\
         {LEGACY_HISTORY};\n\
         CREATE UNIQUE INDEX IF NOT EXISTS idx_history_recorded_at \
             ON record_history (record_id, recorded_at_ms);\n\
         INSERT OR IGNORE INTO meta (key, value) VALUES ('write_counter', '0');\n\
         PRAGMA user_version = 1;"
    ))
    .expect("seed legacy schema v1");
}

fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("agent")
}

fn ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("timestamp")
}

fn source() -> SourceRef {
    SourceRef::new("rhizoma", None, None).expect("source")
}

fn record(id_raw: &str, content: &str, scope: Scope, owner: &str, at_ms: i64) -> MemoryRecord {
    let at = ts(at_ms);
    let body = SemanticBody::new("concept", format!("definition of {content}"), None).unwrap();
    let mut record = MemoryRecord::new(
        MemoryId::new(id_raw).expect("id"),
        content,
        MemoryKind::Semantic,
        KindBody::Semantic(body),
        scope,
        agent(owner),
        source(),
        at,
    )
    .unwrap();
    record.bi_temporal.record_time = at;
    record.updated_at = at;
    record.validate().unwrap();
    record
}

fn table_names(path: &std::path::Path) -> Vec<String> {
    let conn = Connection::open(path).unwrap();
    let mut statement = conn
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        .unwrap();
    statement
        .query_map([], |row| row.get::<_, String>(0))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

fn table_sql(path: &std::path::Path, table: &str) -> String {
    let conn = Connection::open(path).unwrap();
    conn.query_row(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [table],
        |row| row.get::<_, String>(0),
    )
    .unwrap()
}

#[test]
fn additive_multi_agent_tables_keep_legacy_schema_v1_and_preserve_existing_rows() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("legacy.db");
    legacy_database(&path);
    assert_eq!(
        table_names(&path),
        vec!["meta", "record_history", "records"]
    );
    let legacy_sql: Vec<(String, String)> = ["meta", "records", "record_history"]
        .iter()
        .map(|table| (table.to_string(), normalize(&table_sql(&path, table))))
        .collect();

    let store = Store::open(&path, StoreConfig::default()).unwrap();
    assert_eq!(store.schema_version(), 1);
    assert_eq!(store.schema_version(), rhizoma_storage::SCHEMA_VERSION);
    assert!(store.verify().unwrap().is_clean());
    let tables = table_names(&path);
    for expected in [
        "meta",
        "records",
        "record_history",
        "oplog",
        "conflicts",
        "agents",
        "workspaces",
        "workspace_members",
        "workspace_records",
        "shares",
        "envelope_audit",
    ] {
        assert!(
            tables.contains(&expected.to_string()),
            "missing table {expected}"
        );
    }
    for (table, before) in &legacy_sql {
        assert_eq!(
            normalize(&table_sql(&path, table)),
            *before,
            "schema v1 table `{table}` must remain byte-for-byte unchanged"
        );
    }
    let user_version: i64 = Connection::open(&path)
        .unwrap()
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    assert_eq!(user_version, 1, "additive tables do not bump user_version");

    let scope = Scope::Global;
    store
        .put(&record("rec-1", "first", scope, "agent:a", 1_000))
        .unwrap();
    store.register_agent(&agent("agent:a"), 1_001).unwrap();
    store.create_workspace("ws-1", 1_002).unwrap();
    drop(store);

    let reopened = Store::open(&path, StoreConfig::default()).unwrap();
    assert_eq!(reopened.schema_version(), 1);
    assert_eq!(reopened.agents().unwrap().len(), 1);
    assert_eq!(reopened.workspaces().unwrap().len(), 1);
    assert_eq!(
        reopened
            .get_authorized(&agent("agent:a"), &MemoryId::new("rec-1").unwrap(), None)
            .unwrap()
            .map(|record| record.content),
        Some("first".to_string())
    );
    assert!(reopened.verify().unwrap().is_clean());
}

#[test]
fn agents_and_workspaces_are_validated_idempotent_and_persisted() {
    let dir = tempdir().unwrap();
    let store = Store::open(dir.path().join("ma.db"), StoreConfig::default()).unwrap();

    assert!(store.register_agent(&agent("agent:alice"), 1_000).unwrap());
    assert!(
        !store.register_agent(&agent("agent:alice"), 1_001).unwrap(),
        "registering an existing agent is idempotent"
    );
    assert!(matches!(
        store.register_agent(&agent("agent:bob"), i64::MAX),
        Err(StorageError::InvalidInput(_))
    ));
    store.register_agent(&agent("agent:bob"), 1_002).unwrap();
    let agents = store.agents().unwrap();
    assert_eq!(
        agents.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
        vec!["agent:alice", "agent:bob"]
    );
    assert_eq!(
        store.agent("agent:alice").unwrap().unwrap().created_at_ms,
        1_000
    );
    assert!(store.agent("agent:ghost").unwrap().is_none());

    assert!(store.create_workspace("ws-team", 1_010).unwrap());
    assert!(!store.create_workspace("ws-team", 1_011).unwrap());
    for bad in ["", "  ", "bad\u{0007}name"] {
        assert!(
            matches!(
                store.create_workspace(bad, 1_010),
                Err(StorageError::InvalidInput(_))
            ),
            "workspace id {bad:?} must be refused"
        );
    }
    assert!(store.workspace("ws-team").unwrap().is_some());
    assert!(store.workspace("ws-unknown").unwrap().is_none());

    assert!(
        store
            .add_workspace_member("ws-team", &agent("agent:alice"), 1_020)
            .unwrap()
    );
    assert!(
        !store
            .add_workspace_member("ws-team", &agent("agent:alice"), 1_021)
            .unwrap()
    );
    assert!(
        store
            .add_workspace_member("ws-team", &agent("agent:bob"), 1_022)
            .unwrap()
    );
    assert!(matches!(
        store.add_workspace_member("ws-missing", &agent("agent:alice"), 1_030),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        store.add_workspace_member("ws-team", &agent("agent:ghost"), 1_030),
        Err(StorageError::InvalidInput(_))
    ));
    assert_eq!(
        store.workspace_members("ws-team").unwrap(),
        vec!["agent:alice".to_string(), "agent:bob".to_string()]
    );

    store
        .put(&record(
            "rec-shared",
            "team note",
            Scope::shared(vec![agent("agent:alice"), agent("agent:bob")]).unwrap(),
            "agent:alice",
            2_000,
        ))
        .unwrap();
    assert!(
        store
            .assign_record_to_workspace("ws-team", "rec-shared", 2_010)
            .unwrap()
    );
    assert!(
        !store
            .assign_record_to_workspace("ws-team", "rec-shared", 2_011)
            .unwrap()
    );
    assert!(matches!(
        store.assign_record_to_workspace("ws-team", "rec-missing", 2_012),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        store.assign_record_to_workspace("ws-missing", "rec-shared", 2_012),
        Err(StorageError::InvalidInput(_))
    ));
    assert_eq!(
        store.workspace_records("ws-team").unwrap(),
        vec!["rec-shared"]
    );
    assert!(
        store
            .workspaces()
            .unwrap()
            .iter()
            .any(|row| row.id == "ws-team")
    );
}

#[test]
fn share_grants_are_explicit_idempotent_and_authorized() {
    let dir = tempdir().unwrap();
    let store = Store::open(dir.path().join("shares.db"), StoreConfig::default()).unwrap();
    let alice = agent("agent:alice");
    let bob = agent("agent:bob");
    let carol = agent("agent:carol");
    for (name, at) in [
        ("agent:alice", 1_000),
        ("agent:bob", 1_001),
        ("agent:carol", 1_002),
    ] {
        store.register_agent(&agent(name), at).unwrap();
    }
    store
        .put(&record(
            "rec-private",
            "alice secret",
            Scope::Private(alice.clone()),
            "agent:alice",
            2_000,
        ))
        .unwrap();

    // A share grant needs a known record, known grantee and a Share-permitted actor.
    assert!(matches!(
        store.grant_share("rec-missing", &bob, SharePermission::Read, &alice, 2_100),
        Err(AccessError::Denied { .. }) | Err(AccessError::Storage(StorageError::InvalidInput(_)))
    ));
    assert!(matches!(
        store.grant_share(
            "rec-private",
            &agent("agent:ghost"),
            SharePermission::Read,
            &alice,
            2_100
        ),
        Err(AccessError::Storage(StorageError::InvalidInput(_)))
    ));
    assert!(matches!(
        store.grant_share(
            "rec-private",
            &bob,
            SharePermission::Read,
            &agent("agent:ghost"),
            2_100
        ),
        Err(AccessError::Storage(StorageError::InvalidInput(_)))
    ));
    let denied = store
        .grant_share("rec-private", &bob, SharePermission::Read, &carol, 2_101)
        .expect_err("a stranger may not share a private record");
    assert!(
        matches!(
            denied,
            AccessError::Denied {
                action: "share",
                ..
            }
        ),
        "unexpected error: {denied:?}"
    );
    assert!(store.shares(None).unwrap().is_empty());

    assert!(
        store
            .grant_share("rec-private", &bob, SharePermission::Read, &alice, 2_110)
            .unwrap()
    );
    assert!(
        !store
            .grant_share("rec-private", &bob, SharePermission::Read, &alice, 2_111)
            .unwrap(),
        "granting the same grant twice is idempotent"
    );
    let shares = store.shares(Some("rec-private")).unwrap();
    assert_eq!(shares.len(), 1);
    assert_eq!(shares[0].grantee, "agent:bob");
    assert_eq!(shares[0].permission, "read");
    assert_eq!(shares[0].granted_by, "agent:alice");
    assert_eq!(shares[0].granted_at_ms, 2_110);
    assert!(SharePermission::parse("owner").is_none());
    assert_eq!(
        SharePermission::parse("admin"),
        Some(SharePermission::Admin)
    );

    // A grantee without Share permission cannot revoke; the owner can.
    let denied = store
        .revoke_share("rec-private", &bob, SharePermission::Read, &bob)
        .expect_err("a read grantee may not revoke grants");
    assert!(matches!(
        denied,
        AccessError::Denied {
            action: "share",
            ..
        }
    ));
    assert!(
        store
            .revoke_share("rec-private", &bob, SharePermission::Read, &alice)
            .unwrap()
    );
    assert!(
        !store
            .revoke_share("rec-private", &bob, SharePermission::Read, &alice)
            .unwrap()
    );
    assert!(store.shares(Some("rec-private")).unwrap().is_empty());
}

#[test]
fn two_agents_private_in_the_same_workspace_stay_isolated_until_an_explicit_share() {
    let dir = tempdir().unwrap();
    let store = Store::open(dir.path().join("workspace.db"), StoreConfig::default()).unwrap();
    let alice = agent("agent:alice");
    let bob = agent("agent:bob");
    store.register_agent(&alice, 1_000).unwrap();
    store.register_agent(&bob, 1_001).unwrap();
    store.create_workspace("ws-team", 1_010).unwrap();
    store
        .add_workspace_member("ws-team", &alice, 1_011)
        .unwrap();
    store.add_workspace_member("ws-team", &bob, 1_012).unwrap();

    let alice_record = record(
        "rec-alice",
        "alice private note",
        Scope::Private(alice.clone()),
        "agent:alice",
        2_000,
    );
    let bob_record = record(
        "rec-bob",
        "bob private note",
        Scope::Private(bob.clone()),
        "agent:bob",
        2_001,
    );
    store
        .put_authorized(&alice, &alice_record, ScopeAction::Write)
        .unwrap();
    store
        .put_authorized(&bob, &bob_record, ScopeAction::Write)
        .unwrap();
    store
        .assign_record_to_workspace("ws-team", "rec-alice", 2_010)
        .unwrap();
    store
        .assign_record_to_workspace("ws-team", "rec-bob", 2_011)
        .unwrap();

    // Both agents share one workspace, yet each sees only its own private record.
    let alice_visible = store
        .list_authorized(&alice, &rhizoma_domain::RecordQuery::default())
        .unwrap();
    assert_eq!(
        alice_visible
            .iter()
            .map(|record| record.id.as_str())
            .collect::<Vec<_>>(),
        vec!["rec-alice"]
    );
    let bob_visible = store
        .list_authorized(&bob, &rhizoma_domain::RecordQuery::default())
        .unwrap();
    assert_eq!(
        bob_visible
            .iter()
            .map(|record| record.id.as_str())
            .collect::<Vec<_>>(),
        vec!["rec-bob"]
    );
    assert!(
        store
            .get_authorized(&bob, &MemoryId::new("rec-alice").unwrap(), None)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        store.put_authorized(
            &bob,
            &record(
                "rec-alice",
                "tampered",
                Scope::Private(alice.clone()),
                "agent:alice",
                2_100
            ),
            ScopeAction::Write
        ),
        Err(AccessError::Denied { .. })
    ));
    assert!(matches!(
        store.delete_authorized(&bob, &MemoryId::new("rec-alice").unwrap(), ts(2_200)),
        Err(AccessError::Denied {
            action: "admin",
            ..
        })
    ));

    // An explicit share is the only way across: grant read to bob.
    store
        .grant_share("rec-alice", &bob, SharePermission::Read, &alice, 2_300)
        .unwrap();
    let now_visible = store
        .get_authorized(&bob, &MemoryId::new("rec-alice").unwrap(), None)
        .unwrap()
        .expect("the explicit share makes the record readable");
    assert_eq!(now_visible.content, "alice private note");
    let bob_ids: Vec<String> = store
        .list_authorized(&bob, &rhizoma_domain::RecordQuery::default())
        .unwrap()
        .into_iter()
        .map(|record| record.id.as_str().to_string())
        .collect();
    assert_eq!(bob_ids, vec!["rec-alice", "rec-bob"]);
    // A read grant does not authorize writing.
    assert!(matches!(
        store.put_authorized(
            &bob,
            &record(
                "rec-alice",
                "bob edit",
                Scope::Private(alice.clone()),
                "agent:alice",
                2_400
            ),
            ScopeAction::Write
        ),
        Err(AccessError::Denied {
            action: "write",
            ..
        })
    ));
    // The stored record is untouched by every refused write.
    let stored = store
        .get(&MemoryId::new("rec-alice").unwrap(), None)
        .unwrap()
        .unwrap();
    assert_eq!(stored.content, "alice private note");
}

#[test]
fn records_keep_every_contribution_attributable() {
    let dir = tempdir().unwrap();
    let store = Store::open(dir.path().join("provenance.db"), StoreConfig::default()).unwrap();
    let alice = agent("agent:alice");
    let bob = agent("agent:bob");
    store.register_agent(&alice, 1_000).unwrap();
    store.register_agent(&bob, 1_001).unwrap();

    let mut first = record(
        "rec-prov",
        "attributed note",
        Scope::shared(vec![alice.clone(), bob.clone()]).unwrap(),
        "agent:alice",
        2_000,
    );
    first.provenance = Provenance::new(source()).with_contribution(Contribution::new(
        alice.clone(),
        ts(2_000),
        OpKind::Create,
        Some(source()),
    ));
    store
        .put_authorized(&alice, &first, ScopeAction::Write)
        .unwrap();

    let mut second = first.clone();
    second.content = "attributed note v2".to_string();
    second.bi_temporal.record_time = ts(3_000);
    second.updated_at = ts(3_000);
    second.provenance = second
        .provenance
        .clone()
        .with_contribution(Contribution::new(
            bob.clone(),
            ts(3_000),
            OpKind::Update,
            Some(source()),
        ));
    store
        .put_authorized(&bob, &second, ScopeAction::Write)
        .unwrap();

    let stored = store
        .get_authorized(&bob, &MemoryId::new("rec-prov").unwrap(), None)
        .unwrap()
        .unwrap();
    assert_eq!(stored.provenance.contributions.len(), 2);
    assert_eq!(stored.provenance.contributions[0].actor, alice);
    assert_eq!(stored.provenance.contributions[0].operation, OpKind::Create);
    assert_eq!(stored.provenance.contributions[1].actor, bob);
    assert_eq!(stored.provenance.contributions[1].operation, OpKind::Update);
    // The previous version is kept in the append-only history.
    let as_of = store
        .get(&MemoryId::new("rec-prov").unwrap(), Some(2_500))
        .unwrap()
        .unwrap();
    assert_eq!(as_of.content, "attributed note");
}

#[test]
fn envelope_audit_rows_are_append_only_idempotent_and_persisted() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("envelope.db");
    let store = Store::open(&path, StoreConfig::default()).unwrap();
    let row = EnvelopeAuditRow {
        audit_id: "env:0001".to_string(),
        sender: "agent:alice".to_string(),
        receiver: "agent:bob".to_string(),
        action: "share".to_string(),
        payload_json: "{\"record_id\":\"rec-1\"}".to_string(),
        provenance_json: "{\"source\":{},\"contributions\":[]}".to_string(),
        created_at_ms: 1_500,
    };
    assert!(store.record_envelope_audit(&row).unwrap());
    assert!(
        !store.record_envelope_audit(&row).unwrap(),
        "the same audit row is idempotent"
    );
    let mut other = row.clone();
    other.receiver = "agent:carol".to_string();
    assert!(matches!(
        store.record_envelope_audit(&other),
        Err(StorageError::Conflict(_))
    ));
    assert!(matches!(
        store.record_envelope_audit(&EnvelopeAuditRow {
            audit_id: " ".to_string(),
            ..row.clone()
        }),
        Err(StorageError::InvalidInput(_))
    ));
    assert!(matches!(
        store.record_envelope_audit(&EnvelopeAuditRow {
            payload_json: "not-json".to_string(),
            ..row.clone()
        }),
        Err(StorageError::InvalidInput(_))
    ));
    assert_eq!(store.envelope_audits().unwrap().len(), 1);
    assert_eq!(
        store.envelope_audit("env:0001").unwrap().unwrap().receiver,
        "agent:bob"
    );
    assert!(store.envelope_audit("env:missing").unwrap().is_none());
    drop(store);

    let reopened = Store::open(&path, StoreConfig::default()).unwrap();
    assert_eq!(reopened.envelope_audits().unwrap(), vec![row]);
    assert!(reopened.verify().unwrap().is_clean());
}

/// The isolation matrix: visibility x granted permission x operation.
///
/// One agent (owner) creates a record `R` in the given visibility; a second
/// agent (actor) holds an explicit share grant of the given permission on `R`
/// (or none). Every operation is attempted by the actor through the storage
/// query layer and must either succeed with its observable effect or be denied
/// with the closed action name, leaving stored data untouched.
#[test]
fn isolation_matrix_covers_every_visibility_permission_and_operation() {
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

    // Baseline scope predicate of the non-owner actor.
    let baseline = |visibility: Visibility, op: Op| match (visibility, op) {
        (Visibility::Private, _) => false,
        (Visibility::Shared, Op::Read | Op::Update | Op::Create) => true,
        (Visibility::Shared, Op::Delete | Op::Share) => false,
        (Visibility::Global, Op::Read | Op::Update | Op::Share | Op::Create) => true,
        (Visibility::Global, Op::Delete) => false,
    };

    let dir = tempdir().unwrap();
    let store = Store::open(dir.path().join("matrix.db"), StoreConfig::default()).unwrap();
    let mut cells = 0_usize;
    let mut allowed_cells = 0_usize;
    let mut denied_cells = 0_usize;

    for (visibility, vis_name) in visibilities {
        for grant in grants {
            let grant_name = grant.map_or("none", |p| p.as_str());
            for op in Op::ALL {
                cells += 1;
                let tag = format!("{vis_name}-{grant_name}-{}", op.name());
                let owner = agent(&format!("agent:owner-{tag}"));
                let actor = agent(&format!("agent:actor-{tag}"));
                let third = agent(&format!("agent:third-{tag}"));
                store.register_agent(&owner, 1_000).unwrap();
                store.register_agent(&actor, 1_001).unwrap();
                store.register_agent(&third, 1_002).unwrap();
                store.create_workspace(&format!("ws-{tag}"), 1_003).unwrap();
                store
                    .add_workspace_member(&format!("ws-{tag}"), &owner, 1_004)
                    .unwrap();
                store
                    .add_workspace_member(&format!("ws-{tag}"), &actor, 1_005)
                    .unwrap();

                let scope = match visibility {
                    Visibility::Private => Scope::Private(owner.clone()),
                    Visibility::Shared => {
                        Scope::shared(vec![owner.clone(), actor.clone()]).unwrap()
                    }
                    Visibility::Global => Scope::Global,
                };
                let record_id = format!("rec-{tag}");
                let original = record(
                    &record_id,
                    &format!("content for {tag}"),
                    scope.clone(),
                    owner.as_str(),
                    2_000,
                );
                store
                    .put_authorized(&owner, &original, ScopeAction::Write)
                    .unwrap();
                store
                    .assign_record_to_workspace(&format!("ws-{tag}"), &record_id, 2_010)
                    .unwrap();
                if let Some(permission) = grant {
                    store
                        .grant_share(&record_id, &actor, permission, &owner, 2_100)
                        .unwrap();
                }

                let expected_allowed = match op {
                    // Creating a brand-new record is judged on that record's own
                    // scope (the actor's own record), never on a grant over R.
                    Op::Create => true,
                    _ => {
                        baseline(visibility, op)
                            || grant.is_some_and(|permission| {
                                op.required()
                                    .is_some_and(|action| permission.covers(action))
                            })
                    }
                };

                let id = MemoryId::new(&record_id).unwrap();
                let version_before = store.record_version(&id).unwrap();
                let shares_before = store.shares(Some(&record_id)).unwrap().len();
                let fingerprint_before = store.content_fingerprint();

                match op {
                    Op::Create => {
                        let new_id = format!("new-{tag}");
                        let new_scope = match visibility {
                            Visibility::Private => Scope::Private(actor.clone()),
                            Visibility::Shared => {
                                Scope::shared(vec![owner.clone(), actor.clone()]).unwrap()
                            }
                            Visibility::Global => Scope::Global,
                        };
                        let created = record(
                            &new_id,
                            &format!("created by actor for {tag}"),
                            new_scope,
                            actor.as_str(),
                            3_000,
                        );
                        store
                            .put_authorized(&actor, &created, ScopeAction::Write)
                            .unwrap_or_else(|error| {
                                panic!("create must be allowed for {tag}: {error:?}")
                            });
                        let stored = store
                            .get_authorized(&actor, &MemoryId::new(&new_id).unwrap(), None)
                            .unwrap()
                            .expect("the creator reads its own record");
                        assert_eq!(stored.owner, actor);
                        // The grant over R never widened anything for the new record.
                        if visibility == Visibility::Private {
                            assert!(
                                store
                                    .get_authorized(&owner, &MemoryId::new(&new_id).unwrap(), None)
                                    .unwrap()
                                    .is_none(),
                                "the other agent must not read the actor's private record"
                            );
                        }
                    }
                    Op::Read => {
                        let result = store.get_authorized(&actor, &id, None).unwrap();
                        if expected_allowed {
                            assert!(result.is_some(), "{tag}: read must be allowed");
                            assert_eq!(result.unwrap().content, original.content);
                            allowed_cells += 1;
                        } else {
                            assert!(result.is_none(), "{tag}: read must be denied");
                            assert_eq!(
                                store
                                    .authorize_action(&actor, &record_id, ScopeAction::Read)
                                    .unwrap(),
                                Some(AccessDecision::Denied { action: "read" }),
                                "{tag}"
                            );
                            denied_cells += 1;
                        }
                    }
                    Op::Update => {
                        let mut next = original.clone();
                        next.content = format!("updated for {tag}");
                        next.bi_temporal.record_time = ts(3_000);
                        next.updated_at = ts(3_000);
                        let outcome = store.put_authorized(&actor, &next, ScopeAction::Write);
                        if expected_allowed {
                            outcome.unwrap_or_else(|error| {
                                panic!("{tag}: update must be allowed: {error:?}")
                            });
                            let stored = store.get(&id, None).unwrap().unwrap();
                            assert_eq!(stored.content, format!("updated for {tag}"));
                            assert_eq!(
                                store.record_version(&id).unwrap(),
                                version_before.map(|version| version + 1)
                            );
                            allowed_cells += 1;
                        } else {
                            let error =
                                outcome.expect_err(&format!("{tag}: update must be denied"));
                            assert!(
                                matches!(
                                    error,
                                    AccessError::Denied { action, .. }
                                        if action == op.denied_action()
                                ),
                                "{tag}: unexpected error {error:?}"
                            );
                            let stored = store.get(&id, None).unwrap().unwrap();
                            assert_eq!(stored.content, original.content, "{tag}: no overwrite");
                            assert_eq!(store.record_version(&id).unwrap(), version_before);
                            denied_cells += 1;
                        }
                    }
                    Op::Delete => {
                        let outcome = store.delete_authorized(&actor, &id, ts(3_000));
                        if expected_allowed {
                            assert!(outcome.unwrap(), "{tag}: delete must be allowed");
                            let stored = store.get(&id, None).unwrap().unwrap();
                            assert_eq!(stored.status.as_str(), "purged");
                            allowed_cells += 1;
                        } else {
                            let error =
                                outcome.expect_err(&format!("{tag}: delete must be denied"));
                            assert!(
                                matches!(
                                    error,
                                    AccessError::Denied { action, .. }
                                        if action == op.denied_action()
                                ),
                                "{tag}: unexpected error {error:?}"
                            );
                            let stored = store.get(&id, None).unwrap().unwrap();
                            assert_eq!(stored.status.as_str(), "active", "{tag}: not deleted");
                            assert_eq!(store.record_version(&id).unwrap(), version_before);
                            denied_cells += 1;
                        }
                    }
                    Op::Share => {
                        let grantee = third.clone();
                        let outcome = store.grant_share(
                            &record_id,
                            &grantee,
                            SharePermission::Read,
                            &actor,
                            4_000,
                        );
                        if expected_allowed {
                            assert!(outcome.unwrap(), "{tag}: share must be allowed");
                            assert_eq!(
                                store.shares(Some(&record_id)).unwrap().len(),
                                shares_before + 1
                            );
                            allowed_cells += 1;
                        } else {
                            let error = outcome.expect_err(&format!("{tag}: share must be denied"));
                            assert!(
                                matches!(
                                    error,
                                    AccessError::Denied { action, .. }
                                        if action == op.denied_action()
                                ),
                                "{tag}: unexpected error {error:?}"
                            );
                            assert_eq!(
                                store.shares(Some(&record_id)).unwrap().len(),
                                shares_before,
                                "{tag}: denied share leaves no grant row"
                            );
                            denied_cells += 1;
                        }
                    }
                }
                // A refused operation never bumps the write counter; allowed ones
                // write only through the canonical path.
                if !expected_allowed {
                    assert_eq!(
                        store.content_fingerprint(),
                        fingerprint_before,
                        "{tag}: a denied operation must not write"
                    );
                }
            }
        }
    }
    assert_eq!(cells, 75, "3 visibilities x 5 permissions x 5 operations");
    assert!(allowed_cells > 0 && denied_cells > 0);
    assert!(store.verify().unwrap().is_clean());
}
