use std::collections::BTreeSet;
use std::time::Duration;

use rhizoma_domain::record::{
    EpisodicBody, KindBody, MetamemoryBody, ProceduralBody, ProspectiveBody, RelationalBody,
    SemanticBody, TemporalBody, TemporalState, WorkingBody,
};
use rhizoma_domain::{
    AgentId, BiTemporal, Contribution, DomainError, EntityKey, MemoryId, MemoryKind, MemoryRecord,
    MemoryStatus, OpKind, Provenance, Relation, RelationKind, RetentionClass, RetentionPolicy,
    Scope, SourceRef, Timestamp,
};

fn ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("valid timestamp")
}

fn owner() -> AgentId {
    AgentId::new("agent-a").expect("valid agent")
}

fn entity(raw: &str) -> EntityKey {
    EntityKey::new(raw).expect("valid entity key")
}

/// Valid body for each kind, used to build well-formed records.
fn valid_body(kind: MemoryKind) -> KindBody {
    match kind {
        MemoryKind::Episodic => KindBody::Episodic(
            EpisodicBody::new(
                "session-1",
                vec![owner()],
                vec!["user: hi".to_string()],
                None,
            )
            .expect("valid episodic body"),
        ),
        MemoryKind::Semantic => KindBody::Semantic(
            SemanticBody::new(
                "theme",
                "UI theme preference",
                Some("preferences".to_string()),
            )
            .expect("valid semantic body"),
        ),
        MemoryKind::Procedural => KindBody::Procedural(
            ProceduralBody::new(
                vec!["open settings".to_string()],
                vec!["signed in".to_string()],
                Some("theme applied".to_string()),
            )
            .expect("valid procedural body"),
        ),
        MemoryKind::Temporal => KindBody::Temporal(
            TemporalBody::new(vec![
                TemporalState::new("light", Some(ts(10)), Some(ts(20))),
                TemporalState::new("dark", Some(ts(20)), None),
            ])
            .expect("valid temporal body"),
        ),
        MemoryKind::Prospective => KindBody::Prospective(
            ProspectiveBody::new("pending", Some(ts(500)), None, None)
                .expect("valid prospective body"),
        ),
        MemoryKind::Working => KindBody::Working(
            WorkingBody::new("session-1", 30_000, 2_048).expect("valid working body"),
        ),
        MemoryKind::Relational => KindBody::Relational(
            RelationalBody::new(
                (entity("person:ada"), entity("project:rhizoma")),
                RelationKind::InProject,
            )
            .expect("valid relational body"),
        ),
        MemoryKind::Metamemory => KindBody::Metamemory(
            MetamemoryBody::new(
                vec!["rust".to_string()],
                vec!["swift".to_string()],
                Some(0.05),
                Vec::new(),
            )
            .expect("valid metamemory body"),
        ),
    }
}

fn record_with(kind: MemoryKind, body: KindBody) -> Result<MemoryRecord, DomainError> {
    MemoryRecord::new(
        MemoryId::new("mem-1").expect("valid id"),
        "canonical content",
        kind,
        body,
        Scope::Private(owner()),
        owner(),
        source(),
        ts(100),
    )
}

fn base_record() -> MemoryRecord {
    record_with(MemoryKind::Semantic, valid_body(MemoryKind::Semantic)).expect("valid record")
}

fn source() -> SourceRef {
    SourceRef::new("local", None, None).expect("valid source")
}

#[test]
fn new_record_has_documented_defaults_and_validates() {
    let record = base_record();
    assert_eq!(record.confidence, 1.0);
    assert_eq!(record.importance, 0.5);
    assert_eq!(record.status, MemoryStatus::Active);
    assert_eq!(record.created_at, ts(100));
    assert_eq!(record.updated_at, ts(100));
    assert_eq!(record.bi_temporal, BiTemporal::new(ts(100)));
    assert!(record.tags.is_empty());
    assert!(record.entities.is_empty());
    assert!(record.relations.is_empty());
    assert!(record.references.is_empty());
    assert!(record.metadata.is_empty());
    assert_eq!(record.retention_policy, RetentionPolicy::default());
    assert_eq!(record.retention_policy.class, RetentionClass::Canonical);
    assert_eq!(record.provenance.source, source());
    assert!(record.provenance.contributions.is_empty());
    assert_eq!(record.body, valid_body(MemoryKind::Semantic));
    assert_eq!(record.validate(), Ok(()));
}

#[test]
fn rejects_empty_content() {
    for blank in ["", "   ", "\t\n"] {
        let mut record = base_record();
        record.content = blank.to_string();
        assert_eq!(record.validate(), Err(DomainError::EmptyContent));
    }
}

#[test]
fn rejects_out_of_range_or_non_finite_scores() {
    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut record = base_record();
        record.confidence = bad;
        match record.validate() {
            Err(DomainError::InvalidScore { field, .. }) => assert_eq!(field, "confidence"),
            other => panic!("expected confidence score error for {bad}, got {other:?}"),
        }

        let mut record = base_record();
        record.importance = bad;
        match record.validate() {
            Err(DomainError::InvalidScore { field, .. }) => assert_eq!(field, "importance"),
            other => panic!("expected importance score error for {bad}, got {other:?}"),
        }
    }
    for good in [0.0, 0.25, 1.0] {
        let mut record = base_record();
        record.confidence = good;
        record.importance = good;
        assert_eq!(record.validate(), Ok(()));
    }
}

#[test]
fn rejects_updated_at_before_created_at() {
    let mut record = base_record();
    record.updated_at = ts(99);
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidTimeRange(_))
    ));
}

#[test]
fn rejects_record_time_before_created_at() {
    let mut record = base_record();
    record.bi_temporal.record_time = ts(99);
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidTimeRange(_))
    ));
}

#[test]
fn rejects_scope_owner_mismatch() {
    let mut private = base_record();
    private.scope = Scope::Private(AgentId::new("agent-b").expect("valid"));
    assert!(matches!(
        private.validate(),
        Err(DomainError::ScopeDenied { .. })
    ));

    let mut shared = base_record();
    shared.scope = Scope::shared(vec![AgentId::new("agent-b").expect("valid")]).expect("valid");
    assert!(matches!(
        shared.validate(),
        Err(DomainError::ScopeDenied { .. })
    ));

    // owner is a member of the shared scope: valid
    let mut valid_shared = base_record();
    valid_shared.scope = Scope::shared(vec![owner()]).expect("valid");
    assert_eq!(valid_shared.validate(), Ok(()));

    // global scope accepts any owner
    let mut global = base_record();
    global.scope = Scope::Global;
    assert_eq!(global.validate(), Ok(()));
}

#[test]
fn rejects_invalid_tags() {
    let mut empty_tag = base_record();
    empty_tag.tags.insert(String::new());
    assert!(matches!(
        empty_tag.validate(),
        Err(DomainError::InvalidId { kind: "tag", .. })
    ));

    let mut control_tag = base_record();
    control_tag.tags.insert("bad\u{7f}tag".to_string());
    assert!(matches!(
        control_tag.validate(),
        Err(DomainError::InvalidId { kind: "tag", .. })
    ));

    let mut long_tag = base_record();
    long_tag.tags.insert("t".repeat(512));
    assert!(matches!(
        long_tag.validate(),
        Err(DomainError::InvalidId { kind: "tag", .. })
    ));

    let mut good = base_record();
    good.tags = BTreeSet::from(["prefs".to_string(), "ui".to_string()]);
    assert_eq!(good.validate(), Ok(()));
}

#[test]
fn rejects_invalid_relation_weight_and_accepts_a_valid_relation() {
    let target = MemoryId::new("mem-2").expect("valid id");
    let relation = Relation::new(
        MemoryId::new("mem-1").expect("valid"),
        target.clone(),
        RelationKind::Supersedes,
        0.5,
        source(),
    )
    .expect("valid relation");
    assert_eq!(relation.weight, 0.5);

    let err = Relation::new(
        MemoryId::new("mem-1").expect("valid"),
        target.clone(),
        RelationKind::Mentions,
        1.5,
        source(),
    )
    .expect_err("weight above 1 must fail");
    assert!(matches!(
        err,
        DomainError::InvalidScore {
            field: "relation.weight",
            ..
        }
    ));

    let mut record = base_record();
    record.relations.push(relation);
    assert_eq!(record.validate(), Ok(()));

    record.relations[0].weight = f64::NAN;
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidScore {
            field: "relation.weight",
            ..
        })
    ));
}

#[test]
fn rejects_invalid_source_and_metadata_keys() {
    assert!(matches!(
        SourceRef::new("", None, None),
        Err(DomainError::InvalidId { kind: "source", .. })
    ));
    assert!(matches!(
        SourceRef::new("local", Some(String::new()), None),
        Err(DomainError::InvalidId { kind: "store", .. })
    ));
    assert!(matches!(
        SourceRef::new("local", None, Some("".to_string())),
        Err(DomainError::InvalidId {
            kind: "original_key",
            ..
        })
    ));

    let mut record = base_record();
    record.provenance.source = SourceRef {
        system: String::new(),
        store: None,
        original_key: None,
    };
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidId { kind: "source", .. })
    ));

    let mut record = base_record();
    record.provenance.contributions.push(Contribution {
        actor: owner(),
        at: ts(110),
        operation: OpKind::Update,
        source: Some(SourceRef {
            system: String::new(),
            store: None,
            original_key: None,
        }),
    });
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidId { kind: "source", .. })
    ));

    let mut record = base_record();
    record
        .metadata
        .insert(String::new(), serde_json::Value::Bool(true));
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidId {
            kind: "metadata",
            ..
        })
    ));
}

#[test]
fn retention_policy_validates_its_durations() {
    let policy = RetentionPolicy::new(
        RetentionClass::Ephemeral,
        Some(Duration::from_secs(60)),
        Some(Duration::from_secs(30)),
    )
    .expect("valid policy");
    assert_eq!(policy.class, RetentionClass::Ephemeral);

    let err = RetentionPolicy::new(
        RetentionClass::Ephemeral,
        Some(Duration::from_secs(60)),
        Some(Duration::from_secs(120)),
    )
    .expect_err("compress_after beyond ttl must fail");
    assert!(matches!(err, DomainError::InvalidTimeRange(_)));

    let mut record = base_record();
    record.retention_policy = RetentionPolicy {
        class: RetentionClass::Session,
        ttl: Some(Duration::from_secs(10)),
        compress_after: Some(Duration::from_secs(20)),
    };
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidTimeRange(_))
    ));
}

#[test]
fn superseded_and_purged_statuses_require_an_invalidation_instant() {
    for status in [MemoryStatus::Superseded, MemoryStatus::Purged] {
        let mut record = base_record();
        record.status = status;
        assert!(matches!(
            record.validate(),
            Err(DomainError::InvalidInvalidation(_))
        ));

        let invalidated = record.with_invalidation(ts(200)).expect("invalidate");
        assert_eq!(invalidated.status, MemoryStatus::Superseded);
        let mut purged = invalidated.clone();
        purged.status = MemoryStatus::Purged;
        assert_eq!(purged.validate(), Ok(()));
    }
}

#[test]
fn with_invalidation_returns_a_new_superseded_record_without_touching_history() {
    let original = base_record();
    let at = ts(200);
    let invalidated = original.with_invalidation(at).expect("invalidate");

    assert_eq!(invalidated.status, MemoryStatus::Superseded);
    assert_eq!(invalidated.bi_temporal.invalidated_at, Some(at));
    assert_eq!(invalidated.bi_temporal.record_time, ts(100));
    assert_eq!(invalidated.updated_at, at);
    assert_eq!(invalidated.content, original.content);
    assert_eq!(invalidated.id, original.id);
    assert!(!invalidated.is_valid_at(at));
    assert!(invalidated.is_valid_at(ts(150)));

    // the original record is untouched
    assert_eq!(original.status, MemoryStatus::Active);
    assert_eq!(original.bi_temporal.invalidated_at, None);
    assert_eq!(original.updated_at, ts(100));
    assert!(original.is_valid_at(ts(1_000_000)));
}

#[test]
fn with_invalidation_rejects_an_instant_before_record_time() {
    let record = base_record();
    let err = record
        .with_invalidation(ts(99))
        .expect_err("earlier than record time must fail");
    assert!(
        matches!(err, DomainError::InvalidInvalidation(_)),
        "{err:?}"
    );

    let invalidated = record.with_invalidation(ts(150)).expect("invalidate");
    let err = invalidated
        .with_invalidation(ts(200))
        .expect_err("double invalidation must fail");
    assert!(
        matches!(err, DomainError::InvalidInvalidation(_)),
        "{err:?}"
    );
}

#[test]
fn record_serde_roundtrip_preserves_every_field() {
    let mut record = base_record();
    record.tags = BTreeSet::from(["prefs".to_string()]);
    record.entities = BTreeSet::from([EntityKey::new("person:ada").expect("valid")]);
    record.relations = vec![
        Relation::new(
            MemoryId::new("mem-1").expect("valid"),
            MemoryId::new("mem-2").expect("valid"),
            RelationKind::Mentions,
            0.75,
            source(),
        )
        .expect("valid relation"),
    ];
    record.references = vec![MemoryId::new("mem-2").expect("valid")];
    record.metadata.insert(
        "origin".to_string(),
        serde_json::json!({ "store": "local", "row": 3 }),
    );
    record.provenance = Provenance::new(source()).with_contribution(Contribution::new(
        owner(),
        ts(120),
        OpKind::Create,
        Some(source()),
    ));
    record.bi_temporal = record
        .bi_temporal
        .clone()
        .with_validity(Some(ts(90)), Some(ts(900)))
        .expect("valid validity window");

    assert_eq!(record.validate(), Ok(()));
    let json = serde_json::to_string(&record).expect("serialize");
    let back: MemoryRecord = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, record);
    assert_eq!(serde_json::to_string(&back).expect("reserialize"), json);
}

#[test]
fn record_deserialization_rejects_out_of_range_scores() {
    let record = base_record();
    let mut value = serde_json::to_value(&record).expect("serialize");
    value["confidence"] = serde_json::json!(2.0);
    let mut back: MemoryRecord = serde_json::from_value(value).expect("deserialize");
    assert!(matches!(
        back.validate(),
        Err(DomainError::InvalidScore {
            field: "confidence",
            ..
        })
    ));
    back.confidence = 1.0;
    assert_eq!(back.validate(), Ok(()));
}

#[test]
fn every_kind_with_a_valid_body_constructs_validates_and_roundtrips() {
    for kind in MemoryKind::ALL {
        let record = record_with(kind, valid_body(kind)).expect("valid kind and body");
        assert_eq!(record.kind, kind);
        assert_eq!(record.body.kind(), kind);
        assert_eq!(record.validate(), Ok(()));

        let json = serde_json::to_string(&record).expect("serialize");
        let back: MemoryRecord = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, record);
        assert_eq!(back.body, record.body);
        assert_eq!(back.validate(), Ok(()));
        assert_eq!(serde_json::to_string(&back).expect("reserialize"), json);
    }
}

#[test]
fn rejects_kind_body_mismatch_on_both_constructor_and_validate() {
    for kind in MemoryKind::ALL {
        let other = MemoryKind::ALL
            .iter()
            .copied()
            .find(|candidate| *candidate != kind)
            .expect("another kind exists");
        let body = valid_body(other);

        let from_new = record_with(kind, body.clone()).expect_err("mismatched body must fail");
        assert_eq!(
            from_new,
            DomainError::KindBodyMismatch {
                kind: kind.as_str(),
                body: other.as_str(),
            }
        );

        let mut record = record_with(kind, valid_body(kind)).expect("valid record");
        record.body = body;
        assert_eq!(record.validate(), Err(from_new));
    }
}

#[test]
fn constructor_rejects_blank_content() {
    for blank in ["", "   ", "\t\n"] {
        let err = MemoryRecord::new(
            MemoryId::new("mem-1").expect("valid id"),
            blank,
            MemoryKind::Semantic,
            valid_body(MemoryKind::Semantic),
            Scope::Private(owner()),
            owner(),
            source(),
            ts(100),
        )
        .expect_err("blank content must be rejected by the constructor");
        assert_eq!(err, DomainError::EmptyContent);
    }
}

#[test]
fn prospective_requires_a_due_instant_or_a_trigger() {
    let missing = ProspectiveBody::new("pending", None, None, None)
        .expect_err("no due_at and no trigger must fail");
    assert!(matches!(
        missing,
        DomainError::InvalidKindBody {
            kind: "prospective",
            ..
        }
    ));
    assert!(matches!(
        ProspectiveBody::new("pending", None, Some("   ".to_string()), None),
        Err(DomainError::InvalidKindBody {
            kind: "prospective",
            ..
        })
    ));

    let by_time = ProspectiveBody::new("pending", Some(ts(500)), None, None)
        .expect("due_at alone is a valid bound");
    assert!(record_with(MemoryKind::Prospective, KindBody::Prospective(by_time)).is_ok());

    let by_trigger =
        ProspectiveBody::new("pending", None, Some("when tests pass".to_string()), None)
            .expect("trigger alone is a valid bound");
    assert!(record_with(MemoryKind::Prospective, KindBody::Prospective(by_trigger)).is_ok());

    // a deserialized record with an unbounded prospective body is rejected too
    let mut record = record_with(MemoryKind::Prospective, valid_body(MemoryKind::Prospective))
        .expect("valid record");
    record.body = KindBody::Prospective(ProspectiveBody {
        kind_version: 1,
        status: "pending".to_string(),
        due_at: None,
        trigger: None,
        completed_at: None,
    });
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidKindBody {
            kind: "prospective",
            ..
        })
    ));
}

#[test]
fn temporal_requires_at_least_one_state_with_ordered_windows() {
    let empty = TemporalBody::new(Vec::new()).expect_err("no state must fail");
    assert!(matches!(
        empty,
        DomainError::InvalidKindBody {
            kind: "temporal",
            ..
        }
    ));

    let inverted = TemporalBody::new(vec![TemporalState::new(
        "light",
        Some(ts(20)),
        Some(ts(10)),
    )])
    .expect_err("inverted window must fail");
    assert!(matches!(inverted, DomainError::InvalidTimeRange(_)));

    let blank = TemporalBody::new(vec![TemporalState::new("  ", None, None)])
        .expect_err("blank state value must fail");
    assert!(matches!(
        blank,
        DomainError::InvalidKindBody {
            kind: "temporal",
            ..
        }
    ));

    let one_state = TemporalBody::new(vec![TemporalState::new("light", Some(ts(10)), None)])
        .expect("a single state is enough");
    assert!(record_with(MemoryKind::Temporal, KindBody::Temporal(one_state)).is_ok());
}

#[test]
fn working_requires_an_owner_session_and_a_positive_ttl() {
    let no_session = WorkingBody::new("", 30_000, 0).expect_err("blank owner_session must fail");
    assert!(matches!(
        no_session,
        DomainError::InvalidKindBody {
            kind: "working",
            ..
        }
    ));

    let blank_session = WorkingBody::new("   ", 30_000, 0).expect_err("blank session must fail");
    assert!(matches!(
        blank_session,
        DomainError::InvalidKindBody {
            kind: "working",
            ..
        }
    ));

    let zero_ttl = WorkingBody::new("session-1", 0, 1_024).expect_err("zero ttl must fail");
    assert!(matches!(
        zero_ttl,
        DomainError::InvalidKindBody {
            kind: "working",
            ..
        }
    ));

    let valid = WorkingBody::new("session-1", 1, 0).expect("ttl 1 and empty budget are allowed");
    assert!(record_with(MemoryKind::Working, KindBody::Working(valid)).is_ok());

    // the same invariant is enforced on the serde/validate path
    let mut record =
        record_with(MemoryKind::Working, valid_body(MemoryKind::Working)).expect("valid record");
    record.body = KindBody::Working(WorkingBody {
        kind_version: 1,
        owner_session: "session-1".to_string(),
        ttl_ms: 0,
        token_budget: 10,
    });
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidKindBody {
            kind: "working",
            ..
        })
    ));
}

#[test]
fn relational_requires_two_distinct_endpoints() {
    let same = entity("person:ada");
    let err = RelationalBody::new((same.clone(), same), RelationKind::Mentions)
        .expect_err("degenerate self-relation must fail");
    assert!(matches!(
        err,
        DomainError::InvalidKindBody {
            kind: "relational",
            ..
        }
    ));

    let pair = (entity("person:ada"), entity("project:rhizoma"));
    let body = RelationalBody::new(pair.clone(), RelationKind::InProject).expect("valid body");
    assert_eq!(body.endpoints, pair);

    let mut record =
        record_with(MemoryKind::Relational, KindBody::Relational(body)).expect("valid record");
    record.body = KindBody::Relational(RelationalBody {
        kind_version: 1,
        endpoints: (entity("person:ada"), entity("person:ada")),
        relation_kind: RelationKind::Mentions,
    });
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidKindBody {
            kind: "relational",
            ..
        })
    ));
}

#[test]
fn metamemory_rejects_user_fact_claims_and_unbounded_calibration() {
    let with_claims = MetamemoryBody::new(
        vec!["rust".to_string()],
        Vec::new(),
        None,
        vec!["Ada prefers dark mode".to_string()],
    )
    .expect_err("metamemory must not carry subject claims");
    assert!(matches!(
        with_claims,
        DomainError::InvalidKindBody {
            kind: "metamemory",
            ..
        }
    ));

    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        let err = MetamemoryBody::new(Vec::new(), Vec::new(), Some(bad), Vec::new())
            .expect_err("calibration_ece must stay within [0, 1]");
        assert!(matches!(
            err,
            DomainError::InvalidScore {
                field: "calibration_ece",
                ..
            }
        ));
    }

    let valid = MetamemoryBody::new(
        vec!["rust".to_string()],
        vec!["swift".to_string()],
        Some(0.0),
        Vec::new(),
    )
    .expect("valid metamemory body");
    assert!(record_with(MemoryKind::Metamemory, KindBody::Metamemory(valid)).is_ok());

    let mut record = record_with(MemoryKind::Metamemory, valid_body(MemoryKind::Metamemory))
        .expect("valid record");
    record.body = KindBody::Metamemory(MetamemoryBody {
        kind_version: 1,
        known: Vec::new(),
        unknown: Vec::new(),
        calibration_ece: None,
        claims: vec!["Ada prefers dark mode".to_string()],
    });
    assert!(matches!(
        record.validate(),
        Err(DomainError::InvalidKindBody {
            kind: "metamemory",
            ..
        })
    ));
}

#[test]
fn episodic_semantic_and_procedural_bodies_require_their_minimal_fields() {
    assert!(matches!(
        EpisodicBody::new("  ", Vec::new(), Vec::new(), None),
        Err(DomainError::InvalidKindBody {
            kind: "episodic",
            ..
        })
    ));

    assert!(matches!(
        SemanticBody::new("", "a definition", None),
        Err(DomainError::InvalidKindBody {
            kind: "semantic",
            ..
        })
    ));
    assert!(matches!(
        SemanticBody::new("concept", "   ", None),
        Err(DomainError::InvalidKindBody {
            kind: "semantic",
            ..
        })
    ));

    assert!(matches!(
        ProceduralBody::new(Vec::new(), Vec::new(), None),
        Err(DomainError::InvalidKindBody {
            kind: "procedural",
            ..
        })
    ));
    assert!(matches!(
        ProceduralBody::new(vec![" ".to_string()], Vec::new(), None),
        Err(DomainError::InvalidKindBody {
            kind: "procedural",
            ..
        })
    ));

    assert!(SemanticBody::new("concept", "definition", None).is_ok());
    assert!(EpisodicBody::new("session-1", Vec::new(), Vec::new(), None).is_ok());
    assert!(ProceduralBody::new(vec!["step".to_string()], Vec::new(), None).is_ok());
}

#[test]
fn body_kind_version_must_equal_the_current_schema_version() {
    let base = SemanticBody::new("concept", "definition", None).expect("valid body");
    for version in [0, 2, u32::MAX] {
        let mut body = base.clone();
        body.kind_version = version;
        let err = body
            .validate()
            .expect_err("unsupported body version must fail");
        assert!(matches!(
            err,
            DomainError::InvalidKindBody {
                kind: "semantic",
                ..
            }
        ));

        let mut record = base_record();
        record.body = KindBody::Semantic(body);
        assert!(matches!(
            record.validate(),
            Err(DomainError::InvalidKindBody {
                kind: "semantic",
                ..
            })
        ));
    }
    assert_eq!(rhizoma_domain::record::KIND_BODY_VERSION, 1);
    assert_eq!(base.kind_version, rhizoma_domain::record::KIND_BODY_VERSION);
}

#[test]
fn with_invalidation_preserves_body_and_provenance_for_every_kind() {
    for kind in MemoryKind::ALL {
        let mut original = record_with(kind, valid_body(kind)).expect("valid record");
        original.provenance = Provenance::new(source()).with_contribution(Contribution::new(
            owner(),
            ts(120),
            OpKind::Create,
            Some(source()),
        ));
        let invalidated = original.with_invalidation(ts(200)).expect("invalidate");
        assert_eq!(invalidated.body, original.body);
        assert_eq!(invalidated.provenance, original.provenance);
        assert_eq!(invalidated.kind, original.kind);
        assert_eq!(invalidated.validate(), Ok(()));
    }
}
