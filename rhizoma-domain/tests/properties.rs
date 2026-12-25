use std::time::Duration;

use proptest::prelude::*;
use rhizoma_domain::record::{
    EpisodicBody, KindBody, MetamemoryBody, ProceduralBody, ProspectiveBody, RelationalBody,
    SemanticBody, TemporalBody, TemporalState, WorkingBody,
};
use rhizoma_domain::{
    AgentId, BiTemporal, Contribution, DomainError, EntityKey, MemoryId, MemoryKind, MemoryRecord,
    MemoryStatus, OpKind, Provenance, RelationKind, RetentionClass, RetentionPolicy, Scope,
    SourceRef, Timestamp,
};

fn memory_id() -> impl Strategy<Value = MemoryId> {
    "[A-Za-z0-9_-]{1,40}".prop_map(|raw| MemoryId::new(raw).expect("generated id is valid"))
}

fn agent_id() -> impl Strategy<Value = AgentId> {
    "[a-z0-9_-]{1,20}".prop_map(|raw| AgentId::new(raw).expect("generated agent id is valid"))
}

fn entity_key() -> impl Strategy<Value = EntityKey> {
    "[A-Za-z0-9:_-]{1,40}"
        .prop_map(|raw| EntityKey::new(raw).expect("generated entity key is valid"))
}

fn content() -> impl Strategy<Value = String> {
    "[A-Za-z0-9][A-Za-z0-9 .,:;!?-]{0,60}".prop_map(|raw| raw.trim_end().to_string())
}

fn non_blank_text() -> impl Strategy<Value = String> {
    "[A-Za-z0-9][A-Za-z0-9 .,:;!?-]{0,30}".prop_map(|raw| raw.trim_end().to_string())
}

fn fixed_id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("literal id is valid")
}

fn fixed_agent() -> AgentId {
    AgentId::new("agent-a").expect("literal agent is valid")
}

fn fixed_source() -> SourceRef {
    SourceRef::new("local", None, None).expect("literal source is valid")
}

fn fixed_ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("literal timestamp is in range")
}

fn relation_kind() -> impl Strategy<Value = RelationKind> {
    prop::sample::select(RelationKind::ALL.to_vec())
}

fn temporal_state() -> impl Strategy<Value = TemporalState> {
    (
        non_blank_text(),
        prop::option::of(timestamp()),
        prop::option::of(timestamp()),
    )
        .prop_map(|(value, from, until)| {
            let (from, until) = match (from, until) {
                (Some(first), Some(second)) if first > second => (Some(second), Some(first)),
                other => other,
            };
            TemporalState::new(value, from, until)
        })
}

/// Every kind paired with a body that satisfies all of its own invariants.
fn kind_and_body() -> impl Strategy<Value = (MemoryKind, KindBody)> {
    prop_oneof![
        (
            non_blank_text(),
            prop::collection::vec(agent_id(), 0..3),
            prop::collection::vec(non_blank_text(), 0..3),
            prop::option::of(non_blank_text()),
        )
            .prop_map(|(session_id, participants, turns, derived_gist)| (
                MemoryKind::Episodic,
                KindBody::Episodic(
                    EpisodicBody::new(session_id, participants, turns, derived_gist)
                        .expect("generated episodic body is valid")
                ),
            )),
        (
            non_blank_text(),
            non_blank_text(),
            prop::option::of(non_blank_text()),
        )
            .prop_map(|(concept, definition, domain)| (
                MemoryKind::Semantic,
                KindBody::Semantic(
                    SemanticBody::new(concept, definition, domain)
                        .expect("generated semantic body is valid")
                ),
            )),
        (
            prop::collection::vec(non_blank_text(), 1..4),
            prop::collection::vec(non_blank_text(), 0..3),
            prop::option::of(non_blank_text()),
        )
            .prop_map(|(steps, preconditions, expected_outcome)| (
                MemoryKind::Procedural,
                KindBody::Procedural(
                    ProceduralBody::new(steps, preconditions, expected_outcome)
                        .expect("generated procedural body is valid")
                ),
            )),
        prop::collection::vec(temporal_state(), 1..4).prop_map(|states| (
            MemoryKind::Temporal,
            KindBody::Temporal(
                TemporalBody::new(states).expect("generated temporal body is valid")
            ),
        )),
        (
            non_blank_text(),
            prop::option::of(timestamp()),
            prop::option::of(non_blank_text()),
            prop::option::of(timestamp()),
        )
            .prop_map(|(status, due_at, trigger, completed_at)| {
                let trigger = if due_at.is_none() && trigger.is_none() {
                    Some("when tests pass".to_string())
                } else {
                    trigger
                };
                (
                    MemoryKind::Prospective,
                    KindBody::Prospective(
                        ProspectiveBody::new(status, due_at, trigger, completed_at)
                            .expect("generated prospective body is valid"),
                    ),
                )
            }),
        (non_blank_text(), 1u64..100_000).prop_map(|(owner_session, ttl_ms)| (
            MemoryKind::Working,
            KindBody::Working(
                WorkingBody::new(owner_session, ttl_ms, 1_024)
                    .expect("generated working body is valid")
            ),
        )),
        (entity_key(), entity_key(), relation_kind()).prop_filter_map(
            "distinct endpoints",
            |(from, to, kind)| {
                if from == to {
                    None
                } else {
                    Some((
                        MemoryKind::Relational,
                        KindBody::Relational(
                            RelationalBody::new((from, to), kind)
                                .expect("generated relational body is valid"),
                        ),
                    ))
                }
            }
        ),
        (
            prop::collection::vec(non_blank_text(), 0..3),
            prop::collection::vec(non_blank_text(), 0..3),
            prop::option::of(score()),
        )
            .prop_map(|(known, unknown, calibration_ece)| (
                MemoryKind::Metamemory,
                KindBody::Metamemory(
                    MetamemoryBody::new(known, unknown, calibration_ece, Vec::new())
                        .expect("generated metamemory body is valid")
                ),
            )),
    ]
}

/// Valid body for a given kind (used as a template before mutating a record).
fn valid_body(kind: MemoryKind) -> KindBody {
    match kind {
        MemoryKind::Episodic => KindBody::Episodic(
            EpisodicBody::new("session-1", vec![fixed_agent()], Vec::new(), None)
                .expect("valid episodic body"),
        ),
        MemoryKind::Semantic => KindBody::Semantic(
            SemanticBody::new("concept", "definition", None).expect("valid semantic body"),
        ),
        MemoryKind::Procedural => KindBody::Procedural(
            ProceduralBody::new(vec!["step".to_string()], Vec::new(), None)
                .expect("valid procedural body"),
        ),
        MemoryKind::Temporal => KindBody::Temporal(
            TemporalBody::new(vec![TemporalState::new("state", None, None)])
                .expect("valid temporal body"),
        ),
        MemoryKind::Prospective => KindBody::Prospective(
            ProspectiveBody::new("pending", Some(fixed_ts(500)), None, None)
                .expect("valid prospective body"),
        ),
        MemoryKind::Working => KindBody::Working(
            WorkingBody::new("session-1", 30_000, 1_024).expect("valid working body"),
        ),
        MemoryKind::Relational => KindBody::Relational(
            RelationalBody::new(
                (
                    EntityKey::new("person:ada").expect("valid key"),
                    EntityKey::new("project:rhizoma").expect("valid key"),
                ),
                RelationKind::InProject,
            )
            .expect("valid relational body"),
        ),
        MemoryKind::Metamemory => KindBody::Metamemory(
            MetamemoryBody::new(Vec::new(), Vec::new(), None, Vec::new())
                .expect("valid metamemory body"),
        ),
    }
}

/// Bodies that violate a kind-specific invariant of their own kind.
fn invalid_body() -> impl Strategy<Value = KindBody> {
    prop_oneof![
        Just(KindBody::Prospective(ProspectiveBody {
            kind_version: 1,
            status: "pending".to_string(),
            due_at: None,
            trigger: None,
            completed_at: None,
        })),
        Just(KindBody::Prospective(ProspectiveBody {
            kind_version: 1,
            status: "pending".to_string(),
            due_at: None,
            trigger: Some("   ".to_string()),
            completed_at: None,
        })),
        Just(KindBody::Temporal(TemporalBody {
            kind_version: 1,
            states: Vec::new(),
        })),
        Just(KindBody::Working(WorkingBody {
            kind_version: 1,
            owner_session: "session-1".to_string(),
            ttl_ms: 0,
            token_budget: 512,
        })),
        Just(KindBody::Working(WorkingBody {
            kind_version: 1,
            owner_session: "   ".to_string(),
            ttl_ms: 1_000,
            token_budget: 512,
        })),
        Just(KindBody::Relational(RelationalBody {
            kind_version: 1,
            endpoints: (
                EntityKey::new("person:ada").expect("valid key"),
                EntityKey::new("person:ada").expect("valid key"),
            ),
            relation_kind: RelationKind::Mentions,
        })),
        Just(KindBody::Metamemory(MetamemoryBody {
            kind_version: 1,
            known: Vec::new(),
            unknown: Vec::new(),
            calibration_ece: None,
            claims: vec!["Ada prefers dark mode".to_string()],
        })),
        Just(KindBody::Episodic(EpisodicBody {
            kind_version: 1,
            session_id: "   ".to_string(),
            participants: Vec::new(),
            turns: Vec::new(),
            derived_gist: None,
        })),
        Just(KindBody::Semantic(SemanticBody {
            kind_version: 1,
            concept: "concept".to_string(),
            definition: "   ".to_string(),
            domain: None,
        })),
        Just(KindBody::Procedural(ProceduralBody {
            kind_version: 1,
            steps: Vec::new(),
            preconditions: Vec::new(),
            expected_outcome: None,
        })),
        Just(KindBody::Semantic(SemanticBody {
            kind_version: 0,
            concept: "concept".to_string(),
            definition: "definition".to_string(),
            domain: None,
        })),
        Just(KindBody::Episodic(EpisodicBody {
            kind_version: 99,
            session_id: "session-1".to_string(),
            participants: Vec::new(),
            turns: Vec::new(),
            derived_gist: None,
        })),
    ]
}

/// Arbitrary, possibly invalid constructor input: content, kind and body.
fn raw_input() -> impl Strategy<Value = (String, MemoryKind, KindBody)> {
    (
        prop_oneof![content(), Just(String::new()), Just("   ".to_string())],
        kind(),
        prop_oneof![
            kind_and_body().prop_map(|(_, body)| body),
            invalid_body(),
            kind_and_body().prop_map(|(_, body)| body),
        ],
    )
}

fn timestamp() -> impl Strategy<Value = Timestamp> {
    (-1_000_000_000_000i64..2_000_000_000_000i64)
        .prop_map(|millis| Timestamp::from_millis(millis).expect("generated timestamp is in range"))
}

fn score() -> impl Strategy<Value = f64> {
    (0u16..=1000).prop_map(|n| f64::from(n) / 1000.0)
}

fn kind() -> impl Strategy<Value = MemoryKind> {
    prop_oneof![
        Just(MemoryKind::Episodic),
        Just(MemoryKind::Semantic),
        Just(MemoryKind::Procedural),
        Just(MemoryKind::Temporal),
        Just(MemoryKind::Prospective),
        Just(MemoryKind::Working),
        Just(MemoryKind::Relational),
        Just(MemoryKind::Metamemory),
    ]
}

fn scope_and_owner() -> impl Strategy<Value = (Scope, AgentId)> {
    prop_oneof![
        agent_id().prop_map(|agent| (Scope::Private(agent.clone()), agent)),
        prop::collection::vec(agent_id(), 1..4).prop_map(|members| {
            let scope = Scope::shared(members).expect("non-empty member list");
            let owner = scope
                .owner()
                .cloned()
                .expect("shared scope keeps its first member as owner");
            (scope, owner)
        }),
        agent_id().prop_map(|agent| (Scope::Global, agent)),
    ]
}

fn source_ref() -> impl Strategy<Value = SourceRef> {
    "[a-z0-9_.-]{1,20}"
        .prop_map(|system| SourceRef::new(system, None, None).expect("generated source is valid"))
}

fn retention_policy() -> impl Strategy<Value = RetentionPolicy> {
    prop_oneof![
        Just(RetentionPolicy::default()),
        Just(
            RetentionPolicy::new(
                RetentionClass::Ephemeral,
                Some(Duration::from_secs(60)),
                Some(Duration::from_secs(30)),
            )
            .expect("valid retention policy")
        ),
    ]
}

fn record() -> impl Strategy<Value = MemoryRecord> {
    (
        memory_id(),
        content(),
        kind_and_body(),
        scope_and_owner(),
        source_ref(),
        timestamp(),
        score(),
        score(),
        timestamp(),
        prop::collection::vec("[a-z0-9_-]{1,20}".prop_map(|raw| raw.to_string()), 0..4),
        prop::collection::vec(entity_key(), 0..3),
        retention_policy(),
    )
        .prop_map(
            |(
                id,
                content,
                (kind, body),
                (scope, owner),
                source,
                created_at,
                confidence,
                importance,
                other_time,
                tags,
                entities,
                retention_policy,
            )| {
                let earlier = created_at.min(other_time);
                let later = created_at.max(other_time);
                let mut record =
                    MemoryRecord::new(id, content, kind, body, scope, owner, source, earlier)
                        .expect("generated record must satisfy every invariant");
                record.updated_at = later;
                record.confidence = confidence;
                record.importance = importance;
                record.tags = tags.into_iter().collect();
                record.entities = entities.into_iter().collect();
                record.retention_policy = retention_policy;
                record
                    .validate()
                    .expect("generated record must satisfy every invariant");
                record
            },
        )
}

proptest! {
    #[test]
    fn generated_records_validate_and_roundtrip_through_json(record in record()) {
        prop_assert_eq!(record.validate(), Ok(()));
        let json = serde_json::to_string(&record).expect("serialize");
        let back: MemoryRecord = serde_json::from_str(&json).expect("deserialize");
        prop_assert_eq!(&back, &record);
        prop_assert_eq!(serde_json::to_string(&back).expect("reserialize"), json);
    }

    #[test]
    fn validation_rejects_blank_content(mut record in record(), blank in "[ \\t]{0,8}") {
        record.content = blank;
        prop_assert_eq!(record.validate(), Err(DomainError::EmptyContent));
    }

    #[test]
    fn validation_rejects_non_finite_or_out_of_range_scores(
        record in record(),
        bad in prop_oneof![Just(-0.5f64), Just(1.5f64), Just(f64::NAN), Just(f64::INFINITY), Just(f64::NEG_INFINITY)],
    ) {
        let mut with_bad_confidence = record.clone();
        with_bad_confidence.confidence = bad;
        let confidence_rejected = matches!(
            with_bad_confidence.validate(),
            Err(DomainError::InvalidScore { field: "confidence", .. })
        );
        prop_assert!(confidence_rejected);

        let mut with_bad_importance = record;
        with_bad_importance.importance = bad;
        let importance_rejected = matches!(
            with_bad_importance.validate(),
            Err(DomainError::InvalidScore { field: "importance", .. })
        );
        prop_assert!(importance_rejected);
    }

    #[test]
    fn invalidation_is_monotonic_and_keeps_history_immutable(
        record in record(),
        delta in 1i64..10_000,
    ) {
        let record_time = record.bi_temporal.record_time;
        let at = Timestamp::from_millis(record_time.millis() + delta).expect("in range");
        let invalidated = record.with_invalidation(at).expect("invalidation at or after record time");

        prop_assert_eq!(invalidated.bi_temporal.invalidated_at, Some(at));
        prop_assert_eq!(invalidated.status, MemoryStatus::Superseded);
        prop_assert_eq!(invalidated.id.clone(), record.id.clone());
        prop_assert_eq!(invalidated.content.clone(), record.content.clone());
        prop_assert_eq!(invalidated.created_at, record.created_at);
        prop_assert_eq!(invalidated.bi_temporal.record_time, record_time);

        // the original state is never mutated by producing the new one
        prop_assert_eq!(record.bi_temporal.invalidated_at, None);
        prop_assert_eq!(record.status, MemoryStatus::Active);
        prop_assert_eq!(record.validate(), Ok(()));

        // invalidating twice is rejected; so is invalidating before record time
        prop_assert!(invalidated.with_invalidation(at).is_err());
        if let Ok(before) = Timestamp::from_millis(record_time.millis() - 1) {
            let before_result = record.with_invalidation(before);
            prop_assert!(matches!(
                before_result,
                Err(DomainError::InvalidInvalidation(_))
            ));
        }

        // the closed version is never visible as-of the closing instant or later
        prop_assert!(!invalidated.is_valid_at(at));
        prop_assert!(invalidated.is_valid_at(record_time));
    }

    #[test]
    fn as_of_query_is_deterministic(record in record(), offset in -5_000i64..15_000) {
        let query_millis = record.bi_temporal.record_time.millis().saturating_add(offset);
        if let Ok(query) = Timestamp::from_millis(query_millis) {
            let first = record.is_valid_at(query);
            let second = record.is_valid_at(query);
            prop_assert_eq!(first, second);
            prop_assert_eq!(first, query >= record.bi_temporal.record_time);
        }
    }

    #[test]
    fn supersedes_requires_a_closed_monotonic_history(record in record(), delta in 1i64..10_000) {
        let record_time = record.bi_temporal.record_time;
        let at = Timestamp::from_millis(record_time.millis() + delta).expect("in range");
        let closed = record.bi_temporal.invalidate(at).expect("valid invalidation");
        let successor = BiTemporal::new(at);
        let too_early = BiTemporal::new(record_time);

        prop_assert!(successor.supersedes(&closed));
        prop_assert!(!too_early.supersedes(&closed));
        prop_assert!(!successor.supersedes(&record.bi_temporal));
    }

    #[test]
    fn shared_scope_visibility_is_symmetric(
        members in prop::collection::vec(agent_id(), 1..4),
        outsider in agent_id(),
    ) {
        let scope = Scope::shared(members).expect("non-empty members");
        let normalized = match &scope {
            Scope::Shared(list) => list.clone(),
            other => panic!("expected shared scope, got {other:?}"),
        };
        for a in &normalized {
            prop_assert!(scope.can_read(a));
            prop_assert!(scope.can_write(a));
            for b in &normalized {
                prop_assert_eq!(scope.can_read(a), scope.can_read(b));
                prop_assert_eq!(scope.can_write(a), scope.can_write(b));
            }
        }
        if !normalized.contains(&outsider) {
            prop_assert!(!scope.can_read(&outsider));
            prop_assert!(!scope.can_write(&outsider));
        }
    }

    #[test]
    fn private_scope_visibility_is_owner_only(owner in agent_id(), other in agent_id()) {
        let scope = Scope::Private(owner.clone());
        prop_assert!(scope.can_read(&owner));
        prop_assert!(scope.can_write(&owner));
        prop_assert_eq!(scope.can_read(&owner), scope.can_write(&owner));
        if other != owner {
            prop_assert!(!scope.can_read(&other));
            prop_assert!(!scope.can_write(&other));
        }
    }

    #[test]
    fn every_kind_with_a_valid_body_roundtrips_through_serde_and_validates(
        (kind, body) in kind_and_body(),
        created in timestamp(),
    ) {
        let record = MemoryRecord::new(
            fixed_id("mem-1"),
            "canonical content",
            kind,
            body.clone(),
            Scope::Private(fixed_agent()),
            fixed_agent(),
            fixed_source(),
            created,
        )
        .expect("valid kind and body must construct a record");
        prop_assert_eq!(record.kind, kind);
        prop_assert_eq!(record.body.clone(), body.clone());
        prop_assert_eq!(record.validate(), Ok(()));

        let json = serde_json::to_string(&record).expect("serialize");
        let back: MemoryRecord = serde_json::from_str(&json).expect("deserialize");
        prop_assert_eq!(&back, &record);
        prop_assert_eq!(back.body.clone(), body);
        prop_assert_eq!(back.validate(), Ok(()));
        prop_assert_eq!(serde_json::to_string(&back).expect("reserialize"), json);
    }

    #[test]
    fn invalid_kind_specific_bodies_are_rejected(body in invalid_body()) {
        prop_assert!(body.validate().is_err(), "body must violate its kind invariant");

        let kind = body.kind();
        let from_new = MemoryRecord::new(
            fixed_id("mem-1"),
            "canonical content",
            kind,
            body.clone(),
            Scope::Private(fixed_agent()),
            fixed_agent(),
            fixed_source(),
            fixed_ts(100),
        );
        prop_assert!(from_new.is_err(), "constructor must reject the invalid body");

        let mut record = MemoryRecord::new(
            fixed_id("mem-1"),
            "canonical content",
            kind,
            valid_body(kind),
            Scope::Private(fixed_agent()),
            fixed_agent(),
            fixed_source(),
            fixed_ts(100),
        )
        .expect("template record is valid");
        record.body = body;
        prop_assert!(record.validate().is_err(), "validate must reject the invalid body");
    }

    #[test]
    fn kind_body_mismatch_is_rejected_by_constructor_and_validate(
        (kind, body) in kind_and_body(),
    ) {
        let other = MemoryKind::ALL
            .iter()
            .copied()
            .find(|candidate| *candidate != kind)
            .expect("another kind exists");

        let from_new = MemoryRecord::new(
            fixed_id("mem-1"),
            "canonical content",
            other,
            body.clone(),
            Scope::Private(fixed_agent()),
            fixed_agent(),
            fixed_source(),
            fixed_ts(100),
        );
        prop_assert_eq!(from_new, Err(DomainError::KindBodyMismatch {
            kind: other.as_str(),
            body: kind.as_str(),
        }));

        let mut record = MemoryRecord::new(
            fixed_id("mem-1"),
            "canonical content",
            kind,
            body.clone(),
            Scope::Private(fixed_agent()),
            fixed_agent(),
            fixed_source(),
            fixed_ts(100),
        )
        .expect("valid record");
        record.kind = other;
        prop_assert_eq!(record.validate(), Err(DomainError::KindBodyMismatch {
            kind: other.as_str(),
            body: kind.as_str(),
        }));
    }

    #[test]
    fn constructor_and_validate_agree_on_the_same_invariant_set(
        (content, kind, body) in raw_input(),
    ) {
        let via_new = MemoryRecord::new(
            fixed_id("mem-1"),
            content.clone(),
            kind,
            body.clone(),
            Scope::Private(fixed_agent()),
            fixed_agent(),
            fixed_source(),
            fixed_ts(100),
        );

        let mut via_validate = MemoryRecord::new(
            fixed_id("mem-1"),
            "template content",
            MemoryKind::Semantic,
            valid_body(MemoryKind::Semantic),
            Scope::Private(fixed_agent()),
            fixed_agent(),
            fixed_source(),
            fixed_ts(100),
        )
        .expect("template record is valid");
        via_validate.content = content;
        via_validate.kind = kind;
        via_validate.body = body;
        let validated = via_validate.validate();

        prop_assert_eq!(via_new.is_ok(), validated.is_ok());
        if let (Err(from_new), Err(from_validate)) = (&via_new, &validated) {
            prop_assert_eq!(from_new, from_validate);
        }
    }

    #[test]
    fn with_invalidation_preserves_body_and_provenance(
        record in record(),
        delta in 1i64..10_000,
    ) {
        let record_time = record.bi_temporal.record_time;
        let at = Timestamp::from_millis(record_time.millis() + delta).expect("in range");
        let invalidated = record
            .with_invalidation(at)
            .expect("invalidation at or after record time");

        prop_assert_eq!(invalidated.body.clone(), record.body.clone());
        prop_assert_eq!(invalidated.provenance.clone(), record.provenance.clone());
        prop_assert_eq!(invalidated.kind, record.kind);
        prop_assert_eq!(invalidated.validate(), Ok(()));
    }

    #[test]
    fn with_invalidation_preserves_body_and_provenance_across_sources(
        source in source_ref(),
        (kind, body) in kind_and_body(),
        actor in agent_id(),
        at in timestamp(),
    ) {
        let created = fixed_ts(100);
        let mut record = MemoryRecord::new(
            fixed_id("mem-1"),
            "canonical content",
            kind,
            body,
            Scope::Private(actor.clone()),
            actor.clone(),
            source.clone(),
            created,
        )
        .expect("valid record");
        record.provenance = Provenance::new(source.clone()).with_contribution(
            Contribution::new(actor.clone(), created, OpKind::Create, Some(source)),
        );

        let closing = if at > record.bi_temporal.record_time {
            at
        } else {
            fixed_ts(200)
        };
        let invalidated = record
            .with_invalidation(closing)
            .expect("invalidation at or after record time");

        prop_assert_eq!(invalidated.body.clone(), record.body.clone());
        prop_assert_eq!(invalidated.provenance.clone(), record.provenance.clone());
        prop_assert_eq!(invalidated.validate(), Ok(()));
    }
}
