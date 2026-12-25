use rhizoma_domain::{
    CapabilityState, ConflictVerdict, DegradedReason, MemoryKind, MemoryStatus, RelationKind,
    RetentionClass,
};

fn json_value<T: serde::Serialize>(value: &T) -> serde_json::Value {
    serde_json::to_value(value).expect("serialize")
}

fn json_str<T: serde::Serialize>(value: &T) -> String {
    json_value(value)
        .as_str()
        .expect("string value")
        .to_string()
}

#[test]
fn memory_kind_names_letters_and_serde_are_frozen() {
    let expected = [
        (MemoryKind::Episodic, "episodic", 'A'),
        (MemoryKind::Semantic, "semantic", 'B'),
        (MemoryKind::Procedural, "procedural", 'C'),
        (MemoryKind::Temporal, "temporal", 'D'),
        (MemoryKind::Prospective, "prospective", 'E'),
        (MemoryKind::Working, "working", 'F'),
        (MemoryKind::Relational, "relational", 'G'),
        (MemoryKind::Metamemory, "metamemory", 'H'),
    ];
    assert_eq!(MemoryKind::ALL.len(), expected.len());
    for (kind, name, letter) in expected {
        assert_eq!(kind.as_str(), name);
        assert_eq!(kind.type_letter(), letter);
        assert_eq!(json_str(&kind), name);
        let back: MemoryKind = serde_json::from_str(&format!("\"{name}\"")).expect("deserialize");
        assert_eq!(back, kind);
    }
}

#[test]
fn memory_status_names_are_frozen() {
    let expected = [
        (MemoryStatus::Active, "active"),
        (MemoryStatus::Superseded, "superseded"),
        (MemoryStatus::Merged, "merged"),
        (MemoryStatus::Quarantined, "quarantined"),
        (MemoryStatus::Purged, "purged"),
    ];
    assert_eq!(MemoryStatus::ALL.len(), expected.len());
    for (status, name) in expected {
        assert_eq!(status.as_str(), name);
        assert_eq!(json_str(&status), name);
        let back: MemoryStatus = serde_json::from_str(&format!("\"{name}\"")).expect("deserialize");
        assert_eq!(back, status);
    }
}

#[test]
fn relation_kind_names_are_frozen() {
    let expected = [
        (RelationKind::Mentions, "mentions"),
        (RelationKind::AboutPerson, "about_person"),
        (RelationKind::InProject, "in_project"),
        (RelationKind::Precedes, "precedes"),
        (RelationKind::Supersedes, "supersedes"),
        (RelationKind::Contradicts, "contradicts"),
        (RelationKind::ConsolidatedInto, "consolidated_into"),
    ];
    assert_eq!(RelationKind::ALL.len(), expected.len());
    for (kind, name) in expected {
        assert_eq!(kind.as_str(), name);
        assert_eq!(json_str(&kind), name);
        let back: RelationKind = serde_json::from_str(&format!("\"{name}\"")).expect("deserialize");
        assert_eq!(back, kind);
    }
}

#[test]
fn conflict_verdict_names_are_frozen() {
    let expected = [
        (ConflictVerdict::Contradiction, "contradiction"),
        (ConflictVerdict::TemporalChange, "temporal_change"),
        (ConflictVerdict::Complementary, "complementary"),
        (ConflictVerdict::Duplicate, "duplicate"),
        (ConflictVerdict::Unknown, "unknown"),
    ];
    assert_eq!(ConflictVerdict::ALL.len(), expected.len());
    for (verdict, name) in expected {
        assert_eq!(verdict.as_str(), name);
        assert_eq!(json_str(&verdict), name);
        let back: ConflictVerdict =
            serde_json::from_str(&format!("\"{name}\"")).expect("deserialize");
        assert_eq!(back, verdict);
    }
}

#[test]
fn degraded_reason_names_are_the_audited_closed_vocabulary() {
    let expected = [
        (DegradedReason::MemoryUnavailable, "memory_unavailable"),
        (DegradedReason::NoEmbeddings, "no_embeddings"),
        (DegradedReason::EmptyContent, "empty_content"),
        (DegradedReason::DimensionMismatch, "dimension_mismatch"),
        (DegradedReason::NoTemporalFields, "no_temporal_fields"),
        (DegradedReason::NoAccessHistory, "no_access_history"),
        (DegradedReason::UnknownPairKind, "unknown_pair_kind"),
        (DegradedReason::LlmBudgetExhausted, "llm_budget_exhausted"),
        (DegradedReason::NoSemanticProvider, "no_semantic_provider"),
        (
            DegradedReason::GraphProviderUnavailable,
            "graph_provider_unavailable",
        ),
        (
            DegradedReason::ProviderWithoutTokenVectors,
            "provider_without_token_vectors",
        ),
        (DegradedReason::EngramUnavailable, "engram_unavailable"),
        (
            DegradedReason::EmptyCorpusEmbedding,
            "empty_corpus_embedding",
        ),
        (DegradedReason::ProviderError, "provider_error"),
        (DegradedReason::NoCandidates, "no_candidates"),
        (DegradedReason::DegradedFusion, "degraded_fusion"),
        (DegradedReason::CacheCorrupt, "cache_corrupt"),
    ];
    assert_eq!(DegradedReason::ALL.len(), expected.len());
    for (reason, name) in expected {
        assert_eq!(reason.as_str(), name);
        assert_eq!(json_str(&reason), name);
        let back: DegradedReason =
            serde_json::from_str(&format!("\"{name}\"")).expect("deserialize");
        assert_eq!(back, reason);
    }
    assert!(serde_json::from_str::<DegradedReason>("\"free_form_reason\"").is_err());
}

#[test]
fn retention_class_names_are_frozen() {
    let expected = [
        (RetentionClass::Canonical, "canonical"),
        (RetentionClass::Ephemeral, "ephemeral"),
        (RetentionClass::Session, "session"),
        (RetentionClass::Derived, "derived"),
    ];
    assert_eq!(RetentionClass::ALL.len(), expected.len());
    for (class, name) in expected {
        assert_eq!(class.as_str(), name);
        assert_eq!(json_str(&class), name);
    }
    assert!(RetentionClass::default() == RetentionClass::Canonical);
}

#[test]
fn capability_state_maps_to_a_closed_degraded_reason() {
    let available = CapabilityState::Available;
    assert!(available.is_available());
    assert_eq!(available.reason(), None);
    assert_eq!(json_str(&available), "available");

    let unavailable = CapabilityState::Unavailable;
    assert!(!unavailable.is_available());
    assert_eq!(unavailable.reason(), None);
    assert_eq!(json_str(&unavailable), "unavailable");

    let degraded = CapabilityState::Degraded(DegradedReason::NoSemanticProvider);
    assert!(!degraded.is_available());
    assert_eq!(degraded.reason(), Some(DegradedReason::NoSemanticProvider));
    assert_eq!(
        json_value(&degraded),
        serde_json::json!({ "degraded": "no_semantic_provider" })
    );
    let back: CapabilityState = serde_json::from_value(json_value(&degraded)).expect("deserialize");
    assert_eq!(back, degraded);
}
