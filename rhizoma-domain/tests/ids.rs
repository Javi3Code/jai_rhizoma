use rhizoma_domain::{AgentId, DomainError, EntityKey, MAX_ENTITY_KEY_LEN, MAX_ID_LEN, MemoryId};

#[test]
fn accepts_valid_identifiers() {
    let id = MemoryId::new("mem_01HZX").expect("valid id");
    assert_eq!(id.as_str(), "mem_01HZX");
    assert_eq!(id.to_string(), "mem_01HZX");
    assert_eq!(
        AgentId::new("agent-1").expect("valid agent").as_str(),
        "agent-1"
    );
    assert_eq!(
        EntityKey::new("person:ada").expect("valid entity").as_str(),
        "person:ada"
    );
}

#[test]
fn rejects_empty_and_whitespace_only() {
    for raw in ["", "   ", "\t", "\n"] {
        let err = MemoryId::new(raw).expect_err("must reject blank id");
        assert!(
            matches!(err, DomainError::InvalidId { kind: "memory", .. }),
            "unexpected error: {err:?}"
        );
    }
    assert!(matches!(
        AgentId::new("").expect_err("must reject blank agent"),
        DomainError::InvalidId { kind: "agent", .. }
    ));
    assert!(matches!(
        EntityKey::new("  ").expect_err("must reject blank entity"),
        DomainError::InvalidId { kind: "entity", .. }
    ));
}

#[test]
fn rejects_control_characters() {
    for raw in ["a\nb", "a\tb", "a\0b", "a\u{7f}b", "a\u{85}b"] {
        let err = MemoryId::new(raw).expect_err("must reject control characters");
        assert!(
            matches!(err, DomainError::InvalidId { kind: "memory", .. }),
            "unexpected error for {raw:?}: {err:?}"
        );
    }
    let err = EntityKey::new("entity\u{1b}x").expect_err("must reject escape byte");
    assert!(err.to_string().contains("control"), "message: {err}");
}

#[test]
fn rejects_values_longer_than_the_bound() {
    let too_long = "a".repeat(MAX_ID_LEN + 1);
    assert!(matches!(
        MemoryId::new(too_long).expect_err("must reject oversized id"),
        DomainError::InvalidId { kind: "memory", .. }
    ));
    assert!(MemoryId::new("a".repeat(MAX_ID_LEN)).is_ok());

    let too_long_entity = "e".repeat(MAX_ENTITY_KEY_LEN + 1);
    assert!(matches!(
        EntityKey::new(too_long_entity).expect_err("must reject oversized entity"),
        DomainError::InvalidId { kind: "entity", .. }
    ));
    assert!(EntityKey::new("e".repeat(MAX_ENTITY_KEY_LEN)).is_ok());
}

#[test]
fn serde_roundtrip_and_rejects_invalid_on_deserialize() {
    let id = MemoryId::new("mem-1").expect("valid");
    let json = serde_json::to_string(&id).expect("serialize");
    assert_eq!(json, "\"mem-1\"");
    let back: MemoryId = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, id);

    let err = serde_json::from_str::<MemoryId>("\"\"").expect_err("empty id must fail");
    assert!(
        err.to_string().contains("invalid memory identifier"),
        "unexpected message: {err}"
    );
    assert!(serde_json::from_str::<AgentId>("\"a\\u0000b\"").is_err());
    assert!(serde_json::from_str::<EntityKey>("\"\"").is_err());

    let key = EntityKey::new("project:rhizoma").expect("valid");
    let key_json = serde_json::to_string(&key).expect("serialize");
    assert_eq!(
        serde_json::from_str::<EntityKey>(&key_json).expect("deserialize"),
        key
    );
}

#[test]
fn from_str_and_ordering_are_consistent() {
    let a: MemoryId = "a".parse().expect("parse a");
    let b: MemoryId = "b".parse().expect("parse b");
    assert!(a < b);
    assert!("".parse::<MemoryId>().is_err());
    assert!("bad\u{7f}".parse::<AgentId>().is_err());
}
