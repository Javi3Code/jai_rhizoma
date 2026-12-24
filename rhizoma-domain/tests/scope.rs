use rhizoma_domain::{AgentId, DomainError, Scope, ScopeAction};

fn agent(name: &str) -> AgentId {
    AgentId::new(name).expect("valid agent")
}

#[test]
fn private_scope_is_owner_only() {
    let owner = agent("alice");
    let scope = Scope::Private(owner.clone());
    assert_eq!(scope.owner(), Some(&owner));
    assert!(scope.can_read(&owner));
    assert!(scope.can_write(&owner));

    let other = agent("bob");
    assert!(!scope.can_read(&other));
    assert!(!scope.can_write(&other));

    let err = scope.authorize(&other, ScopeAction::Read).expect_err("denied");
    assert!(
        matches!(err, DomainError::ScopeDenied { action: "read", .. }),
        "unexpected error: {err:?}"
    );
    let err = scope.authorize(&other, ScopeAction::Write).expect_err("denied");
    assert!(matches!(err, DomainError::ScopeDenied { action: "write", .. }));
    assert!(scope.authorize(&owner, ScopeAction::Read).is_ok());
    assert!(scope.authorize(&owner, ScopeAction::Write).is_ok());
}

#[test]
fn shared_scope_requires_members_and_normalises_duplicates() {
    let err = Scope::shared(Vec::new()).expect_err("empty shared scope must fail");
    assert!(
        matches!(err, DomainError::InvalidId { kind: "scope", .. }),
        "unexpected error: {err:?}"
    );

    let a = agent("a");
    let b = agent("b");
    let scope = Scope::shared(vec![a.clone(), b.clone(), a.clone()]).expect("valid shared scope");
    assert_eq!(scope.owner(), Some(&a));
    assert!(scope.can_read(&a) && scope.can_read(&b));
    assert!(scope.can_write(&a) && scope.can_write(&b));
    assert!(!scope.can_read(&agent("c")));
    assert!(!scope.can_write(&agent("c")));

    match &scope {
        Scope::Shared(members) => assert_eq!(members, &vec![a.clone(), b.clone()]),
        other => panic!("expected shared scope, got {other:?}"),
    }
}

#[test]
fn global_scope_is_readable_and_writable_by_every_agent() {
    let scope = Scope::Global;
    assert!(scope.owner().is_none());
    assert!(scope.can_read(&agent("anyone")));
    assert!(scope.can_write(&agent("anyone")));
    assert!(scope.authorize(&agent("anyone"), ScopeAction::Write).is_ok());
}

#[test]
fn scope_validate_rejects_an_empty_shared_list() {
    let scope = Scope::Shared(Vec::new());
    assert!(matches!(
        scope.validate(),
        Err(DomainError::InvalidId { kind: "scope", .. })
    ));
}

#[test]
fn scope_serde_roundtrip() {
    let scopes = vec![
        Scope::Private(agent("a")),
        Scope::shared(vec![agent("a"), agent("b")]).expect("valid"),
        Scope::Global,
    ];
    for scope in scopes {
        let json = serde_json::to_string(&scope).expect("serialize");
        let back: Scope = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, scope);
    }
}
