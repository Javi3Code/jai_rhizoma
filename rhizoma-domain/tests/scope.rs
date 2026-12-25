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

    let err = scope
        .authorize(&other, ScopeAction::Read)
        .expect_err("denied");
    assert!(
        matches!(err, DomainError::ScopeDenied { action: "read", .. }),
        "unexpected error: {err:?}"
    );
    let err = scope
        .authorize(&other, ScopeAction::Write)
        .expect_err("denied");
    assert!(matches!(
        err,
        DomainError::ScopeDenied {
            action: "write",
            ..
        }
    ));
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
    assert!(
        scope
            .authorize(&agent("anyone"), ScopeAction::Write)
            .is_ok()
    );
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
fn share_and_admin_are_owner_only_on_private_and_shared_scopes() {
    let owner = agent("alice");
    let other = agent("bob");
    let private = Scope::Private(owner.clone());
    assert!(private.can_share(&owner));
    assert!(private.can_admin(&owner));
    assert!(!private.can_share(&other));
    assert!(!private.can_admin(&other));
    assert!(private.authorize(&owner, ScopeAction::Share).is_ok());
    assert!(private.authorize(&owner, ScopeAction::Admin).is_ok());
    assert!(matches!(
        private.authorize(&other, ScopeAction::Share),
        Err(DomainError::ScopeDenied {
            action: "share",
            ..
        })
    ));
    assert!(matches!(
        private.authorize(&other, ScopeAction::Admin),
        Err(DomainError::ScopeDenied {
            action: "admin",
            ..
        })
    ));

    let member = agent("carol");
    let shared = Scope::shared(vec![owner.clone(), member.clone()]).expect("valid shared scope");
    assert!(shared.can_share(&owner));
    assert!(shared.can_admin(&owner));
    assert!(shared.can_read(&member) && shared.can_write(&member));
    assert!(
        !shared.can_share(&member),
        "a non-owner member may not re-share"
    );
    assert!(
        !shared.can_admin(&member),
        "a non-owner member may not administer"
    );
    assert!(matches!(
        shared.authorize(&member, ScopeAction::Share),
        Err(DomainError::ScopeDenied {
            action: "share",
            ..
        })
    ));
    assert!(matches!(
        shared.authorize(&member, ScopeAction::Admin),
        Err(DomainError::ScopeDenied {
            action: "admin",
            ..
        })
    ));

    let global = Scope::Global;
    assert!(global.can_share(&agent("anyone")));
    assert!(
        !global.can_admin(&agent("anyone")),
        "a global record has no agent owner; administration needs an operator or an admin grant"
    );
    assert!(
        global
            .authorize(&agent("anyone"), ScopeAction::Share)
            .is_ok()
    );
    assert!(matches!(
        global.authorize(&agent("anyone"), ScopeAction::Admin),
        Err(DomainError::ScopeDenied {
            action: "admin",
            ..
        })
    ));
}

#[test]
fn share_and_admin_actions_carry_the_closed_names_and_serde_spelling() {
    assert_eq!(ScopeAction::Read.as_str(), "read");
    assert_eq!(ScopeAction::Write.as_str(), "write");
    assert_eq!(ScopeAction::Share.as_str(), "share");
    assert_eq!(ScopeAction::Admin.as_str(), "admin");
    for (action, spelling) in [
        (ScopeAction::Read, "\"read\""),
        (ScopeAction::Write, "\"write\""),
        (ScopeAction::Share, "\"share\""),
        (ScopeAction::Admin, "\"admin\""),
    ] {
        let json = serde_json::to_string(&action).expect("serialize action");
        assert_eq!(json, spelling);
        let back: ScopeAction = serde_json::from_str(&json).expect("deserialize action");
        assert_eq!(back, action);
    }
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
