//! The per-agent scope guard around `Scope::authorize`.

mod common;

use common::*;
use rhizoma_context::*;
use rhizoma_domain::{Scope, ScopeAction};

#[test]
fn a_private_scope_is_readable_and_writable_only_by_its_owner() {
    let ada = ScopeGuard::new(agent("agent:ada"));
    let bob = ScopeGuard::new(agent("agent:bob"));
    let scope = Scope::Private(agent("agent:ada"));

    assert!(ada.can_read(&scope));
    assert!(ada.can_write(&scope));
    assert!(ada.authorize_read(&scope, "record r-1").is_ok());
    assert!(ada.authorize_write(&scope, "record r-1").is_ok());

    assert!(!bob.can_read(&scope));
    assert!(!bob.can_write(&scope));
    let error = bob
        .authorize_read(&scope, "record r-1")
        .expect_err("denied");
    match &error {
        ContextError::ScopeViolation {
            agent,
            action,
            subject,
        } => {
            assert_eq!(agent, "agent:bob");
            assert_eq!(*action, "read");
            assert_eq!(subject, "record r-1");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(error.to_string().contains("scope violation"));
}

#[test]
fn a_shared_scope_is_governed_by_its_member_list() {
    let ada = ScopeGuard::new(agent("agent:ada"));
    let carol = ScopeGuard::new(agent("agent:carol"));
    let scope = Scope::shared(vec![agent("agent:ada"), agent("agent:bob")]).expect("shared");

    assert!(ada.can_read(&scope));
    assert!(ada.can_write(&scope));
    assert!(!carol.can_read(&scope));
    let error = carol
        .authorize_write(&scope, "record r-2")
        .expect_err("denied");
    match &error {
        ContextError::ScopeViolation { action, .. } => assert_eq!(*action, "write"),
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn a_global_scope_is_open_to_every_agent() {
    let ada = ScopeGuard::new(agent("agent:ada"));
    let scope = Scope::Global;
    assert!(ada.can_read(&scope));
    assert!(ada.can_write(&scope));
    assert!(
        ada.authorize(&scope, ScopeAction::Read, "record r-3")
            .is_ok()
    );
    assert!(
        ada.authorize(&scope, ScopeAction::Write, "record r-3")
            .is_ok()
    );
}

#[test]
fn filtering_splits_allowed_and_denied_preserving_order() {
    let ada = ScopeGuard::new(agent("agent:ada"));
    let records = vec![
        episodic_record("r-1", "one", Scope::Global, "agent:ada", 1_000),
        episodic_record(
            "r-2",
            "two",
            Scope::Private(agent("agent:bob")),
            "agent:bob",
            1_000,
        ),
        episodic_record(
            "r-3",
            "three",
            Scope::shared(vec![agent("agent:ada"), agent("agent:bob")]).expect("shared"),
            "agent:ada",
            1_000,
        ),
    ];
    let filter = ada.filter_readable(&records);
    let allowed: Vec<String> = filter
        .allowed
        .iter()
        .map(|record| record.id.to_string())
        .collect();
    let denied: Vec<String> = filter
        .denied
        .iter()
        .map(|record| record.id.to_string())
        .collect();
    assert_eq!(allowed, vec!["r-1", "r-3"]);
    assert_eq!(denied, vec!["r-2"]);
    assert_eq!(
        filter.stats,
        GuardStats {
            returned: 2,
            denied: 1
        }
    );
}

#[test]
fn a_record_write_is_checked_against_the_guard() {
    let ada = ScopeGuard::new(agent("agent:ada"));
    let mine = episodic_record(
        "r-1",
        "mine",
        Scope::Private(agent("agent:ada")),
        "agent:ada",
        1_000,
    );
    let theirs = episodic_record(
        "r-2",
        "theirs",
        Scope::Private(agent("agent:bob")),
        "agent:bob",
        1_000,
    );
    assert!(ada.check_record(&mine, ScopeAction::Write).is_ok());
    let error = ada
        .check_record(&theirs, ScopeAction::Write)
        .expect_err("denied");
    assert!(matches!(error, ContextError::ScopeViolation { .. }));
}

#[test]
fn the_guard_reports_the_agent_it_was_built_for() {
    let guard = ScopeGuard::new(agent("agent:ada"));
    assert_eq!(guard.agent(), &agent("agent:ada"));
}
