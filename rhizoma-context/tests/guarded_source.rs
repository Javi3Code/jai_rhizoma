//! Scope-enforced storage boundary, migrated from the audited
//! `GuardedCandidateSource` half of `src/rhizoma/memory/memory_scope_guard.py`.

mod common;

use std::cell::Cell;

use common::*;
use rhizoma_context::guarded_source::{
    CALLER_IDENTITY_FIELDS, Candidate, CandidateScope, CandidateSource, CandidateStoreError,
    DELETE_REFUSAL_MESSAGE, GuardedCandidateSource, enforce_scope,
};
use rhizoma_context::{GuardStats, ScopeGuard};
use rhizoma_domain::Scope;

/// A deterministic in-memory backing source for the guard tests.
struct InMemorySource {
    name: String,
    rows: Vec<Candidate>,
    read_only: bool,
    last_error: Option<String>,
    search_calls: Cell<usize>,
}

impl InMemorySource {
    fn new(rows: Vec<Candidate>) -> Self {
        Self {
            name: "memory".to_string(),
            rows,
            read_only: false,
            last_error: None,
            search_calls: Cell::new(0),
        }
    }

    fn read_only(rows: Vec<Candidate>) -> Self {
        Self {
            name: "caller".to_string(),
            rows,
            read_only: true,
            last_error: None,
            search_calls: Cell::new(0),
        }
    }
}

impl CandidateSource for InMemorySource {
    fn name(&self) -> &str {
        &self.name
    }

    fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    fn is_available(&self) -> bool {
        !self.read_only
    }

    fn search(&self, _query: &str, top_k: usize) -> Vec<Candidate> {
        self.search_calls.set(self.search_calls.get() + 1);
        self.rows.iter().take(top_k).cloned().collect()
    }

    fn add(&mut self, candidates: &[Candidate]) -> Result<usize, CandidateStoreError> {
        if self.read_only {
            return Err(CandidateStoreError::ReadOnly {
                name: self.name.clone(),
                operation: "add",
            });
        }
        for candidate in candidates {
            if self.rows.iter().any(|row| row.id == candidate.id) {
                return Err(CandidateStoreError::Duplicate {
                    id: candidate.id.clone(),
                });
            }
        }
        self.rows.extend(candidates.iter().cloned());
        Ok(candidates.len())
    }

    fn upsert(&mut self, candidates: &[Candidate]) -> Result<usize, CandidateStoreError> {
        if self.read_only {
            return Err(CandidateStoreError::ReadOnly {
                name: self.name.clone(),
                operation: "upsert",
            });
        }
        for candidate in candidates {
            if let Some(existing) = self.rows.iter_mut().find(|row| row.id == candidate.id) {
                *existing = candidate.clone();
            } else {
                self.rows.push(candidate.clone());
            }
        }
        Ok(candidates.len())
    }

    fn delete(&mut self, ids: &[String]) -> Result<usize, CandidateStoreError> {
        if self.read_only {
            return Err(CandidateStoreError::ReadOnly {
                name: self.name.clone(),
                operation: "delete",
            });
        }
        let before = self.rows.len();
        self.rows.retain(|row| !ids.contains(&row.id));
        Ok(before - self.rows.len())
    }
}

fn candidate(id: &str, scope: CandidateScope) -> Candidate {
    Candidate::new(id, "title", "isolation notes", scope)
}

fn scoped(id: &str, scope: Scope) -> Candidate {
    candidate(id, CandidateScope::Scoped(scope))
}

fn ada() -> ScopeGuard {
    ScopeGuard::new(agent("agent:ada"))
}

fn shared_ada_bob() -> Scope {
    Scope::shared(vec![agent("agent:ada"), agent("agent:bob")]).expect("shared")
}

#[test]
fn reads_are_filtered_through_the_guard_and_counted() {
    let source = InMemorySource::new(vec![
        scoped("1", shared_ada_bob()),
        scoped("2", Scope::Private(agent("agent:bob"))),
        scoped("3", Scope::Private(agent("agent:ada"))),
        candidate("4", CandidateScope::Unscoped),
        scoped("5", Scope::Global),
    ]);
    let mut guard = GuardedCandidateSource::new(source, ada());
    let rows = guard.search("isolation", 10);
    assert_eq!(
        rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
        vec!["1", "3", "5"]
    );
    assert_eq!(
        guard.stats(),
        GuardStats {
            returned: 3,
            denied: 2,
        }
    );
    assert_eq!(guard.denied_count(), 2);

    // Cumulative and deterministic across calls.
    let again = guard.search("isolation", 10);
    assert_eq!(
        again.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
        vec!["1", "3", "5"]
    );
    assert_eq!(
        guard.stats(),
        GuardStats {
            returned: 6,
            denied: 4,
        }
    );
    assert_eq!(guard.source().search_calls.get(), 2);
    assert_eq!(guard.name(), "memory");
    assert!(guard.is_available());
    assert_eq!(guard.last_error(), None);
}

#[test]
fn allow_unscoped_is_an_explicit_policy_only() {
    let rows = vec![
        scoped("1", shared_ada_bob()),
        candidate("2", CandidateScope::Unscoped),
        scoped("3", Scope::Private(agent("agent:carol"))),
    ];
    let mut strict = GuardedCandidateSource::new(InMemorySource::new(rows.clone()), ada());
    assert_eq!(strict.search("q", 10).len(), 1);
    assert_eq!(strict.denied_count(), 2);

    let mut permissive =
        GuardedCandidateSource::new(InMemorySource::new(rows), ada()).with_allow_unscoped(true);
    let allowed = permissive.search("q", 10);
    assert_eq!(
        allowed
            .iter()
            .map(|row| row.id.as_str())
            .collect::<Vec<_>>(),
        vec!["1", "2"]
    );
    assert_eq!(permissive.denied_count(), 1);
}

#[test]
fn malformed_row_scopes_are_denied_and_counted_never_leaked() {
    let source = InMemorySource::new(vec![
        scoped("1", shared_ada_bob()),
        candidate(
            "2",
            CandidateScope::Malformed("unknown kind 'bogus'".to_string()),
        ),
        scoped("3", Scope::Shared(Vec::new())),
    ]);
    let mut guard = GuardedCandidateSource::new(source, ada()).with_allow_unscoped(true);
    let rows = guard.search("q", 10);
    assert_eq!(
        rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
        vec!["1"]
    );
    assert_eq!(
        guard.stats(),
        GuardStats {
            returned: 1,
            denied: 2,
        }
    );
}

#[test]
fn the_guard_mirrors_the_underlying_last_error_and_availability() {
    struct FailingSource;
    impl CandidateSource for FailingSource {
        fn name(&self) -> &str {
            "failing"
        }
        fn last_error(&self) -> Option<&str> {
            Some("engram_read_failed: boom")
        }
        fn is_available(&self) -> bool {
            false
        }
        fn search(&self, _query: &str, _top_k: usize) -> Vec<Candidate> {
            Vec::new()
        }
        fn add(&mut self, _candidates: &[Candidate]) -> Result<usize, CandidateStoreError> {
            Err(CandidateStoreError::ReadOnly {
                name: "failing".to_string(),
                operation: "add",
            })
        }
        fn upsert(&mut self, _candidates: &[Candidate]) -> Result<usize, CandidateStoreError> {
            Err(CandidateStoreError::ReadOnly {
                name: "failing".to_string(),
                operation: "upsert",
            })
        }
        fn delete(&mut self, _ids: &[String]) -> Result<usize, CandidateStoreError> {
            Err(CandidateStoreError::ReadOnly {
                name: "failing".to_string(),
                operation: "delete",
            })
        }
    }

    let mut guard = GuardedCandidateSource::new(FailingSource, ada());
    assert!(guard.search("anything", 10).is_empty());
    assert_eq!(guard.last_error(), Some("engram_read_failed: boom"));
    assert_eq!(guard.name(), "failing");
    assert!(!guard.is_available());
}

#[test]
fn enforce_scope_preserves_order_and_splits_allowed_denied() {
    let rows = vec![
        scoped("1", Scope::Private(agent("agent:bob"))),
        scoped("2", Scope::Private(agent("agent:ada"))),
        scoped("3", shared_ada_bob()),
        candidate("4", CandidateScope::Unscoped),
    ];
    let filter = enforce_scope(&rows, &ada(), false);
    assert_eq!(
        filter
            .allowed
            .iter()
            .map(|row| row.id.as_str())
            .collect::<Vec<_>>(),
        vec!["2", "3"]
    );
    assert_eq!(
        filter
            .denied
            .iter()
            .map(|row| row.id.as_str())
            .collect::<Vec<_>>(),
        vec!["1", "4"]
    );
    assert_eq!(
        filter.stats,
        GuardStats {
            returned: 2,
            denied: 2,
        }
    );
    // The input is untouched.
    assert_eq!(rows.len(), 4);
}

#[test]
fn out_of_scope_writes_are_refused_before_touching_the_store() {
    let source = InMemorySource::new(vec![scoped("1", shared_ada_bob())]);
    let mut guard = GuardedCandidateSource::new(source, ada());
    let error = guard
        .add(&[scoped("9", Scope::Private(agent("agent:bob")))])
        .expect_err("denied");
    assert_eq!(
        error,
        CandidateStoreError::ScopeViolation {
            operation: "add",
            id: "9".to_string(),
        }
    );
    assert_eq!(
        error.to_string(),
        "scope violation: item 9 is not allowed for caller scope; add refused"
    );
    assert_eq!(guard.last_error(), Some("scope_violation: add refused"));

    let upsert_error = guard
        .upsert(&[scoped("10", Scope::Private(agent("agent:carol")))])
        .expect_err("denied");
    assert_eq!(
        upsert_error,
        CandidateStoreError::ScopeViolation {
            operation: "upsert",
            id: "10".to_string(),
        }
    );
    assert_eq!(guard.last_error(), Some("scope_violation: upsert refused"));

    // All-or-nothing: a batch with one out-of-scope item writes nothing.
    let mixed = vec![
        scoped("5", shared_ada_bob()),
        scoped("6", Scope::Private(agent("agent:bob"))),
    ];
    assert!(guard.add(&mixed).is_err());
    assert_eq!(
        guard
            .source()
            .rows
            .iter()
            .map(|row| row.id.as_str())
            .collect::<Vec<_>>(),
        vec!["1"]
    );
    assert_eq!(guard.source().last_error, None);
}

#[test]
fn unscoped_writes_are_refused_unless_explicitly_allowed() {
    let source = InMemorySource::new(vec![scoped("1", shared_ada_bob())]);
    let mut strict = GuardedCandidateSource::new(source, ada());
    assert!(
        strict
            .add(&[candidate("9", CandidateScope::Unscoped)])
            .is_err()
    );
    assert_eq!(
        strict
            .source()
            .rows
            .iter()
            .map(|row| row.id.as_str())
            .collect::<Vec<_>>(),
        vec!["1"]
    );

    let mut permissive =
        GuardedCandidateSource::new(InMemorySource::new(vec![]), ada()).with_allow_unscoped(true);
    assert_eq!(
        permissive
            .add(&[candidate("9", CandidateScope::Unscoped)])
            .expect("allowed"),
        1
    );
    assert_eq!(
        permissive
            .source()
            .rows
            .iter()
            .map(|row| row.id.as_str())
            .collect::<Vec<_>>(),
        vec!["9"]
    );
}

#[test]
fn in_scope_writes_pass_through_to_a_writable_store() {
    let mut guard = GuardedCandidateSource::new(
        InMemorySource::new(vec![scoped("1", shared_ada_bob())]),
        ada(),
    );
    assert_eq!(
        guard
            .add(&[scoped("5", Scope::Private(agent("agent:ada")))])
            .expect("writes"),
        1
    );
    assert_eq!(
        guard
            .upsert(&[Candidate::new(
                "5",
                "updated",
                "scope isolation",
                CandidateScope::Scoped(Scope::Private(agent("agent:ada"))),
            )
            .with_score(0.9)])
            .expect("writes"),
        1
    );
    let rows = guard.search("isolation", 10);
    assert_eq!(
        rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
        vec!["1", "5"]
    );
}

#[test]
fn a_read_only_backing_store_keeps_its_own_refusal_unchanged() {
    let mut guard = GuardedCandidateSource::new(
        InMemorySource::read_only(vec![scoped("1", shared_ada_bob())]),
        ada(),
    );
    let error = guard
        .add(&[scoped("5", Scope::Private(agent("agent:ada")))])
        .expect_err("read only");
    assert_eq!(
        error,
        CandidateStoreError::ReadOnly {
            name: "caller".to_string(),
            operation: "add",
        }
    );
    assert_eq!(
        error.to_string(),
        "candidate store caller is read-only; add refused"
    );

    // An out-of-scope write on a read-only store is still a scope violation:
    // the guard refuses it before the backing store is reached.
    let scope_error = guard
        .add(&[scoped("6", Scope::Private(agent("agent:bob")))])
        .expect_err("denied");
    assert!(matches!(
        scope_error,
        CandidateStoreError::ScopeViolation { .. }
    ));
}

#[test]
fn delete_is_refused_outright_because_ids_carry_no_scope() {
    let mut guard = GuardedCandidateSource::new(
        InMemorySource::new(vec![
            scoped("1", shared_ada_bob()),
            scoped("2", Scope::Private(agent("agent:ada"))),
        ]),
        ada(),
    );
    let error = guard.delete(&["1".to_string()]).expect_err("refused");
    assert_eq!(error, CandidateStoreError::DeleteRefused);
    assert_eq!(error.to_string(), DELETE_REFUSAL_MESSAGE);
    assert_eq!(guard.last_error(), Some("scope_violation: delete refused"));
    assert_eq!(
        guard
            .source()
            .rows
            .iter()
            .map(|row| row.id.as_str())
            .collect::<Vec<_>>(),
        vec!["1", "2"]
    );
}

#[test]
fn candidates_generate_from_records_and_context_items() {
    let record = episodic_record(
        "rec-1",
        "the record body",
        Scope::Private(agent("agent:ada")),
        "agent:ada",
        1_000,
    );
    let from_record = Candidate::from_record(&record);
    assert_eq!(from_record.id, "rec-1");
    assert_eq!(from_record.content, "the record body");
    assert_eq!(
        from_record.scope,
        CandidateScope::Scoped(Scope::Private(agent("agent:ada")))
    );

    let from_item = Candidate::from_context_item(&item("item-1", "Item", "body", 0.9));
    assert_eq!(from_item.id, "item-1");
    assert_eq!(from_item.scope, CandidateScope::Unscoped);

    let mut guard = GuardedCandidateSource::new(InMemorySource::new(Vec::new()), ada());
    assert!(guard.add(&[from_record]).is_ok());
    assert!(guard.add(&[from_item]).is_err());
}

#[test]
fn the_policy_constants_are_the_audited_ones() {
    assert_eq!(CALLER_IDENTITY_FIELDS, ["agent", "project", "user"]);
    assert_eq!(
        DELETE_REFUSAL_MESSAGE,
        "scope violation: delete refused on a guarded candidate store: \
         ids carry no scope, so ownership cannot be verified at the boundary"
    );
}
