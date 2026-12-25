//! Working-memory (kind F) view assembly: session scoping, TTL expiry, scope
//! authorization, per-record token share and the view budget.

mod common;

use common::*;
use rhizoma_context::*;
use rhizoma_domain::{MemoryStatus, Scope};

const SESSION: &str = "session-working";
const TTL_MS: u64 = 60_000;

fn request<'a>(
    agent: &'a rhizoma_domain::AgentId,
    session: &'a str,
    now_ms: i64,
    budget: usize,
) -> WorkingViewRequest<'a> {
    WorkingViewRequest::new(session, agent, ts(now_ms), TokenBudget::new(budget))
}

#[test]
fn a_live_working_record_is_assembled_into_the_view() {
    let ada = agent("agent:ada");
    let record = working_record(
        "w-1",
        "deploy checklist",
        SESSION,
        TTL_MS,
        256,
        Scope::Global,
        "agent:ada",
        1_000,
    );
    let view = build_working_view(&[record], &request(&ada, SESSION, 30_000, 100)).expect("view");
    assert_eq!(view.session_id, SESSION);
    assert_eq!(view.items.len(), 1);
    assert_eq!(view.items[0].id, Some(id("w-1")));
    assert_eq!(view.items[0].content, "deploy checklist");
    assert!(view.text.contains("deploy checklist"));
    assert!(view.expired.is_empty());
    assert!(view.denied.is_empty());
    assert!(view.over_share.is_empty());
    assert!(!view.truncated);
}

#[test]
fn the_ttl_boundary_is_inclusive_at_expiry() {
    let ada = agent("agent:ada");
    let record = working_record(
        "w-1",
        "deploy checklist",
        SESSION,
        TTL_MS,
        256,
        Scope::Global,
        "agent:ada",
        1_000,
    );
    let live = build_working_view(
        std::slice::from_ref(&record),
        &request(&ada, SESSION, 60_999, 100),
    )
    .expect("view");
    assert_eq!(live.items.len(), 1);
    assert!(live.expired.is_empty());

    let expired =
        build_working_view(&[record], &request(&ada, SESSION, 61_000, 100)).expect("view");
    assert!(expired.items.is_empty());
    assert_eq!(expired.expired, vec![id("w-1")]);
    assert_eq!(expired.tokens_used, 0);
}

#[test]
fn another_sessions_working_records_are_not_part_of_the_view() {
    let ada = agent("agent:ada");
    let mine = working_record(
        "w-1",
        "mine",
        SESSION,
        TTL_MS,
        256,
        Scope::Global,
        "agent:ada",
        1_000,
    );
    let theirs = working_record(
        "w-2",
        "theirs",
        "session-other",
        TTL_MS,
        256,
        Scope::Global,
        "agent:ada",
        1_000,
    );
    let view =
        build_working_view(&[mine, theirs], &request(&ada, SESSION, 2_000, 100)).expect("view");
    assert_eq!(view.items.len(), 1);
    assert_eq!(view.items[0].id, Some(id("w-1")));
    assert!(view.expired.is_empty());
    assert!(view.denied.is_empty());
}

#[test]
fn a_private_record_of_another_agent_is_denied() {
    let ada = agent("agent:ada");
    let secret = working_record(
        "w-1",
        "bob's scratchpad",
        SESSION,
        TTL_MS,
        256,
        Scope::Private(agent("agent:bob")),
        "agent:bob",
        1_000,
    );
    let view = build_working_view(&[secret], &request(&ada, SESSION, 2_000, 100)).expect("view");
    assert!(view.items.is_empty());
    assert_eq!(view.denied, vec![id("w-1")]);
    assert!(view.expired.is_empty());
}

#[test]
fn shared_membership_governs_visibility() {
    let ada = agent("agent:ada");
    let shared = working_record(
        "w-1",
        "shared notes",
        SESSION,
        TTL_MS,
        256,
        Scope::shared(vec![agent("agent:ada"), agent("agent:bob")]).expect("shared"),
        "agent:ada",
        1_000,
    );
    let foreign = working_record(
        "w-2",
        "bob and carol only",
        SESSION,
        TTL_MS,
        256,
        Scope::shared(vec![agent("agent:bob"), agent("agent:carol")]).expect("shared"),
        "agent:bob",
        1_000,
    );
    let view =
        build_working_view(&[shared, foreign], &request(&ada, SESSION, 2_000, 100)).expect("view");
    assert_eq!(view.items.len(), 1);
    assert_eq!(view.items[0].id, Some(id("w-1")));
    assert_eq!(view.denied, vec![id("w-2")]);
}

#[test]
fn a_superseded_working_record_is_not_in_the_view() {
    let ada = agent("agent:ada");
    let record = working_record(
        "w-1",
        "stale task",
        SESSION,
        TTL_MS,
        256,
        Scope::Global,
        "agent:ada",
        1_000,
    )
    .with_invalidation(ts(2_000))
    .expect("invalidates");
    assert_eq!(record.status, MemoryStatus::Superseded);
    let view = build_working_view(&[record], &request(&ada, SESSION, 1_500, 100)).expect("view");
    assert!(view.items.is_empty());
    assert!(view.expired.is_empty());
    assert!(view.denied.is_empty());
}

#[test]
fn non_working_records_are_not_part_of_the_view() {
    let ada = agent("agent:ada");
    let episode = episodic_record("e-1", "an episode", Scope::Global, "agent:ada", 1_000);
    let view = build_working_view(&[episode], &request(&ada, SESSION, 2_000, 100)).expect("view");
    assert!(view.items.is_empty());
    assert_eq!(view.text, "");
}

#[test]
fn the_view_budget_truncates_by_importance() {
    let ada = agent("agent:ada");
    let mut low = working_record(
        "w-low",
        &"l".repeat(40),
        SESSION,
        TTL_MS,
        256,
        Scope::Global,
        "agent:ada",
        1_000,
    );
    low.importance = 0.1;
    let mut high = working_record(
        "w-high",
        &"h".repeat(40),
        SESSION,
        TTL_MS,
        256,
        Scope::Global,
        "agent:ada",
        1_000,
    );
    high.importance = 0.9;
    let view = build_working_view(&[low, high], &request(&ada, SESSION, 2_000, 14)).expect("view");
    assert_eq!(view.items.len(), 1);
    assert_eq!(view.items[0].id, Some(id("w-high")));
    assert!(view.truncated);
    assert!(view.tokens_used <= 14);
}

#[test]
fn a_record_exceeding_its_own_token_budget_is_excluded() {
    let ada = agent("agent:ada");
    let oversized = working_record(
        "w-1",
        "this content costs more than one token",
        SESSION,
        TTL_MS,
        1,
        Scope::Global,
        "agent:ada",
        1_000,
    );
    let view = build_working_view(&[oversized], &request(&ada, SESSION, 2_000, 100)).expect("view");
    assert!(view.items.is_empty());
    assert_eq!(view.over_share, vec![id("w-1")]);
}

#[test]
fn the_view_is_deterministic() {
    let ada = agent("agent:ada");
    let first = working_record(
        "w-1",
        "alpha",
        SESSION,
        TTL_MS,
        256,
        Scope::Global,
        "agent:ada",
        1_000,
    );
    let second = working_record(
        "w-2",
        "beta",
        SESSION,
        TTL_MS,
        256,
        Scope::Global,
        "agent:ada",
        2_000,
    );
    let left = build_working_view(
        &[first.clone(), second.clone()],
        &request(&ada, SESSION, 3_000, 100),
    )
    .expect("view");
    let right =
        build_working_view(&[first, second], &request(&ada, SESSION, 3_000, 100)).expect("view");
    assert_eq!(left, right);
}
